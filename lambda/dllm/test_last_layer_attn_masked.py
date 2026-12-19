"""Phase B of the masked last layer (cs45), attention part, 1 GPU: masked queries only vs the full-query path.

Both paths start from the same mixed QKV (bf16) and RoPE freqs and run rope_fp8 (Triton RoPE + FP8) -> TE FP8
DotProductAttention (cuDNN forward, FA4 FP8 single-pass backward via fa4_fp8_bwd) under per-tensor current scaling:

  full : no_mask attention over all 8192 queries; the loss reads O at masked positions only (unmasked rows get zero
         dO, as in cs44 where those rows are dead)
  padq : q rows reordered per sequence (masked first), padding mask on q (cu_seqlens_q = masked counts), O rows
         gathered back in (s, b) order of the masked positions (last_layer_attn_masked.py's path)

Checks: O at masked rows and d(mixed QKV) of padq vs full, both vs a BF16 (non-FP8) run of the full path; fallback
counters; fwd+bwd time.
"""

import os
import sys

sys.path.insert(0, os.environ.get("FA4_DIR", "/data/dj-dllms-optimization/ref/fa4_probe/fp8bwd_v3"))
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import transformer_engine.pytorch as te  # noqa: E402
from transformer_engine.common.recipe import Float8CurrentScaling, Format  # noqa: E402

import fa4_fp8_bwd  # noqa: E402
import rope_fp8  # noqa: E402

S, B, H, D = 8192, 3, 32, 128
FRAC = float(os.environ.get("FRAC", "0.5"))
dev = "cuda"
torch.manual_seed(0)
mixed = (torch.randn(S, B, H, 3 * D, device=dev) * 2.0).bfloat16()  # Megatron passes [s, b, np, 3 * hn]
inv_freq = 1.0 / (500000.0 ** (torch.arange(0, D, 2, device=dev).float() / D))
f = torch.outer(torch.arange(S, device=dev).float(), inv_freq)
freqs = torch.cat([f, f], -1).reshape(S, 1, 1, D).contiguous()
G = torch.randn(S, B, H * D, device=dev).bfloat16()
# masked fraction varies per sequence, like MDLM's t ~ U(0, 1) per sample
fr = torch.tensor([FRAC * 0.4, FRAC, min(1.0, FRAC * 1.6)], device=dev)
sel = torch.rand(S, B, device=dev) < fr[None, :]
recipe = Float8CurrentScaling(fp8_format=Format.HYBRID, fp8_dpa=True)
fa4_fp8_bwd.install()


def plan(sel):
    bidx = torch.arange(B, device=dev)
    order = torch.sort((~sel).to(torch.int8), dim=0, stable=True).indices
    qperm = (order * B + bidx).reshape(-1)
    qinv = torch.empty_like(qperm)
    qinv[qperm] = torch.arange(S * B, device=dev)
    n_b = sel.sum(0, dtype=torch.int32)
    cu_q = torch.cat([torch.zeros(1, dtype=torch.int32, device=dev), n_b.cumsum(0, dtype=torch.int32)])
    cu_kv = torch.arange(B + 1, dtype=torch.int32, device=dev) * S
    flat_sel = sel.reshape(-1).nonzero().squeeze(1)
    jrank = (sel.cumsum(0) - 1).reshape(-1)
    o_idx = jrank.index_select(0, flat_sel) * B + flat_sel % B
    return qperm, qinv, cu_q, cu_kv, flat_sel, o_idx


P = plan(sel)
dpa_full = te.DotProductAttention(H, D, attn_mask_type="no_mask", qkv_format="sbhd", attention_dropout=0.0,
                                  layer_number=1)
dpa_padq = te.DotProductAttention(H, D, attn_mask_type="padding", qkv_format="sbhd", attention_dropout=0.0,
                                  layer_number=2)
g_sel = G.reshape(S * B, -1).index_select(0, P[4])
G_masked = G * sel[:, :, None]


def run(mode, fp8=True):
    x = mixed.detach().clone().requires_grad_(True)
    qperm, qinv, cu_q, cu_kv, flat_sel, o_idx = P
    if not fp8:  # BF16 reference: plain RoPE in fp32 on q / k, TE bf16 attention
        from transformer_engine.pytorch.attention.rope import apply_rotary_pos_emb
        q, k, v = x.view(S, B, H, 3 * D).split([D, D, D], -1)
        q, k = [apply_rotary_pos_emb(t.float(), freqs).bfloat16() for t in (q, k)]
        o = dpa_full(q, k, v.contiguous()) * sel[:, :, None]  # dead rows
        (o.float() * G.float()).sum().backward()
        return o.reshape(S * B, -1).index_select(0, flat_sel).float(), x.grad.float()
    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
        if mode == "full":
            q, k, v = rope_fp8.RopeQKVFP8.apply(x, freqs, H, D)
            o = dpa_full(q, k, v, bf16_backward=True)
            out = o.reshape(S * B, -1).index_select(0, flat_sel)
            loss_g = g_sel
        else:
            q, k, v = rope_fp8.RopeQKVFP8.apply(x, freqs, H, D, qperm, qinv)
            o = dpa_padq(q, k, v, qkv_format="sbhd", cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv, max_seqlen_q=S,
                         max_seqlen_kv=S, attn_mask_type="padding", bf16_backward=True)
            out = o.reshape(S * B, -1).index_select(0, o_idx)
            loss_g = g_sel
    (out.float() * loss_g.float()).sum().backward()
    return out.detach().float(), x.grad.float()


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


ref_o, ref_g = run("full", fp8=False)
res = {}
for mode in ("full", "padq"):
    for i in range(3):  # FA4's dS scale is delayed per layer: compare the 3rd call
        o, g = run(mode)
    res[mode] = (o, g)
    print(f"{mode}: O rel err vs BF16 {rel(o, ref_o):.3e}  dQKV rel err vs BF16 {rel(g, ref_g):.3e}  "
          f"(dq {rel(g.view(S, B, H, 3 * D)[..., :D], ref_g.view(S, B, H, 3 * D)[..., :D]):.3e}, "
          f"dk {rel(g.view(S, B, H, 3 * D)[..., D:2 * D], ref_g.view(S, B, H, 3 * D)[..., D:2 * D]):.3e}, "
          f"dv {rel(g.view(S, B, H, 3 * D)[..., 2 * D:], ref_g.view(S, B, H, 3 * D)[..., 2 * D:]):.3e})", flush=True)
(o1, g1), (o2, g2) = res["full"], res["padq"]
print(f"padq vs full: O rel {rel(o2, o1):.3e} (bitwise equal {torch.equal(o1, o2)}), dQKV rel {rel(g2, g1):.3e}; "
      f"dq at unmasked positions max |.| {g2.view(S, B, H, 3 * D)[..., :D][~sel].abs().max().item():.3e}; "
      f"finite {bool(torch.isfinite(g2).all())}", flush=True)
print(f"masked rows per sequence {sel.sum(0).tolist()} of {S}; fa4 stats {fa4_fp8_bwd.stats}", flush=True)


def bench(mode, n=20):
    for _ in range(3):
        run(mode)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        run(mode)
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


for _ in range(2):
    tf, tp = bench("full"), bench("padq")
    print(f"rope + attention fwd + bwd (incl. clone / gather): full {tf:.2f} ms, padq {tp:.2f} ms ({tp / tf:.2f}x)",
          flush=True)
