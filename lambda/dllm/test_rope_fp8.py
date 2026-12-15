"""Check lambda/dllm/rope_fp8.py against the stock TE path, and time both (1 GPU).

Stock: TE fused QKV RoPE -> DotProductAttention (FP8 current scaling: concat + amax + cast inside TE).
New:   Triton RoPE+amax / RoPE+cast -> DotProductAttention with FP8 inputs, bf16_backward=True.
"""

import os
import sys

import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.common.recipe import Float8CurrentScaling
from transformer_engine.pytorch.attention.rope import apply_fused_qkv_rotary_pos_emb
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rope_fp8  # noqa: E402
from rope_fp8 import RopeQKVFP8, rope_quantize_qkv  # noqa: E402

S, B, H, D = int(os.getenv("S", 8192)), int(os.getenv("B", 3)), 32, 128
dev = "cuda"
torch.manual_seed(0)
inv_freq = 1.0 / (500000.0 ** (torch.arange(0, D, 2, device=dev, dtype=torch.float32) / D))
f = torch.outer(torch.arange(S, device=dev, dtype=torch.float32), inv_freq)
freqs = torch.cat([f, f], dim=-1)[:, None, None, :].contiguous()  # [S,1,1,D] like MCore RotaryEmbedding
mixed = (torch.randn(S, B, H, 3 * D, device=dev) * 2).to(torch.bfloat16)
mixed[100, 1, 5, 7] = 37.0  # a clear outlier sets amax
dout = torch.randn(S, B, H * D, device=dev).to(torch.bfloat16)
recipe = Float8CurrentScaling(fp8_dpa=True)
autocast = getattr(te, "autocast", None) or te.fp8_autocast


def make_dpa():
    # fresh module per run: FP8 DPA keeps delayed-scaling amax history for S/dP, so a reused module
    # gives different numerics on every call
    return te.DotProductAttention(H, D, attn_mask_type="no_mask", qkv_format="sbhd", attention_dropout=0.0)


def stock(x):
    q, k, v = apply_fused_qkv_rotary_pos_emb(x, freqs, freqs, [D, D, D])
    with autocast(enabled=True, recipe=recipe):
        return make_dpa()(q, k, v)


def new(x):
    with autocast(enabled=True, recipe=recipe):
        q, k, v = RopeQKVFP8.apply(x, freqs, H, D)
        return make_dpa()(q, k, v, bf16_backward=True)


def run(fn):
    x = mixed.clone().requires_grad_(True)
    out = fn(x)
    out.backward(dout)
    return out.detach(), x.grad


# 1) quantized bytes + scale vs TE's combine_and_quantize equivalent
q, k, v = apply_fused_qkv_rotary_pos_emb(mixed, freqs, freqs, [D, D, D])
ref = Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, dev, columnwise=False)(
    torch.cat([t.reshape(-1) for t in (q, k, v)])
)
buf, scale_inv = rope_quantize_qkv(mixed, freqs.view(S, D))
mism = (buf.view(torch.uint8).reshape(-1) != ref._data.reshape(-1)).sum().item()
print(f"fp8 bytes mismatching: {mism} / {buf.numel()}  scale_inv new {scale_inv.item():.9g} stock {ref._scale_inv.item():.9g}")

# 2) end to end: attention output and dQKV
o_s, g_s = run(stock)
o_n, g_n = run(new)
o_s2, g_s2 = run(stock)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


print(f"out  max|diff| new-stock {(o_n.float() - o_s.float()).abs().max().item():.3e}  rel {rel(o_n, o_s):.3e}")
print(f"dqkv rel new-stock {rel(g_n, g_s):.3e}   stock-stock (run-to-run) {rel(g_s2, g_s):.3e}")


# 3) timing
def bench(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


qz = Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, dev, columnwise=False)


def stock_prep():
    q, k, v = apply_fused_qkv_rotary_pos_emb(mixed, freqs, freqs, [D, D, D])
    qz(torch.cat([t.reshape(-1) for t in (q, k, v)]))


for ab, aw, pp, cb, cw in [(32, 4, 8, 16, 4), (16, 4, 8, 16, 4), (64, 8, 4, 16, 4), (32, 4, 16, 32, 4),
                            (32, 4, 8, 32, 8), (32, 4, 8, 8, 4), (64, 4, 8, 64, 8), (128, 8, 4, 32, 4)]:
    rope_fp8.CFG.update(amax_block=ab, amax_warps=aw, amax_progs_per_sm=pp, cast_block=cb, cast_warps=cw)
    rope_fp8._trig_cache.clear()
    fr = freqs.view(S, D)
    t_all = bench(lambda: rope_quantize_qkv(mixed, fr))
    print(f"cfg amax(block {ab}, warps {aw}, progs/SM {pp}) cast(block {cb}, warps {cw}): {t_all:.3f} ms "
          f"= {(mixed.numel() * 2 * 2 + mixed.numel()) / t_all / 1e9:.2f} TB/s effective")
rope_fp8.CFG.update(amax_block=32, amax_warps=4, amax_progs_per_sm=8, cast_block=16, cast_warps=4)
print(f"rope+quantize  stock {bench(stock_prep):.3f} ms   new {bench(lambda: rope_quantize_qkv(mixed, freqs.view(S, D))):.3f} ms")
print(f"rope+attn fwd+bwd  stock {bench(lambda: run(stock)):.3f} ms   new {bench(lambda: run(new)):.3f} ms")
