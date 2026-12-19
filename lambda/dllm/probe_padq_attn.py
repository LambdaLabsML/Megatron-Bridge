"""Phase-B feasibility (last layer, masked queries only): FP8 current-scaling DPA (cuDNN, sbhd) with a padding mask
on the queries only. Per sequence b the first n_b query rows are real (the masked positions moved to the front),
the rest are padding; keys / values are the full 8192. 1 B200, stock TE (no FA4 backward).

Checks: (1) is it accepted / which backend; (2) outputs of the real rows vs no_mask attention on the same queries;
(3) fwd and fwd+bwd time vs the no-mask full-sequence call, for a few n_b mixes.
"""
import os

import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Float8CurrentScaling

S, B, H, D = 8192, 3, 32, 128
dev = "cuda"
torch.manual_seed(0)
recipe = Float8CurrentScaling(fp8_dpa=True)
autocast = getattr(te, "autocast", None) or te.fp8_autocast
q0, k0, v0 = [torch.randn(S, B, H, D, device=dev).to(torch.bfloat16) for _ in range(3)]
dout = torch.randn(S, B, H * D, device=dev).to(torch.bfloat16)
full = te.DotProductAttention(H, D, attn_mask_type="no_mask", qkv_format="sbhd", attention_dropout=0.0)
padq = te.DotProductAttention(H, D, attn_mask_type="padding", qkv_format="sbhd", attention_dropout=0.0,
                              attention_type="cross")


def run(mod, n=None, bwd=True):
    q, k, v = [t.clone().requires_grad_(bwd) for t in (q0, k0, v0)]
    kw = {}
    if n is not None:
        qm = torch.arange(S, device=dev)[None, :] >= torch.tensor(n, device=dev)[:, None]  # True = padded
        kw["attention_mask"] = (qm[:, None, None, :], torch.zeros(B, 1, 1, S, dtype=torch.bool, device=dev))
    with autocast(enabled=recipe is not None, recipe=recipe):
        o = mod(q, k, v, **kw)
    if bwd:
        o.backward(dout)
    return o


def bench(fn, n=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def check(tag):
    o_full = run(full, bwd=False).detach()
    for i in range(3):
        o2 = run(full, bwd=False).detach()
        print(f"{tag} no_mask call {i + 2} vs call 1: rel {((o2.float() - o_full.float()).norm() / o_full.float().norm()).item():.2e}",
              flush=True)
    for n in ([8192, 8192, 8192], [4096, 4096, 4096], [1024, 4096, 7168], [4096, 4096, 4096], [8192, 8192, 8192]):
        try:
            o = run(padq, n, bwd=False).detach()
            errs = []
            for b in range(B):
                r, f = o[: n[b], b].float(), o_full[: n[b], b].float()
                errs.append(((r - f).norm() / f.norm()).item())
            tail = o[max(n):].float().abs().max().item() if max(n) < S else 0.0
            print(f"{tag} n={n}: real-row rel diff vs no_mask {['%.2e' % e for e in errs]}  |pad rows| max {tail:.2e}",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{tag} n={n}: FAILED {type(e).__name__}: {str(e)[:500]}", flush=True)


check("fp8")
_r = recipe
recipe = None
check("bf16")
recipe = _r
