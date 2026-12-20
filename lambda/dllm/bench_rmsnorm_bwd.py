"""Fused RMSNorm backward (+ residual add, + E5M2 cast) vs TE rmsnorm_bwd + torch add + TE delayed-scaling cast, at
the training shape (M 24,576 x N 4096). Accuracy vs the stock sequence and timing sweep over CFG."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer  # noqa: E402
import transformer_engine_torch as tex  # noqa: E402

import rmsnorm_bwd_fused as rf  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
M, N = 3 * 8192, 4096
x = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
w = (1 + 0.1 * torch.randn(N, device=dev)).to(torch.bfloat16)
dy = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 1e-3
g = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 1e-3
_, _, rstd = tex.rmsnorm_fwd(x, w, 1e-5, None, None, tex.DType.kBFloat16, 0, False)
rstd = rstd.reshape(M)


def stock_q():
    return Float8Quantizer(torch.tensor([200.0], device=dev), torch.zeros(1, device=dev), tex.DType.kFloat8E5M2)


def stock():
    dx, dw = tex.rmsnorm_bwd(dy, x, rstd, w, 0, False)
    s = dx + g
    return s, dw, s


def stock_cast():
    s, dw, _ = stock()
    return s, dw, q_ref(s)


q_ref = stock_q()
s_ref, dw_ref, _ = stock()
f8_ref = q_ref(s_ref)
amax_ref = q_ref.amax.clone()

out8 = torch.empty(M, N, device=dev, dtype=torch.float8_e5m2)
amax = torch.zeros(1, device=dev)
sinv = torch.empty(1, device=dev)
scale = torch.tensor([200.0], device=dev)
s_new, dw_new = rf.rmsnorm_bwd(dy, x, rstd, w, g, (out8, scale, amax, sinv, torch.float8_e5m2))
torch.cuda.synchronize()
ne = (s_new != s_ref).sum().item()
print(f"sum: {ne} of {M * N} elements differ ({ne / M / N:.2e}); max |diff| {(s_new.float() - s_ref.float()).abs().max().item():.3e}"
      f" (max |sum| {s_ref.float().abs().max().item():.3e})")
print(f"dgamma rel err {((dw_new.float() - dw_ref.float()).norm() / dw_ref.float().norm()).item():.2e}")
same8 = (out8.view(torch.uint8) == f8_ref._data.view(torch.uint8))
print(f"fp8: bytes equal where sums equal: {bool(same8[s_new == s_ref].all())}; amax {amax.item()} vs TE {amax_ref.item()}"
      f"; scale_inv {sinv.item()} vs {f8_ref._scale_inv.item()}")
s8, _ = rf.rmsnorm_bwd(dy, x, rstd, w, None)
dx_ref, _ = tex.rmsnorm_bwd(dy, x, rstd, w, 0, False)
print(f"no-add dx: {(s8 != dx_ref).sum().item()} differ")


def t(fn, n=50):
    for _ in range(5):
        fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n * 1e3


print(f"TE rmsnorm_bwd alone {t(lambda: tex.rmsnorm_bwd(dy, x, rstd, w, 0, False)):.1f} us")
print(f"stock: rmsnorm_bwd + add {t(stock):.1f} us; + E5M2 cast {t(stock_cast):.1f} us")
best = None
for pps, nw, rows, st in itertools.product((1, 2, 3), (8, 16), (1, 2, 4), (1, 2, 3)):
    rf.CFG.update(progs_per_sm=pps, num_warps=nw, ROWS=rows, STAGES=st)
    try:
        a = t(lambda: rf.rmsnorm_bwd(dy, x, rstd, w, None))
        b = t(lambda: rf.rmsnorm_bwd(dy, x, rstd, w, g))
        c = t(lambda: rf.rmsnorm_bwd(dy, x, rstd, w, g, (out8, scale, amax, sinv, torch.float8_e5m2)))
    except Exception as e:  # noqa: BLE001
        print(f"pps {pps} w {nw} rows {rows} st {st}: {type(e).__name__}")
        continue
    print(f"pps {pps} w {nw} rows {rows} st {st}: norm {a:.1f}  +add {b:.1f}  +add+cast {c:.1f} us", flush=True)
    if best is None or c < best[0]:
        best = (c, pps, nw, rows, st)
print("best +add+cast", best)
