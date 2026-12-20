"""Triton RMSNorm forward + FP8 (rmsnorm_fwd_fp8) vs TE rmsnorm_fwd with a delayed-scaling E4M3 output quantizer:
bitwise check (FP8 bytes, rstd, amax) and timing sweep at M 24,576 x N 4096 (1 GPU)."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer  # noqa: E402
import transformer_engine_torch as tex  # noqa: E402

import rmsnorm_fwd_fp8 as rf  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
M, N = 3 * 8192, 4096
eps = 1e-5
x = (torch.randn(M, N, device=dev) * 3).to(torch.bfloat16)
w = (1 + 0.1 * torch.randn(N, device=dev)).to(torch.bfloat16)
for zc in (False,):
    q = Float8Quantizer(torch.tensor([60.0], device=dev), torch.zeros(1, device=dev), tex.DType.kFloat8E4M3)
    q.set_usage(rowwise=True, columnwise=False)
    y, _, rstd_ref = tex.rmsnorm_fwd(x, w, eps, None, q, tex.DType.kFloat8E4M3, 0, zc)
    torch.cuda.synchronize()
    amax = torch.zeros(1, device=dev)
    out, rstd, sinv = rf.rmsnorm_fwd_fp8(x, w, eps, q.scale, amax, torch.float8_e4m3fn, zc)
    torch.cuda.synchronize()
    ref8 = y._data.view(torch.uint8).reshape(M, N)
    ne = (out.view(torch.uint8) != ref8).sum().item()
    print(f"zc {zc}: fp8 bytes differing {ne} of {M * N}; rstd equal {torch.equal(rstd, rstd_ref.reshape(M))} "
          f"(max rel {((rstd - rstd_ref.reshape(M)).abs() / rstd_ref.reshape(M)).max().item():.2e}); "
          f"amax {amax.item()} vs TE {q.amax.item()}; scale_inv {sinv.item()} vs {y._scale_inv.item()}", flush=True)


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


print(f"TE rmsnorm_fwd -> E4M3: {t(lambda: tex.rmsnorm_fwd(x, w, eps, None, q, tex.DType.kFloat8E4M3, 0, False)):.1f} us")
best = None
for pps, nw, rows, st in itertools.product((1, 2), (4, 8, 16), (1, 2, 4), (2, 3, 4)):
    rf.CFG.update(progs_per_sm=pps, num_warps=nw, ROWS=rows, STAGES=st)
    try:
        us = t(lambda: rf.rmsnorm_fwd_fp8(x, w, eps, q.scale, amax, torch.float8_e4m3fn))
    except Exception as e:  # noqa: BLE001
        print(f"pps {pps} w {nw} rows {rows} st {st}: {type(e).__name__}")
        continue
    print(f"pps {pps} w {nw} rows {rows} st {st}: {us:.1f} us", flush=True)
    if best is None or us < best[0]:
        best = (us, pps, nw, rows, st)
print("best", best)
