"""Go/no-go for the fc1 + SwiGLU epilogue fusion (1 B200).

1) plain FP8 GEMM at fc1's shape (M 24576, K 4096, N 24576): cuBLAS (torch._scaled_mm) vs Triton TMA persistent,
   config sweep
2) fused fc1_swiglu vs cuBLAS fc1 + swiglu_fp8.swiglu_fwd (cs22): time and numerics
"""

import itertools
import os
import sys

import torch
import transformer_engine.pytorch  # noqa: F401  (loads transformer_engine_torch)
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fc1_swiglu_fp8 as fs  # noqa: E402
import swiglu_fp8  # noqa: E402

M, K, F = int(os.getenv("M", 24576)), 4096, 12288
N = 2 * F
dev = "cuda"
torch.manual_seed(0)
x8 = (torch.randn(M, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
w8 = (torch.randn(N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
sx = torch.tensor([0.02], device=dev)
sw = torch.tensor([0.01], device=dev)
scale = sx * sw


def bench(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n * 1e3


def tflops(us):
    return 2 * M * N * K / (us * 1e-6) / 1e12


cublas = lambda: torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)  # noqa: E731
t_cub = bench(cublas)
ref = cublas()
print(f"cuBLAS fc1 GEMM: {t_cub:.1f} us  {tflops(t_cub):.0f} TFLOP/s", flush=True)

best = None
for bm, bn, bk, st, wp, ws, gm in itertools.product([128], [128, 256], [128], [3, 4, 5], [4, 8], [True, False], [8]):
    cfg = dict(BM=bm, BN=bn, BK=bk, stages=st, warps=wp, ws=ws, group_m=gm)
    try:
        out = fs.mm(x8, w8, scale, cfg=cfg)
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        t = bench(lambda: fs.mm(x8, w8, scale, cfg=cfg))
    except Exception as e:  # noqa: BLE001
        print(f"  mm {cfg}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:150]}", flush=True)
        continue
    print(f"  mm {cfg}: {t:.1f} us {tflops(t):.0f} TFLOP/s ({t / t_cub:.3f}x cuBLAS) rel err {err:.1e}", flush=True)
    if best is None or t < best[0]:
        best = (t, cfg)
print(f"best Triton mm: {best[0]:.1f} us = {best[0] / t_cub:.3f}x cuBLAS, cfg {best[1]}" if best else "no Triton mm ran")

# 2) fused vs cuBLAS + cs22 SwiGLU
q_ref = Float8Quantizer(torch.full((1,), 8.0, device=dev), torch.zeros(1, device=dev), tex.DType.kFloat8E4M3)
t_stock = bench(lambda: swiglu_fp8.swiglu_fwd(cublas(), q_ref))
t_sw = bench(lambda: swiglu_fp8.swiglu_fwd(ref, q_ref))
print(f"stock: cuBLAS + swiglu_fwd {t_stock:.1f} us (swiglu alone {t_sw:.1f} us)", flush=True)
ys = torch.full((1,), 8.0, device=dev)
bestf = None
for bm, bn, bk, st, wp, ws, gm in itertools.product([128], [64, 128], [128], [3, 4], [4, 8], [True, False], [8]):
    cfg = dict(BM=bm, BN=bn, BK=bk, stages=st, warps=wp, ws=ws, group_m=gm)
    try:
        ya = torch.zeros(1, device=dev)
        h, y, ysi = fs.fc1_swiglu(x8, w8, scale, ys, ya, cfg=cfg)
        t = bench(lambda: fs.fc1_swiglu(x8, w8, scale, ys, torch.zeros(1, device=dev), cfg=cfg))
    except Exception as e:  # noqa: BLE001
        print(f"  fused {cfg}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:150]}", flush=True)
        continue
    print(f"  fused {cfg}: {t:.1f} us ({t / t_stock:.3f}x stock)", flush=True)
    if bestf is None or t < bestf[0]:
        bestf = (t, cfg, h, y, ya)
if bestf:
    t, cfg, h, y, ya = bestf
    herr = ((h.float() - ref.float()).norm() / ref.float().norm()).item()
    q2 = Float8Quantizer(torch.full((1,), 8.0, device=dev), torch.zeros(1, device=dev), tex.DType.kFloat8E4M3)
    y_from_h = swiglu_fp8.swiglu_fwd(h, q2)  # SwiGLU of the fused kernel's own h: must match bitwise
    same = (y_from_h._data.view(torch.uint8) == y.view(torch.uint8)).float().mean().item()
    print(f"best fused: {t:.1f} us vs stock {t_stock:.1f} us -> saves {t_stock - t:.1f} us/call ({cfg}); "
          f"h rel err vs cuBLAS {herr:.1e}; y bytes equal to swiglu_fwd(h) {same:.6f}; "
          f"amax {ya.item():.6g} vs {q2.amax.item():.6g}")
