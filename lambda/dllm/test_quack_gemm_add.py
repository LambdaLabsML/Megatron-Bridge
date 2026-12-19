"""Go/no-go for folding the residual add into the o_proj / fc2 forward GEMMs (quack gemm_add, D = alpha*A@B + C).

1 B200, per-tensor FP8 E4M3 operands, bf16 residual and output, LLaDA micro-batch M = 24576:
  o_proj: K 4096,  N 4096
  fc2   : K 12288, N 4096
Stock: cuBLAS FP8 GEMM (torch._scaled_mm, the same cublasLt kernels TE uses) -> bf16, then residual add.
Fused: quack gemm_add with C = residual (separate output), default config and autotuned.
"""

import os

import torch
from quack.gemm_interface import gemm_add

dev = "cuda"
M = int(os.getenv("M", 24576))
torch.manual_seed(0)


def bench(fn, n=30):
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


for name, K, N in (("o_proj", 4096, 4096), ("fc2", 12288, 4096)):
    x8 = (torch.randn(M, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    w8 = (torch.randn(N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    res = torch.randn(M, N, device=dev).bfloat16()
    sx, sw = torch.tensor([0.02], device=dev), torch.tensor([0.01], device=dev)
    scale = sx * sw
    ref = (x8.float() @ w8.float().t()) * scale + res.float()

    def stock():
        y = torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
        return y + res

    def gemm_only():
        return torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)

    def add_only():
        return res + res

    out = torch.empty(M, N, dtype=torch.bfloat16, device=dev)

    def fused(tuned):
        return lambda: gemm_add(x8, w8.t(), res, out=out, alpha=scale, out_dtype=torch.bfloat16, tuned=tuned)

    e_stock = ((stock().float() - ref).norm() / ref.norm()).item()
    e_def = ((fused(False)().float() - ref).norm() / ref.norm()).item()
    e_tun = ((fused(True)().float() - ref).norm() / ref.norm()).item()
    print(f"{name}: rel err vs fp32  stock {e_stock:.3e}  quack default {e_def:.3e}  quack tuned {e_tun:.3e}; "
          f"stock vs quack bitwise-equal frac {(stock() == fused(False)()).float().mean().item():.4f}", flush=True)
    for rnd in range(3):
        t = {k: bench(f) for k, f in (("stock", stock), ("gemm", gemm_only), ("add", add_only),
                                       ("q_def", fused(False)), ("q_tuned", fused(True)))}
        print(f"{name} round {rnd}: cuBLAS GEMM + add {t['stock']:.1f} us (GEMM {t['gemm']:.1f}, add {t['add']:.1f}) | "
              f"quack gemm_add default {t['q_def']:.1f} us, tuned {t['q_tuned']:.1f} us "
              f"-> saved {t['stock'] - min(t['q_def'], t['q_tuned']):.1f} us", flush=True)
