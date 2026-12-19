"""Go/no-go for an fc1 + SwiGLU epilogue built on quack's CuTe-DSL SM100 GEMM (1 B200).

1) plain per-tensor FP8 GEMM at fc1's shape (M 24576, K 4096, N 2F 24576): cuBLAS (torch._scaled_mm) vs quack.gemm
   (autotuned and default config)
2) quack.gemm_act(activation="swiglu", concat_layout=("B",)): writes h (bf16 pre-activation, [gate | up]) and
   y = silu(gate) * up (bf16) in the GEMM epilogue, vs cuBLAS + SwiGLU kernels. FP8 output with fc2's delayed scale
   is not in stock quack; this measures whether the GEMM + epilogue can keep up with cuBLAS at all.
"""

import os
import sys
import traceback

import torch
import torch.nn.functional as Fn
import transformer_engine.pytorch  # noqa: F401  (loads transformer_engine_torch)
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import swiglu_fp8  # noqa: E402

from quack.gemm_interface import gemm, gemm_act  # noqa: E402

M, K, F = int(os.getenv("M", 24576)), 4096, 12288
N = 2 * F
dev = "cuda"
torch.manual_seed(0)
x8 = (torch.randn(M, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
w8 = (torch.randn(N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)  # [gate; up] rows, as TE stores fc1
sx = torch.tensor([0.02], device=dev)
sw = torch.tensor([0.01], device=dev)
scale = sx * sw
B = w8.t()  # (K, N), K contiguous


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


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def attempt(name, fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        print(f"{name}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}", flush=True)
        traceback.print_exc(limit=4)
        return None


cublas = lambda: torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)  # noqa: E731
t_cub = bench(cublas)
ref = cublas()
print(f"cuBLAS fc1 GEMM: {t_cub:.1f} us  {tflops(t_cub):.0f} TFLOP/s", flush=True)

# 1) plain GEMM
for tuned in (False, True):
    def run(tuned=tuned):
        f = lambda: gemm(x8, B, alpha=scale, out_dtype=torch.bfloat16, tuned=tuned)  # noqa: E731
        out = f()
        t = bench(f)
        print(f"quack.gemm tuned={tuned}: {t:.1f} us {tflops(t):.0f} TFLOP/s ({t / t_cub:.3f}x cuBLAS) "
              f"rel err vs cuBLAS {rel(out, ref):.1e}", flush=True)
    attempt(f"quack.gemm tuned={tuned}", run)

# 2) GEMM + SwiGLU epilogue
g_ref, u_ref = ref[:, :F], ref[:, F:]
y_ref = Fn.silu(g_ref.float()) * u_ref.float()
q_ref = Float8Quantizer(torch.full((1,), 8.0, device=dev), torch.zeros(1, device=dev), tex.DType.kFloat8E4M3)
t_stock_fp8 = bench(lambda: swiglu_fp8.swiglu_fwd(cublas(), q_ref))
t_sw = bench(lambda: swiglu_fp8.swiglu_fwd(ref, q_ref))
t_stock_bf16 = bench(lambda: (lambda h: Fn.silu(h[:, :F]) * h[:, F:])(cublas()))
print(f"stock: cuBLAS + swiglu_fwd(FP8 out) {t_stock_fp8:.1f} us (swiglu alone {t_sw:.1f} us); "
      f"cuBLAS + torch silu*up (bf16) {t_stock_bf16:.1f} us", flush=True)

for tuned in (False, True):
    for store_preact in (True, False):
        def run(tuned=tuned, store_preact=store_preact):
            f = lambda: gemm_act(x8, B, activation="swiglu", alpha=scale, out_dtype=torch.bfloat16,  # noqa: E731
                                 postact_dtype=torch.bfloat16, store_preact=store_preact,
                                 concat_layout=("B",), tuned=tuned)
            h, y = f()
            t = bench(f)
            msg = (f"quack.gemm_act swiglu tuned={tuned} store_preact={store_preact}: {t:.1f} us "
                   f"({t / t_stock_fp8:.3f}x stock FP8, saves {t_stock_fp8 - t:.1f} us); y rel err {rel(y, y_ref):.1e}")
            if h is not None:
                msg += f"; h rel err vs cuBLAS {rel(h, ref):.1e}"
            print(msg, flush=True)
        attempt(f"gemm_act tuned={tuned} store_preact={store_preact}", run)

# FP8 postact (plain cast, no scale) just to see whether the epilogue accepts an fp8 aux output
def run_fp8():
    f = lambda: gemm_act(x8, B, activation="swiglu", alpha=scale, out_dtype=torch.bfloat16,  # noqa: E731
                         postact_dtype=torch.float8_e4m3fn, concat_layout=("B",), tuned=False)
    h, y = f()
    t = bench(f)
    print(f"quack.gemm_act swiglu postact fp8 (unscaled): {t:.1f} us; y rel err {rel(y.float(), y_ref):.1e}", flush=True)
attempt("gemm_act fp8 postact", run_fp8)
