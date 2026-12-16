"""Triton SwiGLU/dSwiGLU + FP8 delayed-scaling cast (swiglu_fp8.py) vs TE's tex.swiglu / tex.dswiglu.

1 GPU, the LLaDA MLP shape (M = 3 x 8192 tokens, F 12288). Checks FP8 bytes, amax, scale_inv, output type, and
times both. Env BLOCK_M / BLOCK_N / WARPS override swiglu_fp8.CFG for tuning.
"""
import os

import torch
import transformer_engine.pytorch  # noqa: F401  (loads transformer_engine_torch)
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

import swiglu_fp8 as S

for k, e in (("BLOCK_M", "BLOCK_M"), ("BLOCK_N", "BLOCK_N"), ("num_warps", "WARPS")):
    if e in os.environ:
        S.CFG[k] = int(os.environ[e])

M, F = 3 * 8192, 12288
dev = "cuda"
torch.manual_seed(0)
x = (torch.randn(M, 2 * F, device=dev) * 2).to(torch.bfloat16)
dy = (torch.randn(M, F, device=dev) * 1e-3).to(torch.bfloat16)


def quant(dtype, scale):
    return Float8Quantizer(torch.full((1,), scale, device=dev), torch.zeros(1, device=dev), dtype,
                           rowwise=True, columnwise=False)


def bench(fn, it=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(it):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / it


def compare(name, ref, out, qr, qo, nbytes):
    a, b = ref._data.view(torch.uint8), out._data.view(torch.uint8)
    same = (a == b).float().mean().item()
    da = (ref.dequantize().float() - out.dequantize().float()).norm() / ref.dequantize().float().norm()
    print(f"CHECK {name}: type ref {type(ref).__name__} ours {type(out).__name__}; transpose ref "
          f"{getattr(ref, '_transpose', None) is not None}; bytes equal {same * 100:.4f}%; rel diff {da.item():.2e}; "
          f"amax ref {qr.amax.item():.6e} ours {qo.amax.item():.6e}; scale_inv ref {ref._scale_inv.item():.6e} "
          f"ours {out._scale_inv.item():.6e}")


for name, fp8, scale in (("fwd", tex.DType.kFloat8E4M3, 40.0), ("bwd", tex.DType.kFloat8E5M2, 2.0e4)):
    qr, qo = quant(fp8, scale), quant(fp8, scale)
    if name == "fwd":
        ref = tex.swiglu(x, qr)
        out = S.swiglu_fwd(x, qo)
        f_te = lambda: tex.swiglu(x, qr)  # noqa: E731
        f_tr = lambda: S.swiglu_fwd(x, qo)  # noqa: E731
        nbytes = x.numel() * 2 + M * F
    else:
        ref = tex.dswiglu(dy, x, qr)
        out = S.dswiglu(dy, x, qo)
        f_te = lambda: tex.dswiglu(dy, x, qr)  # noqa: E731
        f_tr = lambda: S.dswiglu(dy, x, qo)  # noqa: E731
        nbytes = x.numel() * 2 + dy.numel() * 2 + x.numel()
    torch.cuda.synchronize()
    compare(name, ref, out, qr, qo, nbytes)
    t_te, t_tr = bench(f_te), bench(f_tr)
    print(f"RESULT {name} TE {t_te * 1e3:7.1f} us ({nbytes / t_te / 1e9:5.2f} TB/s)  Triton {t_tr * 1e3:7.1f} us "
          f"({nbytes / t_tr / 1e9:5.2f} TB/s)  cfg {S.CFG}")
