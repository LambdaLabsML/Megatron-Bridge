"""fc1 + SwiGLU + FP8 epilogue on quack (1 B200): layout, numerics vs the cs22+ path (cuBLAS + swiglu_fp8), timing.

1) gemm_act with concat_layout=("B", "out"): h must equal cuBLAS bf16 output in TE's [gate | up] layout
2) custom epilogue fc1_swiglu_quack.fc1_swiglu: h, FP8 y bytes and amax vs swiglu_fp8.swiglu_fwd(cuBLAS h)
3) saturation: a y_scale far too large must give +-max FP8, never NaN
4) timing: fused vs cuBLAS + swiglu_fwd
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
import fc1_swiglu_quack as fq  # noqa: E402
from quack.gemm_interface import gemm_act  # noqa: E402

M, K, F = int(os.getenv("M", 24576)), 4096, 12288
N = 2 * F
dev = "cuda"
torch.manual_seed(0)
x8 = (torch.randn(M, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
w8 = (torch.randn(N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
sx = torch.tensor([0.02], device=dev)
sw = torch.tensor([0.01], device=dev)
alpha = sx * sw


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


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def section(name, fn):
    print(f"--- {name}", flush=True)
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        print(f"{name}: FAILED {type(e).__name__}: {str(e)[:400]}", flush=True)
        traceback.print_exc(limit=6)


cublas = lambda: torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)  # noqa: E731
ref = cublas()
y_ref32 = Fn.silu(ref[:, :F].float()) * ref[:, F:].float()
y_scale_val = 448.0 / y_ref32.abs().max().item() / 2  # delayed-scaling-like scale with 2x headroom
print(f"y amax {y_ref32.abs().max().item():.4g}, y_scale {y_scale_val:.4g}", flush=True)


def q_new(scale):
    return Float8Quantizer(torch.full((1,), scale, device=dev), torch.zeros(1, device=dev), tex.DType.kFloat8E4M3)


def s1():
    h, y = gemm_act(x8, w8.t(), activation="swiglu", alpha=alpha, out_dtype=torch.bfloat16,
                    postact_dtype=torch.bfloat16, concat_layout=("B", "out"), tuned=False)
    print(f"gemm_act concat (B,out): h bitwise equal to cuBLAS {(h == ref).float().mean().item():.6f}, "
          f"h rel {rel(h, ref):.1e}; y rel {rel(y, y_ref32):.1e}", flush=True)


def s2():
    q = q_new(y_scale_val)
    y_stock = swiglu_fp8.swiglu_fwd(ref, q)
    stock_bytes = y_stock._data.view(torch.uint8)
    amax_stock = q.amax.item()
    for tuned in (False, True):
        ya = torch.zeros(1, device=dev)
        h, y8, ysi = fq.fc1_swiglu(x8, w8, alpha, torch.full((1,), y_scale_val, device=dev), ya, tuned=tuned)
        torch.cuda.synchronize()
        b = y8.view(torch.uint8)
        same = (b == stock_bytes).float().mean().item()
        off = (b.to(torch.int16) - stock_bytes.to(torch.int16)).abs().max().item()
        deq = y8.float() * ysi
        h_cat = torch.cat([h[:, 0::2], h[:, 1::2]], dim=1)  # interleaved (gate_j, up_j) -> [gate | up]
        print(f"tuned={tuned}: h (de-interleaved) bitwise equal to cuBLAS {(h_cat == ref).float().mean().item():.6f}; "
              f"y8 bytes equal to swiglu_fwd(cuBLAS h) {same:.6f} (max code diff {off}); "
              f"dequant y rel vs fp32 ref {rel(deq, y_ref32):.2e} (stock {rel(y_stock.dequantize().float(), y_ref32):.2e}); "
              f"amax {ya.item():.6g} vs stock {amax_stock:.6g}; scale_inv {ysi.item():.6g}; "
              f"NaN bytes {int(((b & 0x7F) == 0x7F).sum())}", flush=True)


def s5():
    # interleaved dSwiGLU backward vs the [gate | up] kernel on the same values
    ref_il = torch.stack([ref[:, :F], ref[:, F:]], dim=-1).contiguous()  # (M, F, 2)
    dy = (torch.randn(M, F, device=dev) * 1e-3).to(torch.bfloat16)
    q1, q2 = q_new(1e3), q_new(1e3)
    d_cat = swiglu_fp8.dswiglu(dy, ref, q1)
    d_il = swiglu_fp8.dswiglu_interleaved(dy, ref_il, q2)
    torch.cuda.synchronize()
    same = (d_cat._data == d_il._data).float().mean().item()
    print(f"dswiglu_interleaved: shape {tuple(d_il.shape)}, bytes equal to dswiglu {same:.6f}, "
          f"amax {q2.amax.item():.6g} vs {q1.amax.item():.6g}", flush=True)
    t_cat = bench(lambda: swiglu_fp8.dswiglu(dy, ref, q1))
    t_il = bench(lambda: swiglu_fp8.dswiglu_interleaved(dy, ref_il, q2))
    print(f"dswiglu [gate|up] {t_cat:.1f} us, interleaved {t_il:.1f} us", flush=True)


def s3():
    ya = torch.zeros(1, device=dev)
    big = y_scale_val * 64
    _, y8, _ = fq.fc1_swiglu(x8, w8, alpha, torch.full((1,), big, device=dev), ya, tuned=False)
    torch.cuda.synchronize()
    b = y8.view(torch.uint8)
    n_nan = int(((b & 0x7F) == 0x7F).sum())
    n_max = int(((b & 0x7F) == 0x7E).sum())
    print(f"saturation (scale x64): NaN bytes {n_nan}, max-code bytes {n_max} of {b.numel()}, "
          f"|y8| max {y8.float().abs().max().item()}", flush=True)


def s4():
    q = q_new(y_scale_val)
    t_stock = bench(lambda: swiglu_fp8.swiglu_fwd(cublas(), q))
    print(f"stock cuBLAS + swiglu_fwd: {t_stock:.1f} us", flush=True)
    ys = torch.full((1,), y_scale_val, device=dev)
    ya = torch.zeros(1, device=dev)
    h = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
    y8 = torch.empty(M, F, dtype=torch.float8_e4m3fn, device=dev)
    for tuned in (False, True):
        t = bench(lambda: fq.fc1_swiglu(x8, w8, alpha, ys, ya, tuned=tuned, h=h, y8=y8))
        print(f"fused quack tuned={tuned}: {t:.1f} us ({t / t_stock:.3f}x stock, saves {t_stock - t:.1f} us/call)",
              flush=True)


section("2 numerics", s2)
section("3 saturation", s3)
section("4 timing", s4)
section("5 interleaved backward", s5)
