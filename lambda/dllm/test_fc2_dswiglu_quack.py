"""fc2 dgrad + dSwiGLU + FP8 epilogue on quack (1 B200), and the exact-arithmetic fc1 forward epilogue.

0) PTX of the Triton swiglu_fp8 kernels (exp / div / fma instruction choice the exact variants copy)
1) forward: fc1_swiglu(exact=True / False) y8 bytes vs cuBLAS + swiglu_fwd
2) backward numerics: fc2_dgrad_dswiglu(exact / fast) vs cuBLAS dgrad (E5M2 x E4M3) + dswiglu_interleaved; fp32 ref
3) E5M2 saturation: no NaN / inf codes
4) timing (alternating): stock vs fused exact vs fused fast; W2 N-major (as stored) vs K-major
"""

import os
import re
import sys
import traceback

import torch
import torch.nn.functional as Fn
import transformer_engine.pytorch  # noqa: F401
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fc1_swiglu_quack as fq  # noqa: E402  (installs quack_mixed_fp8 first)
import fc2_dswiglu_quack as bq  # noqa: E402
import swiglu_fp8  # noqa: E402

M, H, F = int(os.getenv("M", 24576)), 4096, 12288
dev = "cuda"
torch.manual_seed(0)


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
        print(f"{name}: FAILED {type(e).__name__}: {str(e)[:600]}", flush=True)
        traceback.print_exc(limit=8)


def q_new(scale, dt=tex.DType.kFloat8E5M2):
    return Float8Quantizer(torch.full((1,), scale, device=dev), torch.zeros(1, device=dev), dt)


def bytes_cmp(a8, b8):
    a, b = a8.view(torch.uint8), b8.view(torch.uint8)
    same = (a == b).float().mean().item()
    off = (a.to(torch.int16) - b.to(torch.int16)).abs().max().item()
    return f"bytes equal {same:.6f} (max code diff {off})"


# ---- data: forward operands (as test_fc1_swiglu_quack) and backward operands
x8 = (torch.randn(M, H, device=dev) * 0.5).to(torch.float8_e4m3fn)
w1 = (torch.randn(2 * F, H, device=dev) * 0.5).to(torch.float8_e4m3fn)
sx, sw1 = torch.tensor([0.02], device=dev), torch.tensor([0.01], device=dev)
h_cat = torch._scaled_mm(x8, w1.t(), scale_a=sx, scale_b=sw1, out_dtype=torch.bfloat16)  # [gate | up]
h_il = torch.stack([h_cat[:, :F], h_cat[:, F:]], dim=-1).contiguous()  # (M, F, 2) as fc1_swiglu_quack stores it
y32 = Fn.silu(h_cat[:, :F].float()) * h_cat[:, F:].float()
y_scale_val = 448.0 / y32.abs().max().item() / 2

dO = torch.randn(M, H, device=dev) * 1e-3
s_dO = 57344.0 / dO.abs().max().item() / 2
dO8 = (dO * s_dO).to(torch.float8_e5m2)
sdo_inv = torch.tensor([1.0 / s_dO], device=dev)
w2 = (torch.randn(H, F, device=dev) * 0.5).to(torch.float8_e4m3fn)  # fc2 weight [out=H, in=F]
sw2 = torch.tensor([0.01], device=dev)
alpha_b = sdo_inv * sw2
w2_k = w2.t().contiguous().t()  # same values, column-major (K-major as B)


def cublas_dgrad():
    return torch._scaled_mm(dO8, w2_k, scale_a=sdo_inv, scale_b=sw2, out_dtype=torch.bfloat16)


dY = cublas_dgrad()
a32, b32 = h_cat[:, :F].float(), h_cat[:, F:].float()
s32 = torch.sigmoid(a32)
dY32 = (dO8.float() @ w2.float()) * alpha_b  # fp32 reference of the GEMM
da32 = dY32 * b32 * s32 * (1 + a32 * (1 - s32))
db32 = dY32 * a32 * s32
ref32 = torch.cat([da32, db32], dim=1)
g_scale_val = 57344.0 / ref32.abs().max().item() / 2
del dY32, a32, b32, s32, da32, db32
print(f"y amax {y32.abs().max().item():.4g} scale {y_scale_val:.4g}; dH amax {ref32.abs().max().item():.4g} "
      f"scale {g_scale_val:.4g}", flush=True)


def s0():
    for name, k in (("_swiglu_fwd_kernel", swiglu_fp8._swiglu_fwd_kernel),
                    ("_dswiglu_il_kernel", swiglu_fp8._dswiglu_il_kernel)):
        q = q_new(y_scale_val, tex.DType.kFloat8E4M3)
        if name == "_swiglu_fwd_kernel":
            swiglu_fp8.swiglu_fwd(h_cat, q)
        else:
            swiglu_fp8.dswiglu_interleaved(dY, h_il, q_new(g_scale_val))
        cache = k.device_caches[0][0] if hasattr(k, "device_caches") else k.cache[0]
        comp = next(iter(cache.values()))
        ptx = comp.asm["ptx"]
        ops = sorted({m.group(0) for m in re.finditer(r"\b(ex2|div|rcp|fma|neg|sub|add|mul)\.[a-z0-9.]+", ptx)})
        print(f"{name} PTX float ops: {ops}", flush=True)
        body = [ln.strip() for ln in ptx.splitlines() if re.search(r"\b(ex2|div|rcp)\.", ln)]
        print("   " + "\n   ".join(body[:6]), flush=True)


def s1():
    q = q_new(y_scale_val, tex.DType.kFloat8E4M3)
    y_stock = swiglu_fp8.swiglu_fwd(h_cat, q)
    for exact in (False, True):
        ya = torch.zeros(1, device=dev)
        h, y8, ysi = fq.fc1_swiglu(x8, w1, sx * sw1, torch.full((1,), y_scale_val, device=dev), ya, exact=exact)
        torch.cuda.synchronize()
        hc = torch.cat([h[:, 0::2], h[:, 1::2]], dim=1)
        print(f"fwd exact={exact}: h equal {(hc == h_cat).float().mean().item():.6f}; y8 {bytes_cmp(y8, y_stock._data)}; "
              f"amax {ya.item():.7g} vs stock {q.amax.item():.7g}; dequant rel vs fp32 "
              f"{rel(y8.float() * ysi, y32):.3e} (stock {rel(y_stock.dequantize().float(), y32):.3e})", flush=True)


def s2():
    q = q_new(g_scale_val)
    stock = swiglu_fp8.dswiglu_interleaved(dY, h_il, q)
    torch.cuda.synchronize()
    st = stock._data.view(torch.float8_e5m2)
    print(f"stock: amax {q.amax.item():.7g}, dequant rel vs fp32 {rel(st.float() / g_scale_val, ref32):.3e}", flush=True)
    for exact in (True, False):
        for wname, wB in (("N-major", w2), ("K-major", w2_k)):
            ga = torch.zeros(1, device=dev)
            out, sinv = bq.fc2_dgrad_dswiglu(dO8, wB, h_il, alpha_b, torch.full((1,), g_scale_val, device=dev), ga,
                                             exact=exact)
            torch.cuda.synchronize()
            print(f"bwd exact={exact} W2 {wname}: {bytes_cmp(out, st)}; amax {ga.item():.7g}; "
                  f"dequant rel vs fp32 {rel(out.float() * sinv, ref32):.3e}", flush=True)


def s3():
    ga = torch.zeros(1, device=dev)
    out, _ = bq.fc2_dgrad_dswiglu(dO8, w2, h_il, alpha_b, torch.full((1,), g_scale_val * 64, device=dev), ga)
    torch.cuda.synchronize()
    b = out.view(torch.uint8) & 0x7F
    print(f"saturation x64: NaN/inf codes {int((b >= 0x7C).sum())}, max-code {int((b == 0x7B).sum())} of {b.numel()}",
          flush=True)


def s4():
    q = q_new(g_scale_val)
    gs = torch.full((1,), g_scale_val, device=dev)
    ga = torch.zeros(1, device=dev)
    out = torch.empty(M, 2 * F, dtype=torch.float8_e5m2, device=dev)
    fns = {
        "stock cuBLAS + dswiglu_il": lambda: swiglu_fp8.dswiglu_interleaved(cublas_dgrad(), h_il, q),
        "cuBLAS dgrad only": cublas_dgrad,
        "fused exact N-major": lambda: bq.fc2_dgrad_dswiglu(dO8, w2, h_il, alpha_b, gs, ga, exact=True, out=out),
        "fused fast N-major": lambda: bq.fc2_dgrad_dswiglu(dO8, w2, h_il, alpha_b, gs, ga, exact=False, out=out),
        "fused fast K-major": lambda: bq.fc2_dgrad_dswiglu(dO8, w2_k, h_il, alpha_b, gs, ga, exact=False, out=out),
    }
    ts = {k: [] for k in fns}
    for _ in range(5):
        for k, fn in fns.items():
            ts[k].append(bench(fn))
    base = sorted(ts["stock cuBLAS + dswiglu_il"])[2]
    for k, v in ts.items():
        med = sorted(v)[2]
        print(f"{k}: median {med:.1f} us ({med / base:.3f}x stock)  all {[round(t) for t in v]}", flush=True)
    yS = torch.full((1,), y_scale_val, device=dev)
    ya = torch.zeros(1, device=dev)
    hb = torch.empty(M, 2 * F, dtype=torch.bfloat16, device=dev)
    yb = torch.empty(M, F, dtype=torch.float8_e4m3fn, device=dev)
    tf = {False: [], True: []}
    for _ in range(5):
        for ex in (False, True):
            tf[ex].append(bench(lambda: fq.fc1_swiglu(x8, w1, sx * sw1, yS, ya, h=hb, y8=yb, exact=ex)))
    print(f"fwd fused fp32-math median {sorted(tf[False])[2]:.1f} us, exact median {sorted(tf[True])[2]:.1f} us",
          flush=True)


for name, fn in (("0 triton ptx", s0), ("1 forward exact", s1), ("2 backward numerics", s2), ("3 saturation", s3),
                 ("4 timing", s4)):
    if os.getenv("ONLY") and name[0] not in os.getenv("ONLY"):
        continue
    section(name, fn)
