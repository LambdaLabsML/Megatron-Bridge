"""Time AND energy of the FA4 FP8 attention backward (and an FP8 GEMM for reference) on one B200.

Training is power-capped, so a kernel change only shortens the step if it lowers energy (or power-limited time),
not just idle-GPU cycles. NVML's total-energy counter over ~N back-to-back calls gives J/call and average watts.

PYTHONPATH must point at a patched flash_attn copy (ref/fa4_probe/<variant>). Env: N (calls, default 200),
GEMM=1 also measures a [24576 x 4096] x [4096 x 12288] FP8 GEMM (torch._scaled_mm).
Prints: RESULT <label> ms/call, J/call, W, TFLOP/s, TFLOP/J.
"""
import math
import os
import time

import pynvml
import torch

import cutlass.cute as cute
import quack.activation as qa

if not hasattr(qa, "sub_packed_f32x2"):  # flash-attn-4 4.0.0b24 vs quack-kernels 0.6.5
    qa.sub_packed_f32x2 = cute.arch.sub_packed_f32x2
import flash_attn.cute.interface as fai  # noqa: E402

N = int(os.getenv("N", 200))
S, B, H, D = 8192, 3, 32, 128
dev = "cuda"
torch.manual_seed(0)
pynvml.nvmlInit()
hdl = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())


def measure(label, fn, flops):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl)  # mJ
    t0 = time.perf_counter()
    clocks = []
    for i in range(N):
        fn()
        if i % 20 == 10:
            clocks.append(pynvml.nvmlDeviceGetClockInfo(hdl, pynvml.NVML_CLOCK_SM))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl)
    j = (e1 - e0) / 1e3 / N
    ms = dt * 1e3 / N
    print(f"RESULT {label:28s} {ms:7.3f} ms  {j:6.3f} J/call  {j / (ms / 1e3):6.0f} W  "
          f"{flops / (ms / 1e3) / 1e12:6.0f} TFLOP/s  {flops / j / 1e12:6.2f} TFLOP/J  "
          f"SM clk {sum(clocks) / len(clocks):5.0f} MHz", flush=True)


q, k, v = [torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16) for _ in range(3)]
dout = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
scale = 1.0 / math.sqrt(D)
out, lse = fai._flash_attn_fwd(q, k, v, softmax_scale=scale, return_lse=True)[:2]


def quant(t):
    d = t.abs().amax().float() / 448.0
    return (t.float() / d).to(torch.float8_e4m3fn), d.item()


(q8, qd), (k8, kd), (v8, vd), (do8, dod) = [quant(t) for t in (q, k, v, dout)]
P_SHIFT = 8.0


def make_scales(amax_ds):
    """Scales as in fa4_fp8_bwd.py: c = 224 / amax|dS| (max |dS8| ~ 224)."""
    c = 224.0 / amax_ds
    ds_scale = c * vd * dod / 2**P_SHIFT
    return torch.tensor([qd * kd, ds_scale, scale * qd / c, dod / 2**P_SHIFT, 0.0, c / 2**P_SHIFT, kd / c, 0.0],
                        device=dev, dtype=torch.float32), c


# Calibrate like training's delayed amax: run with a guess, read the kernel's amax|dS8|, rescale; twice.
scales, c = make_scales(1.0)
for _ in range(2):
    fai._flash_attn_bwd(q8, k8, v8, out, do8, lse.clone(), softmax_scale=scale, dout_bf16=dout, fp8_scales=scales,
                        p_shift=P_SHIFT)
    amax_ds = scales[4].item() / c
    scales, c = make_scales(amax_ds)
print(f"calibrated amax|dS| {amax_ds:.3e}", flush=True)
flops_bwd = 2.5 * 4 * B * H * S * S * D


_extra = {"fp8_ds_amax": False} if os.getenv("DS_AMAX", "1") == "0" else {}  # needs the p8h2 build
if os.getenv("RET_ACC", "0") == "1":  # v5+: skip the dQ postprocess (as training does since cs54)
    _extra["return_dq_accum"] = True


def bwd():
    return fai._flash_attn_bwd(q8, k8, v8, out, do8, lse.clone(), softmax_scale=scale, dout_bf16=dout,
                               fp8_scales=scales, p_shift=P_SHIFT, **_extra)


measure("fa4 fp8 bwd", bwd, flops_bwd)

if os.getenv("GEMM", "0") == "1":
    M, K, Nn = 24576, 4096, 12288
    a = torch.randn(M, K, device=dev).to(torch.float8_e4m3fn)
    bm = torch.randn(Nn, K, device=dev).to(torch.float8_e4m3fn).t()
    one = torch.ones((), device=dev)
    measure("fp8 gemm 24576x4096x12288", lambda: torch._scaled_mm(a, bm, one, one, out_dtype=torch.bfloat16),
            2 * M * K * Nn)

if os.getenv("CHECK", "1") == "1":
    ref = fai._flash_attn_bwd(q, k, v, out, dout, lse, softmax_scale=scale)[:3]
    got = fai._flash_attn_bwd(q8, k8, v8, out, do8, lse.clone(), softmax_scale=scale, dout_bf16=dout,
                              fp8_scales=scales, p_shift=P_SHIFT)[:3]
    errs = [((a.float() - r.float()).norm() / r.float().norm()).item() for a, r in zip(got, ref)]
    print(f"CHECK dq/dk/dv rel err vs FA4 BF16 bwd: {errs[0]:.3e} {errs[1]:.3e} {errs[2]:.3e}  finite "
          f"{all(bool(torch.isfinite(g).all()) for g in got)}", flush=True)
