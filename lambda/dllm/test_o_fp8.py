"""FA4 FP8 backward fed an FP8 (E4M3) O (FA4 build fp8bwd_v12: the preprocess loads O as 8-bit and the caller folds
o_descale into fp8_scales[5], the dPsum multiplier) vs the bf16 O it reads today.

Checks: FP8-O path vs bf16(dequant(O8)) path (should agree to fp32 rounding of dPsum), and both vs the original bf16
O (the size of the O quantization effect itself). Then energy per backward call. Env: N (energy calls, default 200)."""
import math
import os
import time

import pynvml
import torch

import cutlass.cute as cute
import quack.activation as qa

if not hasattr(qa, "sub_packed_f32x2"):
    qa.sub_packed_f32x2 = cute.arch.sub_packed_f32x2
import flash_attn.cute.interface as fai  # noqa: E402

os.environ.setdefault("FA4_DQ_BF16", "1")
S, B, H, D = 8192, 3, 32, 128
dev = "cuda"
torch.manual_seed(0)
N = int(os.getenv("N", 200))

q, k, v = [torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16) for _ in range(3)]
dout = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
scale = 1.0 / math.sqrt(D)
out, lse = fai._flash_attn_fwd(q, k, v, softmax_scale=scale, return_lse=True)[:2]


def quant(t):
    d = t.abs().amax().float() / 448.0
    return (t.float() / d).to(torch.float8_e4m3fn), d.item()


(q8, qd), (k8, kd), (v8, vd), (do8, dod), (o8, od) = [quant(t) for t in (q, k, v, dout, out)]
out_dq = (o8.float() * od).to(torch.bfloat16)  # what a bf16 consumer of the FP8 O would see
P = 8.0


def make_scales(amax_ds):
    c = 224.0 / amax_ds
    return torch.tensor([qd * kd, c * vd * dod / 2**P, scale * qd / c, dod / 2**P, 0.0, c / 2**P, kd / c, 0.0, c],
                        device=dev, dtype=torch.float32), c


scales, c = make_scales(1.0)
for _ in range(2):
    fai._flash_attn_bwd(q8, k8, v8, out, do8, lse.clone(), softmax_scale=scale, dout_bf16=dout, fp8_scales=scales,
                        p_shift=P)
    scales, c = make_scales(scales[4].item() / c)


def run(o, o_descale=None):
    sc = scales.clone()
    sc[4] = 0.0
    if o_descale is not None:
        sc[5] *= o_descale
    return fai._flash_attn_bwd(q8, k8, v8, o, do8, lse.clone(), softmax_scale=scale, dout_bf16=dout, fp8_scales=sc,
                               p_shift=P, return_dq_accum=True)[:3]


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


ref = run(out)
ref_dq = run(out_dq)
got = run(o8, od)
names = ("dQacc", "dK", "dV")
print("CHECK fp8-O vs bf16(dequant O8): " + ", ".join(f"{n} {rel(g, r):.2e}" for n, g, r in zip(names, got, ref_dq)))
print("CHECK fp8-O vs original bf16 O : " + ", ".join(f"{n} {rel(g, r):.2e}" for n, g, r in zip(names, got, ref)))
print("CHECK bf16(dequant) vs original: " + ", ".join(f"{n} {rel(g, r):.2e}" for n, g, r in zip(names, ref_dq, ref)))
print("CHECK dV identical (dPsum not used by dV): " + str(torch.equal(got[2], ref[2])))
ok = all(rel(g, r) < 2e-3 for g, r in zip(got, ref_dq)) and torch.equal(got[2], ref[2])
print("ALL PASS" if ok else "FAIL", flush=True)

pynvml.nvmlInit()
hdl = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())


def measure(label, fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl)
    t0 = time.perf_counter()
    for _ in range(N):
        fn()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    j = (pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl) - e0) / 1e3 / N
    print(f"RESULT {label:24s} {dt * 1e3 / N:7.3f} ms  {j:6.3f} J/call  {j / dt * N:6.0f} W", flush=True)


for _ in range(2):
    measure("bwd O bf16", lambda: run(out))
    measure("bwd O fp8", lambda: run(o8, od))
