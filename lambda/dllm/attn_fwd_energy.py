"""Power-capped time + energy of the FP8 attention forward: TE/cuDNN (what training runs) vs FA4.

One B200, B 3, S 8192, H 32, D 128, bidirectional; N back-to-back calls, NVML energy counter (see
attn_bwd_energy.py). cuDNN path: TE DotProductAttention under a Float8CurrentScaling(fp8_dpa) autocast with E4M3
Float8Tensor Q/K/V in sbhd, as rope_fp8 feeds it in training. FA4 path: flash_attn.cute _flash_attn_fwd on FP8
inputs (PYTHONPATH -> a flash_attn copy; FA_DISABLE_2CTA=1 is FA4's fastest FP8 forward config here).
"""
import math
import os
import time

import pynvml
import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.common.recipe import Float8CurrentScaling, Format
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer

import cutlass.cute as cute
import quack.activation as qa

if not hasattr(qa, "sub_packed_f32x2"):
    qa.sub_packed_f32x2 = cute.arch.sub_packed_f32x2
import flash_attn.cute.interface as fai  # noqa: E402

N = int(os.getenv("N", 1000))
S, B, H, D = 8192, 3, 32, 128
dev = "cuda"
torch.manual_seed(0)
pynvml.nvmlInit()
hdl = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
flops = 4 * B * H * S * S * D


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
    ms = dt * 1e3 / N
    print(f"RESULT {label:24s} {ms:7.3f} ms  {j:6.3f} J/call  {j / (ms / 1e3):6.0f} W  "
          f"{flops / (ms / 1e3) / 1e12:6.0f} TFLOP/s  {flops / j / 1e12:6.2f} TFLOP/J", flush=True)


x = [torch.randn(S, B, H, D, device=dev, dtype=torch.bfloat16) for _ in range(3)]
qz = Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, dev, columnwise=False)
q8, k8, v8 = [qz(t) for t in x]
dpa = te.DotProductAttention(H, D, attn_mask_type="no_mask", qkv_format="sbhd").to(dev)
recipe = Float8CurrentScaling(fp8_format=Format.HYBRID, fp8_dpa=True)


@torch.no_grad()
def cudnn_fwd():
    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
        return dpa(q8, k8, v8)


measure("TE cuDNN fp8 fwd", cudnn_fwd)

qb, kb, vb = [t._data.view(torch.float8_e4m3fn).permute(1, 0, 2, 3).contiguous() for t in (q8, k8, v8)]  # bshd
ones = torch.ones(B, H, device=dev)
scale = 1.0 / math.sqrt(D)


def fa4_fwd():
    return fai._flash_attn_fwd(qb, kb, vb, softmax_scale=scale, q_descale=ones, k_descale=ones, v_descale=ones,
                               return_lse=True)


measure(f"FA4 fp8 fwd 2cta_off={os.getenv('FA_DISABLE_2CTA', '0')}", fa4_fwd)
