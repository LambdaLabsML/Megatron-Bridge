"""Attention-only fwd/bwd timing at the LLaDA training shape (1 GPU), for one env configuration.

Usage (inside the container): python attn_bench.py <label> <mode>
  mode: fp8cs (FP8 current scaling DPA, the cs9 setting), bf16 (no FP8), mxfp8 (MXFP8 DPA)
Env knobs (NVTE_DPA_FP8_RECIPE, NVTE_FP8_DPA_BWD, NVTE_DPA_FP8CS_O_in_F16, NVTE_ALLOW_NONDETERMINISTIC_ALGO, ...)
are read by TE at import time, so set them in the environment of this process.
Prints fwd ms, bwd ms, bwd/fwd ratio, achieved TFLOP/s, and the GPU kernels of one fwd+bwd.
"""

import os
import sys

import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Float8CurrentScaling, MXFP8BlockScaling

label, mode = sys.argv[1], sys.argv[2]
S, B, H, D = int(os.getenv("S", 8192)), int(os.getenv("B", 3)), 32, 128
dev = "cuda"
torch.manual_seed(0)
q, k, v = [(torch.randn(S, B, H, D, device=dev)).to(torch.bfloat16).requires_grad_(True) for _ in range(3)]
dout = torch.randn(S, B, H * D, device=dev).to(torch.bfloat16)
dpa = te.DotProductAttention(H, D, attn_mask_type="no_mask", qkv_format="sbhd", attention_dropout=0.0)
autocast = getattr(te, "autocast", None) or te.fp8_autocast
recipe = {
    "fp8cs": Float8CurrentScaling(fp8_dpa=True),
    "mxfp8": MXFP8BlockScaling(fp8_dpa=True),
    "bf16": None,
}[mode]


def fwd():
    with autocast(enabled=recipe is not None, recipe=recipe):
        return dpa(q, k, v)


def timed(n=10):
    for _ in range(3):
        fwd().backward(dout)
    torch.cuda.synchronize()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    tf = tb = 0.0
    for _ in range(n):
        ev[0].record()
        o = fwd()
        ev[1].record()
        o.backward(dout)
        ev[2].record()
        torch.cuda.synchronize()
        tf += ev[0].elapsed_time(ev[1])
        tb += ev[1].elapsed_time(ev[2])
    return tf / n, tb / n


tf, tb = timed()
flops_fwd = 4 * B * H * S * S * D  # QK^T and PV, full (bidirectional) attention
print(
    f"RESULT {label:<28} mode={mode:<6} fwd {tf:7.3f} ms ({flops_fwd / tf / 1e9:6.0f} TF/s)  "
    f"bwd {tb:7.3f} ms ({2.5 * flops_fwd / tb / 1e9:6.0f} TF/s)  bwd/fwd {tb / tf:4.2f}"
)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    fwd().backward(dout)
    torch.cuda.synchronize()
for e in sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:8]:
    if e.device_time_total > 0:
        print(f"   {e.device_time_total / 1000:7.3f} ms x{e.count:<3} {e.key[:110]}")
