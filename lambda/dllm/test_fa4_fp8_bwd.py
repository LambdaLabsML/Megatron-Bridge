"""fa4_fp8_bwd inside TE DotProductAttention (1 GPU): gradients vs BF16 reference and timing vs TE's cuDNN backward.

Shape = LLaDA training micro-batch: S 8192, B 3, H 32, D 128, sbhd, bidirectional, FP8 current scaling
(fp8_dpa). Run with EXTRA_PYTHONPATH pointing at the patched flash_attn (see fa4_fp8_bwd.py).
"""

import os
import sys

import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Float8CurrentScaling

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fa4_fp8_bwd  # noqa: E402

S, B, H, D = int(os.getenv("S", 8192)), int(os.getenv("B", 3)), 32, 128
torch.manual_seed(0)
# Peaked (non-uniform) attention like a trained model: scale q/k up so softmax is not flat.
qs = float(os.getenv("QK_GAIN", 3.0))
q, k = [(torch.randn(S, B, H, D, device="cuda") * qs).bfloat16() for _ in range(2)]
v = torch.randn(S, B, H, D, device="cuda").bfloat16()
dout = torch.randn(S, B, H * D, device="cuda").bfloat16()
autocast = getattr(te, "autocast", None) or te.fp8_autocast


def run(fp8, n_time=0):
    dpa = te.DotProductAttention(H, D, attn_mask_type="no_mask", qkv_format="sbhd", attention_dropout=0.0)
    qt, kt, vt = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]

    def step():
        for t in (qt, kt, vt):
            t.grad = None
        with autocast(enabled=fp8, recipe=Float8CurrentScaling(fp8_dpa=True) if fp8 else None):
            o = dpa(qt, kt, vt)
        o.backward(dout)

    for _ in range(3):
        step()
    ms = None
    if n_time:
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n_time):
            step()
        b.record()
        torch.cuda.synchronize()
        ms = a.elapsed_time(b) / n_time
    step()
    return [t.grad.float() for t in (qt, kt, vt)], ms


ref, _ = run(False)
base, t_base = run(True, 20)
fa4_fp8_bwd.install()
new, t_new = run(True, 20)
print(f"stats {fa4_fp8_bwd.stats}")
for name, i in (("dq", 0), ("dk", 1), ("dv", 2)):
    e_base = ((base[i] - ref[i]).norm() / ref[i].norm()).item()
    e_new = ((new[i] - ref[i]).norm() / ref[i].norm()).item()
    print(f"CHECK {name}: rel diff vs BF16  cuDNN-FP8 {e_base:.3e}  FA4-FP8 {e_new:.3e}  finite {torch.isfinite(new[i]).all().item()}")
print(f"RESULT fwd+bwd per call (QK_GAIN {qs}): TE cuDNN FP8 {t_base:.3f} ms  ->  cuDNN fwd + FA4 FP8 bwd {t_new:.3f} ms "
      f"({100 * (t_new / t_base - 1):+.1f}%)")
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    run(True)
for e in sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:10]:
    if e.device_time_total > 0:
        print(f"   {e.device_time_total / 1000 / 4:7.3f} ms/call x{e.count / 4:<4} {e.key[:100]}")
