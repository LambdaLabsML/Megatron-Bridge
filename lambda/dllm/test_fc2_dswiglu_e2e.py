"""End to end through TE's op fuser: RMSNorm -> fc1 -> SwiGLU -> fc2, FP8 DelayedScaling (HYBRID), 1 B200.

Same op objects and input for every variant (so amax history / scales match):
  unfused     TE ops + swiglu_fp8 Triton kernels               (cs35 MLP)
  cs37        + fc1 GEMM / SwiGLU / FP8 forward fusion (quack)
  cs39        + fc2 dgrad / dSwiGLU / FP8 backward fusion (quack, fp32 dSwiGLU)
  cs40        cs39 with both epilogues bit-exact (expect every output bitwise equal to unfused)
"""
import os
import sys

import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Format

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fc1_swiglu_fp8 as fs  # noqa: E402
import fc2_dswiglu_fp8 as bd  # noqa: E402
import swiglu_fp8  # noqa: E402

swiglu_fp8.install()
S, B, Hd, F = int(os.getenv("S", 8192)), 3, 4096, 12288
dev = "cuda"
recipe = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=1)
torch.manual_seed(0)
with te.fp8_model_init(enabled=True, recipe=recipe):
    norm = te.ops.RMSNorm(Hd, device=dev, dtype=torch.bfloat16)
    fc1 = te.ops.BasicLinear(Hd, 2 * F, device=dev, dtype=torch.bfloat16)
    act = te.ops.SwiGLU()
    fc2 = te.ops.BasicLinear(F, Hd, device=dev, dtype=torch.bfloat16)
x0 = torch.randn(S, B, Hd, device=dev, dtype=torch.bfloat16)
dy = torch.randn(S, B, Hd, device=dev, dtype=torch.bfloat16) * 0.01
names = ["y", "dx", "dW1", "dW2", "dgamma"]


def run(seq):
    x = x0.clone().requires_grad_(True)
    for p in (fc1.weight, fc2.weight, norm.weight):
        p.grad = None
    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
        y = seq(x)
    y.backward(dy)
    return [t.detach().float().clone() for t in (y, x.grad, fc1.weight.grad, fc2.weight.grad, norm.weight.grad)]


def set_exact(v):
    fs.EXACT = v
    bd.EXACT = v


unfused = te.ops.Sequential(norm, fc1, act, fc2)
for _ in range(3):
    run(unfused)  # settle the amax history on this input
u1, u2 = run(unfused), run(unfused)
fs.install()
s37 = te.ops.Sequential(norm, fc1, act, fc2)
r37 = run(s37)
bd.install()
s39 = te.ops.Sequential(norm, fc1, act, fc2)
r39a, r39b = run(s39), run(s39)
set_exact(True)
run(s39)  # amax history back to the stock values (the fp32-math variants record slightly different amaxes)
r40 = run(s39)
set_exact(False)
u3 = run(unfused)
print(f"fwd fusion {fs.stats}; bwd fusion {bd.stats}; swiglu_fp8 {swiglu_fp8.stats}", flush=True)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def eq(a, b):
    return (a == b).float().mean().item()


for i, n in enumerate(names):
    print(f"{n:7s} unfused-unfused {rel(u2[i], u1[i]):.2e} (later {rel(u3[i], u1[i]):.2e}) | cs37 {rel(r37[i], u1[i]):.2e} "
          f"| cs39 {rel(r39a[i], u1[i]):.2e} (vs cs37 {rel(r39a[i], r37[i]):.2e}, rerun {rel(r39b[i], r39a[i]):.2e}) "
          f"| cs40 {rel(r40[i], u1[i]):.2e}, bitwise eq unfused {eq(r40[i], u1[i]):.6f}", flush=True)


def bench(fn, n=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n * 1e3


def fwd_bwd(seq):
    x = x0.clone().requires_grad_(True)
    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
        y = seq(x)
    y.backward(dy)


variants = {"unfused": (unfused, False), "cs37": (s37, False), "cs39": (s39, False), "cs40": (s39, True)}
ts = {k: [] for k in variants}
for _ in range(5):
    for k, (seq, ex) in variants.items():
        set_exact(ex)
        ts[k].append(bench(lambda: fwd_bwd(seq)))
set_exact(False)
base = sorted(ts["unfused"])[2]
for k, v in ts.items():
    med = sorted(v)[2]
    print(f"MLP fwd+bwd {k}: median {med:.1f} us ({base - med:+.1f} us vs unfused)  all {[round(t) for t in v]}",
          flush=True)
print(f"stats after timing: fwd {fs.stats}; bwd {bd.stats}; swiglu_fp8 {swiglu_fp8.stats}", flush=True)
