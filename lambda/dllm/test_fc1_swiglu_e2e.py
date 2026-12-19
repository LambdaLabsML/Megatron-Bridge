"""End to end through TE's op fuser: RMSNorm -> fc1 -> SwiGLU -> fc2 with FP8 weights under DelayedScaling, unfused vs
the registered fc1+SwiGLU fusion (same op objects, same input every call, so the amax history and scales match)."""
import os, sys
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Format

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fc1_swiglu_fp8 as fs  # noqa: E402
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


def run(seq):
    x = x0.clone().requires_grad_(True)
    for p in (fc1.weight, fc2.weight, norm.weight):
        p.grad = None
    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
        y = seq(x)
    y.backward(dy)
    return [t.detach().float().clone() for t in (y, x.grad, fc1.weight.grad, fc2.weight.grad, norm.weight.grad)]


unfused = te.ops.Sequential(norm, fc1, act, fc2)
for _ in range(3):
    run(unfused)  # settle the amax history on this input
u1 = run(unfused)
u2 = run(unfused)
fs.install()
fused = te.ops.Sequential(norm, fc1, act, fc2)
f1 = run(fused)
f2 = run(fused)
u3 = run(unfused)  # the old Sequential keeps its op list built before registration
print(f"fusion stats {fs.stats}, backend {fs.BACKEND}; swiglu_fp8 stats {swiglu_fp8.stats}")
names = ["y", "dx", "dW1", "dW2", "dgamma"]


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


for i, n in enumerate(names):
    print(f"{n:7s} fused-unfused {rel(f1[i], u1[i]):.3e} | unfused-unfused {rel(u2[i], u1[i]):.3e} "
          f"(after fused calls {rel(u3[i], u1[i]):.3e}) | fused-fused {rel(f2[i], f1[i]):.3e}")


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


x = x0.clone()
with torch.no_grad(), te.fp8_autocast(enabled=True, fp8_recipe=recipe):
    tu = bench(lambda: unfused(x))
    tf = bench(lambda: fused(x))
print(f"MLP forward: unfused {tu:.1f} us, fused {tf:.1f} us ({tu - tf:+.1f} us saved)")


def fwd_bwd(seq):
    x = x0.clone().requires_grad_(True)
    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
        y = seq(x)
    y.backward(dy)


tub = bench(lambda: fwd_bwd(unfused))
tfb = bench(lambda: fwd_bwd(fused))
print(f"MLP forward+backward: unfused {tub:.1f} us, fused {tfb:.1f} us ({tub - tfb:+.1f} us saved)")
print(f"swiglu_fp8 stats after timing {swiglu_fp8.stats}")
