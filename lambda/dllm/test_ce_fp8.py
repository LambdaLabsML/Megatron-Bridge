"""1-GPU checks for ce_fp8.py at the LM head's shape (n masked rows x V = 126464, nsys job 45038's micro-batch).

1. Exactness on identical logits: TE cross entropy -> bf16 gradient -> TE Float8CurrentScaling (E5M2) quantize, vs
   ce_fp8's FP8 gradient: loss diff, FP8 bytes that differ, scale_inv.
2. End to end through a TE Linear (4096 -> V) under Float8CurrentScaling: input / weight gradient relative errors of
   the TE path and the ce_fp8 path against an fp32 reference.
3. Timing: TE chain (CE fwd, CE bwd, amax + cast) vs ce_fp8 (fwd, amax, FP8 bwd), plus a small config sweep.
"""

import os
import sys

import transformer_engine.pytorch as te  # before transformer_engine_torch
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ce_fp8  # noqa: E402
import transformer_engine_torch as tex  # noqa: E402
from megatron.core.extensions.transformer_engine import te_parallel_cross_entropy  # noqa: E402
from transformer_engine.common.recipe import Float8CurrentScaling, Format  # noqa: E402
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
N, V, H = int(os.environ.get("N", "16896")), 126464, 4096


def timed(fn, reps=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


# ---- 1. exactness on identical logits
logits0 = (torch.randn(N, 1, V, device=dev) * 3).to(torch.bfloat16)
y = torch.randint(0, V, (N, 1), device=dev)
g = (torch.rand(N, 1, device=dev) * 2e-4).float()
g[-7:] = 0  # pad rows (their CE is sliced off)

lt = logits0.clone().requires_grad_()
loss_te = te_parallel_cross_entropy(lt, y, None)
(gl_te,) = torch.autograd.grad(loss_te, lt, g.view_as(loss_te))
q = Float8CurrentScalingQuantizer(tex.DType.kFloat8E5M2, dev, rowwise=True, columnwise=False)
f8_te = q(gl_te)

lm = logits0.clone().requires_grad_()
loss_me = ce_fp8.cross_entropy_fp8(lm, y)
(gl_me,) = torch.autograd.grad(loss_me, lm, g.view_as(loss_me))
b_te, b_me = f8_te._data.view(torch.uint8), gl_me._data.view(torch.uint8)
ndiff = (b_te != b_me).sum().item()
print(f"[1] loss max |diff| {(loss_te - loss_me).abs().max().item():.3e} (loss mean {loss_te.mean().item():.3f})  "
      f"FP8 bytes differing {ndiff} of {b_te.numel()} ({100 * ndiff / b_te.numel():.2e}%)  "
      f"scale_inv TE {f8_te._scale_inv.item():.6e} ce_fp8 {gl_me._scale_inv.item():.6e}  "
      f"amax bf16 grad {gl_te.abs().max().item():.6e}")
deq_te, deq_me = f8_te.dequantize().float(), gl_me.dequantize().float()
print(f"    dequantized gradient rel err ce_fp8 vs TE {((deq_me - deq_te).norm() / deq_te.norm()).item():.3e}")
del lt, lm, loss_te, loss_me, gl_te, gl_me, f8_te, deq_te, deq_me
torch.cuda.empty_cache()

# ---- 2. end to end through an FP8 LM head
recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
lin = te.Linear(H, V, bias=False, params_dtype=torch.bfloat16, device=dev)
with torch.no_grad():
    lin.weight.normal_(0, 0.02)
h0 = torch.randn(N, 1, H, device=dev, dtype=torch.bfloat16)


def run(ce):
    lin.weight.grad = None
    h = h0.clone().requires_grad_()
    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
        logits = lin(h)
    loss = ce(logits, y)
    (loss * g.view_as(loss)).sum().backward()
    return loss.detach(), h.grad.float(), lin.weight.grad.float()


l1, gh1, gw1 = run(lambda lg, yy: te_parallel_cross_entropy(lg, yy, None))
l2, gh2, gw2 = run(ce_fp8.cross_entropy_fp8)
# fp32 reference
hr = h0.float().requires_grad_()
wr = lin.weight.detach().float().requires_grad_()
lr = torch.nn.functional.cross_entropy((hr.view(N, H) @ wr.t()), y.view(-1), reduction="none")
(lr * g.view(-1)).sum().backward()


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


print(f"[2] loss vs fp32: TE {rel(l1.view(-1), lr.detach()):.3e}  ce_fp8 {rel(l2.view(-1), lr.detach()):.3e}  "
      f"(TE vs ce_fp8 {rel(l2, l1):.3e})")
print(f"    input grad rel err vs fp32: TE {rel(gh1.view(N, H), hr.grad.view(N, H)):.4e}  ce_fp8 {rel(gh2.view(N, H), hr.grad.view(N, H)):.4e}"
      f"  | TE vs ce_fp8 {rel(gh2, gh1):.3e}")
print(f"    weight grad rel err vs fp32: TE {rel(gw1, wr.grad):.4e}  ce_fp8 {rel(gw2, wr.grad):.4e}"
      f"  | TE vs ce_fp8 {rel(gw2, gw1):.3e}")
del hr, wr, lr, gh1, gh2, gw1, gw2
torch.cuda.empty_cache()

# ---- 3. timing of the CE + gradient-quantize chain on fixed logits
logits = logits0
gq = Float8CurrentScalingQuantizer(tex.DType.kFloat8E5M2, dev, rowwise=True, columnwise=False)


def te_chain():
    lt = logits.clone().requires_grad_()  # TE overwrites its input
    loss = te_parallel_cross_entropy(lt, y, None)
    (gl,) = torch.autograd.grad(loss, lt, g.view_as(loss))
    return gq(gl)


def me_chain():
    lm = logits.detach().requires_grad_()
    loss = ce_fp8.cross_entropy_fp8(lm, y)
    (gl,) = torch.autograd.grad(loss, lm, g.view_as(loss))
    return gl


t_clone = timed(lambda: logits.clone())
t_te = timed(te_chain) - t_clone
t_me = timed(me_chain)
print(f"[3] TE chain {t_te:.3f} ms (CE fwd + bwd + amax + cast, clone excluded)   ce_fp8 {t_me:.3f} ms")
if os.environ.get("SPLIT"):  # sweep forward and backward configs separately
    base = dict(BLOCK=2048, num_warps=4, STAGES=1)
    for which in ("fwd", "bwd"):
        for blk in (1024, 2048, 4096):
            for w in (2, 4, 8):
                for stg in (1, 2):
                    ce_fp8.CFG = {"fwd": dict(base), "bwd": dict(base)}
                    ce_fp8.CFG[which] = dict(BLOCK=blk, num_warps=w, STAGES=stg)
                    print(f"    {which} BLOCK {blk} warps {w} stages {stg}: {timed(me_chain, reps=10):.3f} ms")
    sys.exit(0)
best = None
for blk in (2048, 4096, 8192):
    for w in (4, 8, 16):
        for stg in (1, 2, 3, 4):
            ce_fp8.CFG["fwd"] = dict(BLOCK=blk, num_warps=w, STAGES=stg)
            ce_fp8.CFG["bwd"] = dict(BLOCK=blk, num_warps=w, STAGES=stg)
            try:
                t = timed(me_chain, reps=5)
            except Exception as ex:  # noqa: BLE001
                print(f"    BLOCK {blk} warps {w} stages {stg}: failed ({type(ex).__name__})")
                continue
            print(f"    BLOCK {blk} warps {w} stages {stg}: {t:.3f} ms")
            if best is None or t < best[0]:
                best = (t, blk, w, stg)
print(f"best {best}")
