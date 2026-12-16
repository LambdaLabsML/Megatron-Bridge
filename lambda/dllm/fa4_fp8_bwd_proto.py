"""FP8 single-pass attention backward prototype (FA4 SM100 backward with FP8 operands), timing first.

Run with PYTHONPATH pointing at the patched FA4 copy (ref/fa4_probe/fp8bwd): Q/K/V/dO go in as float8_e4m3fn,
P and dS are converted to FP8 inside the kernel, dQ/dK/dV come out in BF16. Stage 1 uses unit scales (values are
randn, well inside E4M3 range) to measure speed; numerics are compared against the BF16 FA4 backward only as a
sanity check here (P without a scale loses its small values in E4M3).

Env: S, B (default 8192, 3), D (128).
"""

import math
import os

import torch

import cutlass.cute as cute
import quack.activation as qa

if not hasattr(qa, "sub_packed_f32x2"):  # flash-attn-4 4.0.0b24 vs quack-kernels 0.6.5
    qa.sub_packed_f32x2 = cute.arch.sub_packed_f32x2

import flash_attn.cute.interface as fai  # noqa: E402

print(f"flash_attn from {fai.__file__}", flush=True)

S, B, H, D = int(os.getenv("S", 8192)), int(os.getenv("B", 3)), 32, int(os.getenv("D", 128))
dev = "cuda"
torch.manual_seed(0)
q, k, v = [torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16) for _ in range(3)]
dout = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
scale = 1.0 / math.sqrt(D)
flops_fwd = 4 * B * H * S * S * D


def bench(fn, n=10, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def kernels(fn, top=6):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    for e in sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:top]:
        if e.device_time_total > 0:
            print(f"   {e.device_time_total / 1000:7.3f} ms x{e.count:<3} {e.key[:110]}")


out, lse = fai._flash_attn_fwd(q, k, v, softmax_scale=scale, return_lse=True)[:2]


def bwd_bf16():
    return fai._flash_attn_bwd(q, k, v, out, dout, lse, softmax_scale=scale)


tb = bench(bwd_bf16)
print(f"RESULT fa4 bf16 bwd {tb:7.3f} ms ({2.5 * flops_fwd / tb / 1e9:6.0f} TF/s)", flush=True)

E4M3_MAX = 448.0


def quant(t):
    """Per-tensor current scaling (TE Float8CurrentScaling): fp8 data and its descale."""
    d = t.abs().amax().float() / E4M3_MAX
    return (t.float() / d).to(torch.float8_e4m3fn), d.item()


(q8, qd), (k8, kd), (v8, vd), (do8, dod) = [quant(t) for t in (q, k, v, dout)]


@torch.no_grad()
def ds_amax(heads=4):
    """max |dS| = |P * (dP - D)| over a few (b, h) slices, in fp32 from the bf16 tensors."""
    m = 0.0
    for b in range(B):
        for h in range(0, H, max(1, H // heads)):
            qq, kk, vv, oo, gg = [t[b, :, h].float() for t in (q, k, v, out, dout)]
            p_ = torch.softmax(qq @ kk.T * scale, dim=-1)
            dp = gg @ vv.T
            dsum = (gg * oo).sum(-1, keepdim=True)
            m = max(m, (p_ * (dp - dsum)).abs().max().item())
            del p_, dp
    return m


P_SHIFT = 8.0  # P <= 1 -> P * 256 <= 256 < 448
amax_ds = ds_amax()
ds_scale = 0.5 * E4M3_MAX * vd * dod / (2**P_SHIFT * amax_ds)  # max |dS8| ~ 224
c = 2**P_SHIFT * ds_scale / (vd * dod)  # dS8 = c * dS
print(f"descales q {qd:.3e} k {kd:.3e} v {vd:.3e} dO {dod:.3e}  amax|dS| {amax_ds:.3e}  ds_scale {ds_scale:.3e}")


def make_scales(ds_scale_):
    """Device scale vector for the patched FA4 backward (see interface._flash_attn_bwd)."""
    c_ = 2**P_SHIFT * ds_scale_ / (vd * dod)
    return torch.tensor([qd * kd, ds_scale_, scale * qd / c_, dod / 2**P_SHIFT, 0.0,
                         ds_scale_ / (vd * dod), kd / c_, 0.0], device=dev, dtype=torch.float32)


scales = make_scales(ds_scale)


def bwd_fp8(sc=None):
    sc = scales if sc is None else sc
    return fai._flash_attn_bwd(q8, k8, v8, out, do8, lse, softmax_scale=scale, dout_bf16=dout,
                               fp8_scales=sc, p_shift=P_SHIFT)[:3]


t8 = bench(bwd_fp8)
print(f"RESULT fa4 fp8 bwd (device scales, incl. dQ rescale) {t8:7.3f} ms ({2.5 * flops_fwd / t8 / 1e9:6.0f} TF/s)",
      flush=True)
kernels(bwd_fp8)

ref = bwd_bf16()[:3]
got = bwd_fp8()
for name, a, r in zip(("dq", "dk", "dv"), got, ref):
    rel = ((a.float() - r.float()).norm() / r.float().norm()).item()
    print(f"CHECK fa4-fp8 {name} rel diff vs FA4 bf16 {rel:.3e}  finite {torch.isfinite(a).all().item()}")

# Same comparison for TE's cuDNN FP8 backward (what training uses today).
import transformer_engine.pytorch as te  # noqa: E402
from transformer_engine.common.recipe import Float8CurrentScaling  # noqa: E402

dpa = te.DotProductAttention(H, D, attn_mask_type="no_mask", qkv_format="bshd", attention_dropout=0.0)
autocast = getattr(te, "autocast", None) or te.fp8_autocast
qt, kt, vt = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
with autocast(enabled=True, recipe=Float8CurrentScaling(fp8_dpa=True)):
    o_te = dpa(qt, kt, vt)
o_te.backward(dout.reshape(B, S, H * D))
for name, a, r in zip(("dq", "dk", "dv"), (qt.grad, kt.grad, vt.grad), ref):
    rel = ((a.float() - r.float()).norm() / r.float().norm()).item()
    print(f"CHECK te-cudnn-fp8 {name} rel diff vs FA4 bf16 {rel:.3e}")

# Delayed dS scaling: the kernel reports max |dS8|; check it against the target and derive the next scale.
sc = make_scales(ds_scale)
bwd_fp8(sc)
amax8 = sc[4].item()
print(f"CHECK kernel dS amax (fp8 units) {amax8:.1f}  expected ~{0.5 * E4M3_MAX:.0f}; true amax {amax8 / c:.3e} vs ref {amax_ds:.3e}")
for mult in (1 / 64, 4.0):  # under-scaled (precision loss) and over-scaled (overflow -> saturate or NaN?)
    sc = make_scales(ds_scale * mult)
    a = bwd_fp8(sc)
    errs = [((x.float() - r.float()).norm() / r.float().norm()).item() for x, r in zip(a, ref)]
    print(f"CHECK ds_scale x{mult:g}: dq/dk/dv rel {errs[0]:.3e} {errs[1]:.3e} {errs[2]:.3e}  dS8 amax {sc[4].item():.1f}")
