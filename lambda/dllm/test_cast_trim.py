"""Bit-exactness checks for cs52 (llada-v1-cast-trim) and a sanity check of cs53's delayed Q/K/V cast. One B200.

PYTHONPATH must lead with ref/fa4_probe/fp8bwd_v5 (FA4 with return_dq_accum).
  1. FA4 FP8 backward with return_dq_accum: DQAccum.materialize() == FA4's own dQ postprocess on the same accumulator,
     and rope_bwd_cast_acc(accumulator) == rope_bwd_cast(postprocessed dQ) (FP8 bytes, amax, scale_inv).
  2. fa4_fp8_bwd's fused scale-vector kernel == the torch expressions it replaces (with and without a previous call).
  3. amax_finalize == torch.maximum / amax / reciprocal (incl. NaN propagation).
  4. rope_fp8 delayed cast: first call == current scaling; later calls use the history, saturate, and record amax.
"""
import math
import os
import sys

os.environ["LLADA_DQ_ACCUM_ROPE"] = "1"
os.environ["LLADA_FA4_FUSED_SCALES"] = "1"
os.environ["LLADA_AMAX_FINALIZE"] = "1"
os.environ["LLADA_QKV_DELAYED"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import amax_finalize  # noqa: E402
import fa4_fp8_bwd  # noqa: E402
import rope_bwd_fp8  # noqa: E402
import rope_fp8  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
fails = []


def check(name, ok, extra=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {extra}", flush=True)
    if not ok:
        fails.append(name)


def same(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.uint8) if a.dtype.itemsize == 1 else a,
                                              b.view(torch.uint8) if b.dtype.itemsize == 1 else b)


# ---------------------------------------------------------------- 1. dQ accumulator -> RoPE backward
fai = fa4_fp8_bwd._fai()
S, B, H, D = int(os.getenv("S", 2048)), 2, 8, 128
q, k, v = [torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16) for _ in range(3)]
dout = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
sm = 1.0 / math.sqrt(D)
out, lse = fai._flash_attn_fwd(q, k, v, softmax_scale=sm, return_lse=True)[:2]


def quant(t):
    d = t.abs().amax().float() / 448.0
    return (t.float() / d).to(torch.float8_e4m3fn), d.reshape(1)


(q8, qd), (k8, kd), (v8, vd), (do8, dod) = [quant(t) for t in (q, k, v, dout)]
c = 224.0 / 2.0
scales = torch.cat([qd * kd, c * vd * dod / 256, sm * qd / c, dod / 256, torch.zeros_like(qd), c / 256 + 0 * qd,
                    kd / c, torch.zeros_like(qd)]).contiguous()
acc, dk, dv = fai._flash_attn_bwd(q8, k8, v8, out, do8, lse.clone(), softmax_scale=sm, dout_bf16=dout,
                                  fp8_scales=scales, p_shift=8.0, return_dq_accum=True)[:3]
post = fai._flash_attn_bwd.last_dq_post
print(f"dQ accumulator dtype {acc.dtype}", flush=True)
dq_ref = torch.empty(B, S, H, D, device=dev, dtype=torch.bfloat16)
fai._bwd_postprocess_convert(acc.float() if acc.dtype != torch.float32 else acc, dq_ref, sm, None, None, post["arch"], post["dtype"], D, post["block_size"],
                             post["num_threads"], post["atom_layout"], post["swap_ab"],
                             use_2cta_instrs=post["use_2cta_instrs"], cluster_size=1, mscale=scales[6:7])
perm, BM = fa4_fp8_bwd._dq_perm(fai, dev)
# rope / TE side is sbhd: the bshd FA4 tensors transposed (same memory as in training's sbhd views)
shape4 = (S, B, H, D)
dqa = rope_bwd_fp8.DQAccum(acc, perm, scales[6:7], sm, shape4, BM)
dq_mat = dqa.materialize()
check("dQ materialize == FA4 postprocess", same(dq_mat, dq_ref.transpose(0, 1).contiguous()),
      f"(max |diff| {(dq_mat.float() - dq_ref.transpose(0, 1).float()).abs().max().item():.3e}, BM {BM})")

from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer  # noqa: E402
import transformer_engine_torch as tex  # noqa: E402

freqs = torch.randn(S, D, device=dev, dtype=torch.float32)
cos, sin = torch.cos(freqs), torch.sin(freqs)
res = []
for use_acc in (False, True):
    qz = Float8Quantizer(scale=torch.full((1,), 3.0, device=dev), amax=torch.zeros(1, device=dev),
                         fp8_dtype=tex.DType.kFloat8E5M2)
    dkt, dvt = dk.transpose(0, 1), dv.transpose(0, 1)
    if use_acc:
        o = rope_bwd_fp8.rope_bwd_cast_acc(dqa, dkt, dvt, cos, sin, qz)
    else:
        o = rope_bwd_fp8.rope_bwd_cast(dq_ref.transpose(0, 1), dkt, dvt, cos, sin, qz)
    torch.cuda.synchronize()
    res.append((o._data.clone(), qz.amax.clone(), o._scale_inv.clone()))
check("rope_bwd_cast_acc == rope_bwd_cast (fp8 bytes)", same(res[0][0], res[1][0]))
check("rope_bwd_cast_acc == rope_bwd_cast (amax, scale_inv)",
      torch.equal(res[0][1], res[1][1]) and torch.equal(res[0][2], res[1][2]))

# ---------------------------------------------------------------- 2. fused FA4 scale vector
sk = fa4_fp8_bwd._scales_kernel()
for trial in range(200):
    qd_, kd_, vd_, dod_ = [torch.rand(1, device=dev) * 10 ** torch.randint(-4, 3, (1,), device=dev).float()
                           for _ in range(4)]
    prev = None
    if trial % 2:
        prev = torch.rand(9, device=dev) * 100 + 1e-3
    s9 = torch.empty(9, device=dev)
    sk[(1,)](qd_, kd_, vd_, dod_, prev if prev is not None else s9, s9, sm, 256.0, HAS_PREV=prev is not None,
             num_warps=1)
    amax_prev = (prev[4:5] / prev[8:9]) if prev is not None else torch.ones(1, device=dev)
    c_ = fa4_fp8_bwd.DS_TARGET / amax_prev.clamp_min(1e-30)
    p = 256.0
    ref = torch.cat([qd_ * kd_, c_ * vd_ * dod_ / p, sm * qd_ / c_, dod_ / p, torch.zeros_like(c_), c_ / p, kd_ / c_,
                     torch.zeros_like(c_)])
    if not (torch.equal(s9[:8], ref) and torch.equal(s9[8:9], c_)):
        check("fused scales == torch", False, f"trial {trial}: {s9.tolist()} vs {ref.tolist()} c {c_.item()}")
        break
else:
    check("fused scales == torch (200 trials)", True)

# ---------------------------------------------------------------- 3. amax finalize
for n_a, n_b, nan in ((24576, None, False), (12288, 12288, False), (3000, 5000, True), (17, None, False)):
    a = torch.rand(n_a, device=dev) * 7
    b = torch.rand(n_b, device=dev) * 9 if n_b else None
    if nan:
        a[123] = float("nan")
    amax0 = torch.rand(1, device=dev) * 5
    scale = torch.rand(1, device=dev) + 0.1
    am1 = amax0.clone()
    sinv1 = amax_finalize.finalize(am1, scale, a, b)
    am2 = amax0.clone()
    m = a.amax() if b is None else torch.maximum(a.amax(), b.amax())
    torch.maximum(am2, m.reshape(1), out=am2)
    sinv2 = torch.reciprocal(scale)
    ok = torch.equal(sinv1, sinv2) and (torch.equal(am1, am2) or (am1.isnan().all() and am2.isnan().all()))
    check(f"amax_finalize na={n_a} nb={n_b} nan={nan}", ok, f"{am1.item()} vs {am2.item()}")

# ---------------------------------------------------------------- 4. delayed Q/K/V cast
Sx, Bx, Hx = 1024, 2, 8
key = object()
fr = torch.randn(Sx, D, device=dev)
outs = []
for call in range(4):
    x = torch.randn(Sx, Bx, Hx, 3 * D, device=dev, dtype=torch.bfloat16) * (1 + call)  # growing amax
    o, sinv = rope_fp8.rope_quantize_qkv(x, fr, key)
    rope_fp8.QKV_DELAYED = False
    o_cs, sinv_cs = rope_fp8.rope_quantize_qkv(x, fr)  # current scaling reference
    rope_fp8.QKV_DELAYED = True
    torch.cuda.synchronize()
    hist = rope_fp8._delayed[key]["hist"].clone()
    if call == 0:
        check("delayed call 0 == current scaling", same(o, o_cs) and torch.equal(sinv, sinv_cs))
    else:
        exp_amax = hist[[i for i in range(rope_fp8.QKV_HIST) if i not in (call % 16, (call + 1) % 16)]].max()
        # the scale came from the earlier calls' amax (call-1's amax is the largest since x grows)
        ok_scale = torch.allclose(sinv, (exp_amax / 448.0).reshape(1), rtol=1e-6)
        sat = (o.float().abs() == 448).float().mean().item()
        err = ((o.float() * sinv - o_cs.float() * sinv_cs).abs().max() / (o_cs.float() * sinv_cs).abs().max()).item()
        check(f"delayed call {call}: scale from history, amax recorded", ok_scale and hist[call % 16] > 0,
              f"(saturated {100 * sat:.3f}%, max rel diff vs current scaling {err:.3e})")

print("ALL PASS" if not fails else f"FAILED: {fails}", flush=True)
sys.exit(1 if fails else 0)
