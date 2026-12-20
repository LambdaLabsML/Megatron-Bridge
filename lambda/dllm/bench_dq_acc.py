"""Time cs52's accumulator-reading RoPE backward vs FA4 dQ postprocess + cs50's RoPE backward at the training shape."""
import math, os, sys
os.environ["LLADA_DQ_ACCUM_ROPE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import fa4_fp8_bwd, rope_bwd_fp8
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
import transformer_engine_torch as tex

fai = fa4_fp8_bwd._fai()
S, B, H, D = 8192, 3, 32, 128
dev = "cuda"
q, k, v, dout = [torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16) for _ in range(4)]
sm = 1 / math.sqrt(D)
out, lse = fai._flash_attn_fwd(q, k, v, softmax_scale=sm, return_lse=True)[:2]
def quant(t):
    d = t.abs().amax().float() / 448.0
    return (t.float() / d).to(torch.float8_e4m3fn), d.reshape(1)
(q8, qd), (k8, kd), (v8, vd), (do8, dod) = [quant(t) for t in (q, k, v, dout)]
c = 112.0
scales = torch.cat([qd * kd, c * vd * dod / 256, sm * qd / c, dod / 256, torch.zeros_like(qd), c / 256 + 0 * qd, kd / c, torch.zeros_like(qd)]).contiguous()
acc, dk, dv = fai._flash_attn_bwd(q8, k8, v8, out, do8, lse.clone(), softmax_scale=sm, dout_bf16=dout, fp8_scales=scales, p_shift=8.0, return_dq_accum=True)[:3]
post = fai._flash_attn_bwd.last_dq_post
perm, BM = fa4_fp8_bwd._dq_perm(fai, dev)
dqa = rope_bwd_fp8.DQAccum(acc, perm, scales[6:7], sm, (S, B, H, D), BM)
freqs = torch.randn(S, D, device=dev); cos, sin = torch.cos(freqs), torch.sin(freqs)
qz = Float8Quantizer(scale=torch.full((1,), 3.0, device=dev), amax=torch.zeros(1, device=dev), fp8_dtype=tex.DType.kFloat8E5M2)
dq = torch.empty(B, S, H, D, device=dev, dtype=torch.bfloat16)
dkt, dvt = dk.transpose(0, 1), dv.transpose(0, 1)
def old():
    fai._bwd_postprocess_convert(acc, dq, sm, None, None, post["arch"], post["dtype"], D, BM, post["num_threads"], post["atom_layout"], post["swap_ab"], use_2cta_instrs=post["use_2cta_instrs"], cluster_size=1, mscale=scales[6:7])
    rope_bwd_fp8.rope_bwd_cast(dq.transpose(0, 1), dkt, dvt, cos, sin, qz)
def post_only():
    fai._bwd_postprocess_convert(acc, dq, sm, None, None, post["arch"], post["dtype"], D, BM, post["num_threads"], post["atom_layout"], post["swap_ab"], use_2cta_instrs=post["use_2cta_instrs"], cluster_size=1, mscale=scales[6:7])
def rope_only():
    rope_bwd_fp8.rope_bwd_cast(dq.transpose(0, 1), dkt, dvt, cos, sin, qz)
def new():
    return rope_bwd_fp8.rope_bwd_cast_acc(dqa, dkt, dvt, cos, sin, qz)
def t(fn, n=200):
    for _ in range(10): fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); e0.record()
    for _ in range(n): fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n * 1e3
print(f"layout v2: {rope_bwd_fp8._acc_layout_is_v2(perm, BM, D)}", flush=True)
rope_bwd_fp8.CFG.update(dict(BLOCK_R=16, num_warps=4, progs_per_sm=16))
def run(fn):
    qz.amax.zero_()
    o = fn()
    torch.cuda.synchronize()
    return o._data.clone(), qz.amax.clone()
post_only()
ref = run(lambda: rope_bwd_fp8.rope_bwd_cast(dq.transpose(0, 1), dkt, dvt, cos, sin, qz))
print(f"unfused: postprocess {t(post_only):6.1f} us + rope {t(rope_only):6.1f} us = {t(old):6.1f} us", flush=True)
for cfg in [dict(R=2, num_warps=1, progs_per_sm=128), dict(R=2, num_warps=2, progs_per_sm=64), dict(R=2, num_warps=2, progs_per_sm=128), dict(R=2, num_warps=1, progs_per_sm=256), dict(R=1, num_warps=1, progs_per_sm=256), dict(R=4, num_warps=4, progs_per_sm=64), dict(R=4, num_warps=2, progs_per_sm=128)]:
    rope_bwd_fp8.ACC_CFG.update(cfg); rope_bwd_fp8.ACC_CFG['v2'] = True
    got = run(new)
    exact = torch.equal(got[0].view(torch.uint8), ref[0].view(torch.uint8)) and torch.equal(got[1], ref[1])
    print(f"v2 {cfg}: {t(new):6.1f} us  exact={exact}", flush=True)
