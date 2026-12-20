"""RMSNorm forward writing FP8 directly (delayed scaling), as TE's rmsnorm_fwd with an output quantizer does.

TE's rmsnorm_fwd_tuned (bf16 in, FP8 E4M3 out) runs at ~107 us at M 24,576 x N 4096 in training (cs50 profile),
~2.8 TB/s for 302 MB. This is a software-pipelined Triton version with TE's math: rstd = rsqrt(mean(x^2) + eps)
(fp32), z = x * rstd * w (fp32), out = fp8(z * scale) saturated, amax |z| atomically into the quantizer's amax.
"""

import torch
import triton
import triton.language as tl

CFG = {"progs_per_sm": 2, "num_warps": 4, "ROWS": 4, "STAGES": 3}  # job 44478: 52 vs TE 88 us


@triton.jit
def _rmsnorm_fwd_fp8_kernel(x_ptr, w_ptr, out_ptr, rstd_ptr, scale_ptr, amax_ptr, scale_inv_ptr, M, eps,
                            N: tl.constexpr, FMAX: tl.constexpr, E5M2: tl.constexpr, ROWS: tl.constexpr,
                            STAGES: tl.constexpr, ZC: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    if ZC:
        w = w + 1.0
    scale = tl.load(scale_ptr)
    if pid == 0:
        tl.store(scale_inv_ptr, 1.0 / scale)
    a = tl.zeros([], tl.float32)
    for t in tl.range(pid, tl.cdiv(M, ROWS), nprog, num_stages=STAGES):
        rows = t * ROWS + tl.arange(0, ROWS)
        ok = rows < M
        m = ok[:, None]
        off = rows.to(tl.int64)[:, None] * N + cols[None, :]
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        r = tl.math.rsqrt(tl.sum(x * x, axis=1) / N + eps)
        tl.store(rstd_ptr + rows, r, mask=ok)
        z = x * r[:, None] * w[None, :]
        a = tl.maximum(a, tl.max(tl.abs(z)))
        q = tl.clamp(z * scale, -FMAX, FMAX)
        if E5M2:
            tl.store(out_ptr + off, q.to(tl.float8e5), mask=m)
        else:
            tl.store(out_ptr + off, q.to(tl.float8e4nv), mask=m)
    tl.atomic_max(amax_ptr, a)


def rmsnorm_fwd_fp8(x, w, eps, scale, amax, fp8_dtype, zero_centered=False):
    """x [M, N] bf16 contiguous; returns (out fp8 [M, N], rstd fp32 [M], scale_inv fp32 [1])."""
    M, N = x.shape
    n_sm = torch.cuda.get_device_properties(x.device).multi_processor_count
    rows = CFG["ROWS"]
    P = min(n_sm * CFG["progs_per_sm"], triton.cdiv(M, rows))
    out = torch.empty((M, N), device=x.device, dtype=fp8_dtype)
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    sinv = torch.empty(1, device=x.device, dtype=torch.float32)
    e5 = fp8_dtype == torch.float8_e5m2
    _rmsnorm_fwd_fp8_kernel[(P,)](x, w, out, rstd, scale, amax, sinv, M, eps, N=N, FMAX=57344.0 if e5 else 448.0,
                                  E5M2=e5, ROWS=rows, STAGES=CFG["STAGES"], ZC=zero_centered,
                                  num_warps=CFG["num_warps"])
    return out, rstd, sinv


stats = {"fused": 0, "fallback": 0}


def _wrapped(orig, inp, w, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma):
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
    import transformer_engine_torch as tex

    N = inp.shape[-1] if inp.dim() else 0
    if (ln_out is not None or type(quantizer) is not Float8Quantizer or inp.dtype != torch.bfloat16
            or not inp.is_contiguous() or N == 0 or N & (N - 1) or N > 8192 or w.numel() != N
            or quantizer.dtype not in (tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2)):
        stats["fallback"] += 1
        return orig(inp, w, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma)
    x = inp.view(-1, N)
    M = x.shape[0]
    y = quantizer.make_empty(tuple(inp.shape), dtype=torch.bfloat16, device=inp.device)  # TE keeps the input's shape
    if getattr(y, "_transpose", None) is not None or y._data is None:
        stats["fallback"] += 1
        return orig(inp, w, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma)
    dt = torch.float8_e5m2 if quantizer.dtype == tex.DType.kFloat8E5M2 else torch.float8_e4m3fn
    n_sm = torch.cuda.get_device_properties(x.device).multi_processor_count
    rows = CFG["ROWS"]
    P = min(n_sm * CFG["progs_per_sm"], triton.cdiv(M, rows))
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    _rmsnorm_fwd_fp8_kernel[(P,)](x, w.view(N), y._data.view(dt).view(M, N), rstd, quantizer.scale, quantizer.amax,
                                  y._scale_inv, M, eps, N=N, FMAX=57344.0 if dt == torch.float8_e5m2 else 448.0,
                                  E5M2=dt == torch.float8_e5m2, ROWS=rows, STAGES=CFG["STAGES"],
                                  ZC=bool(zero_centered_gamma), num_warps=CFG["num_warps"])
    if stats["fused"] == 0:
        print(f"[rmsnorm_fwd_fp8] Triton RMSNorm forward -> FP8 active (x {tuple(x.shape)}, {type(y).__name__})",
              flush=True)
    stats["fused"] += 1
    return y, None, rstd


def install() -> None:
    """Route TE's RMSNorm forward with a delayed-scaling FP8 output (linear_qkv's LayerNormLinear and the MLP's
    RMSNorm op) through the Triton kernel; everything else keeps TE's kernel."""
    import functools

    import transformer_engine.pytorch.module._common as common
    import transformer_engine.pytorch.ops.basic.rmsnorm as rms_mod

    tex_mod = common.tex

    class _Proxy:
        def __getattr__(self, name):
            return getattr(tex_mod, name)

    proxy = _Proxy()
    proxy.rmsnorm_fwd = functools.partial(_wrapped, tex_mod.rmsnorm_fwd)
    common.tex = proxy
    rms_mod.rmsnorm_fwd = functools.partial(_wrapped, rms_mod.rmsnorm_fwd)
