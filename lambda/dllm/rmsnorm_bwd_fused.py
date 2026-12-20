"""RMSNorm backward fused with the residual-gradient add and (optionally) the next GEMM's FP8 grad cast.

Stock path, per norm per micro-batch (cs50 profile, M = 24,576 tokens, N = 4096):
  rmsnorm_bwd 118 us + rmsnorm_bwd_finalize 4.5 us     dx = RMSNorm'(dy)                    (TE)
  vectorized add 93 us                                  dx + g_residual                      (autograd accumulation)
  cast_fp8 52 us                                        E5M2 cast of that sum for the GEMM that produced the norm's input
This kernel reads dy, x, g once and writes the bf16 sum (and its E5M2 copy), with dgamma as per-program partials.

Rounding is the stock path's: dx is rounded to bf16 before the add, the sum is rounded to bf16, and the FP8 copy is
cast from the rounded sum with the consumer quantizer's own (delayed-scaling) scale, recording amax |sum| into its
amax slot. Only the reduction order of mean(dy * w * x_hat) per row and of dgamma differ from TE.
"""

import torch
import triton
import triton.language as tl

CFG = {"progs_per_sm": 1, "num_warps": 8, "ROWS": 2, "STAGES": 3}  # job 44467: 159 vs 245 us (TE norm bwd + add + cast)


@triton.jit
def _rmsnorm_bwd_kernel(
    dy_ptr, x_ptr, rstd_ptr, w_ptr, g_ptr, dx_ptr, dwp_ptr, f8_ptr, scale_ptr, amax_ptr, scale_inv_ptr,
    M, N: tl.constexpr, HAS_G: tl.constexpr, HAS_F8: tl.constexpr, FMAX: tl.constexpr, E5M2: tl.constexpr,
    ROWS: tl.constexpr, STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    dw = tl.zeros([N], tl.float32)
    a = tl.zeros([], tl.float32)
    if HAS_F8:
        scale = tl.load(scale_ptr)
        if pid == 0:
            tl.store(scale_inv_ptr, 1.0 / scale)
    for t in tl.range(pid, tl.cdiv(M, ROWS), nprog, num_stages=STAGES):
        rows = t * ROWS + tl.arange(0, ROWS)
        ok = rows < M
        m = ok[:, None]
        off = rows.to(tl.int64)[:, None] * N + cols[None, :]
        dy = tl.load(dy_ptr + off, mask=m, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        r = tl.load(rstd_ptr + rows, mask=ok, other=0.0)
        xh = x * r[:, None]
        dyw = dy * w[None, :]
        c = tl.sum(xh * dyw, axis=1) / N
        dx = r[:, None] * (dyw - xh * c[:, None])
        dw += tl.sum(dy * xh, axis=0)
        dx = dx.to(tl.bfloat16)
        if HAS_G:
            g = tl.load(g_ptr + off, mask=m, other=0.0).to(tl.float32)
            dx = (dx.to(tl.float32) + g).to(tl.bfloat16)
        tl.store(dx_ptr + off, dx, mask=m)
        if HAS_F8:
            v = dx.to(tl.float32)
            a = tl.maximum(a, tl.max(tl.abs(v)))
            q = tl.clamp(v * scale, -FMAX, FMAX)
            if E5M2:
                tl.store(f8_ptr + off, q.to(tl.float8e5), mask=m)
            else:
                tl.store(f8_ptr + off, q.to(tl.float8e4nv), mask=m)
    tl.store(dwp_ptr + pid * N + cols, dw)
    if HAS_F8:
        tl.atomic_max(amax_ptr, a)


@triton.jit
def _dw_reduce_kernel(dwp_ptr, dw_ptr, P, N, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = cols < N
    acc = tl.zeros([BLOCK], tl.float32)
    for p in range(P):
        acc += tl.load(dwp_ptr + p * N + cols, mask=ok, other=0.0)
    tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=ok)


def rmsnorm_bwd(dy, x, rstd, w, g=None, f8=None):
    """dy, x, g: [M, N] bf16 contiguous; rstd: [M] fp32; w: [N].
    f8: None or (out uint8/fp8 [M, N], scale fp32[1], amax fp32[1] (atomic max), scale_inv fp32[1], fp8 torch dtype).
    Returns dx (+ g) bf16 [M, N] and dgamma [N] in w's dtype."""
    M, N = x.shape
    n_sm = torch.cuda.get_device_properties(x.device).multi_processor_count
    rows = CFG["ROWS"]
    P = min(n_sm * CFG["progs_per_sm"], triton.cdiv(M, rows))
    dx = torch.empty_like(x)
    dwp = torch.empty((P, N), device=x.device, dtype=torch.float32)
    if f8 is not None:
        out8, scale, amax, scale_inv, dt = f8
        e5 = dt == torch.float8_e5m2
        fmax = 57344.0 if e5 else 448.0
    else:
        out8 = scale = amax = scale_inv = dx
        e5, fmax = True, 1.0
    _rmsnorm_bwd_kernel[(P,)](
        dy, x, rstd, w, g if g is not None else dx, dx, dwp, out8, scale, amax, scale_inv, M, N=N,
        HAS_G=g is not None, HAS_F8=f8 is not None, FMAX=fmax, E5M2=e5, ROWS=rows, STAGES=CFG["STAGES"], num_warps=CFG["num_warps"],
    )
    dw = torch.empty(N, device=x.device, dtype=w.dtype)
    _dw_reduce_kernel[(triton.cdiv(N, 256),)](dwp, dw, P, N, BLOCK=256, num_warps=4)
    return dx, dw
