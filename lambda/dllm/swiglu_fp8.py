"""Triton SwiGLU / dSwiGLU + FP8 delayed-scaling cast for TE's op-fuser MLP (preset cs22, llada-v1-swiglu-fp8).

Under cs21 (TE DelayedScaling) the fused MLP's activation is TE's cast_fp8_gated_kernel:
  forward   y  = silu(a) * b            [M, F]  bf16 in [M, 2F] -> FP8 E4M3 (fc2 input quantizer)
  backward  dx = [dy*b*silu'(a), dy*silu(a)]    bf16 dy [M, F], x [M, 2F] -> FP8 E5M2 [M, 2F] (fc1 grad quantizer)
At M 24576, F 12288 these take 380 / 517 us on B200 (3.9 / 4.6 TB/s) for 1.5 / 2.4 GB of traffic. The kernels
here do the same math in fp32 and the same delayed-scaling cast (x * scale, saturate to the FP8 max, record
amax(|unscaled|) with one atomic max per program into the quantizer's amax buffer; scale_inv = 1 / scale).

install() swaps SwiGLU._tex_swiglu_forward / _tex_swiglu_backward. The Triton path is taken only for a
Float8Quantizer (delayed scaling) on a contiguous bf16 2-D-able input with the feature dim a multiple of the
block; everything else (no quantizer, current scaling, MXFP8, ...) calls TE.
"""

import torch
import triton
import triton.language as tl

stats = {"triton_fwd": 0, "triton_bwd": 0, "triton_bwd_il": 0, "fallback": 0}
CFG = {"BLOCK_M": 8, "BLOCK_N": 1024, "num_warps": 8}  # job 43506: fwd 228 vs TE 324 us, bwd 380 vs 420 us

_FP8 = {}


def _fp8_info(tex_dtype):
    import transformer_engine_torch as tex

    if not _FP8:
        _FP8[tex.DType.kFloat8E4M3] = (torch.float8_e4m3fn, 448.0)
        _FP8[tex.DType.kFloat8E5M2] = (torch.float8_e5m2, 57344.0)
    return _FP8.get(tex_dtype)


@triton.jit
def _swiglu_fwd_kernel(x_ptr, out_ptr, scale_ptr, amax_ptr, scale_inv_ptr, M, F, FMAX: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < M) & (cols[None, :] < F)
    base = rows[:, None].to(tl.int64) * (2 * F) + cols[None, :]
    a = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + base + F, mask=mask, other=0.0).to(tl.float32)
    y = a / (1.0 + tl.exp(-a)) * b
    scale = tl.load(scale_ptr)
    q = tl.clamp(y * scale, -FMAX, FMAX)
    tl.store(out_ptr + rows[:, None].to(tl.int64) * F + cols[None, :], q.to(out_ptr.dtype.element_ty), mask=mask)
    tl.atomic_max(amax_ptr, tl.max(tl.abs(y)), sem="relaxed")
    if (pid_m == 0) & (pid_n == 0):
        tl.store(scale_inv_ptr, 1.0 / scale)


@triton.jit
def _dswiglu_kernel(dy_ptr, x_ptr, out_ptr, scale_ptr, amax_ptr, scale_inv_ptr, M, F, FMAX: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < M) & (cols[None, :] < F)
    r64 = rows[:, None].to(tl.int64)
    xb = r64 * (2 * F) + cols[None, :]
    a = tl.load(x_ptr + xb, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + xb + F, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + r64 * F + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s = 1.0 / (1.0 + tl.exp(-a))
    silu = a * s
    da = dy * b * (s + silu * (1.0 - s))
    db = dy * silu
    scale = tl.load(scale_ptr)
    qa = tl.clamp(da * scale, -FMAX, FMAX)
    qb = tl.clamp(db * scale, -FMAX, FMAX)
    tl.store(out_ptr + xb, qa.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + xb + F, qb.to(out_ptr.dtype.element_ty), mask=mask)
    tl.atomic_max(amax_ptr, tl.maximum(tl.max(tl.abs(da)), tl.max(tl.abs(db))), sem="relaxed")
    if (pid_m == 0) & (pid_n == 0):
        tl.store(scale_inv_ptr, 1.0 / scale)


@triton.jit
def _dswiglu_il_kernel(dy_ptr, xw_ptr, out_ptr, scale_ptr, amax_ptr, scale_inv_ptr, M, F, FMAX: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """_dswiglu_kernel for an interleaved input x[r, 2j] = gate_j, x[r, 2j+1] = up_j (fc1_swiglu_quack's h),
    read as one 32-bit word per (gate, up) pair: gate = low 16 bits, up = high 16 bits (little endian); a bf16
    widens to fp32 by moving it into the high half. The gradient is written in the usual [gate | up] layout."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    r64 = rows[:, None].to(tl.int64)
    mask = (rows[:, None] < M) & (cols[None, :] < F)
    w = tl.load(xw_ptr + r64 * F + cols[None, :], mask=mask, other=0)
    a = (w << 16).to(tl.float32, bitcast=True)
    b = (w & -65536).to(tl.float32, bitcast=True)
    dy = tl.load(dy_ptr + r64 * F + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s = 1.0 / (1.0 + tl.exp(-a))
    silu = a * s
    da = dy * b * (s + silu * (1.0 - s))
    db = dy * silu
    scale = tl.load(scale_ptr)
    qa = tl.clamp(da * scale, -FMAX, FMAX)
    qb = tl.clamp(db * scale, -FMAX, FMAX)
    ob = r64 * (2 * F) + cols[None, :]
    tl.store(out_ptr + ob, qa.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + ob + F, qb.to(out_ptr.dtype.element_ty), mask=mask)
    tl.atomic_max(amax_ptr, tl.maximum(tl.max(tl.abs(da)), tl.max(tl.abs(db))), sem="relaxed")
    if (pid_m == 0) & (pid_n == 0):
        tl.store(scale_inv_ptr, 1.0 / scale)

def _ok(x, quantizer):
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

    return (
        type(quantizer) is Float8Quantizer
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[-1] % (2 * CFG["BLOCK_N"]) == 0
        and _fp8_info(quantizer.dtype) is not None
    )


def _wrap(data, quantizer, shape, scale_inv):
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor

    return Float8Tensor(shape=shape, dtype=torch.bfloat16, data=data.view(torch.uint8), fp8_scale_inv=scale_inv,
                        fp8_dtype=quantizer.dtype, requires_grad=False, data_transpose=None, quantizer=quantizer,
                        device=data.device)


def swiglu_fwd(x, quantizer):
    F = x.shape[-1] // 2
    M = x.numel() // (2 * F)
    tdt, fmax = _fp8_info(quantizer.dtype)
    out = torch.empty((*x.shape[:-1], F), dtype=tdt, device=x.device)
    scale_inv = torch.empty(1, dtype=torch.float32, device=x.device)
    bm, bn = CFG["BLOCK_M"], CFG["BLOCK_N"]
    _swiglu_fwd_kernel[(triton.cdiv(M, bm), triton.cdiv(F, bn))](
        x, out, quantizer.scale, quantizer.amax, scale_inv, M, F, FMAX=fmax, BLOCK_M=bm, BLOCK_N=bn,
        num_warps=CFG["num_warps"])
    return _wrap(out, quantizer, out.shape, scale_inv)


def dswiglu(dy, x, quantizer):
    F = x.shape[-1] // 2
    M = x.numel() // (2 * F)
    tdt, fmax = _fp8_info(quantizer.dtype)
    out = torch.empty(x.shape, dtype=tdt, device=x.device)
    scale_inv = torch.empty(1, dtype=torch.float32, device=x.device)
    bm, bn = CFG["BLOCK_M"], CFG["BLOCK_N"]
    _dswiglu_kernel[(triton.cdiv(M, bm), triton.cdiv(F, bn))](
        dy, x, out, quantizer.scale, quantizer.amax, scale_inv, M, F, FMAX=fmax, BLOCK_M=bm, BLOCK_N=bn,
        num_warps=CFG["num_warps"])
    return _wrap(out, quantizer, out.shape, scale_inv)


def dswiglu_interleaved(dy, x3, quantizer):
    """x3: (..., F, 2) bf16 view of an interleaved h. Returns the FP8 [gate | up] gradient, shape (..., 2F)."""
    F = x3.shape[-2]
    M = x3.numel() // (2 * F)
    tdt, fmax = _fp8_info(quantizer.dtype)
    shape = (*x3.shape[:-2], 2 * F)
    out = torch.empty(shape, dtype=tdt, device=x3.device)
    scale_inv = torch.empty(1, dtype=torch.float32, device=x3.device)
    bm, bn = CFG["BLOCK_M"], CFG["BLOCK_N"]
    _dswiglu_il_kernel[(triton.cdiv(M, bm), triton.cdiv(F, bn))](
        dy, x3.view(torch.int32), out, quantizer.scale, quantizer.amax, scale_inv, M, F, FMAX=fmax, BLOCK_M=bm, BLOCK_N=bn,
        num_warps=CFG["num_warps"])
    return _wrap(out, quantizer, out.shape, scale_inv)


def _ok_interleaved(x3, quantizer):
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

    return (
        type(quantizer) is Float8Quantizer
        and x3.dtype == torch.bfloat16
        and x3.dim() >= 3
        and x3.shape[-1] == 2
        and x3.is_contiguous()
        and x3.shape[-2] % CFG["BLOCK_N"] == 0
        and _fp8_info(quantizer.dtype) is not None
    )


def install() -> None:
    from transformer_engine.pytorch.ops.basic.swiglu import SwiGLU

    orig_f, orig_b = SwiGLU._tex_swiglu_forward, SwiGLU._tex_swiglu_backward

    def fwd(self, input_, quantizer):
        if type(self) is SwiGLU and _ok(input_, quantizer):
            if stats["triton_fwd"] == 0:
                print(f"[swiglu_fp8] Triton SwiGLU+FP8 forward active (shape {tuple(input_.shape)}, cfg {CFG})",
                      flush=True)
            stats["triton_fwd"] += 1
            return swiglu_fwd(input_, quantizer)
        stats["fallback"] += 1
        return orig_f(self, input_, quantizer)

    def bwd(self, grad_output, input_, quantizer):
        if (type(self) is SwiGLU and _ok_interleaved(input_, quantizer) and grad_output.dtype == torch.bfloat16
                and grad_output.is_contiguous()):
            if stats["triton_bwd_il"] == 0:
                print("[swiglu_fp8] Triton dSwiGLU+FP8 backward on interleaved h (fc1_swiglu_quack) active", flush=True)
            stats["triton_bwd_il"] += 1
            return dswiglu_interleaved(grad_output, input_, quantizer)
        if (type(self) is SwiGLU and _ok(input_, quantizer) and grad_output.dtype == torch.bfloat16
                and grad_output.is_contiguous()):
            if stats["triton_bwd"] == 0:
                print("[swiglu_fp8] Triton dSwiGLU+FP8 backward active", flush=True)
            stats["triton_bwd"] += 1
            return dswiglu(grad_output, input_, quantizer)
        stats["fallback"] += 1
        return orig_b(self, grad_output, input_, quantizer)

    SwiGLU._tex_swiglu_forward = fwd
    SwiGLU._tex_swiglu_backward = bwd
    install.stats = stats
