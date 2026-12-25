"""Fused RoPE backward + FP8 delayed-scaling cast of dQKV for linear_qkv's backward (preset cs33, llada-v1-rope-bwd-fp8).

Stock path (cs23), per layer per micro-batch, after the attention backward produces dQ, dK, dV (bf16 [S, B, H, D]):
  1. TE fused_qkv_rope_backward: read dQ/dK/dV, recompute sin/cos of the RoPE angles per element, write dQKV (bf16,
     [S, B, H*3D], the layout of linear_qkv's output)                       ~512 us at S 8192, B 3, H 32, D 128
  2. linear_qkv backward (TE _LayerNormLinear): read dQKV, delayed-scaling cast to FP8 E5M2 for the dgrad / wgrad
     GEMMs (scale from the amax history, amax recorded in the same kernel)    ~138 us
This path: one Triton kernel reads dQ/dK/dV once, applies the inverse rotation with cached cos/sin tables (the same
cache rope_fp8's forward uses), rounds to bf16 exactly where TE writes its bf16 dQKV, and writes FP8 with linear_qkv's
own grad-output quantizer (x * scale, saturate to the format max, atomic max of |x| into the quantizer's amax).
TE's grad_output_preprocess skips quantization for a gradient that is already a Float8Tensor, so the GEMMs consume it
directly. Bytes: 3 x 2 B read + 3 x 1 B written per element, vs 3 x 2 + 3 x 2 (+ trig) and 3 x 2 + 3 x 1.

Math (non-interleaved RoPE, angles f, c = cos f, s = sin f; forward o1 = x1 c - x2 s, o2 = x2 c + x1 s):
  dx1 = dy1 c + dy2 s,   dx2 = dy2 c - dy1 s,   dv passes through.

Scope: rope_fp8's fused path (MHA, sbhd, split [D, D, D]) with linear_qkv under TE delayed scaling (Float8Quantizer)
and a bf16 dQ/dK/dV. Anything else returns None and rope_fp8 runs the stock TE backward.
"""

import torch
import triton
import triton.language as tl

stats = {"fused": 0, "fallback": 0}
CFG = {"BLOCK_R": 16, "num_warps": 4, "progs_per_sm": 16}  # job 43855 (1 B200): 170 us vs TE rope bwd 491 + cast 134 us

_last_qkv = {"module": None}  # linear_qkv that produced the mixed QKV currently being RoPE'd (set by its forward)


@triton.jit
def _rope_bwd_cast_kernel(
    dq_ptr, dk_ptr, dv_ptr, cos_ptr, sin_ptr, out_ptr, scale_ptr, amax_ptr, scale_inv_ptr,
    n_rows, B, H,
    sq_s, sq_b, sq_h, sk_s, sk_b, sk_h, sv_s, sv_b, sv_h,
    FMAX: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr,
):
    # Persistent grid: each program walks row tiles with a grid stride and issues one amax atomic at the end.
    HALF: tl.constexpr = D // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    scale = tl.load(scale_ptr)
    if pid == 0:
        tl.store(scale_inv_ptr, 1.0 / scale)
    c = tl.arange(0, HALF)
    a = tl.zeros([], tl.float32)
    n_tiles = tl.cdiv(n_rows, BLOCK_R)
    for t in range(pid, n_tiles, nprog):
        rows = t * BLOCK_R + tl.arange(0, BLOCK_R)  # row = (s * B + b) * H + h
        ok = rows < n_rows
        m = ok[:, None]
        h = rows % H
        sb = rows // H
        b = sb % B
        s = sb // B
        s64, b64, h64 = s.to(tl.int64), b.to(tl.int64), h.to(tl.int64)
        fb = s64[:, None] * D
        cos1 = tl.load(cos_ptr + fb + c[None, :], mask=m, other=0.0)
        cos2 = tl.load(cos_ptr + fb + HALF + c[None, :], mask=m, other=0.0)
        sin1 = tl.load(sin_ptr + fb + c[None, :], mask=m, other=0.0)
        sin2 = tl.load(sin_ptr + fb + HALF + c[None, :], mask=m, other=0.0)
        qo = (s64 * sq_s + b64 * sq_b + h64 * sq_h)[:, None]
        ko = (s64 * sk_s + b64 * sk_b + h64 * sk_h)[:, None]
        vo = (s64 * sv_s + b64 * sv_b + h64 * sv_h)[:, None]
        q1 = tl.load(dq_ptr + qo + c[None, :], mask=m, other=0.0).to(tl.float32)
        q2 = tl.load(dq_ptr + qo + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
        k1 = tl.load(dk_ptr + ko + c[None, :], mask=m, other=0.0).to(tl.float32)
        k2 = tl.load(dk_ptr + ko + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
        v1 = tl.load(dv_ptr + vo + c[None, :], mask=m, other=0.0).to(tl.float32)
        v2 = tl.load(dv_ptr + vo + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
        # inverse rotation in fp32, rounded to bf16 where TE writes its bf16 dQKV
        gq1 = (q1 * cos1 + q2 * sin2).to(tl.bfloat16).to(tl.float32)
        gq2 = (q2 * cos2 - q1 * sin1).to(tl.bfloat16).to(tl.float32)
        gk1 = (k1 * cos1 + k2 * sin2).to(tl.bfloat16).to(tl.float32)
        gk2 = (k2 * cos2 - k1 * sin1).to(tl.bfloat16).to(tl.float32)
        mx = tl.maximum(tl.maximum(tl.abs(gq1), tl.abs(gq2)), tl.maximum(tl.abs(gk1), tl.abs(gk2)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(v1), tl.abs(v2)))
        a = tl.maximum(a, tl.max(tl.where(m, mx, 0.0)))
        o = rows.to(tl.int64)[:, None] * (3 * D)  # mixed layout: per head [q | k | v]
        ty = out_ptr.dtype.element_ty
        tl.store(out_ptr + o + c[None, :], tl.clamp(gq1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + HALF + c[None, :], tl.clamp(gq2 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + D + c[None, :], tl.clamp(gk1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + D + HALF + c[None, :], tl.clamp(gk2 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + 2 * D + c[None, :], tl.clamp(v1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + 2 * D + HALF + c[None, :], tl.clamp(v2 * scale, -FMAX, FMAX).to(ty), mask=m)
    tl.atomic_max(amax_ptr, a, sem="relaxed")


@triton.jit
def _rope_bwd_cast_acc_kernel(
    acc_ptr, perm_ptr, mscale_ptr, dk_ptr, dv_ptr, cos_ptr, sin_ptr, out_ptr, scale_ptr, amax_ptr, scale_inv_ptr,
    n_rows, B, H, acc_head_stride, sm_scale,
    sk_s, sk_b, sk_h, sv_s, sv_b, sv_h,
    FMAX: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BLOCK_R: tl.constexpr,
):
    """_rope_bwd_cast_kernel with dQ read straight from FA4's fp32 dQ accumulator (cs52, LLADA_DQ_ACCUM_ROPE).

    acc [B, H, S_rounded * D] fp32 holds, per (b, h) and 128-row block m, a BM x D tile in the kernel's internal order:
    element (row r, col c) of block m sits at m * BM * D + perm[r * D + c]. dQ = bf16(acc * (sm_scale * mscale)),
    exactly what FA4's dQ postprocess writes, so everything downstream matches the unfused path bit for bit."""
    HALF: tl.constexpr = D // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    scale = tl.load(scale_ptr)
    qscale = sm_scale * tl.load(mscale_ptr)  # postprocess: scale = softmax_scale * mScale[0]
    if pid == 0:
        tl.store(scale_inv_ptr, 1.0 / scale)
    c = tl.arange(0, HALF)
    a = tl.zeros([], tl.float32)
    n_tiles = tl.cdiv(n_rows, BLOCK_R)
    for t in range(pid, n_tiles, nprog):
        rows = t * BLOCK_R + tl.arange(0, BLOCK_R)  # row = (s * B + b) * H + h
        ok = rows < n_rows
        m = ok[:, None]
        h = rows % H
        sb = rows // H
        b = sb % B
        s = sb // B
        s64, b64, h64 = s.to(tl.int64), b.to(tl.int64), h.to(tl.int64)
        fb = s64[:, None] * D
        cos1 = tl.load(cos_ptr + fb + c[None, :], mask=m, other=0.0)
        cos2 = tl.load(cos_ptr + fb + HALF + c[None, :], mask=m, other=0.0)
        sin1 = tl.load(sin_ptr + fb + c[None, :], mask=m, other=0.0)
        sin2 = tl.load(sin_ptr + fb + HALF + c[None, :], mask=m, other=0.0)
        tile = (b64 * H + h64) * acc_head_stride + (s64 // BM) * (BM * D)
        pr = (s % BM)[:, None] * D
        p1 = tl.load(perm_ptr + pr + c[None, :], mask=m, other=0)
        p2 = tl.load(perm_ptr + pr + HALF + c[None, :], mask=m, other=0)
        q1 = (tl.load(acc_ptr + tile[:, None] + p1, mask=m, other=0.0) * qscale).to(tl.bfloat16).to(tl.float32)
        q2 = (tl.load(acc_ptr + tile[:, None] + p2, mask=m, other=0.0) * qscale).to(tl.bfloat16).to(tl.float32)
        ko = (s64 * sk_s + b64 * sk_b + h64 * sk_h)[:, None]
        vo = (s64 * sv_s + b64 * sv_b + h64 * sv_h)[:, None]
        k1 = tl.load(dk_ptr + ko + c[None, :], mask=m, other=0.0).to(tl.float32)
        k2 = tl.load(dk_ptr + ko + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
        v1 = tl.load(dv_ptr + vo + c[None, :], mask=m, other=0.0).to(tl.float32)
        v2 = tl.load(dv_ptr + vo + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
        gq1 = (q1 * cos1 + q2 * sin2).to(tl.bfloat16).to(tl.float32)
        gq2 = (q2 * cos2 - q1 * sin1).to(tl.bfloat16).to(tl.float32)
        gk1 = (k1 * cos1 + k2 * sin2).to(tl.bfloat16).to(tl.float32)
        gk2 = (k2 * cos2 - k1 * sin1).to(tl.bfloat16).to(tl.float32)
        mx = tl.maximum(tl.maximum(tl.abs(gq1), tl.abs(gq2)), tl.maximum(tl.abs(gk1), tl.abs(gk2)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(v1), tl.abs(v2)))
        a = tl.maximum(a, tl.max(tl.where(m, mx, 0.0)))
        o = rows.to(tl.int64)[:, None] * (3 * D)
        ty = out_ptr.dtype.element_ty
        tl.store(out_ptr + o + c[None, :], tl.clamp(gq1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + HALF + c[None, :], tl.clamp(gq2 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + D + c[None, :], tl.clamp(gk1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + D + HALF + c[None, :], tl.clamp(gk2 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + 2 * D + c[None, :], tl.clamp(v1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + 2 * D + HALF + c[None, :], tl.clamp(v2 * scale, -FMAX, FMAX).to(ty), mask=m)
    tl.atomic_max(amax_ptr, a, sem="relaxed")


@triton.jit
def _rope_bwd_cast_acc2_kernel(
    acc_ptr, mscale_ptr, dk_ptr, dv_ptr, cos_ptr, sin_ptr, out_ptr, scale_ptr, amax_ptr, scale_inv_ptr,
    S, B, H, acc_head_stride, sm_scale,
    sk_s, sk_b, sk_h, sv_s, sv_b, sv_h,
    FMAX: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
):
    """_rope_bwd_cast_acc_kernel for FA4's SM100 2-CTA dQ accumulator order (BM = D = 128, checked by
    _acc_layout_is_v2): within a 128 x 128 block, dQ[r, c] sits at
        (r // 64) * 8192 + (r % 64) * 4 + ((c % 64) // 4) * 512 + (c // 64) * 256 + c % 4,
    i.e. runs of 4 floats. Each program takes R consecutive rows s of one (b, h), so the accumulator is read in 16-byte
    vectors that coalesce across rows (the per-element gather of the generic kernel is ~1.6x slower than unfused)."""
    HALF: tl.constexpr = D // 2
    G: tl.constexpr = HALF // 4
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    scale = tl.load(scale_ptr)
    qscale = sm_scale * tl.load(mscale_ptr)
    if pid == 0:
        tl.store(scale_inv_ptr, 1.0 / scale)
    c = tl.arange(0, HALF)
    g = tl.arange(0, G)
    j = tl.arange(0, 4)
    vec = (g[:, None] * 512 + j[None, :])[None, :, :]  # [1, G, 4]
    a = tl.zeros([], tl.float32)
    n_sblk = tl.cdiv(S, R)
    n_tiles = B * H * n_sblk
    for t in range(pid, n_tiles, nprog):
        bh = t // n_sblk
        s = (t % n_sblk) * R + tl.arange(0, R)
        b = bh // H
        h = bh % H
        ok = s < S
        m = ok[:, None]
        s64 = s.to(tl.int64)
        r = s % 128
        base = bh.to(tl.int64) * acc_head_stride + (s64 // 128) * 16384 + (r // 64) * 8192 + (r % 64) * 4
        m3 = ok[:, None, None]
        q1 = tl.reshape(tl.load(acc_ptr + base[:, None, None] + vec, mask=m3, other=0.0), (R, HALF))
        q2 = tl.reshape(tl.load(acc_ptr + base[:, None, None] + 256 + vec, mask=m3, other=0.0), (R, HALF))
        q1 = (q1 * qscale).to(tl.bfloat16).to(tl.float32)
        q2 = (q2 * qscale).to(tl.bfloat16).to(tl.float32)
        fb = s64[:, None] * D
        cos1 = tl.load(cos_ptr + fb + c[None, :], mask=m, other=0.0)
        cos2 = tl.load(cos_ptr + fb + HALF + c[None, :], mask=m, other=0.0)
        sin1 = tl.load(sin_ptr + fb + c[None, :], mask=m, other=0.0)
        sin2 = tl.load(sin_ptr + fb + HALF + c[None, :], mask=m, other=0.0)
        ko = (s64 * sk_s + b * sk_b + h * sk_h)[:, None]
        vo = (s64 * sv_s + b * sv_b + h * sv_h)[:, None]
        k1 = tl.load(dk_ptr + ko + c[None, :], mask=m, other=0.0).to(tl.float32)
        k2 = tl.load(dk_ptr + ko + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
        v1 = tl.load(dv_ptr + vo + c[None, :], mask=m, other=0.0).to(tl.float32)
        v2 = tl.load(dv_ptr + vo + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
        gq1 = (q1 * cos1 + q2 * sin2).to(tl.bfloat16).to(tl.float32)
        gq2 = (q2 * cos2 - q1 * sin1).to(tl.bfloat16).to(tl.float32)
        gk1 = (k1 * cos1 + k2 * sin2).to(tl.bfloat16).to(tl.float32)
        gk2 = (k2 * cos2 - k1 * sin1).to(tl.bfloat16).to(tl.float32)
        mx = tl.maximum(tl.maximum(tl.abs(gq1), tl.abs(gq2)), tl.maximum(tl.abs(gk1), tl.abs(gk2)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(v1), tl.abs(v2)))
        a = tl.maximum(a, tl.max(tl.where(m, mx, 0.0)))
        o = ((s64 * B + b) * H + h)[:, None] * (3 * D)
        ty = out_ptr.dtype.element_ty
        tl.store(out_ptr + o + c[None, :], tl.clamp(gq1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + HALF + c[None, :], tl.clamp(gq2 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + D + c[None, :], tl.clamp(gk1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + D + HALF + c[None, :], tl.clamp(gk2 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + 2 * D + c[None, :], tl.clamp(v1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + 2 * D + HALF + c[None, :], tl.clamp(v2 * scale, -FMAX, FMAX).to(ty), mask=m)
    tl.atomic_max(amax_ptr, a, sem="relaxed")


@triton.jit
def _rope_bwd_cast_acc2_ilv_kernel(
    acc_ptr, mscale_ptr, dk_ptr, dv_ptr, cos_ptr, sin_ptr, out_ptr, scale_ptr, amax_ptr, scale_inv_ptr,
    S, B, H, acc_head_stride, sm_scale,
    sk_s, sk_b, sk_h, sv_s, sv_b, sv_h,
    FMAX: tl.constexpr, D: tl.constexpr, R: tl.constexpr, SPLIT: tl.constexpr,
):
    """_rope_bwd_cast_acc2_kernel for Q / K whose head dim is in RoPE-pair order (qkv_rope_epi, cs76): column 2j holds
    natural column j and column 2j + 1 natural column j + 64 (V is in natural order). Same arithmetic per element and
    the same natural-order mixed dQKV output, so the result is bit-identical to the natural-order kernel given the
    same gradient values."""
    HALF: tl.constexpr = D // 2
    QTR: tl.constexpr = D // 4
    G: tl.constexpr = HALF // 4
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    scale = tl.load(scale_ptr)
    qscale = sm_scale * tl.load(mscale_ptr)
    if pid == 0:
        tl.store(scale_inv_ptr, 1.0 / scale)
    c = tl.arange(0, HALF)
    p = tl.arange(0, QTR)
    g = tl.arange(0, G)
    j = tl.arange(0, 4)
    vec = (g[:, None] * 512 + j[None, :])[None, :, :]  # [1, G, 4]
    vec_e = tl.reshape(g[:, None] * 512 + tl.arange(0, 2)[None, :] * 2, (1, QTR))  # even columns of each 4-run
    a = tl.zeros([], tl.float32)
    n_sblk = tl.cdiv(S, R)
    n_tiles = B * H * n_sblk
    ty = out_ptr.dtype.element_ty
    for t in range(pid, n_tiles, nprog):
        bh = t // n_sblk
        s = (t % n_sblk) * R + tl.arange(0, R)
        b = bh // H
        h = bh % H
        ok = s < S
        m = ok[:, None]
        s64 = s.to(tl.int64)
        r = s % 128
        base = bh.to(tl.int64) * acc_head_stride + (s64 // 128) * 16384 + (r // 64) * 8192 + (r % 64) * 4
        m3 = ok[:, None, None]
        fb = s64[:, None] * D
        ko = (s64 * sk_s + b * sk_b + h * sk_h)[:, None]
        vo = (s64 * sv_s + b * sv_b + h * sv_h)[:, None]
        o = ((s64 * B + b) * H + h)[:, None] * (3 * D)
        for hf in tl.static_range(2):  # accumulator / dK columns [64 * hf, 64 * hf + 64) = RoPE pairs [32 * hf, +32)
            jj = hf * QTR + p
            if SPLIT:
                x = tl.load(acc_ptr + base[:, None, None] + hf * 256 + vec, mask=m3, other=0.0)
                q1, q2 = tl.split(tl.reshape(x, (R, QTR, 2)))
                kk = tl.load(dk_ptr + ko + hf * HALF + c[None, :], mask=m, other=0.0)
                k1, k2 = tl.split(tl.reshape(kk, (R, QTR, 2)))
            else:
                q1 = tl.load(acc_ptr + base[:, None] + hf * 256 + vec_e, mask=m, other=0.0)
                q2 = tl.load(acc_ptr + base[:, None] + hf * 256 + vec_e + 1, mask=m, other=0.0)
                k1 = tl.load(dk_ptr + ko + hf * HALF + 2 * p[None, :], mask=m, other=0.0)
                k2 = tl.load(dk_ptr + ko + hf * HALF + 2 * p[None, :] + 1, mask=m, other=0.0)
            q1 = (q1 * qscale).to(tl.bfloat16).to(tl.float32)
            q2 = (q2 * qscale).to(tl.bfloat16).to(tl.float32)
            k1 = k1.to(tl.float32)
            k2 = k2.to(tl.float32)
            cos1 = tl.load(cos_ptr + fb + jj[None, :], mask=m, other=0.0)
            cos2 = tl.load(cos_ptr + fb + HALF + jj[None, :], mask=m, other=0.0)
            sin1 = tl.load(sin_ptr + fb + jj[None, :], mask=m, other=0.0)
            sin2 = tl.load(sin_ptr + fb + HALF + jj[None, :], mask=m, other=0.0)
            gq1 = (q1 * cos1 + q2 * sin2).to(tl.bfloat16).to(tl.float32)
            gq2 = (q2 * cos2 - q1 * sin1).to(tl.bfloat16).to(tl.float32)
            gk1 = (k1 * cos1 + k2 * sin2).to(tl.bfloat16).to(tl.float32)
            gk2 = (k2 * cos2 - k1 * sin1).to(tl.bfloat16).to(tl.float32)
            mx = tl.maximum(tl.maximum(tl.abs(gq1), tl.abs(gq2)), tl.maximum(tl.abs(gk1), tl.abs(gk2)))
            a = tl.maximum(a, tl.max(tl.where(m, mx, 0.0)))
            tl.store(out_ptr + o + jj[None, :], tl.clamp(gq1 * scale, -FMAX, FMAX).to(ty), mask=m)
            tl.store(out_ptr + o + HALF + jj[None, :], tl.clamp(gq2 * scale, -FMAX, FMAX).to(ty), mask=m)
            tl.store(out_ptr + o + D + jj[None, :], tl.clamp(gk1 * scale, -FMAX, FMAX).to(ty), mask=m)
            tl.store(out_ptr + o + D + HALF + jj[None, :], tl.clamp(gk2 * scale, -FMAX, FMAX).to(ty), mask=m)
        v1 = tl.load(dv_ptr + vo + c[None, :], mask=m, other=0.0).to(tl.float32)
        v2 = tl.load(dv_ptr + vo + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
        a = tl.maximum(a, tl.max(tl.where(m, tl.maximum(tl.abs(v1), tl.abs(v2)), 0.0)))
        tl.store(out_ptr + o + 2 * D + c[None, :], tl.clamp(v1 * scale, -FMAX, FMAX).to(ty), mask=m)
        tl.store(out_ptr + o + 2 * D + HALF + c[None, :], tl.clamp(v2 * scale, -FMAX, FMAX).to(ty), mask=m)
    tl.atomic_max(amax_ptr, a, sem="relaxed")


_layout_v2 = {}


def _acc_layout_is_v2(perm, BM, D):
    """True when the derived accumulator order is the one _rope_bwd_cast_acc2_kernel hard-codes."""
    key = (perm.data_ptr(), BM, D)
    if key not in _layout_v2:
        ok = BM == 128 and D == 128
        if ok:
            r = torch.arange(128, device=perm.device)[:, None]
            c = torch.arange(128, device=perm.device)[None, :]
            f = (r // 64) * 8192 + (r % 64) * 4 + ((c % 64) // 4) * 512 + (c // 64) * 256 + c % 4
            ok = torch.equal(f.reshape(-1).to(perm.dtype), perm)
        _layout_v2[key] = ok
    return _layout_v2[key]


# job 44444 (1 B200, S 8192, B 3, H 32): R 2 / 1 warp / 128 per SM = 193 us vs FA4 dQ postprocess 142 + RoPE bwd 168 us;
# the generic per-element gather (_rope_bwd_cast_acc_kernel, cs52) takes 493 us. v2 is opt-in (cs54) so cs52 stays as measured.
ILV_SPLIT = hasattr(tl, "split") and __import__("os").environ.get("LLADA_ROPE_BWD_ILV_SPLIT", "1") == "1"
ACC_CFG = {"R": 2, "num_warps": 1, "progs_per_sm": 128,
           "v2": __import__("os").environ.get("LLADA_DQ_ACC_V2", "0") == "1"}


@triton.jit
def _dq_from_acc_kernel(acc_ptr, perm_ptr, mscale_ptr, dq_ptr, n_rows, B, H, acc_head_stride, sm_scale,
                        D: tl.constexpr, BM: tl.constexpr, BLOCK_R: tl.constexpr):
    """FA4's dQ postprocess (fp32 accumulator -> bf16 dQ [S, B, H, D] contiguous) for paths that need dQ itself."""
    pid = tl.program_id(0)
    c = tl.arange(0, D)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    ok = rows < n_rows
    m = ok[:, None]
    h = rows % H
    sb = rows // H
    b = sb % B
    s = sb // B
    qscale = sm_scale * tl.load(mscale_ptr)
    tile = (b.to(tl.int64) * H + h) * acc_head_stride + (s.to(tl.int64) // BM) * (BM * D)
    p = tl.load(perm_ptr + (s % BM)[:, None] * D + c[None, :], mask=m, other=0)
    x = tl.load(acc_ptr + tile[:, None] + p, mask=m, other=0.0) * qscale
    tl.store(dq_ptr + rows.to(tl.int64)[:, None] * D + c[None, :], x.to(tl.bfloat16), mask=m)


class DQAccum:
    """dQ still inside FA4's fp32 accumulator (fa4_fp8_bwd with LLADA_DQ_ACCUM_ROPE=1): acc [B, H, S_r * D],
    perm [BM * D] int32 (tile order, see _rope_bwd_cast_acc_kernel), mscale [1] fp32 device, sm_scale float,
    shape (S, B, H, D) of the dQ it stands for (sbhd)."""

    __slots__ = ("acc", "perm", "mscale", "sm_scale", "shape", "BM")

    def __init__(self, acc, perm, mscale, sm_scale, shape, BM):
        self.acc, self.perm, self.mscale, self.sm_scale, self.shape, self.BM = acc, perm, mscale, sm_scale, shape, BM

    def materialize(self):
        S, B, H, D = self.shape
        dq = torch.empty((S, B, H, D), dtype=torch.bfloat16, device=self.acc.device)
        n_rows = S * B * H
        br = 32
        _dq_from_acc_kernel[(triton.cdiv(n_rows, br),)](
            self.acc, self.perm, self.mscale, dq, n_rows, B, H, self.acc.stride(1), self.sm_scale,
            D=D, BM=self.BM, BLOCK_R=br, num_warps=4)
        return dq


def _fp8_info(tex_dtype):
    import transformer_engine_torch as tex

    return {
        tex.DType.kFloat8E4M3: (torch.float8_e4m3fn, 448.0),
        tex.DType.kFloat8E5M2: (torch.float8_e5m2, 57344.0),
    }.get(tex_dtype)


def rope_bwd_cast(dq, dk, dv, cos, sin, quantizer, out_shape=None):
    """dq/dk/dv [S, B, H, D] bf16 (any strides, unit last dim); cos/sin [S2 >= S, D] fp32 contiguous.

    Returns a Float8Tensor [S, B, H*3*D] (mixed QKV layout; `out_shape` reshapes it, e.g. MCore's [S, B, H, 3*D])
    quantized with `quantizer` (delayed scaling)."""
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor

    S, B, H, D = dq.shape
    tdt, fmax = _fp8_info(quantizer.dtype)
    out = torch.empty((S, B, H * 3 * D), dtype=tdt, device=dq.device)
    scale_inv = torch.empty(1, dtype=torch.float32, device=dq.device)
    n_rows = S * B * H
    n_sm = torch.cuda.get_device_properties(dq.device).multi_processor_count
    br = CFG["BLOCK_R"]
    grid = (min(triton.cdiv(n_rows, br), n_sm * CFG["progs_per_sm"]),)
    _rope_bwd_cast_kernel[grid](
        dq, dk, dv, cos, sin, out, quantizer.scale, quantizer.amax, scale_inv, n_rows, B, H,
        dq.stride(0), dq.stride(1), dq.stride(2), dk.stride(0), dk.stride(1), dk.stride(2),
        dv.stride(0), dv.stride(1), dv.stride(2),
        FMAX=fmax, D=D, BLOCK_R=br, num_warps=CFG["num_warps"],
    )
    if out_shape is not None:
        out = out.view(out_shape)
    return Float8Tensor(shape=out.shape, dtype=torch.bfloat16, data=out.view(torch.uint8), fp8_scale_inv=scale_inv,
                        fp8_dtype=quantizer.dtype, requires_grad=False, data_transpose=None, quantizer=quantizer)


def rope_bwd_cast_acc(dqa, dk, dv, cos, sin, quantizer, out_shape=None, ilv=False):
    """rope_bwd_cast with dQ given as a DQAccum (FA4's fp32 accumulator); same output."""
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor

    S, B, H, D = dqa.shape
    tdt, fmax = _fp8_info(quantizer.dtype)
    out = torch.empty((S, B, H * 3 * D), dtype=tdt, device=dk.device)
    scale_inv = torch.empty(1, dtype=torch.float32, device=dk.device)
    n_rows = S * B * H
    n_sm = torch.cuda.get_device_properties(dk.device).multi_processor_count
    if ilv and not (ACC_CFG["v2"] and _acc_layout_is_v2(dqa.perm, dqa.BM, D)):
        raise RuntimeError("rope_bwd_fp8: pair-order Q/K (qkv_rope_epi) needs the v2 dQ accumulator kernel")
    if ACC_CFG["v2"] and _acc_layout_is_v2(dqa.perm, dqa.BM, D):
        R = 4 if ilv else ACC_CFG["R"]  # job 46021: pair-order kernel 0.227 J at R 4 (0.274 at R 2); natural 0.207
        grid = (min(B * H * triton.cdiv(S, R), n_sm * ACC_CFG["progs_per_sm"]),)
        kern = _rope_bwd_cast_acc2_ilv_kernel if ilv else _rope_bwd_cast_acc2_kernel
        kern[grid](
            dqa.acc, dqa.mscale, dk, dv, cos, sin, out, quantizer.scale, quantizer.amax, scale_inv,
            S, B, H, dqa.acc.stride(1), dqa.sm_scale,
            dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
            FMAX=fmax, D=D, R=R, num_warps=ACC_CFG["num_warps"], **({"SPLIT": ILV_SPLIT} if ilv else {}),
        )
        if out_shape is not None:
            out = out.view(out_shape)
        return Float8Tensor(shape=out.shape, dtype=torch.bfloat16, data=out.view(torch.uint8),
                            fp8_scale_inv=scale_inv, fp8_dtype=quantizer.dtype, requires_grad=False,
                            data_transpose=None, quantizer=quantizer)
    br = CFG["BLOCK_R"]
    grid = (min(triton.cdiv(n_rows, br), n_sm * CFG["progs_per_sm"]),)
    _rope_bwd_cast_acc_kernel[grid](
        dqa.acc, dqa.perm, dqa.mscale, dk, dv, cos, sin, out, quantizer.scale, quantizer.amax, scale_inv,
        n_rows, B, H, dqa.acc.stride(1), dqa.sm_scale,
        dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
        FMAX=fmax, D=D, BM=dqa.BM, BLOCK_R=br, num_warps=CFG["num_warps"],
    )
    if out_shape is not None:
        out = out.view(out_shape)
    return Float8Tensor(shape=out.shape, dtype=torch.bfloat16, data=out.view(torch.uint8), fp8_scale_inv=scale_inv,
                        fp8_dtype=quantizer.dtype, requires_grad=False, data_transpose=None, quantizer=quantizer)


def _grad_quantizer(module):
    """linear_qkv's grad-output quantizer when it runs under delayed scaling, else None."""
    from transformer_engine.pytorch.constants import FP8BwdTensorIdx
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

    if module is None or not getattr(module, "fp8", False):
        return None
    qs = getattr(module, "quantizers", {}).get("scaling_bwd") or []
    idx = int(FP8BwdTensorIdx.GRAD_OUTPUT1)
    q = qs[idx] if len(qs) > idx else None
    if type(q) is not Float8Quantizer or _fp8_info(q.dtype) is None:
        return None
    return q


def backward(module, grads, freqs4d, D, shape=None, ilv=False):
    """Called by rope_fp8.RopeQKVFP8.backward. Returns the FP8 dQKV, or None to use the stock TE path."""
    import rope_fp8

    q = _grad_quantizer(module)
    dqa = grads[0] if isinstance(grads[0], DQAccum) else None
    ok = (
        q is not None
        and all(g.dtype == torch.bfloat16 and g.dim() == 4 and g.stride(-1) == 1 for g in grads[(dqa is not None):])
        and (tuple(grads[0].shape) == tuple(grads[1].shape) == tuple(grads[2].shape))
        and grads[1].shape[-1] == D
        and freqs4d.shape[-1] == D
    )
    if ilv and not (ok and dqa is not None):
        raise RuntimeError("rope_bwd_fp8: pair-order Q/K (qkv_rope_epi) needs the fused FP8 backward with FA4's dQ "
                           "accumulator")
    if not ok:
        if stats["fallback"] == 0:
            why = "no delayed-scaling grad quantizer" if q is None else "tensor layout/dtype"
            print(f"[rope_bwd_fp8] fallback to TE RoPE backward ({why})", flush=True)
        stats["fallback"] += 1
        return None
    if stats["fused"] == 0:
        print(f"[rope_bwd_fp8] fused RoPE backward + FP8 {q.dtype} cast active (shape {tuple(grads[0].shape)}, "
              f"strides {[tuple(g.stride()) for g in grads]})", flush=True)
    stats["fused"] += 1
    cos, sin = rope_fp8._cos_sin(freqs4d.reshape(freqs4d.shape[0], freqs4d.shape[-1]))
    if dqa is not None:
        if stats.get("acc", 0) == 0:
            print("[rope_bwd_fp8] dQ read straight from FA4's fp32 accumulator (no dQ postprocess)", flush=True)
        stats["acc"] = stats.get("acc", 0) + 1
        return rope_bwd_cast_acc(dqa, grads[1], grads[2], cos, sin, q, out_shape=shape, ilv=ilv)
    return rope_bwd_cast(*grads, cos, sin, q, out_shape=shape)


def install() -> None:
    """Record which linear_qkv produced the QKV being RoPE'd and route rope_fp8's backward here.

    Must run after rope_fp8.install(). TELayerNormColumnParallelLinear is linear_qkv in this model (fc1 lives in the
    op-fuser MLP, the LM head is TELMHeadColumnParallelLinear)."""
    import functools

    import rope_fp8
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

    orig = TELayerNormColumnParallelLinear.forward

    @functools.wraps(orig)
    def forward(self, *args, **kwargs):
        _last_qkv["module"] = self
        return orig(self, *args, **kwargs)

    TELayerNormColumnParallelLinear.forward = forward
    # The RoPE forward stores the producing module in its ctx (the backward runs layers in reverse order).
    rope_fp8.CTX_HOOK = lambda: _last_qkv["module"]
    rope_fp8.BWD_HOOK = backward
