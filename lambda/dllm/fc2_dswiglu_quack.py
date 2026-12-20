"""fc2 dgrad FP8 GEMM with dSwiGLU + FP8 cast of fc1's output gradient in its epilogue (quack, SM100).

Stock path (cs37), per layer per micro-batch (M = 24576, H = 4096, F = 12288):
  fc2 dgrad (cuBLAS):  dO8 [M, H] @ W2 [H, F] -> dY [M, F] bf16                 writes 0.6 GB
  dSwiGLU (Triton):    reads dY and the interleaved h [M, 2F] bf16 -> dH8 [M, 2F] FP8 [gate | up]
Fused: the epilogue reads h as C, viewed as fp32 [M, F] (one 32-bit word = the (gate_j, up_j) bf16 pair that
fc1_swiglu_quack stored), computes
    dy = alpha * acc,  (da, db) = dSwiGLU(gate, up, dy),  dH8[:, j] = fp8(da * s), dH8[:, F + j] = fp8(db * s)
and per-row max|da|, max|db| for the delayed-scaling amax. dY never reaches memory.

alpha = dO_scale_inv * W2_scale_inv. dO is E5M2 and W2 E4M3 under TE's HYBRID recipe: quack_mixed_fp8 lifts quack's
same-dtype check (the MMA takes mixed FP8). W2 is used as stored, [H, F] row-major (B is N-major).

exact=True reproduces the stock arithmetic (dy rounded to bf16 as the cuBLAS output was, the Triton kernel's
sigmoid / fma sequence), so dH8 should match the unfused bytes; exact=False keeps dy in fp32 and uses quack's
dswiglu (rcp.approx sigmoid).
"""

import torch

import amax_finalize

import quack_mixed_fp8

quack_mixed_fp8.install()

from quack.activation import dswiglu  # noqa: E402
from quack.epilogue.frontend import gemm_epilogue  # noqa: E402
from quack.epilogue.math import F2  # noqa: E402
from quack.epilogue.ops import ColVecReduce, Scalar  # noqa: E402

import quack_ptx as qp  # noqa: E402

_KW = dict(
    outputs=("dg8", "du8"),
    ops={"alpha": Scalar("alpha"), "gscale": Scalar("gscale")},
    reduces={"amax_g": ColVecReduce("amax_g", combine="max_abs"), "amax_u": ColVecReduce("amax_u", combine="max_abs")},
)


@gemm_epilogue(**_KW)
def fc2_dswiglu_fp8_epi(acc, c, alpha, gscale):
    a, b = qp.bf16_lo(c), qp.bf16_hi(c)
    da, db, _ = dswiglu(a, b, acc * alpha)
    da, db = F2(*da), F2(*db)
    return {"dg8": da * gscale, "du8": db * gscale, "amax_g": da, "amax_u": db}


@gemm_epilogue(**_KW, vectorize=False)
def fc2_dswiglu_fp8_epi_exact(acc, c, alpha, gscale):
    a, b = qp.bf16_lo(c), qp.bf16_hi(c)
    dy = qp.round_bf16(acc * alpha)
    da, db = qp.dswiglu_triton(a, b, dy)
    return {"dg8": da * gscale, "du8": db * gscale, "amax_g": da, "amax_u": db}


def fc2_dgrad_dswiglu(dy8, w8, h, alpha, g_scale, g_amax, g_dtype=torch.float8_e5m2, exact=False, out=None,
                      config=None, tuned=False):
    """dy8 (M, H) fp8 (fc2 grad output), w8 (H, F) fp8 (fc2 weight), h (M, 2F) bf16 interleaved (gate_j, up_j)
    as written by fc1_swiglu_quack; alpha / g_scale / g_amax 1-element fp32 CUDA tensors (g_amax updated in place).
    Returns dH8 (M, 2F) fp8 in [gate | up] layout and its scale_inv (1,)."""
    M, F = dy8.shape[0], w8.shape[1]
    h = h.reshape(M, 2 * F)
    if out is None:
        out = torch.empty(M, 2 * F, dtype=g_dtype, device=dy8.device)
    epi = fc2_dswiglu_fp8_epi_exact if exact else fc2_dswiglu_fp8_epi
    res = epi(
        dy8,
        w8,
        h.view(torch.float32),
        out={"dg8": out[:, :F], "du8": out[:, F:]},
        store_d=False,
        tuned=tuned,
        config=config,
        alpha=alpha,
        gscale=g_scale,
    )
    if amax_finalize.ENABLED:
        return out, amax_finalize.finalize(g_amax, g_scale, res["amax_g"], res["amax_u"])
    torch.maximum(g_amax, torch.maximum(res["amax_g"].amax(), res["amax_u"].amax()).reshape(1), out=g_amax)
    return out, torch.reciprocal(g_scale)
