"""fc1 + SwiGLU + FP8 cast in one quack (CuTe-DSL, SM100) GEMM epilogue.

    h  = alpha * (x8 @ w8^T)                 bf16, [gate | up] along N (as TE's fc1 output)
    y  = silu(h_gate) * h_up                 fp32 in registers
    y8 = fp8(y * y_scale)                    fc2's delayed-scaling input quantizer scale
    amax(|y|) folded into y_amax             (per-row partials from the epilogue, one tiny reduce after)

alpha = x_scale_inv * w_scale_inv (per-tensor FP8 dequant), applied to the fp32 accumulator.
concat_layout=("B",) relabels the [gate; up] weight rows so the accumulator pairs (gate_j, up_j) in adjacent
columns (quack's acc_pair mode). h is stored through D in that same interleaved order, h[:, 2j] = gate_j,
h[:, 2j+1] = up_j (quack writes D tile-contiguously; writing [gate | up] through two half-width aux stores instead
cost ~190 us per call, job 44013). Callers view it as (M, F, 2); swiglu_fp8.dswiglu_interleaved consumes that view
and writes the usual [gate | up] gradient, so fc1's backward is unchanged.
"""

import torch

import amax_finalize

import quack_mixed_fp8

quack_mixed_fp8.install()  # before any quack GEMM module import (fc2_dswiglu_quack needs mixed E5M2 x E4M3)

from quack.activation import swiglu  # noqa: E402
from quack.epilogue.frontend import gemm_epilogue  # noqa: E402
from quack.epilogue.math import pack, unpack  # noqa: E402
from quack.epilogue.ops import ColVecReduce, Scalar  # noqa: E402

import quack_ptx as qp  # noqa: E402


@gemm_epilogue(
    outputs=("y8",),
    ops={"alpha": Scalar("alpha"), "yscale": Scalar("yscale")},
    reduces={"amax": ColVecReduce("amax", combine="max_abs")},
    mode="acc_pair",
)
def fc1_swiglu_fp8_epi(acc, alpha, yscale):
    g, u = unpack(acc * alpha)
    y = swiglu(g, u)
    return {"D": pack(g, u), "y8": y * yscale, "amax": (y, y)}


@gemm_epilogue(
    outputs=("y8",),
    ops={"alpha": Scalar("alpha"), "yscale": Scalar("yscale")},
    reduces={"amax": ColVecReduce("amax", combine="max_abs")},
    mode="acc_pair",
    vectorize=False,  # the SM100 loop vectorizer rejects inline asm (quack_ptx)
)
def fc1_swiglu_fp8_epi_exact(acc, alpha, yscale):
    """As fc1_swiglu_fp8_epi, but SwiGLU from the bf16-rounded h with swiglu_fp8's Triton instruction sequence,
    so y8 / amax match the unfused cuBLAS + swiglu_fwd path byte for byte (the fp32 version differs by one FP8
    code on ~2% of elements)."""
    g, u = unpack(acc * alpha)
    g, u = qp.round_bf16(g), qp.round_bf16(u)
    y = qp.silu_mul_triton(g, u)
    return {"D": pack(g, u), "y8": y * yscale, "amax": (y, y)}


def fc1_swiglu(x8, w8, alpha, y_scale, y_amax, y_dtype=torch.float8_e4m3fn, tuned=False, h=None, y8=None, config=None,
               exact=False):
    """x8 (M, K) fp8, w8 (2F, K) fp8 [gate; up], alpha / y_scale / y_amax 1-element fp32 CUDA tensors.
    Returns h (M, 2F) bf16 interleaved (gate_j, up_j), y8 (M, F) fp8, y_scale_inv (1,) fp32; y_amax updated in place (running max)."""
    M, N = x8.shape[0], w8.shape[0]
    if h is None:
        h = torch.empty(M, N, dtype=torch.bfloat16, device=x8.device)
    if y8 is None:
        y8 = torch.empty(M, N // 2, dtype=y_dtype, device=x8.device)
    epi = fc1_swiglu_fp8_epi_exact if exact else fc1_swiglu_fp8_epi
    res = epi(
        x8,
        w8.t(),
        None,
        out={"D": h, "y8": y8},
        store_d=True,
        tuned=tuned,
        config=config,
        concat_layout=("B",),
        alpha=alpha,
        yscale=y_scale,
    )
    if amax_finalize.ENABLED:
        return h, y8, amax_finalize.finalize(y_amax, y_scale, res["amax"])
    torch.maximum(y_amax, res["amax"].amax().reshape(1), out=y_amax)
    return h, y8, torch.reciprocal(y_scale)
