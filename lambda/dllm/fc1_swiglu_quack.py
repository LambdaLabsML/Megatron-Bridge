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

from quack.activation import swiglu
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import pack, unpack
from quack.epilogue.ops import ColVecReduce, Scalar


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


def fc1_swiglu(x8, w8, alpha, y_scale, y_amax, y_dtype=torch.float8_e4m3fn, tuned=False, h=None, y8=None, config=None):
    """x8 (M, K) fp8, w8 (2F, K) fp8 [gate; up], alpha / y_scale / y_amax 1-element fp32 CUDA tensors.
    Returns h (M, 2F) bf16 interleaved (gate_j, up_j), y8 (M, F) fp8, y_scale_inv (1,) fp32; y_amax updated in place (running max)."""
    M, N = x8.shape[0], w8.shape[0]
    if h is None:
        h = torch.empty(M, N, dtype=torch.bfloat16, device=x8.device)
    if y8 is None:
        y8 = torch.empty(M, N // 2, dtype=y_dtype, device=x8.device)
    res = fc1_swiglu_fp8_epi(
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
    torch.maximum(y_amax, res["amax"].amax().reshape(1), out=y_amax)
    return h, y8, torch.reciprocal(y_scale)
