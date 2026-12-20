"""One-launch amax finalize for the quack fused-MLP epilogues (cs52, LLADA_AMAX_FINALIZE=1).

fc1_swiglu_quack / fc2_dswiglu_quack end with `torch.maximum(amax, partials.amax(), out=amax)` and
`torch.reciprocal(scale)`: three (fc1) or five (fc2) tiny launches per call, each ~2-9 us of serialized GPU time.
This kernel does the same in one launch: amax = max(amax, max(partials_a), max(partials_b)) and scale_inv = 1 / scale
(round-to-nearest division, as torch's reciprocal). NaN propagates like torch.amax / torch.maximum.
"""

import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("LLADA_AMAX_FINALIZE", "0") == "1"


@triton.jit
def _finalize(a_ptr, na, b_ptr, nb, amax_ptr, scale_ptr, scale_inv_ptr, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    m = tl.full([BLOCK], 0.0, tl.float32)
    bad = tl.zeros([BLOCK], tl.int32)
    for i in range(0, na, BLOCK):
        x = tl.load(a_ptr + i + off, mask=i + off < na, other=0.0)
        m = tl.maximum(m, x)
        bad |= (x != x).to(tl.int32)
    if HAS_B:
        for i in range(0, nb, BLOCK):
            x = tl.load(b_ptr + i + off, mask=i + off < nb, other=0.0)
            m = tl.maximum(m, x)
            bad |= (x != x).to(tl.int32)
    r = tl.max(m)
    old = tl.load(amax_ptr)
    r = tl.maximum(old, r)
    r = tl.where((tl.max(bad) > 0) | (old != old), float("nan"), r)
    tl.store(amax_ptr, r)
    tl.store(scale_inv_ptr, tl.math.div_rn(tl.full([], 1.0, tl.float32), tl.load(scale_ptr)))


def finalize(amax, scale, a, b=None):
    """amax [1] fp32 updated in place with max(a, b) (partials are non-negative max|.| values); returns 1 / scale.
    Falls back to the torch ops for anything unexpected."""
    ok = all(t is None or (t.dtype == torch.float32 and t.is_contiguous() and t.is_cuda) for t in (amax, scale, a, b))
    if not ok:
        m = a.amax() if b is None else torch.maximum(a.amax(), b.amax())
        torch.maximum(amax, m.reshape(1), out=amax)
        return torch.reciprocal(scale)
    sinv = torch.empty(1, dtype=torch.float32, device=amax.device)
    _finalize[(1,)](a, a.numel(), b if b is not None else a, b.numel() if b is not None else 0, amax, scale, sinv,
                    HAS_B=b is not None, BLOCK=1024, num_warps=8)
    return sinv
