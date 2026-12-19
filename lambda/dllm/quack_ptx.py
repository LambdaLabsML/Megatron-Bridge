"""Scalar PTX helpers for quack epilogue fns (pure inline asm, so LLVM may CSE / DCE them).

Used to reproduce the exact arithmetic of the Triton kernels in swiglu_fp8 (bf16-rounded operands, ex2.approx,
div.full) inside a quack GEMM epilogue, and to read a bf16 (lo, hi) pair packed in one 32-bit C element.
Every helper takes / returns Float32 scalars or F2 lane pairs (applied per lane).
"""

from cutlass import Float32
from cutlass._mlir.extras import types as T
from quack.epilogue.math import F2
from quack.rounding import _asm


def _s(ptx, *args):
    cons = "=f," + ",".join("f" for _ in args)
    return Float32(_asm(T.f32(), ptx, cons, [Float32(a).ir_value() for a in args]))


def lanes(fn):
    """Lift a scalar fn of Float32 args to F2 lane pairs (scalars broadcast)."""

    def wrapped(*args):
        if not any(isinstance(a, tuple) for a in args):
            return fn(*args)
        outs = [fn(*(a[k] if isinstance(a, tuple) else a for a in args)) for k in range(2)]
        if isinstance(outs[0], tuple):
            return tuple(F2(o0, o1) for o0, o1 in zip(*outs))
        return F2(*outs)

    return wrapped


@lanes
def bf16_lo(w):
    """f32 value of the bf16 in the low 16 bits of w's bit pattern (h[:, 2j], the gate)."""
    return _s("shl.b32 $0, $1, 16;", w)


@lanes
def bf16_hi(w):
    """f32 value of the bf16 in the high 16 bits of w (h[:, 2j + 1], the up projection)."""
    return _s("and.b32 $0, $1, 0xFFFF0000;", w)


@lanes
def round_bf16(x):
    """x rounded to bf16 (RNE) and widened back: what a bf16 store + reload gives."""
    return _s("{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }", x)


_DEN = "mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.f32 e, t; add.rn.f32 d, e, 0f3F800000;"  # 1 + exp(-a), as tl.exp


@lanes
def silu_mul_triton(a, b):
    """a / (1 + exp(-a)) * b with swiglu_fp8._swiglu_fwd_kernel's instruction sequence."""
    return _s("{ .reg .f32 t, e, d, q; " + _DEN + " div.full.f32 q, $1, d; mul.rn.f32 $0, q, $2; }", a, b)


@lanes
def sigmoid_triton(a):
    """1 / (1 + exp(-a)) as in swiglu_fp8._dswiglu_kernel."""
    return _s("{ .reg .f32 t, e, d; " + _DEN + " div.full.f32 $0, 0f3F800000, d; }", a)


@lanes
def dswiglu_triton(a, b, dy):
    """(da, db) = (dy * b * (s + silu * (1 - s)), dy * silu) as in swiglu_fp8._dswiglu_kernel (fma-contracted)."""
    s = sigmoid_triton(a)
    silu = _s("mul.rn.f32 $0, $1, $2;", a, s)
    t = _s("{ .reg .f32 o; sub.rn.f32 o, 0f3F800000, $2; fma.rn.f32 $0, $1, o, $2; }", silu, s)
    da = _s("{ .reg .f32 p; mul.rn.f32 p, $1, $2; mul.rn.f32 $0, p, $3; }", dy, b, t)
    db = _s("mul.rn.f32 $0, $1, $2;", dy, silu)
    return da, db
