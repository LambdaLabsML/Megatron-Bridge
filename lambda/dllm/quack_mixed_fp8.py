"""Let quack's SM100 dense GEMM take mixed FP8 operands (E5M2 x E4M3), as TE's HYBRID recipe produces for dgrad.

quack 0.6.5 GemmSm100.__call__ rejects a_dtype != b_dtype unless blockscaled. The MMA itself is fine with it:
tcgen05.mma kind::f8f6f4 encodes the A and B formats separately, and quack already builds the tiled MMA with
make_trivial_tiled_mma(a_dtype, b_dtype, ...). This loads quack/gemm_sm100.py with that one condition relaxed to
"same width" (8-bit with 8-bit), under its real filename and with linecache primed, so CuTe-DSL's AST preprocessor
(which re-reads the source) sees the patched text. Must run before anything imports quack.gemm_sm100.
"""

import importlib.util
import linecache
import sys

_OLD = "if const_expr(not self.blockscaled and self.a_dtype != self.b_dtype):"
_NEW = "if const_expr(not self.blockscaled and self.a_dtype.width != self.b_dtype.width):"


def install() -> None:
    name = "quack.gemm_sm100"
    mod = sys.modules.get(name)
    if mod is not None:
        if getattr(mod, "_mixed_fp8_patched", False):
            return
        raise RuntimeError("quack_mixed_fp8.install() must run before quack.gemm_sm100 is imported")
    spec = importlib.util.find_spec(name)
    with open(spec.origin) as f:
        src = f.read()
    if src.count(_OLD) != 1:
        raise RuntimeError(f"quack_mixed_fp8: expected one '{_OLD}' in {spec.origin}")
    src = src.replace(_OLD, _NEW)
    lines = src.splitlines(True)
    linecache.cache[spec.origin] = (len(src), None, lines, spec.origin)  # mtime None: never re-read from disk
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        exec(compile(src, spec.origin, "exec"), mod.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    mod._mixed_fp8_patched = True
