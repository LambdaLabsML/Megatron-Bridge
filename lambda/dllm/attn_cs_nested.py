"""Keep FP8 attention on per-tensor current scaling while the rest of the model uses delayed scaling.

Preset cs20 (llada-v1-fp8-cast-fuse) runs the linears / SwiGLU / LM head under TE DelayedScaling. Delayed
scaling quantizes with the scale from the amax history and records the new amax in the same cast kernel. Current
scaling needs an amax pass before every cast: in cs18 the separate amax kernels alone are ~1.3 ms per layer per
micro-batch.

The attention path stays exactly as in cs18: rope_fp8 (Triton RoPE + current-scaling Q/K/V quantize) and TE FP8
DPA with the FA4 FP8 backward (fa4_fp8_bwd.py). Both check for a current-scaling recipe, so each runs inside a
nested fp8_autocast with Float8CurrentScaling (same format and fp8_dpa as cs18). linear_qkv / linear_proj sit
outside the nested context and follow the outer delayed recipe, which also keeps their FP8 parameters (DS
quantizers from fp8_param_gather) consistent.

install() must run after rope_fp8.install() (it wraps the RoPE function and TEDotProductAttention.forward that
rope_fp8 installs).
"""

import functools

stats = {"calls": 0}


def _cs_recipe():
    from transformer_engine.common.recipe import Float8CurrentScaling, Format

    return Float8CurrentScaling(fp8_format=Format.HYBRID, fp8_dpa=True)


def install() -> None:
    import megatron.core.transformer.attention as mattn
    import transformer_engine.pytorch as te
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    recipe = _cs_recipe()

    def nested(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not FP8GlobalStateManager.is_fp8_enabled():
                return fn(*args, **kwargs)
            stats["calls"] += 1
            if stats["calls"] == 1:
                print(f"[attn_cs_nested] attention under nested {type(recipe).__name__} "
                      f"(outer {type(FP8GlobalStateManager.get_fp8_recipe()).__name__})", flush=True)
            # fp8_group None: no amax reduction for the nested context (current scaling has no amax history).
            with te.fp8_autocast(enabled=True, fp8_recipe=recipe, fp8_group=None):
                return fn(*args, **kwargs)

        return wrapper

    mattn.apply_fused_qkv_rotary_pos_emb = nested(mattn.apply_fused_qkv_rotary_pos_emb)
    TEDotProductAttention.forward = nested(TEDotProductAttention.forward)
