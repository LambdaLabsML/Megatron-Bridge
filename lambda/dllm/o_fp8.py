"""Attention output O written as FP8 by cuDNN's forward, with linear_proj's own delayed-scaling input quantizer (cs72).

Before: cuDNN's FP8 forward (nested Float8CurrentScaling, attn_cs_nested.py) writes O in BF16; the O-projection casts
it to E4M3 with its delayed-scaling input quantizer (one 200 MB read + 100 MB write per layer per micro-batch), and
the FA4 backward's preprocess reads the BF16 O again for dPsum = rowsum(dO * O).

Here, for each layer whose linear_proj quantizer is known (from its previous forward):
  * TE's fused_attn_fwd gets that quantizer (a non-internal shallow copy: same scale / amax tensors) as o_quantizer,
    so cuDNN writes O as E4M3 with the projection's scale and records amax(O) into the projection's amax slot;
  * DotProductAttention runs with fp8_output=True and NVTE_DPA_FP8CS_O_in_F16 off for that call, so TE returns the
    Float8Tensor (no dequantize) and saves it for backward instead of a BF16 O;
  * the O-projection (BasicLinear / residual_fwd_add's fused GEMM + add) takes the FP8 input as-is: no cast;
  * fa4_fp8_bwd (LLADA_O_FP8=1) passes the E4M3 O to FA4 (build fp8bwd_v12, 8-bit O in the preprocess) and folds
    o_descale into the dPsum multiplier.

Numerics: dPsum uses the same FP8 O the projection consumes instead of the BF16 O; O's amax is cuDNN's per-call
amax written into the delayed-scaling slot (the TE cast it replaces atomic-maxes into the same slot).
Skipped (unchanged path): layers with a query padding mask (the last layer's masked-row attention gathers BF16 rows),
the first call per layer (quantizer not built yet), eval / no-grad.
"""

import os

import torch

stats = {"fp8_o": 0, "skip": 0}
_QUANT = {}  # layer_number -> (id of linear_proj's input quantizer, non-internal copy)
_CUR = {"q": None}
_notes = set()


def _note(msg):
    if msg in _notes:
        return
    _notes.add(msg)
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(f"[o_fp8] {msg}", flush=True)


def install() -> None:
    import transformer_engine.pytorch.attention.dot_product_attention.backends as be
    from megatron.core.transformer.attention import Attention
    from transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention import DotProductAttention
    from transformer_engine.pytorch.ops.basic import BasicLinear
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

    assert os.environ.get("LLADA_O_FP8", "0") == "1", "o_fp8 needs LLADA_O_FP8=1 (read by fa4_fp8_bwd)"

    # ---- learn each layer's linear_proj input quantizer after its forward ----
    orig_post = Attention.forward_post_core_attn

    def forward_post_core_attn(self, core_attn_out):
        out = orig_post(self, core_attn_out)
        impl = self.linear_proj.__dict__.get("_llada_resid_impl")
        op = None
        if impl is not None:
            op = next((m for m in impl[0].modules() if type(m) is BasicLinear), None)
        qz = op.get_quantizer("forward", 0) if op is not None else None
        if type(qz) is Float8Quantizer:
            hit = _QUANT.get(self.layer_number)
            if hit is None or hit[0] != id(qz):
                c = qz.copy()
                c.internal = False  # a torch-visible Float8Tensor (it leaves an autograd Function)
                c.set_usage(rowwise=True, columnwise=False)
                _QUANT[self.layer_number] = (id(qz), c)
        return out

    Attention.forward_post_core_attn = forward_post_core_attn

    # ---- attention forward: FP8 O for eligible layers ----
    orig_dpa = DotProductAttention.forward

    def dpa_forward(self, *args, **kwargs):
        hit = _QUANT.get(getattr(self, "layer_number", None))
        mask = kwargs.get("attn_mask_type") or getattr(self, "attn_mask_type", None)
        if (hit is None or mask != "no_mask" or kwargs.get("cu_seqlens_q") is not None
                or not (self.training and torch.is_grad_enabled())):
            stats["skip"] += 1
            return orig_dpa(self, *args, **kwargs)
        kwargs["fp8_output"] = True
        prev_flag = be._dpa_fp8_cs_o_in_f16
        be._dpa_fp8_cs_o_in_f16 = False
        _CUR["q"] = hit[1]
        try:
            out = orig_dpa(self, *args, **kwargs)
        finally:
            _CUR["q"] = None
            be._dpa_fp8_cs_o_in_f16 = prev_flag
        if stats["fp8_o"] == 0:
            _note(f"cuDNN writes O as FP8 with linear_proj's delayed scale (out {type(out).__name__} "
                  f"{tuple(out.shape)})")
        stats["fp8_o"] += 1
        return out

    DotProductAttention.forward = dpa_forward

    orig_fa = be.fused_attn_fwd

    def fused_attn_fwd(*args, **kwargs):
        q = _CUR["q"]
        if q is not None:
            if len(args) > 16:
                if args[16] is not None:
                    args = args[:16] + (q,) + args[17:]
            elif kwargs.get("o_quantizer") is not None:
                kwargs["o_quantizer"] = q
        return orig_fa(*args, **kwargs)

    be.fused_attn_fwd = fused_attn_fwd
    install.stats = stats
