"""Last layer's attention queries, O-projection and residual on the masked rows only (llada-v1-last-layer-attn-masked,
preset cs45; extends cs44's last_layer_masked.py).

cs44 runs the last layer's MLP, final norm and LM head on the masked rows only, since the loss reads nothing else.
The same holds one step earlier: an unmasked position's attention output only feeds its own (dead) row, so in the
last layer only the masked positions need queries, attention output and O-projection. Keys and values are still
needed for every position. With MDLMStep publishing the selection (mdlm_step.LAST_LAYER_SELECTION), for the last
layer this:

  1. reorders q's rows within each sequence so the masked positions come first (rope_fp8.QPERM: one index gather of
     the FP8 q bytes after the RoPE + FP8 kernel; RoPE is applied at the original positions and bidirectional
     attention does not depend on query order),
  2. runs TE's FP8 attention with a query padding mask (cu_seqlens_q = masked count per sequence, keys / values
     full): cuDNN forward, FA4 single-pass FP8 backward with seqused_q (fa4_fp8_bwd.py),
  3. gathers the valid attention-output rows in the (s, b) order cs44 already uses for the masked rows (zero rows
     padded to a multiple of 16 for the FP8 GEMM), runs linear_proj on them, and adds the residual gathered the
     same way (with residual_fwd_add, cs48, the gathered residual goes into the O-proj GEMM epilogue instead). The
     MLP hook (last_layer_masked.py) then sees pre-gathered rows and skips its own gather.

Same computation for every row the loss reads; the dropped rows' results were discarded before.
"""

import torch

stats = {"gathered": 0}
FAST_SCAN = False  # cs62: set by the preset ("fast_scan")
INDEX_FN = None  # set by sync_free_select.install()
_state = {"active": False}


def _gather_pad(t, idx):
    """[S, B, ...] -> [n + pad, 1, H]: rows idx of the (s, b)-flattened tensor, zero rows to a multiple of 16."""
    S, B = _state["S"], _state["B"]
    x = t.reshape(S * B, -1).index_select(0, idx)
    if _state["pad"]:
        x = torch.cat([x, x.new_zeros(_state["pad"], x.shape[1])])
    return x.unsqueeze(1)


def install() -> None:
    import transformer_engine.pytorch as te
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.transformer.attention import Attention
    from megatron.core.transformer.transformer_layer import TransformerLayer

    import attn_cs_nested
    import last_layer_masked
    import rope_fp8
    from megatron.bridge.diffusion.models.common import mdlm_step

    sel_state = mdlm_step.LAST_LAYER_SELECTION
    cs_recipe = attn_cs_nested._cs_recipe()
    orig_fwd_attn = TransformerLayer._forward_attention
    orig_bda = TransformerLayer.attention_bda_and_cross_attention
    orig_dpa = TEDotProductAttention.forward
    orig_post = Attention.forward_post_core_attn

    def _forward_attention(self, hidden_states, *args, **kwargs):
        sel = sel_state["sel"]
        if sel is None or self.layer_number != self.config.num_layers or hidden_states.shape[:2] != sel.shape:
            return orig_fwd_attn(self, hidden_states, *args, **kwargs)
        S, B = sel.shape
        dev = sel.device
        bidx = torch.arange(B, device=dev)
        # perm[j, b] = source position of query row j in sequence b (masked first, ascending positions)
        order = torch.sort((~sel).to(torch.int8), dim=0, stable=True).indices  # [S, B]
        qperm = (order * B + bidx).reshape(-1)
        qinv = torch.empty_like(qperm)
        qinv[qperm] = torch.arange(S * B, device=dev)
        n_b = sel.sum(0, dtype=torch.int32)
        zero = torch.zeros(1, dtype=torch.int32, device=dev)
        cu_q = torch.cat([zero, n_b.cumsum(0, dtype=torch.int32)])
        cu_kv = torch.arange(B + 1, dtype=torch.int32, device=dev) * S
        if INDEX_FN is not None:  # cs63 (sync_free_select.py): count read early, indices built without nonzero
            flat_sel = INDEX_FN(sel)
        else:
            flat_sel = sel.reshape(-1).nonzero().squeeze(1)  # (s, b) order; the one host sync (as cs44's gather)
        n = flat_sel.numel()
        # row of each masked position in the reordered q. cumsum along dim 0 of the [S, B] mask runs as one thread
        # block over S (1.56 ms per micro-batch); FAST_SCAN does the same integer scan along the contiguous dim.
        if FAST_SCAN:
            jrank = (sel.t().contiguous().cumsum(1) - 1).t().reshape(-1)
            if stats["gathered"] == 0:  # first call: check against the original scan
                assert torch.equal(jrank, (sel.cumsum(0) - 1).reshape(-1)), "fast scan mismatch"
                print("[last_layer_attn_masked] fast scan matches cumsum(0)", flush=True)
        else:
            jrank = (sel.cumsum(0) - 1).reshape(-1)
        o_idx = jrank.index_select(0, flat_sel) * B + flat_sel % B
        _state.update(active=True, S=S, B=B, cu_q=cu_q, cu_kv=cu_kv, flat_sel=flat_sel, o_idx=o_idx, n=n,
                      pad=-n % 16)
        rope_fp8.QPERM.update(perm=qperm, inv=qinv, used=False)
        try:
            out = orig_fwd_attn(self, hidden_states, *args, **kwargs)
        finally:
            _state["active"] = False
            rope_fp8.QPERM.update(perm=None, inv=None, used=False)
        sel_state["n"] = n
        sel_state["pre_gathered"] = True
        if stats["gathered"] == 0:
            print(f"[last_layer_attn_masked] layer {self.layer_number}: attention queries / O-proj on masked rows "
                  f"only ({n} of {S * B})", flush=True)
        stats["gathered"] += 1
        return out

    def dpa_forward(self, query, key, value, attention_mask, attn_mask_type, *args, **kwargs):
        if not _state["active"]:
            return orig_dpa(self, query, key, value, attention_mask, attn_mask_type, *args, **kwargs)
        assert not args and not kwargs.get("packed_seq_params") and kwargs.get("attention_bias") is None, kwargs
        assert rope_fp8.QPERM.get("used"), "q was not reordered (rope_fp8 fell back?); padding would be wrong"
        S = _state["S"]
        with te.fp8_autocast(enabled=True, fp8_recipe=cs_recipe, fp8_group=None):
            return te.DotProductAttention.forward(
                self, query, key, value, None, qkv_format="sbhd", cu_seqlens_q=_state["cu_q"],
                cu_seqlens_kv=_state["cu_kv"], max_seqlen_q=S, max_seqlen_kv=S, attn_mask_type="padding",
                bf16_backward=True,
            )

    def forward_post_core_attn(self, core_attn_out):
        if not _state["active"]:
            return orig_post(self, core_attn_out)
        S, B = _state["S"], _state["B"]
        x = _gather_pad(core_attn_out, _state["o_idx"])
        resid = self.__dict__.get("_llada_resid")  # stashed by residual_fwd_add (cs48): gather it the same way
        if resid is not None and resid.shape[:2] == (S, B):
            self.__dict__["_llada_resid"] = _gather_pad(resid, _state["flat_sel"])
        return orig_post(self, x)

    def attention_bda_and_cross_attention(self, attention_output_with_bias, residual, *args, **kwargs):
        if (_state["active"] and residual.shape[:2] == (_state["S"], _state["B"])
                and not getattr(attention_output_with_bias[0], "_llada_resid_added", False)):
            residual = _gather_pad(residual, _state["flat_sel"])
        return orig_bda(self, attention_output_with_bias, residual, *args, **kwargs)

    TransformerLayer._forward_attention = _forward_attention
    TransformerLayer.attention_bda_and_cross_attention = attention_bda_and_cross_attention
    TEDotProductAttention.forward = dpa_forward
    Attention.forward_post_core_attn = forward_post_core_attn
    last_layer_masked.install()  # MLP / final norm / LM head on the gathered rows (skips its gather when pre-gathered)
