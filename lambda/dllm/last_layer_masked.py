"""Run the last transformer layer's MLP on the masked positions only (llada-v1-last-layer-masked, preset cs44).

MDLM's loss reads the final hidden states at masked positions only (MDLMStep masked_logits_only), and nothing else
reads the last layer's output. So from the last layer's MLP on, unmasked rows are dead work: this hooks
TransformerLayer._forward_mlp for layer num_layers and, while MDLMStep publishes a selection (LAST_LAYER_SELECTION),
gathers the masked rows of the post-attention hidden states ([s, b, h] -> [n + pad, 1, h], pad = zero rows to a
multiple of 16 for the FP8 GEMMs), runs the MLP + residual on them, and records n. The final norm and the LM head
then see the gathered rows. Gradients flow back through the gather (zero for unmasked rows, which is what they were).
The last layer's attention still runs on every position (its keys / values and queries are full sequence).
"""

import torch

stats = {"gathered": 0, "passthrough": 0}


def install() -> None:
    from megatron.core.transformer.transformer_layer import TransformerLayer

    from megatron.bridge.diffusion.models.common import mdlm_step

    sel_state = mdlm_step.LAST_LAYER_SELECTION
    orig = TransformerLayer._forward_mlp

    def _forward_mlp(self, hidden_states, inference_context=None, **kwargs):
        sel = sel_state["sel"]
        if sel is not None and sel_state.get("pre_gathered") and self.layer_number == self.config.num_layers:
            sel_state["pre_gathered"] = False  # last_layer_attn_masked.py already gathered the rows (and set n)
            stats["gathered"] += 1
            return orig(self, hidden_states, inference_context, **kwargs)
        if sel is None or self.layer_number != self.config.num_layers or hidden_states.shape[:2] != sel.shape:
            stats["passthrough"] += 1
            return orig(self, hidden_states, inference_context, **kwargs)
        h = hidden_states[sel]  # [n, h], (s, b) row-major order as the output processor and labels use
        n = h.shape[0]
        pad = -n % 16
        if pad:
            h = torch.cat([h, h.new_zeros(pad, h.shape[1])])
        sel_state["n"] = n
        if stats["gathered"] == 0:
            print(f"[last_layer_masked] layer {self.layer_number} MLP on masked rows only "
                  f"({n} of {sel.numel()} positions)", flush=True)
        stats["gathered"] += 1
        return orig(self, h.unsqueeze(1), inference_context, **kwargs)

    TransformerLayer._forward_mlp = _forward_mlp
