# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MDLMStep: forward step for pure masked-diffusion LM pretraining (LLaDA).

Implements the LLaDA pretraining objective (ML-GSAI/LLaDA GUIDELINES.md):

    t ~ U(0, 1);  p_mask = (1 - eps) * t + eps            (one t per sequence)
    each token is independently replaced by [MASK] with probability p_mask
    loss = sum_{masked i} CE(logits_i, x_i) / p_mask  /  (batch * seq_len)

The model is run ONCE on the noised sequence with fully bidirectional attention (no causal mask,
no clean copy, no autoregressive term). Labels are the original tokens at the SAME position
(no next-token shift). LLaDA's 1%-random-length sampling is a data-pipeline detail and is not
applied here.

masked_logits_only=True computes the vocabulary projection and cross entropy only at the masked positions
(the only ones with non-zero loss weight), via GPTModel's `output_processor` hook: the final hidden states
are gathered at the masked positions before the output layer, and the per-token CE is scattered back into a
zero [batch, seq] grid so the loss function is unchanged. Loss and gradients are the same as computing every
logit (unmasked positions have weight 0); only rounding of the reductions differs.

masked_logits_pad_ce=True (with masked_logits_only) keeps the zero rows that pad the masked count to a multiple of 16
through the cross entropy and slices the [n + pad] per-token CE instead of the [n + pad, vocab] logits: the logits
slice's backward zero-fills a full logits-sized gradient (~3 GB, ~0.5 ms per micro-batch at MBS 3 x 8192). The pad
rows' CE gets zero gradient, so their logits gradient is zero either way.

masked_last_layer=True (with masked_logits_only and masked_logits_pad_ce) publishes the masked selection in
LAST_LAYER_SELECTION for the duration of the model call. A hook on the last transformer layer (lambda/dllm/
last_layer_masked.py) gathers the masked rows (padded with zero rows to a multiple of 16) before that layer's MLP,
so the MLP, the final norm and the LM head run on the masked rows only: nothing reads the last layer's output at
unmasked positions. It records the count in LAST_LAYER_SELECTION["n"], and the output processor then takes the
already-gathered rows as they come.
"""

import logging
from functools import partial
from typing import Iterable

import torch
from megatron.core import parallel_state
from megatron.core.models.gpt import GPTModel
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import get_model_config

from megatron.bridge.diffusion.common.dllm import forward_process_simple_masking
from megatron.bridge.diffusion.models.common.dgpt_step import get_batch
from megatron.bridge.training.state import GlobalState
from megatron.bridge.utils.common_utils import print_rank_0


logger = logging.getLogger(__name__)

# Set by MDLMStep(masked_last_layer=True) during the model call: {"sel": bool [s, b], "n": rows gathered or None}.
LAST_LAYER_SELECTION = {"sel": None, "n": None}


class MDLMStep:
    """Forward step for masked-diffusion (MDLM / LLaDA) training."""

    def __init__(self, mask_token_id: int = 126336, eps: float = 1e-3, seed: int = 1234,
                 check_bidirectional: bool = True, masked_logits_only: bool = False,
                 masked_logits_pad_ce: bool = False, masked_last_layer: bool = False):
        self.mask_token_id = mask_token_id
        self.masked_logits_only = masked_logits_only
        self.masked_logits_pad_ce = masked_logits_pad_ce
        self.masked_last_layer = masked_last_layer
        assert not masked_last_layer or (masked_logits_only and masked_logits_pad_ce), (
            "masked_last_layer needs masked_logits_only and masked_logits_pad_ce")
        self.eps = eps
        self.seed = seed
        self.check_bidirectional = check_bidirectional
        self._noise_generator = None

    def __call__(
        self,
        state: GlobalState,
        data_iterator: Iterable,
        model: GPTModel,
        return_schedule_plan: bool = False,
    ) -> tuple[torch.Tensor, partial]:
        assert not return_schedule_plan, "MDLMStep does not support schedule plans"
        timers = state.timers
        config = get_model_config(model)

        if self._noise_generator is None:
            # Independent masking noise per data-parallel rank, identical across TP/PP/CP ranks.
            dp_rank = parallel_state.get_data_parallel_rank(with_context_parallel=True)
            self._noise_generator = torch.Generator(device="cuda")
            self._noise_generator.manual_seed(self.seed + 100 * dp_rank)

        timers("batch-generator", log_level=2).start()
        tokens, _labels, _loss_mask, _attention_mask, position_ids, cu_seqlens, _, _ = get_batch(
            data_iterator, state.cfg
        )
        timers("batch-generator").stop()
        if cu_seqlens is not None:
            raise ValueError("Packed sequences are not supported by MDLMStep")

        noisy_tokens, masked_indices, p_mask = forward_process_simple_masking(
            tokens, mask_token_id=self.mask_token_id, eps=self.eps, generator=self._noise_generator
        )

        if self.check_bidirectional:
            self._assert_bidirectional(model, noisy_tokens, position_ids)
            self.check_bidirectional = False

        # attention_mask=None: LLaDA15TEDotProductAttention then runs TE attention with no_mask
        # (fully bidirectional). labels=tokens: predict the original token at each position.
        if self.masked_logits_only:
            # [b, s] -> [s, b]: the decoder's hidden states are sequence-major
            sel = masked_indices.transpose(0, 1).contiguous()
            if self.masked_last_layer:
                LAST_LAYER_SELECTION["sel"], LAST_LAYER_SELECTION["n"] = sel, None
            try:
                per_token_ce = model(input_ids=noisy_tokens, position_ids=position_ids, attention_mask=None,
                                     labels=tokens, output_processor=_masked_logits_ce,
                                     output_processor_context=(sel, self.masked_logits_pad_ce))
            finally:
                LAST_LAYER_SELECTION["sel"], LAST_LAYER_SELECTION["n"] = None, None
        else:
            per_token_ce = model(input_ids=noisy_tokens, position_ids=position_ids, attention_mask=None,
                                 labels=tokens)

        weights = masked_indices.float() / p_mask
        loss_function = partial(
            _mdlm_loss,
            weights,
            tokens.numel(),
            masked_indices,
            check_for_nan_in_loss=state.cfg.rerun_state_machine.check_for_nan_in_loss,
        )
        return per_token_ce, loss_function

    @torch.no_grad()
    def _assert_bidirectional(self, model, noisy_tokens, position_ids):
        """One-time proof that attention is bidirectional: changing the LAST token must change the
        logits at position 0 (impossible under a causal mask)."""
        if parallel_state.get_pipeline_model_parallel_world_size() != 1:
            return
        a = noisy_tokens[:1].clone()
        b = a.clone()
        b[0, -1] = (a[0, -1] + 1) % self.mask_token_id
        pos = position_ids[:1] if position_ids is not None else None
        la = model(input_ids=a, position_ids=pos, attention_mask=None)
        lb = model(input_ids=b, position_ids=pos, attention_mask=None)
        diff = (la[:, 0].float() - lb[:, 0].float()).abs().max().item()
        print_rank_0(f"[MDLMStep] bidirectional check: max |dlogit(pos 0)| after editing last token = {diff:.3e}")
        assert diff > 0, "Attention is NOT bidirectional: position 0 ignores the last token"


def _masked_logits_ce(*, hidden_states, output_layer, output_weight, labels, context, compute_language_model_loss,
                      scale_logits, runtime_gather_output, **_unused):
    """GPTModel output_processor: logits + CE at masked positions only; returns per-token CE [b, s]."""
    sel, pad_ce = context  # bool [s, b]; slice the CE (not the logits) when padding
    assert not getattr(output_layer, "sequence_parallel", False), "masked_logits_only needs the full sequence (no SP)"
    if LAST_LAYER_SELECTION["n"] is not None:  # the last layer already gathered (and padded) the masked rows
        n = LAST_LAYER_SELECTION["n"]
        h = hidden_states.reshape(-1, hidden_states.shape[-1])  # [n + pad, 1, h] -> [n + pad, h]
        pad = h.shape[0] - n
        assert pad_ce and 0 <= pad < 16, (h.shape, n)
    else:
        h = hidden_states[sel]  # [s, b, h] -> [n, h]
        n = h.shape[0]
        pad = -n % 16  # FP8 GEMMs (TE LM head) need the row count divisible by 16; zero rows, sliced off below
        if pad:
            h = torch.cat([h, h.new_zeros(pad, h.shape[1])])
    logits, _ = output_layer(h.unsqueeze(1), weight=output_weight, runtime_gather_output=runtime_gather_output)
    lab = labels.transpose(0, 1)[sel]  # [n]
    if pad and pad_ce:
        lab = torch.cat([lab, lab.new_zeros(pad)])  # any valid id: the pad rows' CE is sliced off (zero grad)
    else:
        logits = logits[:n]
    logits = scale_logits(logits)
    ce = compute_language_model_loss(lab.unsqueeze(0), logits)  # [1, n(+pad)]; the loss transposes labels to [n, 1]
    ce = ce[:, :n]
    full = torch.zeros(sel.shape, dtype=ce.dtype, device=ce.device).masked_scatter(sel, ce.reshape(-1))
    return full.transpose(0, 1).contiguous()  # [b, s]


def _mdlm_loss(
    weights: torch.Tensor,
    num_tokens: int,
    masked_indices: torch.Tensor,
    output_tensor: torch.Tensor,
    check_for_nan_in_loss: bool = True,
):
    """LLaDA loss: sum(CE/p_mask over masked) normalised by batch*seq_len (all tokens)."""
    loss = torch.sum(output_tensor.view(-1).float() * weights.view(-1))
    if check_for_nan_in_loss:
        rsm = get_rerun_state_machine()
        rsm.validate_result(result=loss, rejection_func=torch.isnan, message="found NaN in MDLM loss",
                            tolerance=0.0, fatal=True)
        rsm.validate_result(result=loss, rejection_func=torch.isinf, message="found Inf in MDLM loss",
                            tolerance=0.0, fatal=True)
    n = torch.tensor(num_tokens, device=loss.device, dtype=torch.int)
    n_masked = masked_indices.sum().to(torch.float)
    report = {
        "lm loss": torch.cat([loss.clone().detach().view(1), n.view(1)]),
        "masked frac": torch.cat([n_masked.view(1), n.float().view(1)]),
    }
    return loss, n, report
