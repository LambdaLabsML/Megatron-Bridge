"""Masked-row selection and loss bookkeeping without per-micro-batch host syncs (llada-v1-sync-free-select, cs63).

nsys of cs60 (job 45038) shows ~1.4 ms of GPU idle per micro-batch around the loss: every host sync drains the
GPU queue, and the GPU then waits on the CPU to launch the next kernels. Per micro-batch there were:

  * last layer (last_layer_attn_masked.py): `sel.nonzero()` for the masked rows' flat indices;
  * `_masked_logits_ce`: `labels.T[sel]` (boolean indexing = nonzero) and `masked_scatter` back to [s, b];
  * `_mdlm_loss`: two `rerun_state_machine.validate_result` calls (isnan / isinf), each an `if tensor:`.

This module:
  1. right after the mask is drawn (forward_process_simple_masking), starts an async copy of the masked count to
     pinned host memory and records an event. The count is read when the last layer needs it; by then the GPU has
     the whole forward of the earlier layers queued after the mask kernel, so waiting on that event stalls only
     the CPU, never the GPU;
  2. builds the flat (s, b)-order indices of the masked rows from the count with a scatter (no nonzero), shared
     by the last layer and the loss; labels are gathered with index_select and the per-token CE is put back with
     index_copy_ (same values, same order as boolean indexing / masked_scatter);
  3. ORs the loss NaN/Inf test into grad_nan_check's deferred device flag (cs50), read once per step before the
     optimizer update (needs grad_nan_check "deferred"; otherwise Megatron's per-micro-batch check stays).
"""

import torch

_cnt = {"pinned": None, "event": None, "n": None}
stats = {"counts": 0, "losses": 0}


def host_count():
    """Masked count of the current micro-batch (waits on the event recorded at mask time, CPU only)."""
    if _cnt["n"] is None:
        _cnt["event"].synchronize()
        _cnt["n"] = int(_cnt["pinned"].item())
    return _cnt["n"]


def flat_indices(sel, n):
    """Flat indices of the True entries of sel (row-major), given their count n; no host sync."""
    flat = sel.reshape(-1)
    pos = torch.cumsum(flat, 0) - 1  # 1-D scan
    dest = torch.where(flat, pos, n)  # unselected -> dump slot n
    out = torch.empty(n + 1, dtype=torch.long, device=sel.device)
    out.scatter_(0, dest, torch.arange(flat.numel(), device=sel.device))
    return out[:n]


def install():
    import grad_nan_check
    import last_layer_attn_masked
    from megatron.bridge.diffusion.models.common import mdlm_step
    from megatron.core.rerun_state_machine import RerunMode, get_rerun_state_machine

    sel_state = mdlm_step.LAST_LAYER_SELECTION
    orig_mask = mdlm_step.forward_process_simple_masking

    def forward_process_simple_masking(*a, **k):
        noisy, masked, p_mask = orig_mask(*a, **k)
        if _cnt["pinned"] is None:
            _cnt["pinned"] = torch.empty((), dtype=torch.int64, pin_memory=True)
        _cnt["pinned"].copy_(masked.sum(), non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        _cnt.update(event=ev, n=None)
        stats["counts"] += 1
        return noisy, masked, p_mask

    mdlm_step.forward_process_simple_masking = forward_process_simple_masking

    def index_fn(sel):  # used by last_layer_attn_masked in place of sel.reshape(-1).nonzero()
        n = host_count()
        idx = flat_indices(sel, n)
        if stats["counts"] == 1 and not stats.get("checked"):
            ref = sel.reshape(-1).nonzero().squeeze(1)
            assert torch.equal(idx, ref), "sync-free indices differ from nonzero()"
            stats["checked"] = True
            print(f"[sync_free_select] indices match nonzero() ({n} rows)", flush=True)
        sel_state["flat_sel"] = idx
        return idx

    last_layer_attn_masked.INDEX_FN = index_fn

    def _masked_logits_ce(*, hidden_states, output_layer, output_weight, labels, context, compute_language_model_loss,
                          scale_logits, runtime_gather_output, **_unused):
        sel, pad_ce = context
        idx = sel_state.get("flat_sel")
        if sel_state["n"] is None or idx is None:
            return orig_ce(hidden_states=hidden_states, output_layer=output_layer, output_weight=output_weight,
                           labels=labels, context=context, compute_language_model_loss=compute_language_model_loss,
                           scale_logits=scale_logits, runtime_gather_output=runtime_gather_output, **_unused)
        n = sel_state["n"]
        h = hidden_states.reshape(-1, hidden_states.shape[-1])
        pad = h.shape[0] - n
        assert pad_ce and 0 <= pad < 16 and idx.numel() == n, (h.shape, n, idx.numel())
        logits, _ = output_layer(h.unsqueeze(1), weight=output_weight, runtime_gather_output=runtime_gather_output)
        lab = labels.transpose(0, 1).reshape(-1).index_select(0, idx)  # == labels.T[sel]: (s, b) row-major
        if pad:
            lab = torch.cat([lab, lab.new_zeros(pad)])
        logits = scale_logits(logits)
        ce = compute_language_model_loss(lab.unsqueeze(0), logits)[:, :n]
        full = torch.zeros(sel.numel(), dtype=ce.dtype, device=ce.device).index_copy_(0, idx, ce.reshape(-1))
        sel_state["flat_sel"] = None
        return full.view(sel.shape).transpose(0, 1).contiguous()

    orig_ce = mdlm_step._masked_logits_ce
    mdlm_step._masked_logits_ce = _masked_logits_ce

    orig_loss = mdlm_step._mdlm_loss

    def _mdlm_loss(weights, num_tokens, masked_indices, output_tensor, check_for_nan_in_loss=True):
        deferred = (check_for_nan_in_loss and grad_nan_check.MODE == "deferred"
                    and get_rerun_state_machine().mode == RerunMode.DISABLED)
        loss, n, report = orig_loss(weights, num_tokens, masked_indices, output_tensor,
                                    check_for_nan_in_loss=check_for_nan_in_loss and not deferred)
        if deferred:
            grad_nan_check.defer_flag(~torch.isfinite(loss.detach()), "MDLM loss")
            stats["losses"] += 1
        return loss, n, report

    mdlm_step._mdlm_loss = _mdlm_loss
    print("[sync_free_select] installed: async masked count, sync-free indices / labels / CE scatter, "
          f"loss NaN/Inf check {'deferred' if grad_nan_check.MODE == 'deferred' else 'per micro-batch (Megatron)'}",
          flush=True)
