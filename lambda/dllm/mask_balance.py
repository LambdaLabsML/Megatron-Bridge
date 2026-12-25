"""Masked-token load balance across data-parallel ranks (llada-v1-mask-balance, preset cs64).

Gradients are reduced once per step, so the step ends when the slowest rank finishes its 43 micro-batches. Part of
each rank's work scales with its masked-token count (LM head + CE, the last layer's queries / O-proj / MLP:
~1.4 us per masked row, nsys job 45038), and with one t ~ U(0, 1) per sequence drawn independently per rank, the
per-rank totals differ by ~+-10% (469k-583k masked rows in the profiled step), i.e. ~0.1-0.2 s of waiting.

Here the per-sequence noise levels of a whole step are drawn once, identically on every rank (shared generator),
for all DP x M x b sequences of the global batch; sorted and dealt to the ranks in snake order (equal counts,
near-equal sums); each rank shuffles its share into its micro-batch slots with the shared generator. Token-level
Bernoulli draws keep the rank's own generator. Every t is still an i.i.d. U(0, 1) draw, and which sequence it is
paired with does not depend on the data, so the distribution of the global batch's (sequence, t) pairs, and of
the summed gradient, is unchanged; only which rank processes which pair changes. Not bit-identical to cs60
(the draws are consumed differently).
"""

import torch

stats = {"steps": 0}
_s = {"gen": None, "t": None, "calls": 0}


def install(seed=4321, deal=None):
    _s["deal"] = deal
    from megatron.bridge.diffusion.models.common import mdlm_step
    from megatron.core import parallel_state
    from megatron.core.num_microbatches_calculator import get_num_microbatches

    orig = mdlm_step.forward_process_simple_masking

    def forward_process_simple_masking(input_ids, mask_token_id, eps=1e-3, loss_mask=None, generator=None):
        b, S = input_ids.shape
        dev = input_ids.device
        M = get_num_microbatches()
        dp = parallel_state.get_data_parallel_world_size(with_context_parallel=True)
        r = parallel_state.get_data_parallel_rank(with_context_parallel=True)
        m = _s["calls"] % M
        if _s["gen"] is None:
            _s["gen"] = torch.Generator(device=dev)
            _s["gen"].manual_seed(seed)  # same on every rank
        if m == 0:
            per = M * b
            t_all = torch.rand(dp * per, device=dev, generator=_s["gen"])
            srt = torch.sort(t_all, descending=True).values
            k = torch.arange(per, device=dev)
            pos = k * dp + torch.where(k % 2 == 0, r, dp - 1 - r)  # snake deal: round k gives rank r one value
            mine = srt.index_select(0, pos)
            if _s.get("deal") is not None:  # rank_rebalance (cs73): weighted deal; None until it has timings
                idx = _s["deal"](srt, dp, per, r)
                if idx is not None:
                    mine = srt.index_select(0, idx)
            _s["t"] = mine.index_select(0, torch.randperm(per, device=dev, generator=_s["gen"]))
            if stats["steps"] < 3 and r == 0:
                sums = [srt.index_select(0, k * dp + torch.where(k % 2 == 0, q, dp - 1 - q)).sum() for q in range(dp)]
                plain = t_all.view(dp, per).sum(1)
                print(f"[mask_balance] step {stats['steps']}: sum of t per rank balanced "
                      f"{[round(float(x), 2) for x in sums]} vs unbalanced draw {[round(float(x), 2) for x in plain]}",
                      flush=True)
            stats["steps"] += 1
        _s["calls"] += 1
        t = _s["t"][m * b:(m + 1) * b]
        p_mask = (1 - eps) * t + eps
        p_mask = p_mask[:, None].expand(-1, S)
        masked = torch.rand((b, S), device=dev, generator=generator) < p_mask
        if loss_mask is not None:
            masked[loss_mask == 0] = 0
        noisy = torch.where(masked, mask_token_id, input_ids)
        return noisy, masked, p_mask

    mdlm_step.forward_process_simple_masking = forward_process_simple_masking
    print("[mask_balance] installed: per-step t drawn globally, snake-dealt to DP ranks", flush=True)
