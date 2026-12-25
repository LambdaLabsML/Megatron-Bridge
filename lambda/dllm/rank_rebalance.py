"""Rank load rebalance (llada-v1-rank-rebalance, preset cs73): steer masked-token load away from the slowest GPU.

Gradients are reduced once per step, so the step ends when the slowest rank finishes its micro-batches; the other
ranks idle until then. mask_balance (cs64) equalises the masked-token load, which is right only if the GPUs are
equally fast; on node-002 one GPU is consistently slower. Here every rank records the wall-clock time at which its
compute stream finished the step's last backward (one compute-stream sync per step, the same clock on one node),
the DP ranks exchange those times (one tiny all_reduce per step), and an integral controller moves a per-rank offset
on the rank's sum of noise levels t: the step's globally drawn, sorted t values are dealt greedily to the rank with
the largest remaining deficit against its target sum (equal counts per rank).

As in mask_balance, every t is still an i.i.d. U(0, 1) draw and its pairing with a sequence does not depend on the
data, so the global batch's (sequence, t) distribution and the summed gradient's distribution are unchanged; only
which rank processes which pair changes.

Env: LLADA_REBAL_GAIN (0.6), LLADA_REBAL_MS_PER_T (11.5 ms of rank time per unit of sum(t): ~1.4 us per masked row
x 8192), LLADA_REBAL_MAX (clamp of the offset, in units of sum(t); default 25), LLADA_REBAL_SKIP (steps ignored, 1).
"""

import functools
import os
import time

import torch

GAIN = float(os.environ.get("LLADA_REBAL_GAIN", "0.6"))
MS_PER_T = float(os.environ.get("LLADA_REBAL_MS_PER_T", "11.5"))
MAXOFF = float(os.environ.get("LLADA_REBAL_MAX", "25"))
SKIP = int(os.environ.get("LLADA_REBAL_SKIP", "1"))

_s = {"off": None, "it": 0}


def deal(srt, dp, per, r):
    """srt: all dp*per noise levels sorted descending (identical on every rank). Returns this rank's indices."""
    off = _s["off"]
    if off is None:
        return None  # caller falls back to the snake deal
    vals = srt.tolist()
    tgt = [sum(vals) / dp + o for o in off]
    cur = [0.0] * dp
    cnt = [0] * dp
    mine = []
    for i, v in enumerate(vals):
        q = max((x for x in range(dp) if cnt[x] < per), key=lambda x: (tgt[x] - cur[x]) / (per - cnt[x]))
        cur[q] += v
        cnt[q] += 1
        if q == r:
            mine.append(i)
    _s["sums"] = cur
    return torch.tensor(mine, device=srt.device)


def install() -> None:
    from megatron.core import parallel_state
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel

    orig_finish = DistributedDataParallel.finish_grad_sync

    @functools.wraps(orig_finish)
    def finish_grad_sync(self, *a, **k):
        torch.cuda.current_stream().synchronize()  # this rank's compute is done (comm stream may still run)
        t1 = time.time()
        out = orig_finish(self, *a, **k)
        dp = parallel_state.get_data_parallel_world_size(with_context_parallel=True)
        r = parallel_state.get_data_parallel_rank(with_context_parallel=True)
        v = torch.zeros(dp, dtype=torch.float64, device="cuda")
        v[r] = t1 - 1.7e9
        torch.distributed.all_reduce(v, group=parallel_state.get_data_parallel_group(with_context_parallel=True))
        d = [x * 1e3 for x in (v - v.mean()).tolist()]  # ms behind (+) / ahead (-) of the mean finish time
        _s["it"] += 1
        if _s["it"] > SKIP and dp > 1:
            off = _s["off"] or [0.0] * dp
            off = [o - GAIN * x / MS_PER_T for o, x in zip(off, d)]
            m = sum(off) / dp
            _s["off"] = [max(-MAXOFF, min(MAXOFF, o - m)) for o in off]
        if r == 0:
            print(f"[rank_rebalance] it={_s['it']} finish_ms_vs_mean={[round(x, 1) for x in d]} "
                  f"spread_ms={max(d) - min(d):.1f} sum_t={[round(x, 1) for x in _s.get('sums', [])]} "
                  f"next_offset={[round(x, 2) for x in (_s['off'] or [])]}", flush=True)
        return out

    DistributedDataParallel.finish_grad_sync = finish_grad_sync
    print(f"[rank_rebalance] installed: gain {GAIN}, {MS_PER_T} ms per unit sum(t), clamp {MAXOFF}", flush=True)
