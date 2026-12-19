"""Per-rank step probe (LLADA_STEP_PROBE=1; measurement only, adds one device sync per step).

Prints, every iteration and on every rank:
  * masked tokens this rank processed in the step (sum over its micro-batches),
  * compute ms: from the end of the previous optimizer step to the end of this rank's last backward kernel on the
    compute stream (the overlapped reduce-scatters on the comm stream are not waited for),
  * wait ms: from there to the end of DDP.finish_grad_sync (all streams), i.e. the reduce-scatter tail, which on the
    faster ranks includes waiting for the slowest rank,
  * cudaMalloc calls (num_device_alloc delta) and reserved GB, to see whether the caching allocator still grows in
    steady state.
"""

import functools
import time

import torch

_s = {"masked": None, "t0": None, "allocs": None, "it": 0}


def install() -> None:
    from megatron.bridge.diffusion.models.common import mdlm_step
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel

    orig_noise = mdlm_step.forward_process_simple_masking

    @functools.wraps(orig_noise)
    def noise(*a, **k):
        out = orig_noise(*a, **k)
        m = out[1].sum()
        _s["masked"] = m if _s["masked"] is None else _s["masked"] + m
        return out

    mdlm_step.forward_process_simple_masking = noise

    orig_finish = DistributedDataParallel.finish_grad_sync

    @functools.wraps(orig_finish)
    def finish_grad_sync(self, *a, **k):
        torch.cuda.current_stream().synchronize()  # compute stream only: the overlapped reduce-scatters may still run
        t1 = time.perf_counter()
        out = orig_finish(self, *a, **k)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        st = torch.cuda.memory_stats()
        allocs = st.get("num_device_alloc", 0)
        rank = torch.distributed.get_rank()
        _s["it"] += 1
        if _s["t0"] is not None:
            m = int(_s["masked"].item()) if _s["masked"] is not None else -1
            print(f"[step_probe] it={_s['it']} rank={rank} masked={m} compute_ms={1e3 * (t1 - _s['t0']):.1f} "
                  f"wait_ms={1e3 * (t2 - t1):.1f} cudaMalloc={allocs - _s['allocs']} "
                  f"reserved_GB={st.get('reserved_bytes.all.current', 0) / 2**30:.2f}", flush=True)
        _s["masked"] = None
        _s["allocs"] = allocs
        _s["t0"] = t2  # the optimizer step follows; it is the same on every rank
        return out

    DistributedDataParallel.finish_grad_sync = finish_grad_sync
    print("[step_probe] installed", flush=True)
