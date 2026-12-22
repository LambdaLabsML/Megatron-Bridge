"""Gradient NaN/Inf check without the per-bucket host syncs (llada-v1-grad-nan-check, presets cs49 / cs50).

What Megatron does with ddp.check_for_nan_in_grad=True (the ar_to_dlm recipe turns it on; MCore's default and
Bridge's perf recipes leave it off): on the last micro-batch of every step, right before each gradient bucket's
reduce-scatter is launched (param_and_grad_buffer._ParamAndGradBucketGroup.check_grads), it computes that
bucket's local L2 norm and asks the rerun state machine whether it is NaN and whether it is Inf. With
rerun_mode=disabled each question is a `.item()`-style host sync, so 2 syncs x ~99 buckets = 198 syncs per
step, each stalling the CPU while the GPU drains, in the middle of the backward that is still being launched.
A NaN/Inf raises RuntimeError on the rank that produced it, before the bad gradient is communicated.

Modes (LLADA_GRAD_NAN_CHECK):
  * "off"      (cs49): rely on Megatron's flag being False (preset sets ddp.check_for_nan_in_grad=False); this
                module only installs the optional injector. What remains: the MDLM loss NaN/Inf check (every
                micro-batch, fatal) and the logged grad norm.
  * "deferred" (cs50): same per-bucket local norms, same NaN/Inf test, same rank and bucket in the error, but the
                result is OR-ed into a device flag instead of synced. The flag is read once per step at the start
                of the optimizer's step_with_ready_grads, i.e. after the grads are reduced and before any weight
                is updated; one sync instead of 198. Difference from Megatron's: the bad gradient has already
                gone through the reduce-scatter when the job stops (the job stops either way, weights unchanged).

Test hook: LLADA_INJECT_NAN_GRAD_ITER=N writes a NaN into bucket 0's local gradient on the N-th grad sync (1-based,
counted per bucket group 0), on rank LLADA_INJECT_NAN_GRAD_RANK (default 0), to show what each mode does.
"""

import functools
import os

import torch

_state = {"flag": None, "norms": [], "calls": 0}
MODE = None  # install()'s mode
_deferred = []  # (what, device bool) from defer_flag, reported by verify()


def defer_flag(bad, what):
    """OR a device NaN/Inf flag into the per-step deferred check (mode "deferred" only)."""
    assert MODE == "deferred", MODE
    _state["flag"] = bad if _state["flag"] is None else _state["flag"] | bad
    _deferred.append((what, bad))


def _install_injector():
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup

    it = int(os.environ.get("LLADA_INJECT_NAN_GRAD_ITER", "0"))
    if not it:
        return
    rank = int(os.environ.get("LLADA_INJECT_NAN_GRAD_RANK", "0"))
    orig = _ParamAndGradBucketGroup.start_grad_sync
    first = {"group": None}

    @functools.wraps(orig)
    def start_grad_sync(self, *a, **k):
        if first["group"] is None:
            first["group"] = self
        if self is first["group"] and getattr(self, "is_last_microbatch", True):
            _state["calls"] += 1
            if _state["calls"] == it and torch.distributed.get_rank() == rank:
                self.buckets[0].grad_data.view(-1)[0] = float("nan")
                print(f"[grad_nan_check] injected NaN into bucket 0 on rank {rank} (grad sync {it})", flush=True)
        return orig(self, *a, **k)

    _ParamAndGradBucketGroup.start_grad_sync = start_grad_sync
    print(f"[grad_nan_check] NaN injector armed: grad sync {it}, rank {rank}", flush=True)


def install(mode) -> None:
    assert mode in (None, "off", "deferred"), mode
    global MODE
    MODE = mode
    _install_injector()
    if mode is None:
        return
    if mode == "off":
        print("[grad_nan_check] off: no per-bucket gradient NaN/Inf check (loss NaN/Inf check stays on)", flush=True)
        return

    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
    from megatron.core.optimizer import optimizer as mopt
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.rerun_state_machine import RerunMode, get_rerun_state_machine

    orig_check = _ParamAndGradBucketGroup.check_grads

    @functools.wraps(orig_check)
    def check_grads(self, check_for_nan_or_inf, check_for_large):
        if check_for_large or get_rerun_state_machine().mode != RerunMode.DISABLED:
            return orig_check(self, check_for_nan_or_inf, check_for_large)  # rerun / SDC modes keep Megatron's
        if not check_for_nan_or_inf:
            return
        for i, b in enumerate(self.buckets):
            n = b.grad_data.norm(p=2)
            bad = ~torch.isfinite(n)
            _state["flag"] = bad if _state["flag"] is None else _state["flag"] | bad
            _state["norms"].append((i, n))

    def verify():
        flag = _state["flag"]
        if flag is None:
            return
        norms = _state["norms"]
        _state["flag"], _state["norms"] = None, []
        deferred = list(_deferred)
        _deferred.clear()
        if flag.item():  # the one host sync per step
            losses = sum(1 for _, b in deferred if b.item())
            if losses:
                raise RuntimeError(f"Rank {torch.distributed.get_rank()}: found NaN/Inf in MDLM loss in {losses} "
                                   f"micro-batch(es) this step (deferred check; no weight was updated)")
            bad = [(i, v.item()) for i, v in norms if not torch.isfinite(v)]
            raise RuntimeError(
                f"Rank {torch.distributed.get_rank()}: found NaN/Inf in local grad norm for bucket(s) {bad} "
                f"in backward pass before data-parallel communication collective (deferred check; no weight "
                f"was updated)")

    def wrap(cls):
        orig = cls.__dict__["step_with_ready_grads"]

        @functools.wraps(orig)
        def step_with_ready_grads(self, *a, **k):
            verify()
            return orig(self, *a, **k)

        cls.step_with_ready_grads = step_with_ready_grads

    for cls in {mopt.MixedPrecisionOptimizer, mopt.FP32Optimizer, mopt.ChainedOptimizer, DistributedOptimizer}:
        if "step_with_ready_grads" in cls.__dict__:
            wrap(cls)
    _ParamAndGradBucketGroup.check_grads = check_grads
    print("[grad_nan_check] deferred: per-bucket gradient NaN/Inf flags on the GPU, one sync before the "
          "optimizer update", flush=True)
