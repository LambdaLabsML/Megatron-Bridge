"""Residual-stream gradient add folded into the RMSNorm backward, plus the producer GEMM's FP8 grad cast
(llada-v1-resid-grad-norm-fuse, preset cs57). Needs residual_fwd_add (cs46).

Each sublayer input h feeds two consumers: the sublayer's RMSNorm and, as the residual, the AddExtraInput that ends
the sublayer (fused into its last GEMM by residual_fwd_add). Autograd therefore sums two gradients for h with a
separate bf16 add kernel, and the GEMM that produced h then casts that sum to FP8 E5M2 in another kernel:

  rmsnorm_bwd 118 + finalize 4.5 + add 93 + cast 52 us, twice per layer per micro-batch (cs50 profile)

Here the AddExtraInput backward hands its gradient (the residual's) to the norm backward of the same h instead of
returning it, and rmsnorm_bwd_fused computes norm backward + add + the producer's delayed-scaling cast in one pass
(159 us at the training shape). The bf16 sum goes on through autograd as h's only gradient; its FP8 copy is parked
by data pointer and handed out when the producer's grad-output quantizer is called on that same tensor.

Bookkeeping (forward):
  * ForwardLinearAddC records out -> its BasicLinear's grad-output quantizer (_PRODUCER).
  * A norm whose input will also be a residual registers the input (_NORM_IN, with the producer quantizer popped
    from _PRODUCER): linear_qkv (TE LayerNormLinear) and the MLP's RMSNorm op.
  * ForwardLinearAddC pops _NORM_IN for its residual; when found, its AddExtraInput ctx is marked to fold.
Backward: AddExtraInput (marked) parks grad in _FOLD[h] and returns None for the residual; the patched rmsnorm_bwd
finds _FOLD[x] and runs the fused kernel. A fold that is never picked up would drop a gradient, so the forward
raises if _FOLD is not empty when the next micro-batch starts.
"""

import functools
import os

import torch

stats = {"fold": 0, "cast": 0, "handout": 0, "norm_fallback": 0, "mismatch": 0}
CAST = os.environ.get("LLADA_RESID_GRAD_CAST", "1") == "1"
_PRODUCER = {}  # out data_ptr -> grad-output quantizer of the GEMM (+ residual add) that wrote it
_NORM_IN = {}  # norm input data_ptr -> producer quantizer or None
_FOLD = {}  # residual data_ptr -> (grad, producer quantizer or None)
_F8 = {}  # bf16 grad data_ptr -> (Float8Tensor data, scale_inv, quantizer, numel)
_FP8 = {}


def _fp8_info(q):
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

    if type(q) is not Float8Quantizer:
        return None
    return {tex.DType.kFloat8E5M2: torch.float8_e5m2, tex.DType.kFloat8E4M3: torch.float8_e4m3fn}.get(q.dtype)


def _new_microbatch():
    if _FOLD:
        raise RuntimeError(f"resid_grad_fold: {len(_FOLD)} residual gradient(s) were never added (lost gradient)")
    _PRODUCER.clear()
    _NORM_IN.clear()
    _F8.clear()


def _register_norm_input(x, first=False):
    p = x.data_ptr()
    prod = _PRODUCER.pop(p, None)
    if first:  # linear_qkv: start of a layer; earlier entries are stale
        _PRODUCER.clear()
        _NORM_IN.clear()
    _NORM_IN[p] = (prod, x.numel())


def rmsnorm_bwd(orig, dz, x, rsigma, gamma, sm_margin, zero_centered_gamma):
    ent = _FOLD.pop(x.data_ptr(), None)
    if ent is None:
        return orig(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma)
    g, q = ent
    N = x.shape[-1]
    ok = (not zero_centered_gamma and dz.dtype == x.dtype == g.dtype == torch.bfloat16
          and x.is_contiguous() and dz.numel() == x.numel() == g.numel() and N & (N - 1) == 0
          and rsigma.numel() * N == x.numel() and rsigma.dtype == torch.float32)
    if not ok:
        stats["norm_fallback"] += 1
        dx, dw = orig(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma)
        return dx + g.view(dx.shape), dw
    import rmsnorm_bwd_fused as rf

    M = x.numel() // N
    f8 = None
    dt = _fp8_info(q) if (CAST and q is not None) else None
    if dt is not None:
        out8 = torch.empty((M, N), dtype=dt, device=x.device)
        sinv = torch.empty(1, dtype=torch.float32, device=x.device)
        f8 = (out8, q.scale, q.amax, sinv, dt)
    dx, dw = rf.rmsnorm_bwd(dz.contiguous().view(M, N), x.view(M, N), rsigma.view(M), gamma.view(N),
                            g.contiguous().view(M, N), f8)
    if stats["fold"] == 0:
        print(f"[resid_grad_fold] norm backward + residual add{' + FP8 cast' if f8 else ''} fused "
              f"(x {tuple(x.shape)})", flush=True)
    stats["fold"] += 1
    if stats["fold"] in (16, 2048):
        print(f"[resid_grad_fold] stats {stats}", flush=True)
    if f8 is not None:
        _F8[dx.data_ptr()] = (out8, sinv, q, dx.numel())
        stats["cast"] += 1
    return dx.view(dz.shape), dw.view(gamma.shape)


def install() -> None:
    import transformer_engine.pytorch.module.layernorm_linear as lnl
    import transformer_engine.pytorch.ops.basic.rmsnorm as rms_mod
    import transformer_engine_torch as tex
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
    from transformer_engine.pytorch.ops.basic import AddExtraInput
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer, Float8Tensor

    import residual_fwd_add

    # norm backward (both call sites)
    if lnl.tex is not tex:
        raise RuntimeError("resid_grad_fold: unexpected tex binding in layernorm_linear")

    class _TexProxy:
        def __getattr__(self, name):
            return getattr(tex, name)

    proxy = _TexProxy()
    proxy.rmsnorm_bwd = functools.partial(rmsnorm_bwd, tex.rmsnorm_bwd)
    lnl.tex = proxy
    rms_mod.rmsnorm_bwd = functools.partial(rmsnorm_bwd, rms_mod.rmsnorm_bwd)

    # norm forward registration
    orig_qkv = TELayerNormColumnParallelLinear.forward

    @functools.wraps(orig_qkv)
    def qkv_forward(self, x, *args, **kwargs):
        if torch.is_grad_enabled():
            if _FOLD:
                _new_microbatch()  # raises
            _register_norm_input(x, first=True)
        return orig_qkv(self, x, *args, **kwargs)

    TELayerNormColumnParallelLinear.forward = qkv_forward

    orig_rms_fwd = rms_mod.RMSNorm.op_forward

    @functools.wraps(orig_rms_fwd)
    def rms_op_forward(self, ctx, input_, *args, **kwargs):
        if ctx.requires_grad:
            _register_norm_input(input_)
        return orig_rms_fwd(self, ctx, input_, *args, **kwargs)

    rms_mod.RMSNorm.op_forward = rms_op_forward

    # producer / fold marking in the GEMM + residual add
    residual_fwd_add.FOLD_HOOK = _fold_hook

    orig_add_bwd = AddExtraInput.fuser_backward

    @functools.wraps(orig_add_bwd)
    def add_bwd(self, basic_op_ctxs, grad_output, **kwargs):
        fold = getattr(basic_op_ctxs[0], "llada_fold", None)
        if fold is None:
            return orig_add_bwd(self, basic_op_ctxs, grad_output, **kwargs)
        basic_op_ctxs[0].llada_fold = None
        ptr, numel, q = fold
        if grad_output.numel() != numel or grad_output.dtype != torch.bfloat16:
            stats["mismatch"] += 1
            return orig_add_bwd(self, basic_op_ctxs, grad_output, **kwargs)
        _FOLD[ptr] = (grad_output, q)
        return grad_output, [()], [(None,)]

    AddExtraInput.fuser_backward = add_bwd

    # FP8 hand-out to the producer's grad-output quantizer
    orig_call = Float8Quantizer.__call__

    def q_call(self, tensor):
        if _F8 and isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16:
            ent = _F8.pop(tensor.data_ptr(), None)
            if ent is not None:
                out8, sinv, q, numel = ent
                if q is self and tensor.numel() == numel:
                    stats["handout"] += 1
                    return Float8Tensor(shape=tensor.shape, dtype=torch.bfloat16,
                                        data=out8.view(torch.uint8).view(tensor.shape), fp8_scale_inv=sinv,
                                        fp8_dtype=self.dtype, requires_grad=False, data_transpose=None,
                                        quantizer=self)
                stats["mismatch"] += 1
        return orig_call(self, tensor)

    Float8Quantizer.__call__ = q_call


def _fold_hook(lctx_args, actx, resid, out):
    """Called by residual_fwd_add.ForwardLinearAddC.fuser_forward after the fused GEMM + add."""
    q = lctx_args.grad_output_quantizer
    if actx.requires_grad:
        ent = _NORM_IN.pop(resid.data_ptr(), None)
        if ent is not None and ent[1] == resid.numel():
            actx.llada_fold = (resid.data_ptr(), resid.numel(), ent[0])
    if _fp8_info(q) is not None:
        _PRODUCER[out.data_ptr()] = q
