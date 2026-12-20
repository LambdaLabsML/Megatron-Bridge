"""Residual add folded into the o_proj / fc2 forward GEMMs (llada-v1-residual-fwd-add, preset cs46).

Each layer adds its attention output and its MLP output to the residual stream with a separate kernel per add
(bias-dropout-add with no bias and no dropout): reads 2 x 201 MB, writes 201 MB, ~64 us per add per micro-batch
(cs44 profile), 64 adds per micro-batch. Here the producing GEMM adds the residual in its epilogue instead
(quack gemm_add: D = alpha * A @ B + C, C = residual, D a new tensor; the GEMM is compute bound so reading C is
mostly hidden). The residual cannot be accumulated into in place (TE's own ForwardLinearBiasAdd): the norm that
follows saves it for its backward.

  * fc2: MCore's TEFusedMLP op sequence gets an AddExtraInput(in_place=False) after fc2 and is called with the
    residual as its extra input; the forward fusion BasicLinear + AddExtraInput below runs the GEMM + add.
  * o_proj: linear_proj runs as the op sequence BasicLinear + AddExtraInput, the BasicLinear aliasing the module's
    weight (MCore's helper, as TEFusedMLP does for fc1 / fc2).
  * TransformerLayer's bda steps pass the already-summed output through (hidden_dropout must be 0, no bias).

The backward is unchanged: the fused op fills BasicLinear's context exactly as BasicLinear would, and
AddExtraInput's backward hands the output gradient to both the GEMM and the residual.
"""

import dataclasses
import functools

import torch

stats = {"fused": 0, "fallback": 0, "mlp": 0, "proj": 0, "bda_skip": 0}
FOLD_HOOK = None  # resid_grad_fold._fold_hook (cs57): (args, add ctx, residual, out) after a fused GEMM + add
_FP8 = {}


def _fp8_torch(dt):
    if not _FP8:
        import transformer_engine_torch as tex

        _FP8.update({tex.DType.kFloat8E4M3: torch.float8_e4m3fn, tex.DType.kFloat8E5M2: torch.float8_e5m2})
    return _FP8[dt]


def _make_fused_op_class():
    from transformer_engine.pytorch.ops.basic import AddExtraInput, BasicLinear
    from transformer_engine.pytorch.ops.op import FusedOperation
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
    from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage
    from quack.gemm_interface import gemm_add

    def eligible(args, resid):
        w = args.weight
        q = args.input_quantizer
        return (
            args.with_quantized_compute
            and args.backward_override is None
            and args.tensor_parallel_mode is None
            and args.bias is None
            and args.output_quantizer is None
            and args.dtype == torch.bfloat16
            and resid.dtype == torch.bfloat16 and resid.is_contiguous()
            and isinstance(w, Float8TensorStorage) and w._data is not None and w._data.is_contiguous()
            and (isinstance(args.input_, Float8TensorStorage) or type(q) is Float8Quantizer)
        )

    class ForwardLinearAddC(FusedOperation):
        """Linear GEMM + residual add in the GEMM epilogue (forward only; out-of-place)."""

        def __init__(self, *, linear, add):
            super().__init__((linear, add))

        def fuser_forward(self, basic_op_ctxs, input_, *, basic_op_extra_inputs, prev_op_grad_output_quantizer,
                          next_op_input_quantizer, basic_op_kwargs, use_custom_ops=False):
            linear, add = self.basic_ops
            lctx, actx = basic_op_ctxs
            resid = basic_op_extra_inputs[1][0]
            args = linear.pack_forward_args(
                [lctx], input_, prev_op_grad_output_quantizer=prev_op_grad_output_quantizer,
                next_op_input_quantizer=None, basic_op_kwargs=basic_op_kwargs[:1])
            if not eligible(args, resid):
                if stats["fallback"] == 0:
                    print("[residual_fwd_add] fallback to unfused linear + add", flush=True)
                stats["fallback"] += 1
                out, _, aux = BasicLinear.forward_compute(args)
                linear.forward_setup_context([lctx], args, aux)
                return out + resid, [(), ()]
            x = input_
            args.input_quantizer.set_usage(rowwise=True, columnwise=args.weight_requires_grad)
            if not isinstance(x, Float8TensorStorage):
                x = args.input_quantizer(x)  # delayed-scaling cast, as BasicLinear does for a bf16 input
                args = dataclasses.replace(args, input_=x)
            w = args.weight
            K = x.shape[-1]
            lead = x.shape[:-1]
            x8 = x._data.view(_fp8_torch(x._fp8_dtype)).reshape(-1, K)
            w8 = w._data.view(_fp8_torch(w._fp8_dtype))
            alpha = (x._scale_inv * w._scale_inv).reshape(1)
            N = w8.shape[0]
            out = torch.empty(*lead, N, dtype=torch.bfloat16, device=x8.device)
            gemm_add(x8, w8.t(), resid.reshape(-1, N), out=out.view(-1, N), alpha=alpha,
                     out_dtype=torch.bfloat16, tuned=False)
            linear.forward_setup_context([lctx], args, (None, None))
            if FOLD_HOOK is not None:
                FOLD_HOOK(args, actx, resid, out)
            if stats["fused"] == 0:
                print(f"[residual_fwd_add] GEMM + residual add active (x {tuple(x.shape)}, w {tuple(w8.shape)})",
                      flush=True)
            stats["fused"] += 1
            return out, [(), ()]

        @staticmethod
        def fuse_forward_ops(ops, **unused):
            out = []
            i = 0
            while i < len(ops):
                a = ops[i]
                b = ops[i + 1] if i + 1 < len(ops) else None
                if (type(a) is BasicLinear and type(b) is AddExtraInput and not b._in_place
                        and a.tensor_parallel_mode is None):
                    out.append(ForwardLinearAddC(linear=a, add=b))
                    i += 2
                else:
                    out.append(a)
                    i += 1
            return out

    return ForwardLinearAddC


def _mark(t):
    t._llada_resid_added = True
    return t


def install() -> None:
    import transformer_engine.pytorch as te
    from megatron.core.extensions import transformer_engine as mte
    from megatron.core.transformer.attention import Attention
    from megatron.core.transformer.transformer_layer import TransformerLayer
    from transformer_engine.pytorch.ops.fuser import register_forward_fusion

    ops = te.ops
    cls = _make_fused_op_class()
    register_forward_fusion(cls.fuse_forward_ops)

    # ---- MLP: (RMSNorm, fc1, SwiGLU, fc2) + AddExtraInput ----
    orig_make = mte.TEFusedMLP._make_fused_impl
    orig_mlp_fwd = mte.TEFusedMLP.forward

    def make_mlp(self):
        impl = orig_make(self)
        return ops.Sequential(*list(impl), ops.AddExtraInput(in_place=False))

    def mlp_forward(self, hidden_states, **kwargs):
        resid = self.__dict__.pop("_llada_resid", None)
        assert resid is not None, "residual_fwd_add: TEFusedMLP called without a residual"
        assert not self.linear_fc2.te_return_bias, "residual_fwd_add: fc2 bias return is not supported"
        stats["mlp"] += 1
        return _mark(self._get_fused_impl()(hidden_states, resid)), None

    mte.TEFusedMLP._make_fused_impl = make_mlp
    mte.TEFusedMLP.forward = mlp_forward

    orig_run_mlp = TransformerLayer._run_mlp

    @functools.wraps(orig_run_mlp)
    def run_mlp(self, pre_mlp_layernorm_output, residual, *args, **kwargs):
        if isinstance(self.mlp, mte.TEFusedMLP):
            self.mlp.__dict__["_llada_resid"] = residual
        return orig_run_mlp(self, pre_mlp_layernorm_output, residual, *args, **kwargs)

    TransformerLayer._run_mlp = run_mlp

    # ---- attention: linear_proj as BasicLinear + AddExtraInput ----
    def proj_impl(attn):
        impl = attn.linear_proj.__dict__.get("_llada_resid_impl")
        if impl is None:
            lp = attn.linear_proj
            tp_world_size, _ = mte._get_te_ops_tensor_parallel_context()
            assert tp_world_size == 1, "residual_fwd_add: TP 1 only"
            assert lp.bias is None or lp.bias.numel() == 0 or lp.te_return_bias
            impl = (ops.Sequential(
                mte._make_te_ops_basic_linear_from_mcore_te_linear(
                    lp, module_name="linear_proj",
                    rng_state_tracker_function=mte._get_te_ops_rng_state_tracker_function()),
                ops.AddExtraInput(in_place=False),
            ),)  # tuple: not registered as a submodule (the weight is an alias)
            lp.__dict__["_llada_resid_impl"] = impl
        return impl[0]

    orig_post = Attention.forward_post_core_attn

    def forward_post_core_attn(self, core_attn_out):
        resid = self.__dict__.pop("_llada_resid", None)
        if resid is None or resid.shape[:-1] != core_attn_out.shape[:-1]:
            return orig_post(self, core_attn_out)
        stats["proj"] += 1
        return _mark(proj_impl(self)(core_attn_out, resid)), None

    Attention.forward_post_core_attn = forward_post_core_attn

    orig_ln = TransformerLayer._run_input_layernorm

    @functools.wraps(orig_ln)
    def run_input_layernorm(self, hidden_states, *args, **kwargs):
        res = orig_ln(self, hidden_states, *args, **kwargs)
        sa = getattr(self, "self_attention", None)
        if isinstance(sa, Attention):
            sa.__dict__["_llada_resid"] = res[1]  # (layernorm output, residual, state)
        return res

    TransformerLayer._run_input_layernorm = run_input_layernorm

    # ---- bda: the GEMM already added the residual ----
    def passthrough(training, fused):
        def f(x_with_bias, residual, prob):
            x, bias = x_with_bias
            assert bias is None and (prob == 0.0 or not training), "residual_fwd_add: needs no bias / dropout"
            if stats["bda_skip"] == 0:
                print("[residual_fwd_add] bias-dropout-add skipped (residual already added by the GEMM)", flush=True)
            stats["bda_skip"] += 1
            return x
        return f

    def wrap_bda(orig, attr):
        @functools.wraps(orig)
        def bda(self, out_with_bias, residual, *args, **kwargs):
            if not getattr(out_with_bias[0], "_llada_resid_added", False):
                return orig(self, out_with_bias, residual, *args, **kwargs)
            had = attr in self.__dict__
            saved = self.__dict__.get(attr)
            self.__dict__[attr] = passthrough
            try:
                return orig(self, out_with_bias, residual, *args, **kwargs)
            finally:
                if had:
                    self.__dict__[attr] = saved
                else:
                    del self.__dict__[attr]
        return bda

    TransformerLayer._apply_self_attn_bda_step = wrap_bda(TransformerLayer._apply_self_attn_bda_step, "self_attn_bda")
    TransformerLayer._apply_mlp_bda_step = wrap_bda(TransformerLayer._apply_mlp_bda_step, "mlp_bda")
    print("[residual_fwd_add] installed: residual add in the o_proj / fc2 GEMM epilogues (quack gemm_add)", flush=True)
