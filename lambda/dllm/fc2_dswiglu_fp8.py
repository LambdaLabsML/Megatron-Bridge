"""Backward-only TE op-fuser fusion: SwiGLU + fc2 BasicLinear -> fc2 dgrad GEMM with dSwiGLU + FP8 cast in a quack
epilogue (fc2_dswiglu_quack), then fc2's wgrad through TE as before (llada-v1-fc2-dswiglu, preset cs39).

Takes over from swiglu_fp8's interleaved dSwiGLU when the forward was fc1_swiglu_fp8's quack fusion (h saved
interleaved, (..., F, 2)); anything else (h in [gate | up], current scaling, tensor parallel, ...) runs the two basic
ops' backward unchanged. LLADA_FC2_DSWIGLU_EXACT=1 selects the bit-exact epilogue (stock arithmetic).
"""

import dataclasses
import os

import torch

stats = {"fused": 0, "fallback": 0}
EXACT = os.environ.get("LLADA_FC2_DSWIGLU_EXACT", "0") == "1"


def _make_fused_op_class():
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.ops._common import is_quantized_tensor
    from transformer_engine.pytorch.ops.basic import BasicLinear, SwiGLU
    from transformer_engine.pytorch.ops.op import FusedOperation
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
    from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage
    from transformer_engine.pytorch.utils import clear_tensor_data

    import fc2_dswiglu_quack
    import swiglu_fp8

    fp8_torch = {tex.DType.kFloat8E4M3: torch.float8_e4m3fn, tex.DType.kFloat8E5M2: torch.float8_e5m2}

    def _eligible(linear, sctx, lctx, grad_output):
        if not (lctx.with_quantized_compute and lctx.input_requires_grad and linear.tensor_parallel_mode is None
                and lctx.dtype == torch.bfloat16):
            return False
        gq, oq = sctx.prev_op_grad_output_quantizer, lctx.grad_output_quantizer
        if type(gq) is not Float8Quantizer or type(oq) is not Float8Quantizer or gq.dtype not in fp8_torch:
            return False
        (h,) = sctx.saved_tensors
        w = lctx.saved_tensors[1]
        F = h.shape[-2] if h.dim() >= 3 else -1
        return (
            h.dtype == torch.bfloat16 and h.dim() >= 3 and h.shape[-1] == 2 and h.is_contiguous()
            and isinstance(w, Float8TensorStorage) and w._data is not None and w._data.is_contiguous()
            and w._data.shape[-1] == F
            and (not is_quantized_tensor(grad_output) or isinstance(grad_output, Float8TensorStorage))
        )

    class BackwardSwiGLUFc2(FusedOperation):
        """fc2 dgrad + dSwiGLU + FP8 cast of fc1's grad in one quack GEMM; fc2 wgrad via TE."""

        def __init__(self, *, swiglu, linear):
            super().__init__((swiglu, linear))

        def fuser_backward(self, basic_op_ctxs, grad_output, *, basic_op_grad_extra_outputs, use_custom_ops=False):
            swiglu, linear = self.basic_ops
            sctx, lctx = basic_op_ctxs
            if not _eligible(linear, sctx, lctx, grad_output):
                if stats["fallback"] == 0:
                    print("[fc2_dswiglu] fallback to unfused fc2 backward + SwiGLU backward", flush=True)
                stats["fallback"] += 1
                dy, lparams, _ = linear.fuser_backward([lctx], grad_output, basic_op_grad_extra_outputs=[()])
                dx, _, _ = swiglu.fuser_backward([sctx], dy, basic_op_grad_extra_outputs=[()])
                return dx, [(), lparams[0]], [(), ()]

            args = linear.pack_backward_args([lctx], grad_output)
            (h,) = sctx.saved_tensors
            w = args.weight
            gq, oq = sctx.prev_op_grad_output_quantizer, args.grad_output_quantizer
            oq.set_usage(rowwise=True, columnwise=args.weight_requires_grad)
            if is_quantized_tensor(grad_output):
                dy = grad_output
                dy.update_usage(rowwise_usage=True, columnwise_usage=args.weight_requires_grad)
            else:
                dy = oq(grad_output)
            lead = grad_output.shape[:-1]
            Hd = grad_output.shape[-1]
            F = h.shape[-2]
            dy8 = dy._data.view(fp8_torch[dy._fp8_dtype]).reshape(-1, Hd)
            w8 = w._data.view(fp8_torch[w._fp8_dtype])
            alpha = (dy._scale_inv * w._scale_inv).reshape(1)
            out, sinv = fc2_dswiglu_quack.fc2_dgrad_dswiglu(dy8, w8, h, alpha, gq.scale, gq.amax,
                                                            g_dtype=fp8_torch[gq.dtype], exact=EXACT)
            dx = swiglu_fp8._wrap(out.view(*lead, 2 * F), gq, (*lead, 2 * F), sinv)
            clear_tensor_data(h)
            dparams = [(None,)]
            if args.weight_requires_grad:
                wargs = dataclasses.replace(args, grad_output=dy, input_requires_grad=False)
                _, dparams, _ = BasicLinear.backward_compute(wargs)
            if stats["fused"] == 0:
                print(f"[fc2_dswiglu] fused fc2 dgrad + dSwiGLU + FP8 cast active (dO {tuple(grad_output.shape)}, "
                      f"w {tuple(w8.shape)} {w8.dtype}, dO8 {dy8.dtype}, exact {EXACT})", flush=True)
            stats["fused"] += 1
            return dx, [(), dparams[0]], [(), ()]

        @staticmethod
        def fuse_backward_ops(ops, **unused):
            out = []
            i = 0
            while i < len(ops):
                a = ops[i]
                b = ops[i + 1] if i + 1 < len(ops) else None
                if (type(a) is SwiGLU and type(b) is BasicLinear and b.tensor_parallel_mode is None
                        and a.glu_interleave_size is None):
                    out.append(BackwardSwiGLUFc2(swiglu=a, linear=b))
                    i += 2
                else:
                    out.append(a)
                    i += 1
            return out

    return BackwardSwiGLUFc2


def install() -> None:
    """Register the backward fusion with TE's op fuser (before the first MLP forward)."""
    from transformer_engine.pytorch.ops.fuser import register_backward_fusion

    cls = _make_fused_op_class()
    register_backward_fusion(cls.fuse_backward_ops)
    install.cls = cls
    install.stats = stats
    print(f"[fc2_dswiglu] registered backward fusion SwiGLU + BasicLinear (exact {EXACT})", flush=True)
