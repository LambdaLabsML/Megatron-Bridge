"""Single-pass FP8 attention backward (FlashAttention 4 SM100 backward, patched for FP8) inside TE.

TE's FP8 attention backward is cuDNN's two-kernel bprop (dK/dV kernel, then dQ kernel, each recomputing S and P;
5.34 ms at S 8192, B 3, H 32, D 128 on B200). FA4's SM100 backward is single-pass (P computed once, dQ accumulated
in fp32). `fa4_fp8_bwd.patch` (applied to the container's flash_attn/cute) makes it take FP8 Q/K/V/dO:

  S  = Q8 K8^T * qk_descale            P8  = 2^8 * P (via lse_log2; P <= 1)
  dS8 = P8 * (dP8 * ds_scale - dPsum * c / 2^8),   c = 2^8 * ds_scale / (v_descale * dO_descale) = 224 / amax(dS)
  dK, dV epilogues and the dQ postprocess apply the descales; outputs are BF16.

All scales live in a device float32[8] vector (no host sync). ds_scale is delayed: the kernel reports max |dS8| and
the next call on the same layer derives c from it (target |dS8| ~ 224 of E4M3's 448; FP8 conversion saturates).
FA4_DS_AMAX_EVERY=K (preset cs23: 8) scans amax(dS) only on every K-th call per layer and reuses the last value in
between: the scan is ~2% of the kernel's energy (5.47 vs 5.59 ms power-capped), and the delayed scale already has 2x
headroom. K > 1 needs the fa4_fp8_bwd.patch with the fp8_ds_amax argument (llada-v1-attn-bwd-energy).

This module replaces `_fused_attn_backward_impl` in TE's attention backends module, which FusedAttnFunc.backward
looks up by name, and takes over only our case (FP8 current scaling, E4M3 Float8Tensor Q/K/V, separate sbhd/bshd,
no mask/bias/dropout/window, vanilla softmax, head dim 128, BF16 dO); everything else calls TE's original. The
forward stays cuDNN's: its softmax Stats [b, h, s, 1] are the natural-log LSE of the scaled scores, which is what
FA4's backward takes. dO is quantized here to E4M3 with per-tensor current scaling (TE would use E5M2).

The patched flash_attn must be first on PYTHONPATH (baseline_llada.sbatch: EXTRA_PYTHONPATH=<dir containing the
patched flash_attn>) since the package imports itself by absolute name.
"""

import os

import torch

_orig_impl = None
_state = {}  # layer key -> amax(dS) of the previous call (device scalar)
_calls = {}  # layer key -> number of backward calls so far
_notes = set()
P_SHIFT = 8.0
DS_TARGET = 224.0  # |dS8| target, half of E4M3 max
stats = {"fa4": 0, "fallback": 0}


def _note(msg):
    if msg in _notes:
        return
    _notes.add(msg)
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(f"[fa4_fp8_bwd] {msg}", flush=True)


def _fai():
    import cutlass.cute as cute
    import quack.activation as qa

    if not hasattr(qa, "sub_packed_f32x2"):  # flash-attn-4 4.0.0b24 vs quack-kernels 0.6.5
        qa.sub_packed_f32x2 = cute.arch.sub_packed_f32x2
    import flash_attn.cute.interface as fai

    return fai


def _e4m3_data(t):
    """Float8Tensor (E4M3, one per-tensor scale) -> (float8_e4m3fn tensor, scale_inv [1]) or None."""
    import transformer_engine_torch as tex

    data, sinv = getattr(t, "_data", None), getattr(t, "_scale_inv", None)
    if data is None or sinv is None or sinv.numel() != 1 or getattr(t, "_fp8_dtype", None) != tex.DType.kFloat8E4M3:
        return None
    return data.view(torch.float8_e4m3fn), sinv.reshape(1).float()


def _why_not(a):
    if not a.fp8 or a.qkv_type != "current":
        return f"fp8={a.fp8} qkv_type={a.qkv_type}"
    if a.qkv_layout not in ("sbhd_sbhd_sbhd", "bshd_bshd_bshd"):
        return f"qkv_layout {a.qkv_layout}"
    if a.attn_mask_type not in ("no_mask", "padding") or a.attn_bias_type != "no_bias" or (a.dropout_p or 0.0) != 0.0:
        return f"mask {a.attn_mask_type} bias {a.attn_bias_type} dropout {a.dropout_p}"
    if a.softmax_type != "vanilla" or (a.window_size is not None and tuple(a.window_size) not in ((-1, -1), (-1, 0))):
        return f"softmax {a.softmax_type} window {a.window_size}"
    if a.use_FAv2_bwd or a.grad_output is None or not isinstance(a.grad_output, torch.Tensor):
        return "FAv2 bwd / no plain dO"
    from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage

    if isinstance(a.grad_output, Float8TensorStorage) or a.grad_output.dtype != torch.bfloat16:
        return f"dO type {type(a.grad_output).__name__} {getattr(a.grad_output, 'dtype', None)}"
    if a.out is None or a.out.dtype != torch.bfloat16 or a.softmax_stats is None:
        return "no bf16 O / stats"
    if a.attn_mask_type == "padding" and (
            a.cu_seqlens_q is None or a.cu_seqlens_kv is None
            or a.cu_seqlens_q_padded not in (None, a.cu_seqlens_q)  # TE passes the unpadded tensor itself (sbhd)
            or a.cu_seqlens_kv_padded not in (None, a.cu_seqlens_kv)):
        return "padding without plain cu_seqlens"
    for t in (a.q_fp8, a.k_fp8, a.v_fp8):
        if t is None or _e4m3_data(t) is None or t.shape[-1] != 128:
            return "Q/K/V not E4M3 Float8Tensor with head dim 128"
    return None


def _bshd(t, layout):
    return t.transpose(0, 1) if layout.startswith("sbhd") else t


def _impl(args):
    why = _why_not(args)
    if why is not None:
        stats["fallback"] += 1
        _note(f"fallback to TE/cuDNN backward ({why})")
        return _orig_impl(args)
    stats["fa4"] += 1
    fai = _fai()
    layout = args.qkv_layout
    (q8, qd), (k8, kd), (v8, vd) = [_e4m3_data(t) for t in (args.q_fp8, args.k_fp8, args.v_fp8)]
    shape4 = q8.shape  # [s, b, h, d] or [b, s, h, d]
    out = args.out.reshape(shape4)
    dout = args.grad_output.reshape(shape4)
    if not dout.is_contiguous():
        dout = dout.contiguous()

    # dO -> E4M3, per-tensor current scaling (amax + cast)
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
    import transformer_engine_torch as tex

    dq_ = Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, dout.device, columnwise=False)
    do_fp8 = dq_(dout)
    do8, dod = do_fp8._data.view(torch.float8_e4m3fn), do_fp8._scale_inv.reshape(1).float()

    key = args.layer_number  # TE builds new quantizer objects per call; the layer number is stable
    amax_prev = _state.get(key)
    if amax_prev is None:
        amax_prev = torch.ones(1, device=dout.device, dtype=torch.float32)
    c = DS_TARGET / amax_prev.clamp_min(1e-30)
    p = 2.0**P_SHIFT
    sm = float(args.attn_scale)
    scales = torch.cat([qd * kd, c * vd * dod / p, sm * qd / c, dod / p, torch.zeros_like(c), c / p, kd / c,
                        torch.zeros_like(c)])

    lse = args.softmax_stats
    lse = lse.reshape(lse.shape[0], lse.shape[1], lse.shape[2])  # [b, h, s, 1] -> [b, h, s]
    if not lse.is_contiguous():
        lse = lse.contiguous()
    every = int(os.environ.get("FA4_DS_AMAX_EVERY", "1"))
    n = _calls.get(key, 0)
    _calls[key] = n + 1
    do_amax = n % every == 0
    extra = {} if every == 1 else {"fp8_ds_amax": do_amax}
    seqused_q = None
    if args.attn_mask_type == "padding":  # sbhd/bshd with per-sequence valid lengths (rows past them are padding)
        seqused_q = args.cu_seqlens_q.diff().to(torch.int32)
        extra["seqused_q"] = seqused_q
        extra["seqused_k"] = args.cu_seqlens_kv.diff().to(torch.int32)
    dq, dk, dv = fai._flash_attn_bwd(
        _bshd(q8, layout), _bshd(k8, layout), _bshd(v8, layout), _bshd(out, layout), _bshd(do8, layout), lse,
        softmax_scale=sm, dout_bf16=_bshd(dout, layout), fp8_scales=scales, p_shift=P_SHIFT, **extra,
    )[:3]
    if do_amax:
        _state[key] = scales[4:5] / c  # this call's amax(dS), for the following calls on this layer
    if stats["fa4"] == 1:
        _note(f"FA4 single-pass FP8 backward active (layout {layout}, shape {tuple(shape4)}, "
              f"flash_attn from {os.path.dirname(fai.__file__)})")
    if seqused_q is not None:  # FA4 leaves dq of padded query rows unwritten
        bq, sq = dq.shape[:2]
        pad = torch.arange(sq, device=dq.device)[None, :] >= seqused_q[:, None]
        dq.masked_fill_(pad[:, :, None, None], 0)
    dq, dk, dv = [_bshd(t, layout) for t in (dq, dk, dv)]  # back to TE's layout (same storage order)
    return dq, dk, dv, None, None


def install():
    """Route TE's FP8 fused-attention backward through the FA4 FP8 single-pass kernel (our case only)."""
    global _orig_impl
    import transformer_engine.pytorch.attention.dot_product_attention.backends as be

    if _orig_impl is not None:
        return
    _orig_impl = be._fused_attn_backward_impl
    be._fused_attn_backward_impl = _impl
    fai = _fai()
    _note(f"installed; flash_attn.cute from {os.path.dirname(fai.__file__)}")
