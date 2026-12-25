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

import atexit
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


DQ_ACCUM = os.environ.get("LLADA_DQ_ACCUM_ROPE", "0") == "1"  # cs52: hand dQ to the RoPE backward as fp32 accumulator
FUSED_SCALES = os.environ.get("LLADA_FA4_FUSED_SCALES", "0") == "1"  # cs52: one kernel for the scale vector
# cs72 (o_fp8.py): O saved as E4M3 (cuDNN wrote it with linear_proj's delayed input scale); the patched preprocess
# (FA4 fp8bwd_v12) reads it as 8-bit and o_descale is folded into fp8_scales[5], the dPsum multiplier.
O_FP8 = os.environ.get("LLADA_O_FP8", "0") == "1"
# cs77: dO quantized without TE's amax scan: one cast pass that also collects amax. dO's amax swings by 10-100x from
# one micro-batch to the next (it follows the batch's noise levels through the 1/t loss weights), so the previous
# call's amax is useless as a scale (job 46096: up to 4% of dO saturated). What is stable is a layer's amax relative
# to the layer above it, so the scale is predicted as
#   amax_pred[L] = amax_prev[L] / amax_prev[L+1] * amax_now[L+1]        (L+1 ran just before L in this backward)
# with x2 headroom (target 224 of 448). The top layer, layer 1 and each layer's first call keep current scaling.
DO_DELAYED = os.environ.get("LLADA_DO_DELAYED", "0") == "1"
DO_TARGET = float(os.environ.get("LLADA_DO_TARGET", "224"))  # |dO8| at the predicted amax (E4M3 max 448)
DO_CHECK = int(os.environ.get("LLADA_DO_CHECK", "0"))  # print amax / predicted and saturation for the first N calls
# layers kept on current scaling besides the top one: layer 1's amax does not follow the layer above (job 46098: off by
# up to 11x, 1.2% of dO saturated)
DO_CS_LAYERS = {int(x) for x in os.environ.get("LLADA_DO_CS_LAYERS", "1").split(",") if x}
_do_state = {}  # layer key -> float32[3] ring: call n reads slot n % 3, collects amax in (n + 1) % 3, clears (n + 2) % 3
_do_last = {}  # layer key -> call index of the layer's latest ring update
_DOK = []
_perm_cache = {}


def _do_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def k(x_ptr, out_ptr, st_ptr, up_ptr, sinv_ptr, n, rd, wr, zr, target, BLOCK: tl.constexpr, STAGES: tl.constexpr):
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        rel = tl.math.div_rn(tl.load(st_ptr + rd), tl.maximum(tl.load(up_ptr + rd), 1e-30))
        amax = tl.maximum(rel * tl.load(up_ptr + wr), 1e-30)
        scale = tl.math.div_rn(target, amax)
        if pid == 0:
            tl.store(sinv_ptr, tl.math.div_rn(amax, target))
            tl.store(st_ptr + zr, 0.0)  # the next call's amax slot (nothing reads or writes it in this call)
        a = tl.zeros([], tl.float32)
        off0 = tl.arange(0, BLOCK)
        for t in tl.range(pid, tl.cdiv(n, BLOCK), nprog, num_stages=STAGES):
            off = t * BLOCK + off0
            m = off < n
            x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
            a = tl.maximum(a, tl.max(tl.abs(x)))
            q = tl.clamp(x * scale, -448.0, 448.0)
            tl.store(out_ptr + off, q.to(tl.float8e4nv), mask=m)
        tl.atomic_max(st_ptr + wr, a)

    return k


def _do_delayed(dout, key, n_call):
    """bf16 dO -> (E4M3 bytes, scale_inv [1]) on the predicted scale, or None (no previous call on this layer, or the
    layer above has not run in this backward)."""
    st, up = _do_state.get(key), _do_state.get(key + 1)
    if (key in DO_CS_LAYERS or st is None or up is None or _do_last.get(key) != n_call - 1 or _do_last.get(key + 1) != n_call
            or dout.numel() >= 2**31):
        return None
    import triton

    if not _DOK:
        _DOK.append(_do_kernel())
    out = torch.empty(dout.shape, device=dout.device, dtype=torch.float8_e4m3fn)
    sinv = torch.empty(1, device=dout.device, dtype=torch.float32)
    n = dout.numel()
    block = 4096
    n_sm = torch.cuda.get_device_properties(dout.device).multi_processor_count
    progs = min(n_sm * 2, triton.cdiv(n, block))
    _DOK[0][(progs,)](dout, out, st, up, sinv, n, n_call % 3, (n_call + 1) % 3, (n_call + 2) % 3, DO_TARGET,
                      BLOCK=block, STAGES=3, num_warps=4)
    _do_last[key] = n_call
    stats["do_delayed"] = stats.get("do_delayed", 0) + 1
    if DO_CHECK and stats["do_delayed"] <= DO_CHECK:  # smoke only: host syncs
        pred, cur = float(sinv) * DO_TARGET, float(st[(n_call + 1) % 3])
        sat = float((out.view(torch.uint8) & 0x7F).eq(0x7E).float().mean())
        print(f"[fa4_fp8_bwd] dO check rank {torch.distributed.get_rank() if torch.distributed.is_initialized() else 0}"
              f" layer {key} call {n_call}: amax {cur:.4e} / predicted {pred:.4e} = {cur / max(pred, 1e-30):.3f}, "
              f"saturated {sat:.2e}", flush=True)
    return out, sinv


def _dq_perm(fai, device):
    """Order of FA4's fp32 dQ accumulator inside one BM x D block: perm[r * D + c] = offset of dQ[r, c].

    Derived from FA4's own dQ postprocess on two synthetic blocks (low and high base-128 digits of the offset, both
    exact in bf16), so it follows whatever TMEM / reduce layout the backward kernel uses."""
    post = fai._flash_attn_bwd.last_dq_post
    key = tuple(sorted((k, str(v)) for k, v in post.items())) + (str(device),)
    hit = _perm_cache.get(key)
    if hit is not None:
        return hit
    BM, D = post["block_size"], post["hdim"]
    assert post["head_dim_rounded"] == D and D <= 128 and BM * D <= 128 * 128
    idx = torch.arange(BM * D, device=device, dtype=torch.int32)
    digits = []
    for acc in ((idx % 128).float(), (idx // 128).float()):
        out = torch.empty(1, BM, 1, D, dtype=torch.bfloat16, device=device)
        fai._bwd_postprocess_convert(
            acc.view(1, 1, BM * D), out, 1.0, None, None, post["arch"], post["dtype"], D, BM, post["num_threads"],
            post["atom_layout"], post["swap_ab"], use_2cta_instrs=post["use_2cta_instrs"], cluster_size=1,
            mscale=None)
        digits.append(out.view(BM * D).float().round().to(torch.int32))
    perm = (digits[1] * 128 + digits[0]).contiguous()
    assert torch.equal(perm.sort().values, idx), "dQ accumulator order is not a permutation of one block"
    _perm_cache[key] = (perm, BM)
    _note(f"dQ accumulator block order derived ({BM}x{D}, identity={bool(torch.equal(perm, idx))})")
    return perm, BM


def _scales_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def k(qd_ptr, kd_ptr, vd_ptr, dod_ptr, prev_ptr, out_ptr, sm, p, HAS_PREV: tl.constexpr):
        """The fp8_scales vector of _impl in one launch, same float32 operation order as the torch expressions
        (torch's `scalar / t` is a reciprocal then a multiply). out[8] = c (kept for the next call's amax)."""
        qd = tl.load(qd_ptr)
        kd = tl.load(kd_ptr)
        vd = tl.load(vd_ptr)
        dod = tl.load(dod_ptr)
        if HAS_PREV:
            amax = tl.math.div_rn(tl.load(prev_ptr + 4), tl.load(prev_ptr + 8))  # scales[4:5] / c of that call
        else:
            amax = tl.full([], 1.0, tl.float32)
        amax = tl.maximum(amax, 1e-30)  # clamp_min
        c = tl.math.div_rn(tl.full([], 1.0, tl.float32), amax) * 224.0
        tl.store(out_ptr + 0, qd * kd)
        tl.store(out_ptr + 1, tl.math.div_rn(c * vd * dod, p))
        tl.store(out_ptr + 2, tl.math.div_rn(sm * qd, c))
        tl.store(out_ptr + 3, tl.math.div_rn(dod, p))
        tl.store(out_ptr + 4, 0.0)
        tl.store(out_ptr + 5, tl.math.div_rn(c, p))
        tl.store(out_ptr + 6, tl.math.div_rn(kd, c))
        tl.store(out_ptr + 7, 0.0)
        tl.store(out_ptr + 8, c)

    return k


_SK = []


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
    if a.qkv_layout not in ("sbhd_sbhd_sbhd", "bshd_bshd_bshd", "sbh3d"):  # sbh3d: qkv_rope_epi (cs76)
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
    o_ok = a.out is not None and a.out.dtype == torch.bfloat16
    if not o_ok and O_FP8:
        o_ok = a.out_fp8 is not None and _e4m3_data(a.out_fp8) is not None
    if not o_ok or a.softmax_stats is None:
        return "no bf16 / E4M3 O, or no stats"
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
    return t.transpose(0, 1) if layout[0] == "s" else t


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
    od = None
    if args.out is not None and args.out.dtype == torch.bfloat16:
        out = args.out.reshape(shape4)
    else:  # E4M3 O (cs72)
        o8, od = _e4m3_data(args.out_fp8)
        out = o8.reshape(shape4)
    dout = args.grad_output.reshape(shape4)
    if not dout.is_contiguous():
        dout = dout.contiguous()

    # dO -> E4M3, per-tensor current scaling (amax + cast)
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
    import transformer_engine_torch as tex

    key = args.layer_number  # TE builds new quantizer objects per call; the layer number is stable
    n_call = _calls.get(key, 0)
    dd = _do_delayed(dout, key, n_call) if DO_DELAYED else None
    if dd is not None:
        do8, dod = dd
    else:
        dq_ = Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, dout.device, columnwise=False)
        do_fp8 = dq_(dout)
        do8, dod = do_fp8._data.view(torch.float8_e4m3fn), do_fp8._scale_inv.reshape(1).float()
        if DO_DELAYED:  # current scaling (top layer, first call): record this call's amax = scale_inv * 448
            st = _do_state.get(key)
            if st is None:
                st = _do_state[key] = torch.zeros(3, device=dout.device, dtype=torch.float32)
            torch.mul(dod, 448.0, out=st[(n_call + 1) % 3:(n_call + 1) % 3 + 1])
            st[(n_call + 2) % 3:(n_call + 2) % 3 + 1].zero_()
            _do_last[key] = n_call
            _note("dO on predicted scaling (layer amax relative to the layer above, target "
                  f"{DO_TARGET:g} of 448; top layer and first calls on current scaling)")
    p = 2.0**P_SHIFT
    sm = float(args.attn_scale)
    if FUSED_SCALES:
        if not _SK:
            _SK.append(_scales_kernel())
        prev = _state.get(key)
        scales9 = torch.empty(9, device=dout.device, dtype=torch.float32)
        _SK[0][(1,)](qd, kd, vd, dod, prev if prev is not None else scales9, scales9, sm, p,
                     HAS_PREV=prev is not None, num_warps=1)
        scales, c = scales9[:8], None
    else:
        amax_prev = _state.get(key)
        if amax_prev is None:
            amax_prev = torch.ones(1, device=dout.device, dtype=torch.float32)
        c = DS_TARGET / amax_prev.clamp_min(1e-30)
        scales = torch.cat([qd * kd, c * vd * dod / p, sm * qd / c, dod / p, torch.zeros_like(c), c / p, kd / c,
                            torch.zeros_like(c)])

    if od is not None:
        scales[5:6].mul_(od)  # dPsum = o_descale * sum(O8 * dO)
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
    use_acc = DQ_ACCUM and seqused_q is None and layout[0] == "s"
    if use_acc:
        extra["return_dq_accum"] = True
    dq, dk, dv = fai._flash_attn_bwd(
        _bshd(q8, layout), _bshd(k8, layout), _bshd(v8, layout), _bshd(out, layout), _bshd(do8, layout), lse,
        softmax_scale=sm, dout_bf16=_bshd(dout, layout), fp8_scales=scales, p_shift=P_SHIFT, **extra,
    )[:3]
    if do_amax:
        # this call's amax(dS), for the following calls on this layer (fused: the kernel derives it from scales9)
        _state[key] = scales9 if FUSED_SCALES else scales[4:5] / c
    if use_acc:
        import rope_bwd_fp8
        import rope_fp8

        perm, BM = _dq_perm(fai, dq.device)
        stand_in = torch.empty((), dtype=torch.bfloat16, device=dq.device).expand(shape4)  # sbhd, zero bytes
        rope_fp8.DQ_PENDING[stand_in.data_ptr()] = rope_bwd_fp8.DQAccum(dq, perm, scales[6:7], sm, tuple(shape4), BM)
        if len(rope_fp8.DQ_PENDING) > 4:
            raise RuntimeError("fa4_fp8_bwd: dQ accumulators are not being picked up by the RoPE backward")
        dk, dv = [_bshd(t, layout) for t in (dk, dv)]
        if stats["fa4"] == 1:
            _note("dQ handed to the RoPE backward as FA4's fp32 accumulator (dQ postprocess skipped)")
        return stand_in, dk, dv, None, None
    if stats["fa4"] == 1:
        _note(f"FA4 single-pass FP8 backward active (layout {layout}, shape {tuple(shape4)}, "
              f"flash_attn from {os.path.dirname(fai.__file__)})")
    if seqused_q is not None:  # FA4 leaves dq of padded query rows unwritten
        bq, sq = dq.shape[:2]
        pad = torch.arange(sq, device=dq.device)[None, :] >= seqused_q[:, None]
        dq.masked_fill_(pad[:, :, None, None], 0)
    dq, dk, dv = [_bshd(t, layout) for t in (dq, dk, dv)]  # back to TE's layout (same storage order)
    return dq, dk, dv, None, None


def _report():
    if stats["fa4"] and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        print(f"[fa4_fp8_bwd] stats {stats}", flush=True)


def install():
    """Route TE's FP8 fused-attention backward through the FA4 FP8 single-pass kernel (our case only)."""
    global _orig_impl
    import transformer_engine.pytorch.attention.dot_product_attention.backends as be

    if _orig_impl is not None:
        return
    _orig_impl = be._fused_attn_backward_impl
    be._fused_attn_backward_impl = _impl
    atexit.register(_report)
    fai = _fai()
    _note(f"installed; flash_attn.cute from {os.path.dirname(fai.__file__)}")
