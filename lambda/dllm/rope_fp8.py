"""Fused RoPE + FP8 current-scaling quantization of Q/K/V for TE FP8 attention (Triton).

Stock path (MCore ``fused_single_qkv_rope`` + TE FP8 current-scaling DPA), per attention call:
  1. TE fused_qkv_rope_forward: read mixed QKV (bf16), write separate q, k, v (bf16)
  2. TE combine_and_quantize:   torch.cat(q, k, v) -> one bf16 buffer (read + write)
  3.                            amax kernel over that buffer (read)
  4.                            cast kernel to FP8 E4M3 (read bf16, write fp8)
  ~13 bytes of HBM traffic per QKV element.

This path:
  1. _rope_amax_kernel: read mixed QKV, apply RoPE in registers, atomic-max |x| -> amax   (no write)
  2. _rope_cast_kernel: read mixed QKV again, apply RoPE, scale, write q/k/v FP8 directly
  ~5 bytes per element. Q/K/V go to TE DotProductAttention as Float8Tensors (TE's "input is FP8" path,
  which skips its own concat + quantize), with bf16_backward=True so dQ/dK/dV come back in BF16, and the
  backward reuses TE's fused QKV RoPE backward kernel (one kernel writing a single dQKV buffer).

Numerics match the stock path: RoPE in fp32, rounded to bf16 before amax/cast (as TE does when it
writes bf16 q/k), one per-tensor scale for q, k and v together (as combine_and_quantize does),
scale = 448 / amax computed with round-to-nearest division, cast with round-to-nearest + saturation.

Scope: self-attention, sbhd, MHA (num_query_groups == num_heads, split [D, D, D]), non-interleaved RoPE
over the full head dim, no context parallelism, FP8 current-scaling DPA. Anything else falls back to the
original MCore/TE function.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

FP8_E4M3_MAX = tl.constexpr(448.0)
FLT_MAX = tl.constexpr(3.4028234663852886e38)


@triton.jit
def _rope_tile(x_ptr, cos_ptr, sin_ptr, rows, ok, BH, D: tl.constexpr):
    """Load a tile of rows of mixed QKV [rows, 3*D]; return RoPE'd q/k halves and v (fp32, bf16-rounded)."""
    HALF: tl.constexpr = D // 2
    c = tl.arange(0, HALF)
    m = ok[:, None]
    base = rows.to(tl.int64)[:, None] * (3 * D)
    fbase = (rows // BH).to(tl.int64)[:, None] * D
    cos1 = tl.load(cos_ptr + fbase + c[None, :], mask=m, other=0.0)
    cos2 = tl.load(cos_ptr + fbase + HALF + c[None, :], mask=m, other=0.0)
    sin1 = tl.load(sin_ptr + fbase + c[None, :], mask=m, other=0.0)
    sin2 = tl.load(sin_ptr + fbase + HALF + c[None, :], mask=m, other=0.0)
    q1 = tl.load(x_ptr + base + c[None, :], mask=m, other=0.0).to(tl.float32)
    q2 = tl.load(x_ptr + base + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
    k1 = tl.load(x_ptr + base + D + c[None, :], mask=m, other=0.0).to(tl.float32)
    k2 = tl.load(x_ptr + base + D + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
    v1 = tl.load(x_ptr + base + 2 * D + c[None, :], mask=m, other=0.0).to(tl.float32)
    v2 = tl.load(x_ptr + base + 2 * D + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
    # rotate_half (non-interleaved): out[:H] = x[:H]*cos - x[H:]*sin ; out[H:] = x[H:]*cos + x[:H]*sin
    oq1 = (q1 * cos1 - q2 * sin1).to(tl.bfloat16).to(tl.float32)
    oq2 = (q2 * cos2 + q1 * sin2).to(tl.bfloat16).to(tl.float32)
    ok1 = (k1 * cos1 - k2 * sin1).to(tl.bfloat16).to(tl.float32)
    ok2 = (k2 * cos2 + k1 * sin2).to(tl.bfloat16).to(tl.float32)
    return oq1, oq2, ok1, ok2, v1, v2


@triton.jit
def _rope_amax_kernel(x_ptr, cos_ptr, sin_ptr, amax_ptr, n_rows, BH, D: tl.constexpr, BLOCK_R: tl.constexpr):
    # Persistent: each program walks tiles with a grid stride and issues one atomic at the end
    # (one atomic per tile serializes ~50k atomics on a single address).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_tiles = tl.cdiv(n_rows, BLOCK_R)
    a = tl.zeros([], tl.float32)
    for t in range(pid, n_tiles, nprog):
        rows = t * BLOCK_R + tl.arange(0, BLOCK_R)
        ok = rows < n_rows
        oq1, oq2, ok1, ok2, v1, v2 = _rope_tile(x_ptr, cos_ptr, sin_ptr, rows, ok, BH, D)
        m = tl.maximum(tl.maximum(tl.abs(oq1), tl.abs(oq2)), tl.maximum(tl.abs(ok1), tl.abs(ok2)))
        m = tl.maximum(m, tl.maximum(tl.abs(v1), tl.abs(v2)))
        a = tl.maximum(a, tl.max(m))
    tl.atomic_max(amax_ptr, a)


@triton.jit
def _rope_cast_kernel(
    x_ptr, cos_ptr, sin_ptr, amax_ptr, scale_inv_ptr, out_ptr, n_rows, BH,
    D: tl.constexpr, BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    ok = rows < n_rows
    amax = tl.load(amax_ptr)
    # TE compute_scale_from_amax (epsilon 0, no pow2): scale = max_fp8 / amax; 1 if amax is 0 or inf;
    # FLT_MAX if the division overflows.
    scale = tl.math.div_rn(tl.full([], FP8_E4M3_MAX, tl.float32), amax)
    scale = tl.where(scale == float("inf"), FLT_MAX, scale)
    scale = tl.where((amax == 0.0) | (amax == float("inf")), 1.0, scale)
    if pid == 0:
        tl.store(scale_inv_ptr, tl.math.div_rn(tl.full([], 1.0, tl.float32), scale))
    oq1, oq2, ok1, ok2, v1, v2 = _rope_tile(x_ptr, cos_ptr, sin_ptr, rows, ok, BH, D)
    HALF: tl.constexpr = D // 2
    c = tl.arange(0, HALF)
    m = ok[:, None]
    o = rows.to(tl.int64)[:, None] * D
    plane = n_rows.to(tl.int64) * D  # q at [0, N), k at [N, 2N), v at [2N, 3N)
    tl.store(out_ptr + o + c[None, :], (oq1 * scale).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + o + HALF + c[None, :], (oq2 * scale).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + plane + o + c[None, :], (ok1 * scale).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + plane + o + HALF + c[None, :], (ok2 * scale).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + 2 * plane + o + c[None, :], (v1 * scale).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + 2 * plane + o + HALF + c[None, :], (v2 * scale).to(tl.float8e4nv), mask=m)


@triton.jit
def _rope_cast_delayed_kernel(
    x_ptr, cos_ptr, sin_ptr, hist_ptr, cur, nxt, scale_inv_ptr, out_ptr, n_rows, BH,
    D: tl.constexpr, BLOCK_R: tl.constexpr, HIST: tl.constexpr,
):
    """Delayed scaling (cs53, LLADA_QKV_DELAYED=1): scale from the amax history of this layer's earlier calls (every
    slot except `cur`, filled by this call, and `nxt`, cleared by it for the next call), cast with saturation, and
    this call's amax recorded into hist[cur]. No separate amax pass over Q/K/V."""
    pid = tl.program_id(0)
    hs = tl.arange(0, HIST)
    hv = tl.load(hist_ptr + hs)
    amax = tl.max(tl.where((hs == cur) | (hs == nxt), 0.0, hv))
    scale = tl.math.div_rn(tl.full([], FP8_E4M3_MAX, tl.float32), amax)
    scale = tl.where(scale == float("inf"), FLT_MAX, scale)
    scale = tl.where((amax == 0.0) | (amax == float("inf")), 1.0, scale)
    if pid == 0:
        tl.store(scale_inv_ptr, tl.math.div_rn(tl.full([], 1.0, tl.float32), scale))
        tl.store(hist_ptr + nxt, 0.0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    ok = rows < n_rows
    oq1, oq2, ok1, ok2, v1, v2 = _rope_tile(x_ptr, cos_ptr, sin_ptr, rows, ok, BH, D)
    mx = tl.maximum(tl.maximum(tl.abs(oq1), tl.abs(oq2)), tl.maximum(tl.abs(ok1), tl.abs(ok2)))
    mx = tl.maximum(mx, tl.maximum(tl.abs(v1), tl.abs(v2)))
    tl.atomic_max(hist_ptr + cur, tl.max(tl.where(ok[:, None], mx, 0.0)), sem="relaxed")
    HALF: tl.constexpr = D // 2
    c = tl.arange(0, HALF)
    m = ok[:, None]
    o = rows.to(tl.int64)[:, None] * D
    plane = n_rows.to(tl.int64) * D
    F = FP8_E4M3_MAX
    tl.store(out_ptr + o + c[None, :], tl.clamp(oq1 * scale, -F, F).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + o + HALF + c[None, :], tl.clamp(oq2 * scale, -F, F).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + plane + o + c[None, :], tl.clamp(ok1 * scale, -F, F).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + plane + o + HALF + c[None, :], tl.clamp(ok2 * scale, -F, F).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + 2 * plane + o + c[None, :], tl.clamp(v1 * scale, -F, F).to(tl.float8e4nv), mask=m)
    tl.store(out_ptr + 2 * plane + o + HALF + c[None, :], tl.clamp(v2 * scale, -F, F).to(tl.float8e4nv), mask=m)


QKV_DELAYED = os.environ.get("LLADA_QKV_DELAYED", "0") == "1"
QKV_HIST = 16  # history slots; 14 earlier calls feed the scale (cur and nxt are excluded)
_delayed = {}  # layer key (linear_qkv module) -> {"hist": fp32 [QKV_HIST], "n": calls so far}


# Tuned on B200 with test_rope_fp8.py (S 8192, B 3, H 32, D 128); override for sweeps.
CFG = {
    "amax_block": int(os.getenv("LLADA_ROPE_FP8_AMAX_BLOCK", "16")),
    "amax_warps": int(os.getenv("LLADA_ROPE_FP8_AMAX_WARPS", "4")),
    "amax_progs_per_sm": int(os.getenv("LLADA_ROPE_FP8_AMAX_PPSM", "8")),
    "cast_block": int(os.getenv("LLADA_ROPE_FP8_CAST_BLOCK", "16")),
    "cast_warps": int(os.getenv("LLADA_ROPE_FP8_CAST_WARPS", "4")),
}
_trig_cache = {}
# Optional backward override (rope_bwd_fp8.install): CTX_HOOK() runs in the forward and its result is kept in the
# autograd ctx; BWD_HOOK(obj, (dq, dk, dv), freqs4d, D, shape) returns dQKV (shape of the mixed QKV input) or None for the stock TE backward.
CTX_HOOK = None
BWD_HOOK = None
# fa4_fp8_bwd with LLADA_DQ_ACCUM_ROPE=1: the attention backward returns a zero-stride stand-in for dQ and parks the
# fp32 accumulator here (rope_bwd_fp8.DQAccum), keyed by the stand-in's data_ptr; RopeQKVFP8.backward picks it up.
DQ_PENDING = {}


def _cos_sin(freqs: torch.Tensor):
    """cos/sin tables for a freqs tensor; MCore reuses one freqs tensor for every layer of a step."""
    key = (freqs.data_ptr(), freqs.shape, freqs._version)
    hit = _trig_cache.get("last")
    if hit is not None and hit[0] == key:
        return hit[1], hit[2]
    cos, sin = torch.cos(freqs), torch.sin(freqs)
    _trig_cache["last"] = (key, cos, sin, freqs)  # hold freqs so its storage (and data_ptr) is not reused
    return cos, sin


def rope_quantize_qkv(mixed_qkv: torch.Tensor, freqs: torch.Tensor, layer_key=None):
    """mixed_qkv: [S, B, H, 3*D] bf16 contiguous; freqs: [S2>=S, D] fp32 contiguous.

    Returns (fp8 buffer [3, S, B, H, D] as torch.float8_e4m3fn, scale_inv [1] fp32)."""
    S, B, H, D3 = mixed_qkv.shape
    D = D3 // 3
    n_rows = S * B * H
    cos, sin = _cos_sin(freqs)
    out = torch.empty((3, S, B, H, D), dtype=torch.float8_e4m3fn, device=mixed_qkv.device)
    scale_inv = torch.empty(1, dtype=torch.float32, device=mixed_qkv.device)
    st = None
    if QKV_DELAYED and layer_key is not None:
        st = _delayed.get(layer_key)
        if st is None:
            st = _delayed[layer_key] = {"hist": torch.zeros(QKV_HIST, dtype=torch.float32, device=mixed_qkv.device),
                                        "n": 0}
        if st["n"] > 0:
            cur = st["n"] % QKV_HIST
            st["n"] += 1
            cb = CFG["cast_block"]
            _rope_cast_delayed_kernel[(triton.cdiv(n_rows, cb),)](
                mixed_qkv, cos, sin, st["hist"], cur, (cur + 1) % QKV_HIST, scale_inv, out, n_rows, B * H,
                D=D, BLOCK_R=cb, HIST=QKV_HIST, num_warps=CFG["cast_warps"])
            return out, scale_inv
        st["n"] = 1  # first call on this layer: current scaling, its amax seeds history slot 0
    amax = st["hist"][0:1] if st is not None else torch.zeros(1, dtype=torch.float32, device=mixed_qkv.device)
    n_sm = torch.cuda.get_device_properties(mixed_qkv.device).multi_processor_count
    ab = CFG["amax_block"]
    grid_a = (min(triton.cdiv(n_rows, ab), n_sm * CFG["amax_progs_per_sm"]),)
    _rope_amax_kernel[grid_a](
        mixed_qkv, cos, sin, amax, n_rows, B * H, D=D, BLOCK_R=ab, num_warps=CFG["amax_warps"]
    )
    cb = CFG["cast_block"]
    _rope_cast_kernel[(triton.cdiv(n_rows, cb),)](
        mixed_qkv, cos, sin, amax, scale_inv, out, n_rows, B * H, D=D, BLOCK_R=cb, num_warps=CFG["cast_warps"]
    )
    return out, scale_inv


# Set by last_layer_attn_masked.py around the last layer's attention: {"perm": long [S*B], "inv": long [S*B]}.
# q's (s, b) rows are reordered so row r of the output is input row perm[r] (masked queries first in each sequence);
# the backward maps dq back with inv. k and v are not reordered.
QPERM = {"perm": None, "inv": None}


class RopeQKVFP8(torch.autograd.Function):
    """mixed QKV (bf16) -> RoPE'd q, k, v as TE Float8Tensors sharing one current-scaling scale."""

    @staticmethod
    def forward(ctx, mixed_qkv, freqs4d, H, D, qperm=None, qinv=None):
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.tensor.float8_tensor import (
            Float8CurrentScalingQuantizer,
            Float8Tensor,
        )

        S, B = mixed_qkv.shape[:2]
        x = mixed_qkv.view(S, B, H, 3 * D)
        freqs2d = freqs4d.reshape(freqs4d.shape[0], freqs4d.shape[-1])
        out, scale_inv = rope_quantize_qkv(x, freqs2d, CTX_HOOK() if (QKV_DELAYED and CTX_HOOK is not None) else None)
        quantizer = Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, mixed_qkv.device, columnwise=False)
        data = out.view(torch.uint8)
        parts = [data[0], data[1], data[2]]
        if qperm is not None:  # FP8 bytes reordered in place (q, k, v stay one buffer: TE's sbhd_sbhd_sbhd layout)
            q2d = data[0].view(S * B, H * D)
            q2d.copy_(q2d.index_select(0, qperm))
        q, k, v = (
            Float8Tensor(
                shape=(S, B, H, D),
                dtype=mixed_qkv.dtype,
                data=parts[i],
                fp8_scale_inv=scale_inv,
                fp8_dtype=tex.DType.kFloat8E4M3,
                quantizer=quantizer,
            )
            for i in range(3)
        )
        ctx.save_for_backward(freqs4d)
        ctx.D = D
        ctx.hook_obj = CTX_HOOK() if CTX_HOOK is not None else None
        ctx.in_shape = mixed_qkv.shape
        ctx.qinv = qinv
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.cpp_extensions.fused_attn import QKVFormat
        from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage

        (freqs4d,) = ctx.saved_tensors
        dqa = DQ_PENDING.pop(dq.data_ptr(), None) if DQ_PENDING and dq.stride() == (0, 0, 0, 0) else None
        if dqa is not None and (ctx.qinv is not None or BWD_HOOK is None):
            dq, dqa = dqa.materialize(), None  # consumers that need dQ itself
        grads = [dqa] if dqa is not None else []
        for g in ((dk, dv) if dqa is not None else (dq, dk, dv)):
            if isinstance(g, QuantizedTensorStorage):
                g = g.dequantize()
            grads.append(g.contiguous())
        if ctx.qinv is not None:  # undo the q reordering (rows of padded queries carry zero dq)
            dq0 = grads[0]
            dq = grads[0] = dq0.view(dq0.shape[0] * dq0.shape[1], -1).index_select(0, ctx.qinv).view(dq0.shape)
        D = ctx.D
        if BWD_HOOK is not None:
            dqkv = BWD_HOOK(ctx.hook_obj, tuple(grads), freqs4d, D, ctx.in_shape)  # rope_bwd_fp8 (preset rope_bwd_fp8)
            if dqkv is not None:
                return dqkv, None, None, None, None, None
        if dqa is not None:
            grads[0] = dqa.materialize()
        dqkv = tex.fused_qkv_rope_backward(
            *grads, freqs4d, freqs4d, [D, D, D], QKVFormat["sbhd"], False, 1, 0
        )
        return dqkv, None, None, None, None, None


def _fp8_cs_attention_active() -> bool:
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    if not FP8GlobalStateManager.is_fp8_enabled():
        return False
    recipe = FP8GlobalStateManager.get_fp8_recipe()
    if not (recipe.float8_current_scaling() and recipe.fp8_dpa):
        return False
    return os.getenv("NVTE_DPA_FP8_RECIPE", "") in ("", "Float8CurrentScaling")


def install() -> None:
    """Route MCore's fused single-QKV RoPE through the Triton RoPE+FP8 path (needs fused_single_qkv_rope)."""
    import megatron.core.transformer.attention as mattn
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage

    orig_rope = mattn.apply_fused_qkv_rotary_pos_emb
    stats = {"fused": 0, "fallback": 0}

    def rope(mixed_qkv, q_freqs, k_freqs, split, *args, **kwargs):
        D = split[0] if len(split) == 3 else -1
        ok = (
            not args
            and not kwargs
            and D > 0
            and list(split) == [D, D, D]
            and q_freqs is k_freqs
            and q_freqs.dtype == torch.float32
            and q_freqs.is_contiguous()
            and q_freqs.dim() == 4
            and q_freqs.shape[-1] == D
            and q_freqs.shape[0] >= mixed_qkv.shape[0]
            and mixed_qkv.dtype == torch.bfloat16
            and mixed_qkv.is_contiguous()
            and mixed_qkv[0, 0].numel() % (3 * D) == 0
            and _fp8_cs_attention_active()
        )
        if not ok:
            if stats["fallback"] == 0:
                print(f"[rope_fp8] fallback to stock fused QKV RoPE (shape {tuple(mixed_qkv.shape)})", flush=True)
            stats["fallback"] += 1
            return orig_rope(mixed_qkv, q_freqs, k_freqs, split, *args, **kwargs)
        if stats["fused"] == 0:
            print(f"[rope_fp8] Triton RoPE+FP8 path active (shape {tuple(mixed_qkv.shape)}, cfg {CFG})", flush=True)
        stats["fused"] += 1
        H = mixed_qkv[0, 0].numel() // (3 * D)
        if QPERM["perm"] is not None:
            QPERM["used"] = True
        return RopeQKVFP8.apply(mixed_qkv, q_freqs, H, D, QPERM["perm"], QPERM["inv"])

    mattn.apply_fused_qkv_rotary_pos_emb = rope

    orig_fwd = TEDotProductAttention.forward

    def forward(self, query, key, value, attention_mask, attn_mask_type, *args, **kwargs):
        if isinstance(query, Float8TensorStorage) and kwargs.get("bf16_backward") is None:
            kwargs["bf16_backward"] = True  # dQ/dK/dV in BF16 for the fused RoPE backward
        return orig_fwd(self, query, key, value, attention_mask, attn_mask_type, *args, **kwargs)

    TEDotProductAttention.forward = forward
    install.stats = stats
