"""QKV GEMM with RoPE + the delayed-scaled FP8 cast of Q / K / V in its epilogue (llada-v1-qkv-rope-epi, preset cs76).

cs72, per layer per micro-batch (M 24576, N 12288, K 4096):
  cuBLAS QKV GEMM -> mixed QKV bf16 (604 MB);  rope_fp8._rope_cast_delayed_kernel reads it, applies RoPE, writes FP8
  Q / K / V (302 MB) with the delayed scale and records this call's amax.
Here the GEMM (quack CuTe-DSL, SM100) rotates the accumulator pairs in its epilogue and stores FP8 directly; the bf16
mixed QKV is never written or re-read. Probe 46016: 1.025 vs 1.113-1.156 J per call, FP8 output bit-identical.

Exactness: the epilogue reproduces the unfused arithmetic (GEMM output rounded to bf16, Triton's RoPE FMA sequence
with the same cos / sin values from a table, rounded to bf16, times the delayed scale, saturating FP8 store), and the
recorded amax is that of the same bf16 values.

Layout: RoPE pairs head-dim columns (j, j + 64) and quack's acc_pair epilogue pairs adjacent accumulator columns,
so the FP8 weight rows are gathered into pair order for this GEMM. The output is one [S, B, H, 3, D] buffer (TE's
sbh3d layout) whose Q and K head dims are in pair order (column 2j = natural j, 2j + 1 = natural j + 64; V is in
natural order). Q K^T does not depend on the order of the head dim as long as Q and K agree, so the attention forward
is unchanged; the attention backward returns dQ / dK in that same order and rope_bwd_fp8's pair-order kernel maps
them back while writing the natural-order mixed dQKV that linear_qkv's own (unchanged) backward consumes.

Wiring: linear_qkv (TE LayerNormLinear) keeps its autograd node. Its forward GEMM call is intercepted and returns a
zero-byte stand-in for the mixed QKV; MCore then calls the fused QKV RoPE on it, where the fused GEMM runs. The
last layer (q rows reordered for the masked-row attention, cs45) and each layer's first call (current scaling seeds
the delayed scale) keep the unfused path.
"""

import functools
import os

import torch
import triton
import triton.language as tl

import quack_mixed_fp8

quack_mixed_fp8.install()  # before any quack GEMM module import

from quack.epilogue.frontend import gemm_epilogue  # noqa: E402
from quack.epilogue.math import pack, unpack  # noqa: E402
from quack.epilogue.ops import ColVecLoad, ColVecReduce, RowVecLoad, Scalar  # noqa: E402
from quack.epilogue.rotary import _angle_turns, _ff_turns_head, _sincos_turns, rotary_cos_sin_load  # noqa: E402
from quack.gemm_config import GemmConfig  # noqa: E402

import quack_ptx as qp  # noqa: E402
import rope_fp8  # noqa: E402

stats = {"fused": 0, "unfused": 0}
PENDING = {}  # stand-in data_ptr -> dict(stand_in, w, x, module, call)
_CUR = {}
_cache = {}
CFG = GemmConfig(tile_m=256, tile_n=192, cluster_m=2, pingpong=False, device_capacity=10)  # probe 46016
# cs80: cos / sin from quack's in-kernel sincos (no table load), plain fp32 rotation (no bf16 rounding steps).
# Not bit-identical: ~2.9% of Q / K FP8 codes differ by one (probe 46016: 0.938 J per call at 256x256).
MUFU = os.environ.get("LLADA_QKV_ROPE_EPI_MUFU", "0") == "1"
CFG_MUFU = GemmConfig(tile_m=256, tile_n=256, cluster_m=2, pingpong=False, device_capacity=10)


@qp.lanes
def _rope_tri(x1, x2, c, s):  # Triton's sequence in rope_fp8._rope_tile: fma(x1, c, -(x2 * s)), fma(x1, s, x2 * c)
    o1 = qp._s("{ .reg .f32 q; mul.rn.f32 q, $2, $4; neg.f32 q, q; fma.rn.f32 $0, $1, $3, q; }", x1, x2, c, s)
    o2 = qp._s("{ .reg .f32 p; mul.rn.f32 p, $2, $3; fma.rn.f32 $0, $1, $4, p; }", x1, x2, c, s)
    return o1, o2


@gemm_epilogue(
    ops={"alpha": Scalar("alpha"), "sc": Scalar("sc"), "cs": rotary_cos_sin_load("cs", tma=True)},
    reduces={"amax": ColVecReduce("amax", combine="max_abs")},
    mode="acc_pair",
    vectorize=False,  # the SM100 loop vectorizer rejects inline asm (quack_ptx)
)
def qkv_rope_fp8_epi(acc, alpha, sc, cs):
    g1, g2 = unpack(acc * alpha)
    g1, g2 = qp.round_bf16(g1), qp.round_bf16(g2)
    c, s = unpack(cs)
    o1, o2 = _rope_tri(g1, g2, c, s)
    r1, r2 = qp.round_bf16(o1), qp.round_bf16(o2)
    return {"D": pack(r1 * sc, r2 * sc), "amax": (r1, r2)}


@gemm_epilogue(
    ops={"asc": Scalar("asc"), "pos": ColVecLoad("pos"), "freq": RowVecLoad("freq")},
    reduces={"amax": ColVecReduce("amax", combine="max_abs")},
    mode="acc_pair",
)
def qkv_rope_fp8_mufu_epi(acc, asc, pos, freq):  # asc = alpha * delayed scale; amax is of the scaled values
    x1, x2 = unpack(acc * asc)
    s, c = _sincos_turns(*_angle_turns(pos, freq))
    o1, o2 = x1 * c - x2 * s, x1 * s + x2 * c
    return {"D": pack(o1, o2), "amax": (o1, o2)}


@triton.jit
def _prep_kernel(hist_ptr, cur, nxt, xs_ptr, ws_ptr, alpha_ptr, sc_ptr, sinv_ptr, asc_ptr, HIST: tl.constexpr):
    """Delayed scale exactly as rope_fp8._rope_cast_delayed_kernel derives it, plus alpha = x_scale_inv * w_scale_inv."""
    hs = tl.arange(0, HIST)
    hv = tl.load(hist_ptr + hs)
    amax = tl.max(tl.where((hs == cur) | (hs == nxt), 0.0, hv))
    scale = tl.math.div_rn(tl.full([], 448.0, tl.float32), amax)
    scale = tl.where(scale == float("inf"), 3.4028234663852886e38, scale)
    scale = tl.where((amax == 0.0) | (amax == float("inf")), 1.0, scale)
    tl.store(sc_ptr, scale)
    tl.store(sinv_ptr, tl.math.div_rn(tl.full([], 1.0, tl.float32), scale))
    tl.store(hist_ptr + nxt, 0.0)
    alpha = tl.load(xs_ptr) * tl.load(ws_ptr)
    tl.store(alpha_ptr, alpha)
    tl.store(asc_ptr, alpha * scale)


@triton.jit
def _amax_kernel(part_ptr, n, hist_ptr, cur, sc_ptr, SCALED: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    m = tl.full([BLOCK], 0.0, tl.float32)
    for i in range(0, n, BLOCK):
        m = tl.maximum(m, tl.load(part_ptr + i + off, mask=i + off < n, other=0.0))
    r = tl.max(m)
    if SCALED:  # partials are of the scaled values (cs80)
        r = tl.math.div_rn(r, tl.load(sc_ptr))
    tl.store(hist_ptr + cur, r)


def pair_perm(N, D, device):
    """perm[n'] = natural column (row of the QKV weight) that pair-order column n' takes. Per head [q | k | v]: q and
    k columns (2j, 2j + 1) <- natural (j, j + 64); v in natural order (rotated by angle 0 in the epilogue)."""
    key = ("perm", N, D, str(device))
    if key not in _cache:
        n = torch.arange(N, device=device)
        h, t, d = n // (3 * D), (n % (3 * D)) // D, n % D
        dn = torch.where(t < 2, (d % 2) * (D // 2) + d // 2, d)
        _cache[key] = (h * 3 * D + t * D + dn).contiguous()
    return _cache[key]


def cs_table(freqs2d, S, B, D):
    """[S * B, 3 * D] fp32: per row (position m // B) and head [q | k | v]: (cos_j, sin_j) interleaved for q and k
    (the cos / sin rope_fp8 uses), (1, 0) for v. Rebuilt whenever rope_fp8's cos / sin cache is."""
    cos, sin = rope_fp8._cos_sin(freqs2d)
    key = (rope_fp8._trig_cache["last"][0], S, B, D)
    hit = _cache.get("table")
    if hit is not None and hit[0] == key:
        return hit[1]
    half = D // 2
    cs = torch.stack([cos[:S, :half], sin[:S, :half]], dim=-1).reshape(S, D)
    vid = torch.stack([torch.ones_like(cs[:, :half]), torch.zeros_like(cs[:, :half])], dim=-1).reshape(S, D)
    table = torch.cat([cs, cs, vid], dim=1).repeat_interleave(B, dim=0).contiguous()
    _cache["table"] = (key, table)
    return table


def mufu_vecs(freqs2d, S, B, H, D):
    """pos [S * B] fp32 (row's position) and freq [3 * H * D] fp32 (per head [q | k | v]: quack's turns-per-position
    for each pair lane, 0 for v), from MCore's freqs = pos * inv_freq (checked once)."""
    rope_fp8._cos_sin(freqs2d)  # refreshes rope_fp8's cache key for these freqs
    key = (rope_fp8._trig_cache["last"][0], S, B, H, D)
    hit = _cache.get("mufu")
    if hit is not None and hit[0] == key:
        return hit[1], hit[2]
    half = D // 2
    inv_freq = freqs2d[1, :half].contiguous()
    want = torch.outer(torch.arange(S, device=freqs2d.device, dtype=torch.float32), inv_freq)
    if not (torch.equal(freqs2d[:S, :half], want) and torch.equal(freqs2d[:S, half:], want)):
        raise RuntimeError("qkv_rope_epi (MUFU): RoPE freqs are not arange(S) x inv_freq")
    hd = _ff_turns_head(inv_freq)
    freq = torch.cat([hd, hd, torch.zeros_like(hd)]).repeat(H).float().contiguous()
    pos = (torch.arange(S * B, device=freqs2d.device) // B).float().contiguous()
    _cache["mufu"] = (key, pos, freq)
    return pos, freq


def fused_qkv(x8, w8, xs_inv, ws_inv, freqs2d, st, S, B, H, D):
    """x8 [M, K] E4M3, w8 [3HD, K] E4M3 (natural row order), st = rope_fp8's delayed state of this layer (n > 0).
    Returns (out8 [S, B, H, 3, D] E4M3, Q / K head dims in pair order; scale_inv [1])."""
    dev = x8.device
    M, N = x8.shape[0], w8.shape[0]
    w8p = w8.view(torch.uint8).index_select(0, pair_perm(N, D, dev)).view(torch.float8_e4m3fn)
    cur = st["n"] % rope_fp8.QKV_HIST
    st["n"] += 1
    sca = torch.empty(4, dtype=torch.float32, device=dev)  # alpha, scale, scale_inv, alpha * scale
    _prep_kernel[(1,)](st["hist"], cur, (cur + 1) % rope_fp8.QKV_HIST, xs_inv, ws_inv, sca[0:1], sca[1:2], sca[2:3],
                       sca[3:4], HIST=rope_fp8.QKV_HIST, num_warps=1)
    out8 = torch.empty(M, N, dtype=torch.float8_e4m3fn, device=dev)
    if MUFU:
        pos, freq = mufu_vecs(freqs2d, S, B, H, D)
        res = qkv_rope_fp8_mufu_epi(x8, w8p.t(), None, out={"D": out8}, store_d=True, asc=sca[3:4], pos=pos,
                                    freq=freq, config=CFG_MUFU)
    else:
        res = qkv_rope_fp8_epi(x8, w8p.t(), None, out={"D": out8}, store_d=True, alpha=sca[0:1], sc=sca[1:2],
                               cs=cs_table(freqs2d, S, B, D), config=CFG)
    part = res["amax"].reshape(-1)
    _amax_kernel[(1,)](part, part.numel(), st["hist"], cur, sca[1:2], SCALED=MUFU, BLOCK=1024, num_warps=8)
    return out8.view(S, B, H, 3, D), sca[2:3]


class _Subst(torch.autograd.Function):
    """Replace the stand-in by the real mixed QKV (unfused fallback); the gradient goes to the stand-in's node."""

    @staticmethod
    def forward(ctx, stand_in, real):
        return real.view(stand_in.shape)

    @staticmethod
    def backward(ctx, g):
        return g, None


class RopeQKVEpi(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mixed, freqs4d, H, D):
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer, Float8Tensor

        p = _CUR.pop("pend")
        S, B = mixed.shape[:2]
        x8 = p["x8"].view(torch.float8_e4m3fn).reshape(S * B, -1)
        w8 = p["w8"].view(torch.float8_e4m3fn)
        freqs2d = freqs4d.reshape(freqs4d.shape[0], freqs4d.shape[-1])
        out8, scale_inv = fused_qkv(x8, w8, p["xs"].reshape(1), p["ws"].reshape(1), freqs2d, p["st"], S, B, H, D)
        data = out8.view(torch.uint8)
        quantizer = Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, mixed.device, columnwise=False)
        q, k, v = (
            Float8Tensor(shape=(S, B, H, D), dtype=mixed.dtype, data=data[:, :, :, i, :], fp8_scale_inv=scale_inv,
                         fp8_dtype=tex.DType.kFloat8E4M3, quantizer=quantizer)
            for i in range(3)
        )
        ctx.save_for_backward(freqs4d)
        ctx.D = D
        ctx.hook_obj = p["module"]
        ctx.in_shape = mixed.shape
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage

        (freqs4d,) = ctx.saved_tensors
        dqa = None
        if rope_fp8.DQ_PENDING and dq.stride() == (0, 0, 0, 0):
            dqa = rope_fp8.DQ_PENDING.pop(dq.data_ptr(), None)
        if dqa is None or rope_fp8.BWD_HOOK is None:
            raise RuntimeError("qkv_rope_epi: needs rope_bwd_fp8 with FA4's dQ accumulator (LLADA_DQ_ACCUM_ROPE=1)")
        grads = [dqa]
        for g in (dk, dv):
            if isinstance(g, QuantizedTensorStorage):
                g = g.dequantize()
            grads.append(g.contiguous())
        dqkv = rope_fp8.BWD_HOOK(ctx.hook_obj, tuple(grads), freqs4d, ctx.D, ctx.in_shape, ilv=True)
        if dqkv is None:
            raise RuntimeError("qkv_rope_epi: the fused RoPE backward declined (pair-order dQ / dK need it)")
        return dqkv, None, None, None


def install() -> None:
    """After rope_fp8.install() and rope_bwd_fp8.install()."""
    import megatron.core.transformer.attention as mattn
    import transformer_engine.pytorch.module.layernorm_linear as lnl
    import transformer_engine_torch as tex
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage

    arm = {"module": None}
    orig_fwd = TELayerNormColumnParallelLinear.forward

    @functools.wraps(orig_fwd)
    def forward(self, *args, **kwargs):
        arm["module"] = self
        try:
            return orig_fwd(self, *args, **kwargs)
        finally:
            arm["module"] = None

    TELayerNormColumnParallelLinear.forward = forward

    def _e4m3(t):
        return (isinstance(t, Float8TensorStorage) and getattr(t, "_data", None) is not None
                and t._fp8_dtype == tex.DType.kFloat8E4M3 and t._scale_inv is not None and t._scale_inv.numel() == 1
                and t._data.is_contiguous())

    orig_gemm = lnl.general_gemm

    def general_gemm(weightmat, inputmat, *args, **kwargs):
        mod = arm["module"]
        if os.environ.get("LLADA_QKV_ROPE_EPI_DEBUG") and stats.setdefault("seen", 0) < 6:
            stats["seen"] += 1
            print(f"[qkv_rope_epi] general_gemm seen: armed={mod is not None} nargs={len(args)} kw={sorted(kwargs)}",
                  flush=True)
        if mod is None or args or kwargs.get("grad") or kwargs.get("layout", "TN") != "TN":
            return orig_gemm(weightmat, inputmat, *args, **kwargs)
        arm["module"] = None  # one forward GEMM per module call
        st = rope_fp8._delayed.get(mod)
        ok = (
            rope_fp8.QKV_DELAYED and st is not None and st["n"] > 0
            and rope_fp8.QPERM["perm"] is None
            and mod.training  # (grad mode is off here: this runs inside the autograd Function forward)
            and all(kwargs.get(k) is None for k in ("quantization_params", "bias", "ub", "extra_output", "out"))
            and kwargs.get("out_dtype") == torch.bfloat16
            and _e4m3(weightmat) and _e4m3(inputmat)
            and weightmat._data.dim() == 2 and weightmat._data.shape[0] % 384 == 0
            and inputmat._data.shape[-1] == weightmat._data.shape[1]
        )
        if not ok:
            stats["unfused"] += 1
            if os.environ.get("LLADA_QKV_ROPE_EPI_DEBUG") and stats["unfused"] <= 12:
                print(f"[qkv_rope_epi] unfused: delayed={rope_fp8.QKV_DELAYED} st={None if st is None else st['n']} "
                      f"qperm={rope_fp8.QPERM['perm'] is not None} train={mod.training} grad={torch.is_grad_enabled()} "
                      f"kw={ {k: (type(v).__name__ if not isinstance(v, (bool, str, type(None), torch.dtype)) else v) for k, v in kwargs.items()} } "
                      f"w={type(weightmat).__name__} {_e4m3(weightmat)} x={type(inputmat).__name__} {_e4m3(inputmat)} "
                      f"wshape={tuple(getattr(weightmat, '_data', weightmat).shape)}", flush=True)
            return orig_gemm(weightmat, inputmat, *args, **kwargs)
        shape = (*inputmat._data.shape[:-1], weightmat._data.shape[0])
        stand_in = torch.empty((), dtype=torch.bfloat16, device=weightmat._data.device).expand(shape)
        # hold the FP8 bytes now: TE drops the input's rowwise data right after the GEMM (update_usage)
        PENDING[stand_in.data_ptr()] = dict(stand_in=stand_in, module=mod, st=st,
                                            x8=inputmat._data, xs=inputmat._scale_inv,
                                            w8=weightmat._data, ws=weightmat._scale_inv,
                                            call=functools.partial(orig_gemm, weightmat, inputmat, **kwargs))
        if len(PENDING) > 4:
            raise RuntimeError("qkv_rope_epi: mixed-QKV stand-ins are not being picked up by the fused QKV RoPE")
        return stand_in, None

    lnl.general_gemm = general_gemm

    prev_rope = mattn.apply_fused_qkv_rotary_pos_emb  # rope_fp8's

    def rope(mixed_qkv, q_freqs, k_freqs, split, *args, **kwargs):
        pend = None
        if PENDING and all(s == 0 for s in mixed_qkv.stride()):
            pend = PENDING.pop(mixed_qkv.data_ptr(), None)
        if pend is None:
            return prev_rope(mixed_qkv, q_freqs, k_freqs, split, *args, **kwargs)
        D = split[0] if len(split) == 3 else -1
        ok = (
            not args and not kwargs and D == 128 and list(split) == [D, D, D]
            and q_freqs is k_freqs and q_freqs.dtype == torch.float32 and q_freqs.is_contiguous()
            and q_freqs.dim() == 4 and q_freqs.shape[-1] == D and q_freqs.shape[0] >= mixed_qkv.shape[0]
            and mixed_qkv.dim() == 4 and mixed_qkv.shape[-1] == 3 * D
            and rope_fp8.QPERM["perm"] is None and rope_fp8.BWD_HOOK is not None
            and FP8GlobalStateManager.is_fp8_enabled()  # (attn_cs_nested's current-scaling context is inside prev_rope)
        )
        if not ok:
            stats["unfused"] += 1
            if stats["unfused"] == 1:
                print("[qkv_rope_epi] late fallback: running the unfused QKV GEMM", flush=True)
            real = _Subst.apply(mixed_qkv, pend["call"]()[0])
            return prev_rope(real, q_freqs, k_freqs, split, *args, **kwargs)
        if stats["fused"] == 0:
            print(f"[qkv_rope_epi] QKV GEMM with RoPE + delayed FP8 cast in the epilogue active "
                  f"({'in-kernel sincos, 256x256' if MUFU else 'exact table, 256x192'}; mixed "
                  f"{tuple(mixed_qkv.shape)}, Q/K head dim in pair order, layout sbh3d)", flush=True)
        stats["fused"] += 1
        _CUR["pend"] = pend
        return RopeQKVEpi.apply(mixed_qkv, q_freqs, mixed_qkv.shape[2], D)

    mattn.apply_fused_qkv_rotary_pos_emb = rope

    def _report():
        import sys

        fa4 = sys.modules.get("fa4_fp8_bwd")
        print(f"[qkv_rope_epi] stats {stats} fa4_fp8_bwd {getattr(fa4, 'stats', None)}", flush=True)

    import atexit

    atexit.register(_report)
    print("[qkv_rope_epi] installed", flush=True)
