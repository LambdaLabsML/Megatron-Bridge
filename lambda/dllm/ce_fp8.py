"""LM-head cross entropy whose backward writes the logit gradient directly in FP8 (llada-v1-ce-fp8, preset cs65).

cs60's LM head (TE Linear under nested Float8CurrentScaling, HYBRID) ends in TE's Triton cross entropy. Per
micro-batch, at n masked rows x V = 126464 (nsys job 45038, n = 16896):

  CE forward   1.81 ms  reads the bf16 logits (4.3 GB, ~2.4 TB/s)
  CE backward  3.03 ms  reads them again, writes the bf16 gradient in place (8.5 GB, ~2.8 TB/s)
  amax         0.66 ms  TE current scaling: scan of the bf16 gradient
  cast         0.97 ms  bf16 gradient -> FP8 E5M2

This module replaces all four:
  * forward: per row, the max m, the sum of exponentials d, the target logit and the largest non-target logit;
    loss = m + log(d) - x_target (TE's formula);
  * backward pass 1 (tiny, no logits read): TE's gradient element is (exp(x - m) / d - [x is the target]) * g, so
    its largest magnitude in a row is max((1 - p_target) * g, p_max_non_target * g), computed with the same fp32
    operations; bf16 rounding is monotonic, so amax of the bf16 gradient = bf16(that) and the global amax is
    exactly TE's (given the same m and d). Scale from the amax as TE's compute_scale_from_amax (E5M2, epsilon 0,
    no power-of-2);
  * backward pass 2: per element the same fp32 gradient, rounded to bf16 (as TE stores it), times the scale, cast to
    E5M2: the bytes TE's cast would produce from the bf16 gradient. Returned as a Float8Tensor, which TE's Linear
    backward uses without re-quantizing (grad_output_preprocess); on SM100 FP8 GEMMs read row-major data for the
    wgrad too (no transpose needed).

Numerics vs cs60: m and d come from a different summation order than TE's kernel (fp32 last-bit differences in the
softmax), otherwise the same values. Only for the case this model uses: single rank (no TP), no label smoothing,
reduce_loss=False, bf16 logits [B, SQ, V]; anything else falls back to TE.
"""

import torch
import triton
import triton.language as tl

E5M2_MAX = 57344.0
FLT_MAX = 3.4028234663852886e38
# test_ce_fp8.py job 45103 (n 16896): 2.71 ms for fwd + amax + FP8 bwd vs TE chain 5.13 ms
# split sweep (job 45113): fwd 2048 / 2 warps, bwd 4096 / 8 warps (2.66-2.69 ms; differences ~2%)
CFG = {"fwd": dict(BLOCK=2048, num_warps=2, STAGES=1), "bwd": dict(BLOCK=4096, num_warps=8, STAGES=1)}
stats = {"calls": 0}


@triton.jit
def _ce_fwd_kernel(x_ptr, y_ptr, st_ptr, loss_ptr, V, BLOCK: tl.constexpr, STAGES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    xr = x_ptr + row * V
    y = tl.load(y_ptr + row)
    m = float("-inf")
    d = 0.0
    mx = float("-inf")  # max over non-target columns
    for i in tl.range(0, V, BLOCK, num_stages=STAGES):
        offs = i + tl.arange(0, BLOCK)
        msk = offs < V
        x = tl.load(xr + offs, mask=msk, other=float("-inf")).to(tl.float32)
        bm = tl.max(x)
        mn = tl.maximum(m, bm)
        d = d * tl.exp(m - mn) + tl.sum(tl.exp(x - mn))
        m = mn
        mx = tl.maximum(mx, tl.max(tl.where(offs == y, float("-inf"), x)))
    xt = tl.load(xr + y).to(tl.float32)
    tl.store(st_ptr + row * 4, m)
    tl.store(st_ptr + row * 4 + 1, d)
    tl.store(st_ptr + row * 4 + 2, mx)
    tl.store(st_ptr + row * 4 + 3, xt)
    tl.store(loss_ptr + row, -(xt - m - tl.log(d)))


@triton.jit
def _ce_amax_kernel(st_ptr, g_ptr, amax_ptr, n_rows, BLOCK_R: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    ok = rows < n_rows
    m = tl.load(st_ptr + rows * 4, mask=ok, other=0.0)
    d = tl.load(st_ptr + rows * 4 + 1, mask=ok, other=1.0)
    mx = tl.load(st_ptr + rows * 4 + 2, mask=ok, other=float("-inf"))
    xt = tl.load(st_ptr + rows * 4 + 3, mask=ok, other=0.0)
    g = tl.load(g_ptr + rows, mask=ok, other=0.0)
    gt = (tl.exp(xt - m) / d - 1.0) * g  # target element, same fp32 ops as the elementwise pass
    go = (tl.exp(mx - m) / d) * g  # largest non-target element
    a = tl.maximum(tl.abs(gt), tl.abs(go))
    a = a.to(tl.bfloat16).to(tl.float32)  # amax of the bf16-rounded gradient
    a = tl.where(ok, a, 0.0)
    tl.atomic_max(amax_ptr, tl.max(a), sem="relaxed")


@triton.jit
def _ce_bwd_fp8_kernel(x_ptr, y_ptr, st_ptr, g_ptr, amax_ptr, out_ptr, sinv_ptr, V,
                       FMAX: tl.constexpr, FLTMAX: tl.constexpr, BLOCK: tl.constexpr, STAGES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    amax = tl.load(amax_ptr)
    # TE compute_scale_from_amax (epsilon 0, no pow2)
    scale = tl.math.div_rn(tl.full([], FMAX, tl.float32), amax)
    scale = tl.where(scale == float("inf"), FLTMAX, scale)
    scale = tl.where((amax == 0.0) | (amax == float("inf")), 1.0, scale)
    if row == 0:
        tl.store(sinv_ptr, tl.math.div_rn(tl.full([], 1.0, tl.float32), scale))
    xr = x_ptr + row * V
    orow = out_ptr + row * V
    y = tl.load(y_ptr + row)
    m = tl.load(st_ptr + row * 4)
    d = tl.load(st_ptr + row * 4 + 1)
    g = tl.load(g_ptr + row)
    for i in tl.range(0, V, BLOCK, num_stages=STAGES):
        offs = i + tl.arange(0, BLOCK)
        msk = offs < V
        x = tl.load(xr + offs, mask=msk, other=float("-inf")).to(tl.float32)
        gr = tl.exp(x - m) / d
        gr -= tl.where(offs == y, 1.0, 0.0)
        gb = (gr * g).to(tl.bfloat16).to(tl.float32)
        q = tl.minimum(tl.maximum(gb * scale, -FMAX), FMAX)
        tl.store(orow + offs, q.to(tl.float8e5), mask=msk)


class _CEFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target):
        B, SQ, V = logits.shape
        x = logits.contiguous().view(-1, V)
        n = x.shape[0]
        y = target.contiguous().view(-1)
        st = torch.empty((n, 4), dtype=torch.float32, device=x.device)
        loss = torch.empty(n, dtype=torch.float32, device=x.device)
        c = CFG["fwd"]
        _ce_fwd_kernel[(n,)](x, y, st, loss, V, BLOCK=c["BLOCK"], STAGES=c["STAGES"], num_warps=c["num_warps"])
        ctx.save_for_backward(x, y, st)
        ctx.shape = (B, SQ, V)
        return loss.view(B, SQ)

    @staticmethod
    def backward(ctx, grad_out):
        from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
        import transformer_engine_torch as tex

        x, y, st = ctx.saved_tensors
        n, V = x.shape
        g = grad_out.contiguous().view(-1).float()
        amax = torch.zeros(1, dtype=torch.float32, device=x.device)
        _ce_amax_kernel[(triton.cdiv(n, 1024),)](st, g, amax, n, BLOCK_R=1024, num_warps=4)
        out = torch.empty((n, V), dtype=torch.uint8, device=x.device)
        sinv = torch.empty(1, dtype=torch.float32, device=x.device)
        c = CFG["bwd"]
        _ce_bwd_fp8_kernel[(n,)](x, y, st, g, amax, out.view(torch.float8_e5m2), sinv, V, FMAX=E5M2_MAX,
                                 FLTMAX=FLT_MAX, BLOCK=c["BLOCK"], STAGES=c["STAGES"], num_warps=c["num_warps"])
        q = Float8CurrentScalingQuantizer(tex.DType.kFloat8E5M2, x.device, rowwise=True, columnwise=False)
        grad = q.create_tensor_from_data(out.view(ctx.shape), fake_dtype=torch.bfloat16)
        grad._scale_inv = sinv
        stats["calls"] += 1
        return grad, None


def cross_entropy_fp8(logits, target):
    return _CEFP8.apply(logits, target)


def install():
    import megatron.core.extensions.transformer_engine as mte

    orig = mte.parallel_cross_entropy

    def parallel_cross_entropy(logits, labels, label_smoothing=0.0, reduce_loss=False, dist_process_group=None,
                               ignore_idx=-100, **kw):
        world = 1 if dist_process_group is None else torch.distributed.get_world_size(dist_process_group)
        if (world != 1 or label_smoothing != 0.0 or reduce_loss or logits.dtype != torch.bfloat16
                or logits.dim() != 3 or not logits.requires_grad):
            return orig(logits, labels, label_smoothing=label_smoothing, reduce_loss=reduce_loss,
                        dist_process_group=dist_process_group, ignore_idx=ignore_idx, **kw)
        if stats["calls"] == 0 and not stats.get("announced"):
            stats["announced"] = True
            print(f"[ce_fp8] LM-head CE with FP8 E5M2 gradient output ({tuple(logits.shape)})", flush=True)
        return cross_entropy_fp8(logits, labels)

    mte.parallel_cross_entropy = parallel_cross_entropy
