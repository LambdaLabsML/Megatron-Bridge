"""fc1 FP8 GEMM with the SwiGLU + FP8 cast in its epilogue (Triton, Blackwell TMA; llada-v1-fc1-swiglu).

Stock path (cs22+), per layer per micro-batch (M = 24576 tokens, K = 4096, F = 12288):
  fc1 GEMM (cuBLAS):   X8 [M, K] @ W1^T [K, 2F] -> h [M, 2F] bf16          writes 1.2 GB
  SwiGLU (cs22 Triton): reads h, y = silu(h[:, :F]) * h[:, F:] -> FP8 [M, F]  reads 1.2 GB, writes 0.3 GB
Fused: each output tile computes the gate block (W1 rows n..n+BN) and the matching up block (rows F+n..F+n+BN) with
two accumulators, writes both as bf16 at their usual columns (h keeps TE's [gate | up] layout; the backward's dSwiGLU
reads it), and writes y in FP8 with fc2's delayed-scaling input quantizer (scale from the history, amax recorded,
one atomic per persistent program). The SwiGLU math matches swiglu_fp8 (computed from the bf16-rounded h).

The GEMM itself must stay within a few percent of cuBLAS for this to pay: test_fc1_swiglu.py measures both.
"""

import os

import torch
import triton
import triton.language as tl

CFG = {"BM": 128, "BN": 128, "BK": 128, "stages": 4, "warps": 8, "group_m": 8, "ws": True}


def _alloc(size, alignment, stream):  # TMA descriptors created on device need a scratch allocator
    return torch.empty(size, device="cuda", dtype=torch.int8)


_ALLOC_SET = [False]


def _ensure_allocator():
    if not _ALLOC_SET[0]:
        triton.set_allocator(_alloc)
        _ALLOC_SET[0] = True


@triton.jit
def _tile_ids(tile_id, num_pid_m, num_pid_n, GROUP_M: tl.constexpr):
    group = GROUP_M * num_pid_n
    gid = tile_id // group
    first_m = gid * GROUP_M
    gsize = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (tile_id % group) % gsize
    pid_n = (tile_id % group) // gsize
    return pid_m, pid_n


@triton.jit
def _mm_kernel(a_ptr, b_ptr, c_ptr, scale_ptr, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr, NUM_SMS: tl.constexpr,
               STAGES: tl.constexpr, WS: tl.constexpr):
    """C[M, N] bf16 = (A[M, K] fp8 @ B[N, K]^T fp8) * scale. Reference GEMM for the cuBLAS comparison."""
    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    b_desc = tl.make_tensor_descriptor(b_ptr, shape=[N, K], strides=[K, 1], block_shape=[BN, BK])
    c_desc = tl.make_tensor_descriptor(c_ptr, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
    scale = tl.load(scale_ptr)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    k_tiles = tl.cdiv(K, BK)
    for tile_id in tl.range(tl.program_id(0), num_pid_m * num_pid_n, NUM_SMS, flatten=True, warp_specialize=WS):
        pid_m, pid_n = _tile_ids(tile_id, num_pid_m, num_pid_n, GROUP_M)
        om = pid_m * BM
        on = pid_n * BN
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in tl.range(k_tiles, num_stages=STAGES):
            a = a_desc.load([om, ki * BK])
            b = b_desc.load([on, ki * BK])
            acc = tl.dot(a, b.T, acc)
        c_desc.store([om, on], (acc * scale).to(tl.bfloat16))


@triton.jit
def _fc1_swiglu_kernel(x_ptr, w_ptr, h_ptr, y_ptr, scale_ptr, y_scale_ptr, y_amax_ptr, y_scale_inv_ptr, M, F, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
                       NUM_SMS: tl.constexpr, STAGES: tl.constexpr, WS: tl.constexpr, FMAX: tl.constexpr):
    """h[M, 2F] bf16 = (X[M, K] @ W[2F, K]^T) * scale; y[M, F] fp8 = cast(silu(h[:, :F]) * h[:, F:])."""
    x_desc = tl.make_tensor_descriptor(x_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    w_desc = tl.make_tensor_descriptor(w_ptr, shape=[2 * F, K], strides=[K, 1], block_shape=[BN, BK])
    h_desc = tl.make_tensor_descriptor(h_ptr, shape=[M, 2 * F], strides=[2 * F, 1], block_shape=[BM, BN])
    y_desc = tl.make_tensor_descriptor(y_ptr, shape=[M, F], strides=[F, 1], block_shape=[BM, BN])
    scale = tl.load(scale_ptr)
    ys = tl.load(y_scale_ptr)
    # every program stores the same value: an `if pid == 0` branch breaks Triton 3.8's warp-specialization partitioning
    tl.store(y_scale_inv_ptr, 1.0 / ys)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(F, BN)
    k_tiles = tl.cdiv(K, BK)
    amax = tl.zeros([], tl.float32)
    for tile_id in tl.range(tl.program_id(0), num_pid_m * num_pid_n, NUM_SMS, flatten=True, warp_specialize=WS):
        pid_m, pid_n = _tile_ids(tile_id, num_pid_m, num_pid_n, GROUP_M)
        om = pid_m * BM
        on = pid_n * BN
        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in tl.range(k_tiles, num_stages=STAGES):
            x = x_desc.load([om, ki * BK])
            wg = w_desc.load([on, ki * BK])
            wu = w_desc.load([F + on, ki * BK])
            acc_g = tl.dot(x, wg.T, acc_g)
            acc_u = tl.dot(x, wu.T, acc_u)
        g = (acc_g * scale).to(tl.bfloat16)
        u = (acc_u * scale).to(tl.bfloat16)
        h_desc.store([om, on], g)
        h_desc.store([om, F + on], u)
        gf = g.to(tl.float32)
        y = gf / (1.0 + tl.exp(-gf)) * u.to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y)))
        y_desc.store([om, on], tl.clamp(y * ys, -FMAX, FMAX).to(y_ptr.dtype.element_ty))
    tl.atomic_max(y_amax_ptr, amax, sem="relaxed")


def _num_sms(dev):
    return torch.cuda.get_device_properties(dev).multi_processor_count


def mm(a8, b8, scale, out=None, cfg=None):
    """a8 [M, K], b8 [N, K] float8 (row-major), scale fp32 [1] -> bf16 [M, N]."""
    _ensure_allocator()
    c = cfg or CFG
    M, K = a8.shape
    N = b8.shape[0]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=a8.device) if out is None else out
    n_sms = _num_sms(a8.device)
    tiles = triton.cdiv(M, c["BM"]) * triton.cdiv(N, c["BN"])
    _mm_kernel[(min(n_sms, tiles),)](a8, b8, out, scale, M, N, K, BM=c["BM"], BN=c["BN"], BK=c["BK"],
                                     GROUP_M=c["group_m"], NUM_SMS=min(n_sms, tiles), STAGES=c["stages"],
                                     WS=c["ws"], num_warps=c["warps"])
    return out


def fc1_swiglu(x8, w8, scale, y_scale, y_amax, y_dtype=torch.float8_e4m3fn, cfg=None):
    """x8 [M, K], w8 [2F, K] float8; scale = x_scale_inv * w_scale_inv. Returns (h bf16 [M, 2F], y fp8 [M, F],
    y_scale_inv [1]); y_amax (fc2 input quantizer amax) is updated with max |y|."""
    _ensure_allocator()
    c = cfg or CFG
    M, K = x8.shape
    F = w8.shape[0] // 2
    h = torch.empty((M, 2 * F), dtype=torch.bfloat16, device=x8.device)
    y = torch.empty((M, F), dtype=y_dtype, device=x8.device)
    y_scale_inv = torch.empty(1, dtype=torch.float32, device=x8.device)
    fmax = 448.0 if y_dtype == torch.float8_e4m3fn else 57344.0
    n_sms = _num_sms(x8.device)
    tiles = triton.cdiv(M, c["BM"]) * triton.cdiv(F, c["BN"])
    _fc1_swiglu_kernel[(min(n_sms, tiles),)](
        x8, w8, h, y, scale, y_scale, y_amax, y_scale_inv, M, F, K, BM=c["BM"], BN=c["BN"], BK=c["BK"],
        GROUP_M=c["group_m"], NUM_SMS=min(n_sms, tiles), STAGES=c["stages"], WS=c["ws"], FMAX=fmax,
        num_warps=c["warps"])
    return h, y, y_scale_inv


# ---------------------------------------------------------------------------------------------------------------------
# TE op-fuser integration: forward fusion of BasicLinear (fc1) + SwiGLU. The backward is unchanged: the fused op fills
# both basic ops' contexts exactly as unfused execution does with an FP8 input and FP8 weight (BasicLinear saves the
# quantized tensors as they are; SwiGLU saves its bf16 input h and fc1's grad-output quantizer).
# ---------------------------------------------------------------------------------------------------------------------
stats = {"fused": 0, "fallback": 0}
BACKEND = os.environ.get("LLADA_FC1_BACKEND", "quack")
EXACT = os.environ.get("LLADA_FC1_EXACT", "0") == "1"  # quack epilogue with swiglu_fp8's exact arithmetic
# LLADA_FC1_BACKEND=quack (default): fc1_swiglu_quack (CuTe-DSL GEMM, cuBLAS-speed mainloop) writes h interleaved
# (gate_j, up_j); SwiGLU saves it as an (..., F, 2) view and swiglu_fp8's backward hook runs dswiglu_interleaved.
# LLADA_FC1_BACKEND=triton: the Triton kernel above (slower GEMM, kept for reference).
QUACK_CFG = None  # quack GemmConfig; None = quack's SM100 default (128x192, cluster 2x1)
# LLADA_FC1_QUACK_CFG="tile_m,tile_n,cluster_m,cluster_n,dynamic_persistent", e.g. "256,256,2,1,0"
if os.environ.get("LLADA_FC1_QUACK_CFG"):
    from quack.gemm_config import GemmConfig

    _tm, _tn, _cm, _cn, _dyn = (int(v) for v in os.environ["LLADA_FC1_QUACK_CFG"].split(","))
    QUACK_CFG = GemmConfig(tile_m=_tm, tile_n=_tn, cluster_m=_cm, cluster_n=_cn, pingpong=False,
                           is_dynamic_persistent=bool(_dyn), device_capacity=10, max_swizzle_size=8)


def _eligible(args, x, next_q):
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
    from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage

    w = args.weight
    return (
        args.with_quantized_compute
        and args.backward_override is None
        and args.tensor_parallel_mode is None
        and args.dtype == torch.bfloat16
        and isinstance(x, Float8TensorStorage) and x._data is not None
        and isinstance(w, Float8TensorStorage) and w._data is not None
        and type(next_q) is Float8Quantizer
        and x._data.is_contiguous() and w._data.is_contiguous()
        and x._data.shape[-1] == w._data.shape[-1]
        and (w._data.shape[0] // 2) % CFG["BN"] == 0
        and (w._data.shape[0] // 2) % 1024 == 0  # swiglu_fp8 BLOCK_N for the interleaved backward
    )


def _make_fused_op_class():
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.ops.basic import BasicLinear, SwiGLU
    from transformer_engine.pytorch.ops.op import FusedOperation

    import swiglu_fp8

    fp8_torch = {tex.DType.kFloat8E4M3: torch.float8_e4m3fn, tex.DType.kFloat8E5M2: torch.float8_e5m2}

    class ForwardFc1SwiGLU(FusedOperation):
        """fc1 GEMM + SwiGLU + FP8 cast of the activation in one Triton kernel (forward only)."""

        def __init__(self, *, linear, swiglu):
            super().__init__((linear, swiglu))

        def fuser_forward(self, basic_op_ctxs, input_, *, basic_op_extra_inputs, prev_op_grad_output_quantizer,
                          next_op_input_quantizer, basic_op_kwargs, use_custom_ops=False):
            linear, swiglu = self.basic_ops
            lctx, sctx = basic_op_ctxs
            args = linear.pack_forward_args(
                [lctx], input_, prev_op_grad_output_quantizer=prev_op_grad_output_quantizer,
                next_op_input_quantizer=None, basic_op_kwargs=basic_op_kwargs[:1])
            if not _eligible(args, input_, next_op_input_quantizer):
                if stats["fallback"] == 0:
                    print("[fc1_swiglu] fallback to unfused fc1 + SwiGLU", flush=True)
                stats["fallback"] += 1
                out, _, aux = BasicLinear.forward_compute(args)
                linear.forward_setup_context([lctx], args, aux)
                y = swiglu.op_forward(sctx, out, prev_op_grad_output_quantizer=args.grad_output_quantizer,
                                      next_op_input_quantizer=next_op_input_quantizer)
                return y, [(), ()]
            # what BasicLinear._functional_forward does to the quantizers for already-quantized operands
            args.input_quantizer.set_usage(rowwise=True, columnwise=args.weight_requires_grad)
            x, w, q = input_, args.weight, next_op_input_quantizer
            lead = x.shape[:-1]
            K = x.shape[-1]
            x8 = x._data.view(fp8_torch[x._fp8_dtype]).reshape(-1, K)
            w8 = w._data.view(fp8_torch[w._fp8_dtype])
            scale = (x._scale_inv * w._scale_inv).reshape(1)
            F = w8.shape[0] // 2
            if BACKEND == "quack":
                import fc1_swiglu_quack

                h, y8, y_scale_inv = fc1_swiglu_quack.fc1_swiglu(x8, w8, scale, q.scale, q.amax,
                                                                 y_dtype=fp8_torch[q.dtype], config=QUACK_CFG,
                                                                 exact=EXACT)
                h = h.view(*lead, F, 2)  # interleaved: picked up by swiglu_fp8.dswiglu_interleaved
            else:
                h, y8, y_scale_inv = fc1_swiglu(x8, w8, scale, q.scale, q.amax, y_dtype=fp8_torch[q.dtype])
                h = h.view(*lead, 2 * F)
            y = swiglu_fp8._wrap(y8.view(*lead, F), q, (*lead, F), y_scale_inv)
            linear.forward_setup_context([lctx], args, (None, None))
            if sctx.requires_grad:
                sctx.save_for_backward(h)
                sctx.dtype = torch.bfloat16
                sctx.prev_op_grad_output_quantizer = args.grad_output_quantizer
            if stats["fused"] == 0:
                print(f"[fc1_swiglu] fused fc1 GEMM + SwiGLU + FP8 cast active (x {tuple(x.shape)}, "
                      f"w {tuple(w8.shape)}, backend {BACKEND}, exact {EXACT}, cfg {QUACK_CFG if BACKEND == 'quack' else CFG})", flush=True)
            stats["fused"] += 1
            return y, [(), ()]

        @staticmethod
        def fuse_forward_ops(ops, **unused):
            out = []
            i = 0
            while i < len(ops):
                a = ops[i]
                b = ops[i + 1] if i + 1 < len(ops) else None
                if (type(a) is BasicLinear and type(b) is SwiGLU and a.tensor_parallel_mode is None
                        and b.glu_interleave_size is None and not b.cache_quantized_input):
                    out.append(ForwardFc1SwiGLU(linear=a, swiglu=b))
                    i += 2
                else:
                    out.append(a)
                    i += 1
            return out

    return ForwardFc1SwiGLU


def install() -> None:
    """Register the forward fusion with TE's op fuser (before the first MLP forward)."""
    from transformer_engine.pytorch.ops.fuser import register_forward_fusion

    cls = _make_fused_op_class()
    register_forward_fusion(cls.fuse_forward_ops)
    install.cls = cls
    print("[fc1_swiglu] registered forward fusion BasicLinear + SwiGLU", flush=True)
