# dLLM throughput baselines (Megatron-Bridge, 1 node B200)

Study goal: show an optimized dense masked-diffusion LM (LLaDA-8B) reaching training efficiency that
rivals / beats a dense AR reference of the same size (Llama 3 8B).

Model: **LLaDA-8B** (GSAI-ML/LLaDA-8B-Base architecture: 32 layers, d 4096, 32 heads MHA, FFN 12288 SwiGLU,
vocab 126464). Pure masked diffusion (MDLM): fully bidirectional attention, single pass over the noised
sequence, LLaDA loss (CE on masked tokens / p_mask, normalised by batch*seq). Random init, mock data.

TFLOP/s/GPU "corrected" = Megatron's formula conventions with bidirectional attention (n^2 pairs instead of
the causal n^2/2 Megatron counts): x1.125 at seq 8192. MFU quoted vs BF16 2.25 PF and FP8/MXFP8 4.5 PF dense.

FLOP accounting check (2026-12-16), B = batch, L = layers, S = seq, H = hidden (= heads x head_dim = 4096):
- Megatron-Bridge `training/utils/flop_utils.py` (standard MHA branch, no window) counts core attention as
  `seqlen_sum * 3*2*L * (q_proj * S/2 * 2)` = 6*B*L*S^2*H: the causal (AR) count. LLaDA's provider has no FLOP
  override, so the logged "Megatron TF/GPU" uses it.
- LLaDA runs TE attention with no_mask (bidirectional; the rank-0 dlogit check confirms it), so the true core
  attention is 12*B*L*S^2*H. `dllm_flops.py` computes "corrected" with that term; every other term is Megatron's
  (QKV+O, 3 SwiGLU GEMMs, logits over all S tokens, fwd+bwd = 3x fwd, 2 FLOPs/MAC; embeddings/norms/softmax not
  counted). Logits over all tokens are right for MDLM: MDLMStep calls the model with labels=tokens for every
  position and weights the per-token CE by mask afterwards; one forward over S tokens per sample.
- Per sample at S 8192: linear 3.685e14, attention 1.056e14 bidirectional (22.3% of the total) vs 5.28e13
  causal. Factor 1.12528 (32 layers), 1.10605 (8-layer smokes).
- Recomputed from first principles (GBS x FLOPs / step time / GPUs): cs11 43408 1712.0 (table 1712.1; Megatron
  1521.4 vs logged 1521.5), p0 43279 831.0 (table 831.0). The Llama 3 8B reference (1,519) is an AR model, for
  which Megatron's causal count is the correct one.

## AR reference (published, not run here)
Megatron-Bridge perf archive, 25.11 NeMo container, DGX-B200: Llama 3 8B, 8 GPUs, FP8-MX, GBS 128, MBS 2,
seq 8192, TP/PP/CP 1, GA 8 -> 29,521 tok/s/GPU, **1,519 TFLOP/s/GPU** (FP8-CS: 1,576).

## LLaDA-8B results
| date | job | GPUs | layout | precision | GBS/MBS | seq | step s | Megatron TF/GPU | corrected TF/GPU | MFU bf16 / fp8 | tok/s/GPU | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-15 | 43279 | 4 | TP4 x DP1 | MXFP8 (`bf16_with_mxfp8_mixed`) | 512/1 | 8192 | 73.02 | 738.5 | **831.0** | 36.9% / 18.5% | 14,360 | 53.6 |
| 2026-12-14 | 43083 (smoke, 8 layers) | 1 | TP1 | MXFP8 | 8/1 | 8192 | 0.90 | 1102.4 | 1219.3 | 54.2% / 27.1% | 72,584 | 65.2 |

Baseline notes (43279): ITERS=7, steady state = iters 4-7 (median). Bidirectional check printed `max |dlogit(pos 0)| = 1.568e+00` (non-zero, so attention is non-causal). Loss 12.55 -> 11.93 from random init, masked frac ~0.50. Bridge 893f9a84d (`dllm/llada-mdlm`), MCore 0a558ef7f. node-001 NODE_FAILed twice at launch (job 43084), rerun pinned to node-002. Gap to Llama3 8B published 1,519 TF/GPU: 0.55x.

Stack: NeMo 26.10.01, Bridge v0.7.1 + branch `dllm/llada-mdlm` (MDLMStep 6983bb47b, rank-0 check print 893f9a84d), MCore 0a558ef7f.
Non-model settings come from the generic dLLM pretrain builder: distributed optimizer, grad reduce fp32,
grad/param-gather overlap off, TE fused CE, no recompute, no CUDA graphs. Launcher: `scripts/baseline_llada.sbatch`.

## llada-v0-param-optimization (config-only sweep, 4xB200, GBS 512, seq 8192, MXFP8)
Branch `llada-v0-param-optimization`. Presets in `train_llada_mdlm.py` (`PRESETS`), each cumulative on the
row above; no math or kernel-code changes. 5 iterations, median of iterations 3-5 (43283 used 7, median 4-7).
All on ml-16-b200-node-002. Activation recompute is off in every row (it was already off in the recipe).

| preset | job | change | TP/DP | MBS | step s | Megatron TF/GPU | corrected TF/GPU | vs p0 | tok/s/GPU | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| p0_baseline | 43279 | recipe layout | 4/1 | 1 | 73.02 | 738.5 | 831.0 | 1.00x | 14,360 | 53.6 |
| p1_tp1 | 43283 | no tensor parallelism | 1/4 | 1 | 49.26 | 1094.8 | 1231.9 | 1.48x | 21,287 | 121.0 |
| p2_tp1_mbs2 | 43289 | MBS 2 | 1/4 | 2 | 48.68 | 1107.6 | 1246.4 | 1.50x | 21,538 | 167.5 |
| p3_dp_overlap | 43290 | overlap grad reduce + param gather, average_in_collective | 1/4 | 2 | 48.65 | 1108.3 | 1247.1 | 1.50x | 21,552 | 167.5 |
| p4_fusions | 43291 | apply_rope_fusion + bias_activation_fusion (SwiGLU) | 1/4 | 2 | 40.30 | 1338.1 | 1505.7 | 1.81x | 26,020 | 141.4 |
| p5_lmhead_mxfp8 | 43292 | fp8_output_proj (LM head GEMM in MXFP8) | 1/4 | 2 | 39.35 | 1370.3 | 1542.0 | 1.86x | 26,646 | 145.6 |
| p6_bf16_grad_reduce | 43293 | grad_reduce_in_fp32=False (numerics change) | 1/4 | 2 | 39.12 | 1378.6 | 1551.3 | 1.87x | 26,807 | 129.6 |
| p9_fp8_attention | 43303 | p6 + fp8_dot_product_attention (numerics change) | 1/4 | 2 | 38.00 | 1419.1 | **1596.9** | 1.92x | 27,595 | 130.0 |

Side branches (not in the cumulative line):

| preset | job | change | step s | corrected TF/GPU | peak mem GB | result |
|---|---|---|---|---|---|---|
| p4a_rope_fusion_only | 43299 | p3 + apply_rope_fusion | 42.83 | 1416.7 | 167.2 | +13.6% vs p3 |
| p4b_swiglu_fusion_only | 43300 | p3 + bias_activation_fusion | 46.04 | 1317.9 | 141.7 | +5.7% vs p3 |
| p7_mbs4 | 43298 | p6 + MBS 4 | - | - | OOM (168 of 178 GB at OOM) | does not fit |
| p8_cudagraph_te | 43304 | p6 + TE CUDA graphs, whole layer (7 iters, median 5-7; iter 4 = capture) | 39.32 | 1543.3 | 138.5 | -0.5% vs p6, not adopted |

Llama 3 8B published reference: 1,519 TF/GPU (Megatron's causal count, which is exact for an AR model).
p5 (no numerics change vs baseline) = 1.015x, p6 = 1.021x, p9 = 1.051x that number on corrected (true) model FLOPs.
Smokes (1 GPU, 8 layers): p6 43282 1537.7, p8 43301 1527.7, p9 43302 1566.4 corrected TF/GPU.

## llada-v1-fp8-current-scaling (2026-12-15) - side comparison, NOT precision-matched to the MXFP8 Llama reference
Per-tensor FP8 current scaling (`bf16_with_fp8_current_scaling_mixed`, e4m3 fwd / e5m2 bwd) with every p9 setting
except `fp8_output_proj` (MXFP8-only, so the LM head runs in BF16 here). 4x B200, MBS 2, GBS 512, seq 8192.
p9 reference: 1596.9 (job 43303) and 1593.2 (job 43333, with timers): run-to-run spread ~0.2%.

| preset | job | change | step s | corrected TF/GPU | vs p9 (1596.9) | peak mem GB |
|---|---|---|---|---|---|---|
| cs1_fp8cs_recipe | 43339 | recipe as-is: first and last layer in BF16 | 38.73 | 1566.6 | -1.9% | 112.7 |
| cs2_fp8cs_all_layers | 43340 | every layer FP8 (same coverage as MXFP8) | 37.80 | 1605.2 | +0.5% | 111.2 |
| cs3_fp8cs_all_layers_fp8_params | 43341 | + FP8 param storage / gather | 37.78 | **1606.2** | +0.6% | 111.2 |

Throughput is a wash (+0.6%, just over noise) even with the LM head back in BF16; the real difference is memory:
19 GB less than MXFP8 p9 (MXFP8 keeps row- and column-wise quantized copies plus block scales).
Smoke 43331 (cs2, 1 GPU, 8 layers): 1500.0.

### MBS 4 (use the freed HBM for a larger micro-batch)
| preset | job | change | step s | corrected TF/GPU | vs p9 (1596.9) | peak mem GB |
|---|---|---|---|---|---|---|
| cs4_fp8cs_mbs4 | 43359 | cs3 at MBS 4 | 37.57 | **1615.2** | +1.1% | 171.6 |
| cs5_fp8cs_bf16_moments_mbs4 | 43360 | cs4 + BF16 Adam moments / main grads | 37.62 | 1612.7 | +1.0% | 163.6 |

MBS 4 adds ~0.6% on top of cs3 (fewer, larger GEMM/attention launches; 64 -> 32 micro-batches per step).
MXFP8 p9 at MBS 4 does not fit even with BF16 moments (job 43361, OOM at 175.7 GB), so this is only reachable
with per-tensor FP8. BF16 moments save 8 GB but cost 0.15% and change optimizer numerics, so cs4 is the pick.

## Scrapped
Nemotron-Labs-Diffusion 8B (BF16 job 43064, 612 corrected TF/GPU): dropped 2026-12-14 because it is a hybrid
(block diffusion + 1.0x AR loss over a doubled [x_t|x_0] sequence), not a pure dLLM.

## llada-v1-fp8cs-mbs3-fused-mlp (2026-12-15) - MBS 3 and TE op-fuser MLP on FP8 current scaling (cs3 settings)
4x B200, seq 8192. MBS 3 runs at GBS 516 (GBS must divide by 3 x DP 4); TF/GPU is a per-GPU rate, so it still compares.
All runs with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.

| preset | job | MBS | GBS | change | step s | corrected TF/GPU | vs cs4 (1615.2) | peak mem GB |
|---|---|---|---|---|---|---|---|---|
| cs6_fp8cs_mbs3 | 43370 | 3 | 516 | cs3 at MBS 3 | 37.96 | 1611.2 | -0.2% | 141.4 |
| cs7_fp8cs_mbs3_fused_mlp | 43371 | 3 | 516 | cs6 + `model.use_transformer_engine_op_fuser` | 37.07 | **1649.7** | +2.1% | 141.4 |
| cs8_fp8cs_mbs4_fused_mlp | 43372 | 4 | 512 | cs4 + `model.use_transformer_engine_op_fuser` | 36.81 | 1648.5 | +2.1% | 171.6 |

- The op-fuser MLP is worth +2.1% under FP8 current scaling but was a wash under MXFP8 (llada-v1-te-fused-mlp t1, +0.1%).
- MBS 3 and MBS 4 tie (within the ~0.2% run-to-run spread); MBS 3 uses 30 GB less, so cs7 is the pick.
- Numerics unchanged: lm loss with vs without the fuser agrees to ~1e-4 relative at every iteration
  (cs4 vs cs8: 12.55099/12.55139 ... 12.29084/12.29099; cs6 vs cs7: 12.56700/12.56665 ... 12.23993/12.24121).

### Profile of cs4 (job 43369, GBS 32 = 2 micro-batches/rank, rank 0, `profile_summary.py`)
| bucket | cs4 (FP8 CS, MBS 4) | p9 (MXFP8, MBS 2, job 43358) |
|---|---|---|
| GEMM | 43.1% | 38.5% |
| attention (cuDNN FP8 SDPA) | 29.2% (bprop 516 ms vs fprop 187 ms) | 32.2% |
| FP8 cast/transpose + amax | 8.2% (amax pass alone 2.9%) | 7.7% |
| SwiGLU (unfused triton) | 5.5% | 5.2% |
| RoPE | 2.7% | 2.6% |
| idle on compute stream | 3.0% | 6.6% |
MBS 4 halves the launch-gap idle time. The unfused triton SwiGLU kernels (5.5%) are what the TE op fuser
removes in cs7/cs8. Attention backward is now the single largest item (21% of wall time).

## llada-v1-fused-qkv-rope (2026-12-15) - fuse QKV split + RoPE (`model.fused_single_qkv_rope`) on cs7
4x B200, MBS 3, GBS 516, seq 8192, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.

| preset | job | change | step s | corrected TF/GPU | vs cs7 repeat | peak mem GB |
|---|---|---|---|---|---|---|
| cs7_fp8cs_mbs3_fused_mlp (repeat) | 43380 | same-session reference (first run 43371: 1649.7) | 37.08 | 1649.4 | - | 141.4 |
| cs9_fp8cs_mbs3_fused_mlp_qkv_rope | 43378 | + `model.fused_single_qkv_rope` | 36.93 | **1655.7** | +0.4% | 141.4 |
| cs9 + NVTE_NORM_FWD/BWD_USE_CUDNN=1 | 43379 | + cuDNN RMSNorm kernels (env) | 36.93 | 1655.8 | +0.4% (norm knob: no effect) | 141.4 |

lm loss of cs9 is bit-identical to cs7 at every iteration (12.56665 ... 12.24121); the cuDNN-norm run differs at 1e-5.

### Profile of cs7 (job 43377, GBS 24 = 2 micro-batches/rank, rank 0), before the RoPE fusion
GEMM 44.0%, attention 30.0% (bprop 398 ms vs fprop 139 ms of 1,792 ms), FP8 cast + amax 11.4%, RoPE 2.8%,
copies 2.0%, elementwise 1.9%, RMSNorm 1.7%, idle 3.9%. SwiGLU is now inside TE's `cast_fp8_gated` kernel (71 ms).
Remaining standalone FP8 work by caller (ms per profiled step):
- gradient quantization in backward (amax pass + cast) for Linear / LayerNormLinear / fused-MLP dgrad inputs: ~53
- FP8 attention input: torch.cat of q,k,v (11.8) + amax (7.9) + cast (8.5) in TE `combine_and_quantize`
  (q, k, v arrive as separate tensors, layout sbhd_sbhd_sbhd, so TE concatenates before quantizing)
- QKV split backward concat (12.5): removed by cs9.

## llada-v1-attention-backward (2026-12-15) - Triton RoPE + FP8 quantize, attention-backward investigation

### cs10: Triton fused RoPE + amax + FP8 cast for the attention input (`lambda/dllm/rope_fp8.py`)
Replaces TE fused QKV RoPE -> torch.cat(q,k,v) -> amax -> cast (~13 B/element of HBM traffic) with a RoPE+amax pass
and a RoPE+cast pass (~5 B/element); TE DotProductAttention receives FP8 Q/K/V (its "input is FP8" path), with
bf16_backward=True, and the backward reuses TE's fused QKV RoPE backward. Installed from the launcher (`rope_fp8: True`
in the preset); MCore is untouched.

Unit test (`test_rope_fp8.py`, 1 B200, S 8192, B 3, H 32, D 128):
- per-tensor scale bit-identical to TE; 82 of 302M FP8 bytes differ (last-ulp sin/cos)
- attention output rel diff vs stock 1.8e-4, dQKV rel diff 3.4e-4 (stock vs stock: 0, fresh DPA module per run)
- RoPE + quantize: 0.846 ms stock -> 0.270 ms (5.6 TB/s); RoPE + attention fwd+bwd: 9.045 -> 8.703 ms (-3.8%)

| run | job | GPUs / layers | step s | corrected TF/GPU | change | lm loss iter 1 / 8 |
|---|---|---|---|---|---|---|
| cs9 smoke | 43399 | 1 / 8, GBS 24 | 2.10 | 1569.4 | - | 12.10223 / 12.33829 |
| cs10 smoke | 43400 | 1 / 8, GBS 24 | 2.06 | 1606.4 | +2.4% | 12.10574 / 12.33780 |

4-GPU full model (TP1 x DP4, MBS 3, GBS 516, seq 8192, 5 iters, median of iters 3-5; peak mem 141.4 GB for all):

| run | job | step s (min-max) | Megatron TF/GPU | corrected TF/GPU | vs cs9 | lm loss iter 1 / 5 |
|---|---|---|---|---|---|---|
| cs9 repeat | 43393 | 36.99 (36.94-37.00) | 1469.4 | 1653.5 | - | 12.56665 / 12.24121 |
| cs10 (Triton RoPE+FP8) | 43392 | 36.18 (36.14-36.19) | 1502.0 | 1690.2 | +2.2% | 12.56691 / 12.23943 |
| cs10 + `NVTE_DPA_FP8DS_REDUCE_AMAX=0` (env) | 43394 | 35.79 (35.78-35.80) | 1518.6 | 1708.8 | +3.3% | 12.56778 / 12.24100 |
| **cs11** (same, via preset `env`) | 43408 | 35.72 (35.71-35.74) | 1521.5 | **1712.1** | **+3.5%** | 12.56778 / 12.24100 |

cs9 repeat matches the original cs9 (43378, 1655.7) within 0.1%. cs11 losses are bit-identical to 43394, so the
preset sets the flag correctly. TE reads `NVTE_DPA_FP8DS_REDUCE_AMAX` at import, before the preset is known, so
`_apply_preset_env` also sets TE's module global `_dpa_fp8ds_reduce_amax`.
REDUCE_AMAX=0 removes the per-layer, per-micro-batch DP all-reduce of the S/dP delayed-scaling amax (see below);
each rank then scales S/dP from its own amax history. Q/K/V/O/dO/dQKV keep current scaling, and loss over 5 iters
stays within 2e-3 of cs9 (random-init noise level; same seed differs at 1e-4 between cs9 and cs10 already).

### Attention backward: what the knobs can and cannot do (`attn_bench.py`, `cudnn_fp8_bwd_engines.py`, 1 B200)
Attention only, S 8192, B 3, H 32, D 128, bidirectional (job 43391), ms per call:

| setting | fwd | bwd | bwd/fwd | bwd kernels |
|---|---|---|---|---|
| FP8 current scaling (cs9 default) | 2.65 | **5.67** | 2.14 | fp8 bprop kernel0 2.85 + kernel1 2.35 |
| NVTE_DPA_FP8_RECIPE=DelayedScaling | 2.57 | 5.78 | 2.25 | same two kernels |
| NVTE_DPA_FP8CS_O_in_F16=0 | 2.74 | 5.66 | 2.06 | same; extra O cast in fwd |
| NVTE_FP8_DPA_BWD=0 (FP8 fwd, BF16 bwd) | 2.87 | 7.04 | 2.45 | one f16 bprop kernel 6.29 |
| NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 | 2.61 | 5.61 | 2.15 | same |
| MXFP8 attention | 2.66 | 6.83 | 2.57 | mxfp8 kernel0 3.47 + kernel1 3.10 |
| BF16 attention | 2.75 | 7.25 | 2.64 | one f16 bprop kernel 7.03 + fp32 dQ convert |

- The FP8 current-scaling backward is already the fastest option; no env knob improves it.
- cuDNN 9.26.1 offers exactly one execution plan for the FP8 SDPA backward at this shape (heuristics A, B, FALLBACK):
  engine 5, TILE_M 3, TILE_N 2, TILE_CGA_M 0, KERNEL_CFG 2, STREAM_K 0, STAGES 2 (job 43395).
- Knob sweep around it (jobs 43396, 43397): only TILE_CGA_M {0,1}, KERNEL_CFG {0,2}, STREAM_K {0,1}, STAGES {1,2}
  build; all 16 combinations land within 5.65-5.82 ms (the heuristic config 5.68, best 5.65 = noise) with
  bit-identical dQ/dK/dV. The plan TE picks is the tuned optimum of the kernel that exists.
- The FP8 backward is two kernels (as in cuDNN's open-source MXFP8 d256 reference: a dK/dV kernel and a dQ kernel),
  versus one kernel with FP32 atomic dQ for BF16. Further gains need a different kernel design, not knobs.
- The bwd/fwd ratio of 2.8 in the GBS 24 training profile (2 micro-batches) overstates the kernel: half of those
  backward passes overlap the DP gradient all-reduce, which a 43-micro-batch step does only once.
- The training profile also shows 64 x 0.2 ms NCCL all-reduces inside _LayerNormLinearBackward plus 68 small ones in
  forward: TE's delayed-scaling amax reduction for the attention S/dP quantizers, run per layer per micro-batch on
  the compute stream (a cross-GPU sync each time). Turning it off (NVTE_DPA_FP8DS_REDUCE_AMAX=0, cs11) gives +1.3%
  over cs10 on 4 GPUs (jobs 43394, 43408).

## Dense MFU whitepaper ("Reproducible MFU optimization techniques", Lambda, Nov 2025) mapped to LLaDA (2026-12-16)

| paper item | LLaDA status |
|---|---|
| 1.1 merged QKV GEMM | in use: MCore's fused linear_qkv; cs9 also fuses the QKV split + RoPE (+0.4%), cs10 the RoPE + FP8 cast (+2.2%) |
| 1.2 fused optimizer kernels | in use: TE FusedAdam inside Megatron's distributed optimizer |
| 1.3 torch.compile (model + loss) | equivalent in use: TE fused kernels (RoPE, SwiGLU via op fuser, fused CE, norm+GEMM); torch.compile not used by Megatron |
| 2 / 2.4 / 2.5 / 2.6 no AC, no TP/CP/PP, max DP | in use: TP1 x DP4, no recompute (p1-p3: TP4 -> TP1 +~45%) |
| 2.1 main weights in bf16 | tried (llada-v1-bf16-optimizer): bf16 params unsupported in FusedAdam path; bf16 Adam moments -0.1% |
| 2.2 optimizer in backward | nothing to recover: no step-boundary overhead (below) |
| 2.3 bf16 gradient reduction | in use (p6, +0.6%) |
| 2.7 HSDP | not applicable (single node) |
| 3.1 FSDP prefetching | Megatron DDP + distributed optimizer with overlapped param all-gather (p3); FSDP no-reshard / deeper prefetch tried: -2.3% |
| 3.2 pinned memory / data loader | nothing to gain: data loading < 0.1 s of a 35.7 s step |
| 3.3 first-layer prefetch, 3.4 FP8 scale precompute during backward | nothing to recover: doubling GBS (43 -> 86 micro-batches, job 43451) gives 71.77 s vs 2 x 35.68 s (43449), 1704.1 vs 1713.9 TF/GPU; the per-step fixed cost (optimizer, FP8 param cast, first all-gather, last reduce-scatter) is within noise of zero |
| 4.1 CPU affinity | tried (cs12, branch llada-v1-cpu-affinity, local): ranks pinned to their GPU's NUMA node within the 48-CPU allocation (2 ranks per 24 CPUs) -> 1702.3 vs 1713.9 (-0.7%, job 43450), losses identical. Dropped |
| 4.2 vboost | not possible: `nvidia-smi boost-slider --vboost` needs admin (Insufficient Permissions); current value 0. ~1% per the paper; needs a cluster admin and would apply to every job on the node |
| 4.3 CPU turbo | BIOS setting, out of scope |
| checklist 3: raise batch size while memory allows | done: MBS 3 (141 GB); MBS 4 (172 GB) ties (cs8 1648.5 vs cs7 1649.7) |

cs11 rerun (job 43449): 1713.9 corrected TF/GPU (1712.1 in 43408), loss bit-identical.

## llada-v1-masked-logits (2026-12-16) - vocabulary projection + CE only at masked positions (cs13)
MDLMStep(masked_logits_only=True) passes GPTModel an `output_processor`: the final hidden states are gathered at
the masked positions before the (BF16) output layer, CE runs on those rows, and the per-token CE is scattered back
into a zero [b, s] grid, so `_mdlm_loss` is unchanged. Unmasked positions have loss weight 0, so loss and gradients
are the same as computing all logits. MCore untouched (the hook is part of GPTModel.forward).

FLOP accounting: the skipped logits are no longer performed, so `dllm_flops.py --masked-logits` (applied by the
launcher to presets named *masked_logits*) counts the LM head for the logged masked fraction of tokens only
(mean 0.505 -> 0.9734 x the full-logit count). Reporting the full-logit count for cs13 would inflate TF/GPU
(1764.7); tokens/s is the like-for-like speed metric.

| run | job | step s (min-max) | data tok/s/GPU | corrected TF/GPU | peak mem GB | lm loss iter 1 / 3 / 5 |
|---|---|---|---|---|---|---|
| cs11 (all logits) | 43449 | 35.68 (35.65-35.73) | 29,616 | 1713.9 | 141.4 | 12.56778 / 12.50484 / 12.24100 |
| **cs13** (masked logits) | 43452 | 34.65 (34.57-34.74) | **30,496 (+3.0%)** | **1717.8** (masked-logit count) | 140.3 | 12.56778 / 12.50484 / 12.23963 |

Losses are bit-identical through iteration 3 and within 1.4e-4 after (gradient-sum rounding); grad norms match to
<0.1%. Step time -2.9%: the BF16 LM head (2 x 4096 x 126464 per token per GEMM) and its CE now run on ~50% of tokens.

## llada-v1-fp8-lm-head (2026-12-16) - vocabulary projection in FP8 under per-tensor current scaling (cs14)
MCore builds its TE LM head (`TELMHeadColumnParallelLinear`) only when `is_mxfp8_output_proj_active(config)`, and
`TransformerConfig` rejects `fp8_output_proj` for anything but MXFP8. `_enable_fp8_lm_head()` in
`train_llada_mdlm.py` replaces that check (in `fp8_utils` and `gpt_model`) with "FP8 is on", so the head is a TE
linear running under the configured recipe (here per-tensor current scaling). MCore is not modified. The masked
rows from cs13 are zero-padded to a multiple of 16 for the FP8 GEMM and the padding is sliced off before the CE.

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) | peak alloc GB |
|---|---|---|---|---|---|
| cs13 | 43452 | 34.65 | 30,496 | 1717.8 | 140.3 |
| cs13 rerun (same session as cs14) | 43454 | 34.72 | 30,439 | 1714.7 | |
| **cs14 = cs13 + FP8 LM head** | 43453 | **34.14** | **30,955** | **1743.7** | 144.6 |

+1.5-1.7% tok/s. Losses match cs13 to within 2.4e-3 at iteration 1 (12.5654 vs 12.5678) and 7e-4 by iteration 5
(12.2389 vs 12.2396), the size of difference FP8 logits give; grad norms within 0.4%. `dllm_flops.py` now applies
the masked-logit count whenever the log says `masked_logits_only=True`, whatever the preset is called.

### Tried on top of cs14, not adopted (local branch llada-v1-last-layer-compact, 97b04ab5c)
8 iterations, median of iterations 5-8, same session.

| run | job | GBS | step s | data tok/s/GPU | TF/GPU (performed FLOPs) | peak alloc GB |
|---|---|---|---|---|---|---|
| cs14 rerun | 43458 | 516 | 34.20 | 30,898 | 1740.3 | 144.6 |
| cs15 = cs14 + final-layer compaction | 43457 | 516 | 34.76 | 30,401 (-1.6%) | 1691.0 | 144.4 |
| cs16 = cs14 at MBS 4 | 43459 | 512 | 33.85 | 30,977 (+0.3%) | 1744.3 | 176.2 |

- cs15: the last layer runs queries, attention output, O-proj, MLP and final norm only at masked tokens (K/V
  full-length, per-sample rectangular attention, cuDNN FP8 fused backend confirmed). Sound and loss-identical
  (<=1e-3), removes 1.24% of FLOPs, but the per-micro-batch host sync, 3 per-sample attention calls with separate
  K/V quantization and the BF16 RoPE path in that layer cost ~1 s/step against ~0.4 s saved.
- cs16: MBS 4 is within run-to-run spread of MBS 3 (as cs8 vs cs7 was) and leaves 2 GB of headroom. Activation
  recompute is already off everywhere, so the free HBM at MBS 3 has no recompute to buy back.

## llada-v1-fa4-fp8-bwd (2026-12-16) - single-pass FP8 attention backward (cs18)
TE's FP8 attention backward is cuDNN's two-kernel bprop: a dK/dV kernel and a dQ kernel, each recomputing S = QK^T,
P and dP (5.34 ms at S 8192, B 3, H 32, D 128). FlashAttention 4's SM100 backward is single-pass (P once, dQ
accumulated in fp32) but BF16 only (6.3-6.4 ms). `fa4_fp8_bwd.patch` makes it FP8, `fa4_fp8_bwd.py` puts it under
TE for our case, `setup_fa4_fp8_bwd.sh <dir>` builds the patched flash_attn from the container (run with
`EXTRA_PYTHONPATH=<dir>`).

- Q/K/V (E4M3 Float8Tensors from rope_fp8) and dO (quantized here to E4M3, current scaling) feed all five GEMMs in
  FP8; P and dS are converted to E4M3 in-kernel; dQ/dK/dV come out in BF16 (TE's bf16_backward contract).
- Scales: P x 2^8 through lse_log2 (P <= 1); dS x c folded into the existing dP - dPsum op (dP*ds_scale - dPsum*c/2^8)
  with c = 224 / amax(dS) from the previous call on the same layer (in-kernel amax, one atomic max per warp); dK/dV
  descales in the TMA epilogue, dQ descale in the dQ postprocess. All scales are a device float32[8] (no host sync).
  E4M3 conversion saturates, so a stale scale costs precision, not NaNs (4x over-scaled dS: 6.9% vs 6.8% error).
- Fixes needed for 8-bit operands: P/dS TMEM store repetition, sK/sV smem sized for the BF16 dK/dV epilogue staging,
  and a 64-byte swizzle for FP8 dS in 2-CTA mode (the dS half-exchange between the CTA pair assumes contiguous
  64-column halves; 8-bit SW128 interleaves them -> NaN dQ).
- The forward stays cuDNN's FP8 kernel; its softmax Stats are the LSE FA4's backward takes.

Where FA4's BF16 backward spends time (probe jobs 43463-43466): 6.46 ms as shipped, 6.33 without exp2, 6.04 without
the dQ fp32 reduce-add, 5.78 without both, so it is GEMM/pipeline bound and FP8 GEMMs pay off.

Attention only, TE DotProductAttention, 1 B200 (`test_fa4_fp8_bwd.py`, jobs 43477/43478; QK gain scales q, k up for
peaked attention):

| QK gain | fwd+bwd TE cuDNN FP8 | fwd+bwd cuDNN fwd + FA4 FP8 bwd | dQ/dK/dV error vs BF16: cuDNN FP8 | FA4 FP8 |
|---|---|---|---|---|
| 1 | 8.02 ms | 7.70 ms (-4.1%) | 9.8 / 9.4 / 7.1% | 7.2 / 6.6 / 5.4% |
| 3 | 7.80 ms | 7.57 ms (-3.0%) | 24.1 / 24.0 / 14.8% | 24.2 / 24.1 / 14.1% |

4x B200, GBS 516, 8 iterations, median of iterations 5-8, same session:

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) | peak alloc GB |
|---|---|---|---|---|---|
| cs14 rerun | 43481 | 34.18 | 30,915 | 1741.2 | 144.6 |
| **cs18 = cs14 + FA4 FP8 backward** | 43480 | **33.62** | **31,432 (+1.7%)** | **1770.4** | 144.6 |

Losses match cs14 within 6.6e-4 over 8 iterations, grad norms within 0.3%. Open items: each layer's first backward
uses an initial amax(dS) of 1.0; dO amax + cast are two passes (~0.15 ms/call) that could fold into the dPsum
preprocess; the FP8 kernel still uses the BF16 tile/stage configuration (FP8 halves smem per stage).

### Profile of cs18 (job 43482, GBS 48 = 4 micro-batches/rank, rank 0, one step = 3,366 ms, `profile_summary.py`)
| group | ms | % of step | notes |
|---|---|---|---|
| GEMMs (all FP8, incl. LM head) | 1,404 | 41.7% | forward (TN) ~452, dgrad (NN) ~506, wgrad (NT) ~439; ~3.0 PFLOP/s = 68% of FP8 dense peak |
| attention backward, FA4 FP8 main kernel | 747 | 22.2% | 5.84 ms/call (4.65 ms on an idle single GPU: clocks under full load); largest single kernel |
| attention forward, cuDNN FP8 | 275 | 8.2% | 2.15 ms/call |
| attention bwd pre/post (dPsum, dQ convert) | 37 | 1.1% | |
| FP8 casts / amax (TE quantize, SwiGLU+cast, RoPE+FP8) | 362 | 10.8% | gated SwiGLU cast 140, 1D casts 116, amax 48, RoPE amax+cast 38 |
| RoPE backward | 65 | 1.9% | |
| RMSNorm fwd+bwd | 59 | 1.8% | |
| torch elementwise / reduce | 63 | 1.9% | MDLM masking, FA4 scale vectors, grad bookkeeping |
| memory ops, optimizer, CE, other | 55 | 1.6% | Adam 14 (4-micro-batch window over-weights per-step work) |
| GPU idle on the compute stream | 300 | 8.9% | launch gaps + host syncs (masked-logit gather) + step boundary |

Attention is 31.5% of the step for 23% of the FLOPs (1.2 PFLOP/s, 27% of FP8 peak) while GEMMs run at 68%.

## llada-v1-fp8-cast-fuse (2026-12-16) - delayed scaling for the linears, attention stays current scaling (cs20/cs21)
Per-tensor current scaling runs an amax pass before every cast (TE amax kernel + compute-scale + cast; RMSNorm and
dSwiGLU write BF16 first). TE DelayedScaling casts with the scale from the amax history and records the new amax
in the same kernel, so those passes go away: RMSNorm and dSwiGLU write FP8 directly. cs20 runs the model under
Bridge's `bf16_with_fp8_delayed_scaling_mixed` (HYBRID, history 1024, max) and keeps attention (rope_fp8 + FP8 DPA
+ FA4 FP8 backward) on current scaling through a nested Float8CurrentScaling autocast around the RoPE+quantize
function and TE DotProductAttention (`attn_cs_nested.py`). linear_qkv/linear_proj follow the outer delayed recipe,
which also keeps their FP8 parameters consistent. Activation/grad amaxes are rank-local (`tp_only_amax_red`, TP 1);
FP8 weights still reduce amax over DP when cast from the master weights. cs21 = cs20 with a 16-step amax history.

4x B200, GBS 516, 30 iterations, median of iterations 5-30, same session:

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) | loss at iter 10 / 20 / 30 |
|---|---|---|---|---|---|
| cs18 rerun | 43498 | 33.61 | 31,441 | 1770.7 | 11.6609 / 11.2194 / 11.1013 |
| cs20 = cs18 + delayed scaling (history 1024) | 43499 | 32.23 | 32,787 (+4.3%) | 1846.6 | 11.7432 / 11.2432 / 11.1084 |
| **cs21 = cs20, amax history 16** | 43500 | **32.35** | **32,662 (+3.9%)** | **1839.6** | 11.7401 / 11.2362 / **11.1000** |

8-iteration pair earlier in the session: cs18 43486 33.66 s / 31,399 vs cs20 43491 32.44 s / 32,579 (+3.8%).

Convergence: delayed scaling starts with unit scales, so the first gradients are quantized before any amax is
recorded (iteration-1 grad norm 30.7 vs 32.0 for the same weights and data) and both delayed runs trail cs18 by
about one iteration early on. With history 1024 the gap is 0.082 at iteration 10, 0.024 at 20 and 0.007 at 30.
With history 16 it is 0.079 / 0.017 / -0.001: cs21 is back on cs18's loss curve by iteration 27.

Steady micro-batch (backward of micro-batch 1 + forward of 2, rank 0; cs18 job 43482 vs cs20 job 43494, GBS 48):

| group | cs18 ms | % | cs20 ms | % |
|---|---|---|---|---|
| GEMMs | 348.2 | 45.9 | 346.2 | 48.0 |
| FA4 FP8 bwd main / pre+post | 186.4 / 9.2 | 24.6 / 1.2 | 185.3 / 9.2 | 25.7 / 1.3 |
| attention fwd (cuDNN FP8) | 72.0 | 9.5 | 72.9 | 10.1 |
| FP8 casts / amax | 87.4 | 11.5 | 61.1 | 8.5 |
| RoPE bwd | 16.4 | 2.2 | 16.4 | 2.3 |
| RMSNorm | 15.0 | 2.0 | 8.1 | 1.1 |
| torch elementwise | 15.4 | 2.0 | 15.2 | 2.1 |
| other | 3.7 | 0.5 | 3.6 | 0.5 |
| idle | 5.7 | 0.7 | 4.6 | 0.6 |
| micro-batch | 758.7 | | 722.0 (-4.8%) | |

Gone under delayed scaling: the dSwiGLU amax + cast pair (122 + 260 us per layer per micro-batch), 3 of 7
hidden-size casts and 4 of 5 amax passes per layer; the SwiGLU/dSwiGLU gated cast drops 548 -> 467 us.
Profile caveat: the profiled step 3 at GBS 48 still grows the caching allocator (one aten::empty in the logits'
SliceBackward0 blocks the CPU 0.15 s in cs18 and 1.6 s in cs20), so whole-step idle there (8.9% / 42%) is a
start-up artifact. The full GBS-516 run has 0 allocator retries (job 43486, `DLLM_ALLOC_STATS=1` on
llada-v1-idle-alloc), and steady micro-batches are under 1% idle.

Tried in the same round, not adopted (local branches):
- llada-v1-fa4-bwd-tune (cs19): FA4 FP8 bwd with a 2-stage dO pipeline is 4.835 vs 5.01 ms on one idle GPU, but
  33.64 vs 33.66 s in training (job 43488). The GPUs run power-capped (DCGM: ~985 W peaks, power slowdown flagged),
  so better overlap inside one kernel does not shorten the step; removing bytes/ops does.
- llada-v1-attn-fwd: FA4 FP8 forward sweep (ex2 emulation frequency, 2-CTA, registers): best 1.90 ms, the same as
  cuDNN's FP8 forward kernel (1.85-1.98 ms).

## llada-v1-swiglu-fp8 (2026-12-16) - Triton SwiGLU / dSwiGLU fused with the FP8 delayed-scaling cast (cs22)
Under cs21 the op-fuser MLP's activation is TE's cast_fp8_gated_kernel: 380 us forward / 517 us backward per layer
per micro-batch in training (3.9 / 4.6 TB/s for 1.5 / 2.4 GB). `swiglu_fp8.py` swaps SwiGLU's `tex.swiglu` /
`tex.dswiglu` for Triton kernels doing the same fp32 math and the same delayed-scaling cast (scale from the
quantizer, saturate, one atomic amax per program, scale_inv = 1/scale), only for Float8Quantizer outputs.
`test_swiglu_fp8.py` (job 43506, 1 B200, M 24576, F 12288): FP8 bytes, amax and scale_inv identical to TE;
forward 228 vs 324 us (6.6 TB/s), backward 380 vs 420 us (6.4 TB/s) at BLOCK_M 8, BLOCK_N 1024, 8 warps.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating order in one session:

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) |
|---|---|---|---|---|
| cs21 | 43508 | 32.47 | 32,548 | 1833.4 |
| cs22 = cs21 + Triton SwiGLU | 43509 | 32.24 | 32,777 | 1846.3 |
| cs21 | 43510 | 32.48 | 32,532 | 1832.4 |
| **cs22** | 43511 | **32.23** | **32,785 (+0.7%)** | **1846.8** |

Losses match cs21 to within run-to-run noise (<= 8e-4 over 10 iterations).

## llada-v1-attn-bwd-energy (2026-12-17) - attention kernels measured by energy; amax(dS) every 8th call (cs23)
Training is power-capped (~1 kW per B200), so a kernel change only helps if it lowers energy. `attn_bwd_energy.py`
runs 1,000 back-to-back calls on one GPU (which also sits at the cap) and reads NVML's energy counter;
`probe_runner.py` repeats it per patched-FA4 copy (job 43515, 43517; FP8 bwd, B 3, S 8192, H 32, D 128):

| FA4 FP8 backward variant | ms/call | J/call | TFLOP/J |
|---|---|---|---|
| as in cs22 | 5.59 | 5.55 | 1.48 |
| probe: no exp2 | 4.99 | 4.98 (-10.6%) | 1.66 |
| probe: no dQ fp32 reduce-add | 5.17 | 5.11 (-8.2%) | 1.61 |
| probe: neither | 4.51 | 4.46 (-19.8%) | 1.85 |
| no amax(dS) scan (real option, same numerics) | 5.475 | 5.44 (-2.1%) | 1.52 |
| FP8 GEMM 24576x4096x12288, for reference | | | 2.79 |

- cs23: the kernel gets a compile-time `fp8_ds_amax` switch (fa4_fp8_bwd.patch, `_flash_attn_bwd(fp8_ds_amax=...)`);
  `FA4_DS_AMAX_EVERY=8` scans amax(dS) on 1 of 8 calls per layer and reuses it in between (the delayed dS scale
  keeps 2x headroom; dQ/dK/dV errors unchanged).
- Tried, dropped: exp2 in f16x2 with a direct f16x2 -> e4m3x2 convert for P. The kernel needs P in fp32 again for
  dS = P (dP - dPsum), so it would have to unpack anyway; as written it was slower (5.69 ms) and wrong for dS.
- Forward under the cap (`attn_fwd_energy.py`, job 43522): TE/cuDNN FP8 1.92 ms, 1.87-1.89 J; FA4 FP8 (1-CTA)
  1.91 ms, 1.86-1.89 J (2-CTA 2.09 ms). Same energy, no reason to swap.
- What is left in the backward is the single-pass algorithm itself (exp, dQ reduce-add, TMEM/smem traffic around
  five GEMMs); the dQ reduce-add is already halved by the 2-CTA pairing.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating order, kernel build fp8bwd_v3 for both:

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) |
|---|---|---|---|---|
| cs22 | 43518 | 32.19 | 32,831 | 1849.3 |
| cs23 = cs22 + amax(dS) every 8th call | 43519 | 32.05 | 32,969 | 1857.1 |
| cs22 | 43520 | 32.23 | 32,791 | 1847.0 |
| **cs23** | 43521 | **32.02** | **33,002 (+0.5%)** | **1858.9** |

Losses match cs22 to within run-to-run noise (<= 1.5e-3 over 10 iterations).

## llada-v1-rope-bwd-fp8 (2026-12-18) - RoPE backward fused with linear_qkv's FP8 grad cast (cs33)

TE's `fused_qkv_rope_backward` writes a bf16 dQKV that linear_qkv's backward then reads again to cast to FP8.
`rope_bwd_fp8.py` does both in one persistent Triton kernel: reads dQ/dK/dV once, applies the inverse rotation in
fp32 and rounds to bf16 where TE writes its bf16 dQKV, then writes FP8 E5M2 with linear_qkv's own delayed-scaling
grad quantizer (amax recorded in the same kernel). TE's `grad_output_preprocess` skips quantization for an
already-quantized gradient. `rope_fp8.py` gains two hooks (forward ctx object, backward override); without the
preset it is unchanged.

`test_rope_bwd_fp8.py` (1 B200, job 43855): FP8 bytes, amax and scale_inv identical to TE's RoPE backward + cast
(0 bytes differ); TE LayerNormLinear -> RoPE -> FP8 attention end to end: input, weight and norm-weight gradients
bitwise identical with and without the fused path. ~625 us -> 170 us per layer. 4-layer training profile: TE's
RoPE backward kernel gone, FP8 cast kernels per micro-batch window 21 -> 17.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating order:

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) |
|---|---|---|---|---|
| cs23 | 43859 | 32.00 | 33,025 | 1860.3 |
| cs33 = cs23 + fused RoPE backward / dQKV cast | 43860 | 31.49 | 33,555 | 1890.1 |
| cs23 | 43861 | 31.99 | 33,033 | 1860.7 |
| **cs33** | 43862 | **31.45** | **33,599 (+1.6%)** | **1892.6** |

Losses match cs23 (iteration 10, cs23 vs cs33: 11.8063 vs 11.8064 and 11.8069 vs 11.8069).

Not adopted (local branch llada-v1-residual-bwd-add, cs34): fusing the residual-stream gradient add into the
RMSNorm backward with TE's op fuser (MakeExtraOutput -> BackwardAddRMSNorm, linear_qkv rebuilt as TE ops). The
4-layer profile removes 0.68 ms of adds per micro-batch, but `rmsnorm_bwd_add` costs 0.62 ms more than
`rmsnorm_bwd`, so the net is ~0.

## llada-v1-lm-head-cs (2026-12-18) - LM head on per-tensor current scaling (cs35)

The LM head's dlogits carry MDLM's 1/t loss weight, so they jump by up to 100x between micro-batches and saturate
under delayed scaling. cs35 runs only the output layer under a nested `Float8CurrentScaling` autocast
(`LLADA_LM_HEAD_RECIPE=current`); the 32 transformer layers stay on delayed scaling.

Gradient fidelity vs a BF16 reference (`fidelity.py`, job 43850, 48 C4-validation micro-batches of 8192 tokens;
two BF16 runs with different mask samples differ by rel 0.92):

| run | all-param grad rel err | cos | LM head grad rel | layers 27-31 rel |
|---|---|---|---|---|
| cs23 | 0.867 | 0.62 | 1.23 | 0.68 |
| cs32 = cs23 + LM head current scaling | **0.764** | **0.71** | **0.87** | **0.54** |

Forward activations of all 32 layers are bitwise identical to cs23; only the head changes.

Speed, 4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating order:

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) |
|---|---|---|---|---|
| cs33 | 43863 | 31.41 | 33,642 | 1895.0 |
| cs35 = cs33 + LM head current scaling | 43864 | 31.34 | 33,716 | 1899.2 |
| cs33 | 43865 | 31.35 | 33,705 | 1898.6 |
| cs35 | 43866 | 31.38 | 33,674 | 1896.8 |

No speed cost (within noise). Iteration-10 losses 11.806-11.808 for both.

Not adopted (local, cs36): delayed scaling for the attention QKV cast fused into the RoPE forward. 13% of calls
saturate (max amax/scale-source ratio 1.19) for ~0.1% speed.

## llada-v1-fc1-swiglu (2026-12-19) - fc1 GEMM with SwiGLU + FP8 cast in its epilogue (cs37)

cs35 runs fc1 as a cuBLAS FP8 GEMM writing bf16 h [M, 2F], then a Triton kernel re-reads h for
y = silu(gate) * up and its FP8 cast. `fc1_swiglu_quack.py` does both in one quack (CuTe-DSL, SM100) GEMM: the
epilogue writes h (bf16, needed by the backward), y as FP8 with fc2's delayed scale, and per-row amax partials.
quack pairs gate/up in adjacent accumulator columns, so h is stored interleaved (gate_j, up_j); the dSwiGLU backward
(`swiglu_fp8.dswiglu_interleaved`) reads it as 32-bit (gate, up) words and writes the usual [gate | up] FP8
gradient, so fc1's backward and the weight layout are unchanged. TE op-fuser forward fusion
(`fc1_swiglu_fp8.py`). A Triton version of the fused GEMM was 1.3x slower than cuBLAS on the plain GEMM and was
dropped; quack's plain FP8 GEMM matches cuBLAS (1,576 vs 1,573 us, bitwise equal).

Checks (1 B200): h bitwise equal to cuBLAS; 97.8% of FP8 y bytes equal to cuBLAS + `swiglu_fwd`, the rest one code
apart (SwiGLU from the fp32 accumulator instead of bf16-rounded h); dequantized y error vs fp32 2.66e-2 (cs35
2.64e-2); saturation clean (no NaN). Interleaved dSwiGLU: bytes and amax equal to `dswiglu`, 380 vs 382 us. TE
op-fuser MLP (job 44018): dx, dW1, dgamma bitwise equal to unfused; y and dW2 differ by 1.4e-2 relative (FP8 y one
code apart / slightly different amax; fused-vs-fused 0.97e-2). Training profile (1 GPU, 4 layers): fc1 + SwiGLU
forward ~1,790 -> ~1,600 us per layer per micro-batch.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating order:

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) |
|---|---|---|---|---|
| cs35 | 44026 | 31.58 | 33,464 | 1885.0 |
| cs37 = cs35 + fused fc1/SwiGLU (quack default config) | 44027 | 31.44 | 33,617 | 1893.6 |
| cs38 = cs37 with 256x256 tiles, cluster 2x1 | 44028 | 31.50 | 33,548 | 1889.7 |
| cs35 | 44029 | 31.49 | 33,563 | 1890.6 |
| **cs37** | 44030 | **31.29** | **33,768 (+0.6%)** | **1902.1** |
| cs38 | 44031 | 31.38 | 33,681 | 1897.2 |

cs37 vs the adjacent cs35: -0.44% and -0.64% step time (mean +0.5% tok/s). cs38 is between the two in both
rounds. Iteration-10 losses 11.8076-11.8084 for all three.

## llada-v1-fc2-dswiglu (2026-12-19) - fc2 dgrad GEMM with dSwiGLU + FP8 cast in its epilogue (cs39)

The backward counterpart of cs37. cs37's backward runs fc2's dgrad as a cuBLAS FP8 GEMM writing bf16 dy [M, F],
then a Triton kernel re-reads dy and the saved h for dSwiGLU and the E5M2 cast of the [gate | up] gradient.
`fc2_dswiglu_quack.py` does both in one quack GEMM: the epilogue takes the fp32 accumulator (dO_fp8 x W2_fp8), reads
the interleaved h as 32-bit (gate, up) words, and writes dgate / dup as FP8 with fc1's delayed grad scale plus
per-row amax partials, so dy is never stored. quack's SM100 GEMM refuses mixed FP8 inputs (E5M2 grad x E4M3
weight); `quack_mixed_fp8.py` relaxes that check to equal element widths at import time (the MMA supports the mix).
TE op-fuser backward fusion of SwiGLU + fc2 BasicLinear (`fc2_dswiglu_fp8.py`); fc2's wgrad is unchanged
(`BasicLinear.backward_compute`), and anything that does not match (no FP8, TP, other quantizers) falls back to the
basic ops.

Checks (1 B200, job 44090): mixed E5M2 x E4M3 works for W2 in either layout; 99.19% of the FP8 gradient bytes equal
to cuBLAS + `dswiglu`, the rest one code apart (dSwiGLU from the fp32 accumulator instead of bf16-rounded dy);
dequantized error vs fp32 5.273e-2 (stock 5.276e-2); saturation clean. Kernel time 934 us vs 1,448 us for cuBLAS
dgrad + `dswiglu` (cuBLAS dgrad alone 948 us). TE op-fuser MLP (job 44095): fused path taken, no fallbacks; outputs
within 1.4-1.6% relative of unfused (cs37 alone 1.39e-2); MLP forward + backward 8,493 vs 9,019 us (cs37) and
9,085 us (unfused).

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating order:

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) |
|---|---|---|---|---|
| cs37 | 44096 | 31.37 | 33,691 | 1897.8 |
| cs39 = cs37 + fused fc2 dgrad/dSwiGLU | 44097 | 30.98 | 34,108 | 1921.3 |
| cs37 | 44098 | 31.35 | 33,714 | 1899.0 |
| **cs39** | 44099 | **30.95** | **34,145 (+1.3%)** | **1923.3** |

cs39 vs the adjacent cs37: +1.24% and +1.28% tok/s. Iteration-10 losses 11.8070-11.8084 for both (cs37 repeats
differ by 6e-4 among themselves).

Not adopted (test-only, `LLADA_FC1_EXACT=1` / `LLADA_FC2_DSWIGLU_EXACT=1`): "exact" epilogues that round the
accumulator to bf16 and use Triton's PTX for silu / sigmoid, so the FP8 outputs are bitwise equal to the unfused
path (job 44095: y, dx, dW1, dW2, dgamma bitwise equal). The rounding needs inline PTX, which disables quack's
epilogue vectorizer: the backward kernel takes 3,190 us (2.2x the unfused path), MLP forward + backward 10,281 us.
The one-code differences of the fast epilogues are within FP8 noise, so they are kept.

## llada-v1-lmhead-pad-ce + llada-v1-embed-fast (2026-12-19) - redundant per-micro-batch work around the LM head and the embedding (cs41-cs43)

A profile of cs37 (job 44024) showed work whose result is discarded or rewritten. Same math in each case; only
how a tensor is produced or written changes.

- cs41 (`masked_logits_pad_ce`, llada-v1-lmhead-pad-ce): the masked-logits LM head pads the gathered rows to a
  multiple of 16 for the FP8 GEMM and then sliced the logits [n + pad, V] back to n rows, whose backward zero-fills
  a 3 GB gradient (~0.5 ms per micro-batch). The labels are now padded instead and the per-token CE [n + pad] is
  sliced, so no logits-sized copy or fill remains.
- cs42 (`embed_ids_t`, llada-v1-embed-fast): Megatron's embedding looks up [b, s] ids and transposes the
  [b, s, h] output to [s, b, h] (a copy forward and backward, 0.25 + 0.29 ms). Transposing the ids (int64, 98 KB)
  before the lookup gives the same [s, b, h] tensor directly.
- cs43 (`embed_sparse_wgrad`): Megatron's fused embedding wgrad covers 3,073-8,192 tokens per call; at 24,576
  tokens it falls back to `embedding_dense_backward` (a dense [V, h] fp32 gradient) plus `main_grad.add_` over
  all 126,464 rows, ~2.3 ms per micro-batch. `embed_fast.install_sparse_wgrad` adds the gradient rows of the
  tokens present straight into main_grad: a Triton atomic row scatter-add, with the [MASK] row (about half the
  tokens) done as one (ids == MASK) x grad GEMV to avoid atomic contention. It is a different way of writing the
  same dense gradient: rows of tokens absent from the batch get zero in both. The model, optimizer (dense
  AdamW on every row) and FLOP count are unchanged (the embedding is not counted).

Checks: unit test (job 44100) rel err vs fp64 1.17e-3 (dense path 1.23e-3), untouched rows unchanged, 126 vs
3,201 us (fp32 main_grad) and 90 vs 1,989 us (bf16). 1-GPU 4-layer smokes (jobs 44101-44104): iterations 1-2
losses identical to cs39 for cs41/cs42/cs43, later ones within 1e-3; profiles show the fill (cs41), both
transpose copies (cs42) and the dense embedding backward (cs43) gone, 4.4 ms less per 2 micro-batches in total.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating order (cs41 and cs42 are each too small to
separate from noise on their own and were measured as part of cs43):

| run | job | step s | data tok/s/GPU | TF/GPU (masked-logit count) |
|---|---|---|---|---|
| cs39 | 44106 | 30.97 | 34,123 | 1922.1 |
| cs43 = cs39 + cs41 + cs42 + sparse embedding wgrad | 44107 | 30.85 | 34,253 | 1929.4 |
| cs39 | 44109 | 31.00 | 34,089 | 1920.2 |
| **cs43** | 44110 | **30.84** | **34,261 (+0.5%)** | **1929.9** |

cs43 vs the adjacent cs39: +0.38% and +0.50% tok/s. Iteration-10 losses 11.8076-11.8084 for both.

## llada-v1-last-layer-masked (2026-12-19) - last layer's MLP, final norm and LM head on masked rows only (cs44)

The MDLM loss reads the final hidden states only at masked positions (cs13), and nothing else reads the last
layer's output, so from the last layer's MLP on the unmasked rows (~50%) are dead work. `last_layer_masked.py`
hooks the last TransformerLayer's `_forward_mlp`: it gathers the masked rows of the post-attention hidden states
(zero-padded to a multiple of 16 for the FP8 GEMMs), runs the MLP + residual, final norm and LM head on them, and
the CE reads them without another gather. The last layer's attention still runs on every position. Gradients of
unmasked rows into the last layer's MLP are zero before and after, so the loss and every gradient are the same
computation; the run only skips FLOPs whose results were discarded. This is not model sparsity: every weight
is used and updated as before.

Unlike cs15 (above, not adopted) it leaves attention alone, so there are no per-sample attention calls or extra
K/V quantization, and the one host sync per micro-batch (the boolean gather) is the one the masked-logits path
already had, moved earlier.

`dllm_flops.py` counts the last layer's MLP at the masked fraction when the log says `masked_last_layer=True`
(performed FLOPs only), so cs44's TF/GPU is slightly below cs43's while its tokens/s is higher; tokens/s is the
comparable number here. 1-GPU 4-layer smoke (job 44105): iteration-1 loss 12.29007 vs 12.29010, 12,096 of 24,576
positions gathered, ~7 ms less per micro-batch than cs43 in the profile.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating with the cs39 / cs43 runs above:

| run | job | step s | data tok/s/GPU | TF/GPU (performed FLOPs) |
|---|---|---|---|---|
| cs43 | 44107 | 30.85 | 34,253 | 1929.4 |
| **cs44 = cs43 + masked-row last-layer MLP** | 44108 | **30.65** | **34,478 (+0.7%)** | 1926.6 |
| cs43 | 44110 | 30.84 | 34,261 | 1929.9 |
| cs44 | 44111 | 30.66 | 34,467 | 1926.0 |

cs44 vs the adjacent cs43: +0.65% and +0.60% tok/s. Iteration-10 losses 11.8084-11.8087 (cs43 11.8076-11.8084).

## llada-v1-last-layer-attn-masked (2026-12-19) - last layer's attention queries, O-proj and residual on masked rows only (cs45)

cs44 leaves the last layer's attention on every position, but after cs44 only the masked rows of its output are
read. Keys and values still come from every position, while queries, O-proj and the attention residual are only
needed on the masked rows. `last_layer_attn_masked.py` hooks the last layer's `_forward_attention`:
- The fused RoPE + FP8 QKV kernel (`rope_fp8.py`) reorders Q in place inside the shared FP8 QKV buffer, so each
  sample's masked queries come first. The buffer stays one tensor, which TE needs for the sbhd layout.
- Attention runs through TE DPA with `attn_mask_type="padding"`: `cu_seqlens_q` holds each sample's masked count
  and `cu_seqlens_kv` the full length. There is no mask tensor and no extra host sync.
- The FA4 FP8 backward (`fa4_fp8_bwd.py`) now takes the padding case through `seqused_q/k`, and zeroes dQ for the
  unused query rows.
- O rows are gathered back to the cs44 masked-row order, so O-proj, the residual add and cs44's masked MLP / LM
  head run on the masked rows only.

Unmasked queries in the last layer had zero gradient before and after, so this computes the same loss and
gradients. It only skips work whose results were thrown away; every weight is still used and updated.
`dllm_flops.py` counts the last layer's attention and O-proj at the masked fraction (`masked_last_attn=True`),
so TF/GPU drops slightly while tokens/s rises.

Checks:
- Unit test (job 44140): the masked path matches the full-attention path against a BF16 reference: O error
  1.03e-1 and dQKV error 1.25e-1 (FP8) for both. Masked vs full: O 2.2e-3, dQKV 5.8e-3. Attention takes 0.70x
  the time.
- 1-GPU 4-layer smoke (job 44141): iteration-1 loss 12.28994 (cs44 12.29007); iteration-1 grad norm 4.743
  (cs44 4.740).

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating:

| run | job | step s | data tok/s/GPU | TF/GPU (performed FLOPs) |
|---|---|---|---|---|
| cs44 | 44142 | 30.72 | 34,397 | 1922.1 |
| **cs45 = cs44 + masked-row last-layer attention** | 44143 | **30.61** | **34,523 (+0.37%)** | 1920.5 |
| cs44 | 44144 | 30.72 | 34,400 | 1922.2 |
| cs45 | 44145 | 30.55 | 34,595 (+0.57%) | 1924.5 |

cs45 vs the adjacent cs44: +0.37% and +0.57% tok/s (mean +0.47%). Iteration-10 losses 11.8080-11.8083 (cs44
11.8078-11.8086).

## llada-v1-residual-fwd-add (2026-12-19) - residual add folded into the O-proj and fc2 forward GEMMs (cs46)

Each layer adds the residual after O-proj and after fc2 in a separate bandwidth-bound kernel: it reads two
[tokens, 4096] BF16 tensors and writes one. `residual_fwd_add.py` registers a TE op-fuser fusion,
`ForwardLinearAddC`, for BasicLinear + AddExtraInput(in_place=False). The FP8 GEMM is quack's `gemm_add`
(D = alpha*A@B + C), which reads the residual C in its epilogue and writes the sum to a new tensor. The residual
itself is left unchanged, so the next norm's saved input is intact; this is why TE's own in-place fusion could not
be used. Megatron's bias-dropout-add is skipped for those outputs, which is safe because there is no bias and
hidden dropout is 0 (both asserted). The backward is unchanged: AddExtraInput passes grad_output to both inputs.

Checks:
- Microbenchmark (job 44130): error vs FP32 matches cuBLAS GEMM + add (1.49e-3 O-proj, 1.63e-3 fc2), and 99% of
  outputs are bitwise equal. O-proj 279-320 us vs 340-409 us; fc2 797-940 us vs 1,005-1,194 us.
- 1-GPU 4-layer smoke (job 44133): losses within cs44's run-to-run spread; iteration-1 grad norm 4.735 (cs44
  4.740).

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating:

| run | job | step s | data tok/s/GPU | TF/GPU |
|---|---|---|---|---|
| cs44 | 44136 | 30.75 | 34,370 | 1920.6 |
| **cs46 = cs44 + GEMM + residual add** | 44137 | **30.64** | **34,492 (+0.35%)** | **1927.4** |
| cs44 | 44138 | 30.71 | 34,409 | 1922.7 |
| cs46 | 44139 | 30.64 | 34,490 (+0.24%) | 1927.3 |

cs46 vs the adjacent cs44: +0.35% and +0.24% tok/s (mean +0.29%). The FLOP count is unchanged. Iteration-10
losses 11.7994-11.8000 (cs44 11.8080-11.8086). That gap is 0.07% and comes from rounding: the residual add
now rounds once in the GEMM epilogue instead of rounding the GEMM output first. It is inside the spread seen
at earlier iterations (cs46 is higher than cs44 at iterations 8-9): iteration 3 of two cs44 runs differed by 1.2e-2 in the 4-layer smoke.

## llada-v1-attn-masked-resid-add (2026-12-19) - cs45 + cs46 stacked (cs48)

cs48 runs both on top of cs44: the last layer's attention queries, O-proj and residual on the masked rows only
(cs45), and the residual add folded into the O-proj / fc2 forward GEMMs (cs46). Both hook the step after the
core attention, so `residual_fwd_add` installs first. `last_layer_attn_masked`'s `forward_post_core_attn` then
gathers the residual that `residual_fwd_add` stashed into the same masked-row order as the attention output, so
the last layer's masked-row O-proj also adds it in the GEMM epilogue. The bda step skips its own residual gather
when the output already carries the residual.

1-GPU 4-layer smoke (job 44151): iteration-1 loss 12.29204 and grad norm 4.731 (cs44 / cs45 / cs46:
12.290-12.292, 4.735-4.743). The profile has 16 fewer standalone add kernels than cs45 (49 vs 65): the
O-proj and fc2 adds of 4 layers x 2 micro-batches, including the last layer's masked-row O-proj.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, alternating:

| run | job | step s | data tok/s/GPU | TF/GPU (performed FLOPs) |
|---|---|---|---|---|
| cs45 | 44152 | 30.59 | 34,546 | 1921.8 |
| **cs48 = cs45 + GEMM + residual add** | 44153 | **30.45** | **34,701 (+0.45%)** | **1930.4** |
| cs45 | 44154 | 30.60 | 34,540 | 1921.5 |
| cs48 | 44155 | 30.46 | 34,693 (+0.44%) | 1930.0 |

cs48 vs the adjacent cs45: +0.45% and +0.44% tok/s, the sum of cs45's and cs46's separate gains over cs44
(+0.47% and +0.29%, measured in separate A/Bs). Iteration-10 losses 11.7987-11.7990 (cs45 11.8086-11.8087).
That is the same 0.07% shift cs46 showed against cs44, from the one-rounding epilogue add. It does not grow:
cs48 is higher than cs45 at iterations 8-9.

## llada-v1-grad-nan-check (2026-12-19) - gradient NaN/Inf check without per-bucket host syncs (cs50; cs49 reference)

Megatron's `ddp.check_for_nan_in_grad`, which the `ar_to_dlm` recipe turns on and MCore and Bridge's perf
recipes leave off, runs on the last micro-batch of every step. Before each of the ~99 gradient buckets is
reduce-scattered, it computes the bucket's local L2 norm and asks two questions, NaN? and Inf?, each a host sync
(198 per step), while the backward is still being launched. On a hit it raises on the rank that produced the bad
gradient, before the gradient is communicated or any weight changes.

- cs49 turns the check off. This is the speed reference only. In the NaN-injection test (job 44162) the NaN went
  through the reduce-scatter (grad norm: nan), Adam wrote NaN into the weights, and the job only died one step
  later on the loss check. That error has no rank or bucket attribution, and a checkpoint saved in between would
  contain NaN weights.
- cs50 (`grad_nan_check.py`) keeps the same per-bucket NaN/Inf test, OR-ed into a GPU flag instead of synced. It
  reads the flag once, before the optimizer applies the update. Injection test 44163: it stops on the bad step and
  reports the rank and bucket ("no weight was updated"), the same outcome as Megatron's check (44175). The only
  difference: the bad gradient has already passed through the reduce-scatter when the job stops. The rerun / SDC
  and large-grad modes keep Megatron's implementation.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, same session:

| run | jobs | step s | data tok/s/GPU | TF/GPU |
|---|---|---|---|---|
| cs48 | 44176, 44178 | 30.40 / 30.42 | 34,764 / 34,737 | 1933.9 / 1932.4 |
| **cs50 = cs48 + deferred check** | 44165, 44168, 44177 | **30.35-30.41** | **34,824 / 34,754 / 34,793** | **1933.4-1937.3** |
| cs49 = cs48, check off | 44166, 44169 | 30.36 / 30.36 | 34,805 / 34,803 | 1936.2 / 1936.1 |

cs50 vs cs48: +0.12% (mean 34,790 vs 34,751), which matches the ~21 ms per step the profile attributed to the
syncs. cs50 matches cs49 within noise, so deferring the check costs nothing. Iteration-10 losses 11.7987-11.8002
for all three.

## llada-v1-cast-trim (2026-12-20) - dQ from FA4's fp32 accumulator into the RoPE backward, fewer scale launches (cs54)

cs50 profile (job 44426, one micro-batch window, rank 0): besides GEMMs and attention, ~5-6% of the window is format
conversion glue. cs54 removes the parts that can go without changing a single value:

- dQ: FA4's dQ postprocess read the fp32 accumulator and wrote a bf16 dQ (142 us per layer); the RoPE backward
  (`rope_bwd_fp8`, 168 us) read it back. With `return_dq_accum` (fa4_fp8_bwd.patch, now the v5 build) FA4 skips the
  postprocess; `fa4_fp8_bwd.py` returns a zero-byte stand-in for dQ and parks the accumulator for `rope_fp8`'s backward,
  whose kernel reads it directly. The accumulator's in-block order (runs of 4 floats; derived at startup from FA4's
  own postprocess and checked against the formula the kernel hard-codes) is read in 16-byte vectors, consecutive
  sequence rows per program: 193 us vs 142 + 168 (job 44444). It applies the postprocess's exact scale and bf16
  rounding, so the FP8 dQKV bytes and amax are bit-identical (`test_cast_trim.py`, job 44427).
- cs52 is the first version, a per-element gather through the order table: 493 us, slower than unfused (44428).
- FA4 FP8 scale vector: ~12 one-element torch kernels per layer -> one Triton launch, same float32 operation order
  (torch's `scalar / t` is a reciprocal then a multiply), bit-identical over 200 random trials.
- fc1-SwiGLU / fc2-dSwiGLU epilogues: the amax reduce + maximum + reciprocal tail (3 / 5 launches) -> one launch
  (`amax_finalize.py`), bit-identical including NaN propagation.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, same session, FA4 build v5 for all runs (v5 = v3 plus the
opt-in `return_dq_accum`):

| run | jobs | step s | data tok/s/GPU | TF/GPU (performed FLOPs) |
|---|---|---|---|---|
| cs50 | 44429, 44432, 44447 | 30.39 / 30.47 / 30.40 | 34,779 / 34,683 / 34,759 | 1934.8 / 1929.5 / 1933.6 |
| cs52 = cs50 + cast trim, gather version | 44428 | 30.62 | 34,518 | 1920.3 |
| **cs54 = cs52 with the vectorized accumulator read** | 44445, 44448 | **30.25 / 30.24** | **34,940 / 34,948** | **1943.7 / 1944.1** |
| cs55 = cs54 + delayed Q/K/V scaling (numerics change, not adopted) | 44446, 44449 | 30.13 / 30.10 | 35,069 / 35,110 | 1950.9 / 1953.1 |

cs54 vs cs50: +0.59% (mean 34,944 vs 34,740). Losses match cs50 within run-to-run noise (iteration 1 identical,
12.57606; iteration 10 11.7992-11.7998 vs 11.7993-11.7996). Peak reserved memory unchanged (149.25 GB).

cs53 / cs55 (`LLADA_QKV_DELAYED=1`, `rope_fp8._rope_cast_delayed_kernel`): the attention Q/K/V FP8 cast takes its
scale from the layer's amax history and records the new amax in the same kernel, dropping the separate amax pass.
+0.42% over cs54, but the numerics change shows: grad norm is 0.3-1% above cs50 at every iteration (e.g. 17.36 /
17.38 vs 17.20-17.25 at iteration 7) and iteration-1 loss differs (12.57529 vs 12.57606). Iteration-10 loss is within
noise (11.7996). Needs a longer loss comparison before it can count.

## llada-v1-resid-grad-fold / llada-v1-rmsnorm-fwd-fp8 (2026-12-21) - RMSNorm backward with the residual-gradient add, Triton RMSNorm forward -> FP8 (cs58, cs59, cs60)

- cs57 / cs58 (`resid_grad_fold.py`, `rmsnorm_bwd_fused.py`): cs46 folds the forward residual add into the O-proj /
  fc2 GEMMs; in backward that residual gradient was still added to the next norm's dx by a separate 93 us BF16 add.
  `AddExtraInput`'s backward now parks the gradient and a persistent Triton RMSNorm backward (software-pipelined,
  159 us vs TE 112 + add 93, job 44467) adds it in-kernel, in the same order and rounding as before (bf16 dx, then
  fp32 add, bf16). 32-40 of 100M values differ by 1 ULP; dgamma rel 1e-4. cs57 also does the producer GEMM's E5M2
  grad cast in that kernel (2015 of 2048 folds per step); it is no faster than cs58, so cs58 (no cast) is the one used.
- cs59 (`rmsnorm_fwd_fp8.py`): TE's `rmsnorm_fwd` with a Float8Quantizer output -> one persistent Triton kernel
  (norm, amax, saturated cast, rstd): 52 vs 88 us (job 44478); 47 of 100M FP8 bytes differ, amax / scale_inv equal.
- cs60 = cs58 + cs59.
- cs56 (amax of dO inside FA4's backward preprocess, `LLADA_DO_AMAX_PRE=1`, FA4 build v6): bit-exact, 84.7 -> 44.4 us
  in isolation, but neutral end to end (34,883 / 34,806 vs 34,868 / 34,839); not kept.

4x B200, GBS 516, 10 iterations, median of iterations 5-10, cs54 run alongside each batch:

| run | jobs | step s | data tok/s/GPU | TF/GPU (performed FLOPs) |
|---|---|---|---|---|
| cs54 | 44471, 44474, 44482, 44506, 44508 | 30.36 / 30.30 / 30.25 / 30.22 / 30.28 | 34,803 / 34,871 / 34,932 / 34,964 / 34,905 | 1936.1 / 1939.9 / 1943.3 / 1945.0 / 1941.8 |
| cs57 = cs54 + fold with cast | 44472, 44475 | 30.15 / 30.17 | 35,049 / 35,032 | 1949.8 / 1948.9 |
| cs58 = cs54 + fold | 44473, 44476 | 30.15 / 30.12 | 35,054 / 35,083 | 1950.1 / 1951.7 |
| cs59 = cs54 + Triton norm forward | 44481, 44483 | 30.19 / 30.20 | 35,005 / 34,992 | 1947.3 / 1946.6 |
| **cs60 = cs58 + cs59** | 44505, 44507 | **30.01 / 30.00** | **35,216 / 35,224** | **1959.0 / 1959.5** |

cs60 vs cs54 in the same batch: +0.8% (35,220 vs 34,935). Over 200 iterations (job 44509): 35,188 tok/s/GPU,
1956.9 TF/GPU, vs cs54's 34,922 / 1942.1 (44458).

200-iteration loss, mean gap vs cs54 job 44458 per 20-iteration window, with a second cs54 run (44544, same preset,
same code) as the noise floor. Runs first differ at iteration 3 (non-deterministic atomics), and in the iteration
80-200 range, where grad norms swing between 70 and 120, small differences grow:

| iterations | cs54 repeat (44544) | cs60 (44509) | cs55 (44459) |
|---|---|---|---|
| 1-60 | <= 0.01% | <= 0.01% | <= 0.01% |
| 61-80 | +0.29% | -0.01% | +0.08% |
| 81-100 | +1.48% | +0.71% | +0.49% |
| 101-120 | +1.90% | +0.95% | +0.49% |
| 121-140 | +1.80% | +0.42% | +0.79% |
| 141-160 | +1.62% | +0.11% | +1.12% |
| 161-180 | +1.21% | -0.05% | +1.56% |
| 181-200 | +1.45% | +0.22% | +1.93% |
| loss at iteration 200 | 4.8629 (cs54: 4.8043) | 4.8173 | 4.8925 |

cs60 stays inside the cs54-vs-cs54 spread at every window: loss not compromised. The same data shows cs55's
200-iteration gap is also within that spread, so its earlier rejection on loss drift is not supported by this test
(its grad norm is still higher from iteration 1, a real numerics change); cs55 remains undecided, not adopted.

## llada-v1-redundancy-stack (2026-12-22) - FP8 CE gradient, sync-free masked-row selection, fast scan, masked-token load balance (cs62-cs67)

From an nsys profile of cs60 (job 45038, rank 0, step 30.27 s): GEMMs ~52% of the step at 2.7-3.0 PF/s, FA4
backward 27%, cuDNN forward 11%, RoPE 2.5%, 544 ms idle of which ~328 ms is rank 0 waiting at the gradient sync for
the slowest rank (masked rows per rank and step range 470k-583k). Redundant-token work is nearly exhausted: layer-1
[MASK] rows are identical (~0.13% of the step), the last layer's Q projection on unmasked rows ~0.02%.

- cs62 (`last_layer_attn_masked.FAST_SCAN`): the last layer's masked-row rank came from a single-block
  `tensor_kernel_scan_outer_dim` (1.56 ms per micro-batch); a cumsum along the contiguous dim gives the same indices.
- cs63 (`sync_free_select.py`): masked-row count copied to pinned host memory asynchronously, flat indices by
  cumsum-scatter instead of `nonzero`, labels / CE by index_select / index_copy_, loss NaN check deferred (cs50 style);
  removes ~1.4 ms of host syncs per micro-batch.
- cs64 (`mask_balance.py`): each step all ranks draw the step's noise levels t from one shared generator, sort them
  and snake-deal them to the DP ranks, so each rank's masked-token total is near equal (step-1 sums 3.23-3.27 vs
  2.89-3.78). The t values are the same i.i.d. uniform draws, only assigned differently; per-token mask draws stay on
  the rank's generator. Masks differ from cs60, so losses differ from iteration 1.
- cs65 (`ce_fp8.py`): Triton cross entropy for the LM head (under its per-tensor current scaling) that writes the
  logit gradient directly as an E5M2 Float8Tensor with TE's scale: fwd stats, amax and the FP8 gradient in 3 kernels
  instead of TE's CE + amax + cast. 632 of 2.14e9 FP8 bytes differ, scale identical, loss diff 1.9e-6; 2.69 vs
  5.13 ms per micro-batch (jobs 45103, 45113).
- cs67 = cs65 + cs62 + cs63; cs66 = cs67 + cs64.

Alone, cs62-cs64 are within noise (A/B jobs 45104-45112: cs60 35,335 / 35,327, cs62 35,316 / 35,319, cs63
35,358 / 35,337, cs64 35,320 / 35,379 tok/s/GPU): on power-capped GPUs, removing idle or low-power time lets the
other kernels clock down less, so little of it shows. Stacked, they shorten the step-end wait (A/B jobs
45148-45156, run in rotation, median of iterations 5-10; the node ran ~0.7% slower than the day before, so compare
within the batch):

| run | jobs | step s | data tok/s/GPU | full-model TF/GPU | MFU vs FP8 | vs cs60 |
|---|---|---|---|---|---|---|
| cs60 | 45148, 45152, 45156 | 30.12 / 30.12 / 30.13 | 35,087 / 35,085 / 35,070 | 2030.5 / 2030.3 / 2029.5 | 45.1% | - |
| cs65 | 45149, 45153 | 30.08 / 30.07 | 35,131 / 35,140 | 2033.0 / 2033.5 | 45.2% | +0.15% |
| cs67 | 45150, 45154 | 30.00 / 30.03 | 35,230 / 35,192 | 2038.7 / 2036.5 | 45.3% | +0.35% |
| **cs66** | 45151, 45155 | **29.97 / 29.98** | **35,257 / 35,254** | **2040.3 / 2040.1** | **45.3%** | **+0.49%** |

100-iteration loss (launched with train_iters=200 and stopped at 100, so the LR schedule and data match), mean gap
vs cs54 job 44458 per window:

| iterations | cs54 repeat 44544 | cs54 repeat 44663 | cs60 44509 | cs67 45182 | cs66 45183 |
|---|---|---|---|---|---|
| 1-60 | -0.00% | -0.00% | +0.00% | +0.01% | -0.07% |
| 61-80 | +0.29% | -0.01% | -0.01% | -0.04% | -0.55% |
| 81-100 | +1.48% | +0.39% | +0.71% | +0.04% | -0.15% |
| loss at iteration 100 (cs54: 8.5430) | 8.7071 | 8.5826 | 8.6297 | 8.5710 | 8.5869 |

Both inside the cs54-vs-cs54 spread: loss not compromised. cs66 is the new best.

cs61 (`llada-v1-fp8-grad-reduce`, not pushed): FP8 (E4M3, block-128) gradient reduce-scatter as all-to-all + FP32
sum: 327 us vs NCCL BF16's 136 us per 40M-element bucket, with 5x the error; not adopted. cs55 (delayed scaling
for Q/K/V, 3 vs 3 runs at 100 iterations): loss inside the cs54 spread but late mean +0.6% (~1 SE) and grad norm
+0.6-1.5% in all three; not adopted.

## llada-v1-dq-bf16 (2026-12-23) - FA4 FP8 backward reduce-adds dQ partial sums in bf16 instead of fp32 (cs68)

Power-wall study: the cs23 energy split of the FA4 FP8 backward put the fp32 dQ bulk reduce-add (every KV tile's
dQ partial sum added into global memory) at 8.2% of its joules. Since step time is ~ step energy / power cap,
only removing joules helps. `fa4_fp8_bwd.patch` (now reproduces FA4 build `fp8bwd_v8`; v7 = v5 + bf16 dQ) adds
env switches that default off, so without them it matches v5:

- `FA4_DQ_BF16=1`: the dQ accumulator is bf16, partial sums are converted in registers and reduce-added with
  `cp.reduce.async.bulk ... add.noftz.bf16`; the postprocess (and `return_dq_accum`, read by rope_bwd_fp8) upcasts.
  Half the L2/HBM reduce bytes.
- `FA4_EXP_F16X2=1`: exp2 two at a time in fp16 (`ex2.approx.f16x2`). Not adopted, see below.

Isolated backward (attn_bwd_energy.py, 8K bidirectional, N=400, two passes each):

| build | ms/call | J/call | dQ / dK / dV rel err vs BF16 FA4 bwd |
|---|---|---|---|
| v5 (cs66) | 5.50 / 5.50 | 5.49 / 5.67 | 6.756e-2 / 6.684e-2 / 5.484e-2 |
| v7 FA4_DQ_BF16=1 | 5.24 / 5.25 | 5.20 / 5.15 | 6.830e-2 / same / same |
| v8 DQ_BF16 + EXP_F16X2 | 5.30 / 5.30 | 5.21 / 5.20 | 6.832e-2 / 6.686e-2 / 5.487e-2 |
| v8 EXP_F16X2 only | 5.58 | 5.50 | 6.758e-2 / 6.686e-2 / 5.487e-2 |

bf16 dQ: -6 to -9% J, ~1% relative extra dQ error on top of the FP8 backward's ~7%. fp16 exp: no energy saving
and ~1% slower (the f32<->f16 conversions cost what the half-rate exp saves); not adopted. test_cast_trim.py
passes with the bf16 accumulator (dQ materialize bit-exact vs FA4's postprocess; rope_bwd_cast_acc FP8 bytes,
amax, scale_inv match). 4-layer smoke 45226: iteration 10 loss 12.36293 (cs66: 12.36305).

A/B (4xB200 node-002, GBS 516, MBS 3, seq 8192, jobs 45227-45232 alternating, all with FA4 build v7):

| run | jobs | step s | data tok/s/GPU | full-model TF/GPU | MFU vs FP8 | performed TF/GPU |
|---|---|---|---|---|---|---|
| cs66 | 45227, 45229, 45231 | 29.95 / 29.97 / 29.78 | 35,287 / 35,257 / 35,480 | 2042.0 / 2040.3 / 2053.2 | 45.4-45.6% | 1960.0-1972.4 |
| **cs68** | 45228, 45230, 45232 | **29.63 / 29.63 / 29.47** | **35,663 / 35,666 / 35,858** | **2063.8 / 2063.9 / 2075.1** | **45.9-46.1%** | 1982.5-1993.4 |

Mean +1.10% tokens/s (35,729 vs 35,341); every cs68 run beats every cs66 run.

100-iteration loss (train_iters=200, stopped at 100), mean gap vs cs54 job 44458:

| iterations | cs54 repeat 44544 | cs54 repeat 44663 | cs66 45183 | cs68 45287 | cs68 repeat 45333 |
|---|---|---|---|---|---|
| 1-60 | -0.00% | -0.00% | -0.07% | -0.06% | -0.07% |
| 61-80 | +0.29% | -0.01% | -0.54% | +0.47% | -0.47% |
| 81-100 | +1.47% | +0.39% | -0.15% | +1.79% | +0.68% |
| loss at iteration 100 (cs54: 8.5430) | 8.7071 | 8.5826 | 8.5869 | 8.7663 | 8.7105 |

The first cs68 run sat at the top of the run-to-run band (cs55 repeats reached +1.71%), so it was repeated; the
repeat lands mid-band (+0.68%). Mean of the two (+1.2%) is within the cs54-vs-cs54 spread: loss not compromised.
cs68 is the new best. To run it: `setup_fa4_fp8_bwd.sh <dir>` and `EXTRA_PYTHONPATH=<dir>`; the preset sets
`FA4_DQ_BF16=1`.

## llada-v1-bwd-ex2-emu (2026-12-23) - part of the FA4 backward's exp2 on the FMA pipe (cs69)

FA4's forward already computes part of its exp2 with a degree-3 polynomial on the FMA pipe instead of the MUFU
unit; the backward (P recompute, one exp2 per score) used MUFU only. `fa4_fp8_bwd.patch` (now reproduces FA4
build `fp8bwd_v9` = v8 + this switch, default off) adds env `FA4_BWD_EX2_EMU=N`: every N-th exp2 pair goes through
`utils.ex2_emulation_2`. Preset cs69_cs68_bwd_ex2_emu4 = cs68 + `FA4_BWD_EX2_EMU=4`.

Isolated backward (attn_bwd_energy.py via probe_runner.py, job 45382, N=400, all with FA4_DQ_BF16=1):

| exp2 pairs on FMA | ms/call | J/call | dQ / dK / dV rel err vs BF16 FA4 bwd |
|---|---|---|---|
| none (cs68) | 5.554 / 5.568 | 5.653 / 5.417 | 6.830e-2 / 6.684e-2 / 5.484e-2 |
| every 8th | 5.472 | 5.436 | same |
| every 4th | 5.474 / 5.478 | 5.387 / 5.439 | same |
| every 2nd | 5.664 | 5.700 | same |
| all | 6.211 | 6.150 | same |

Every 4th/8th: ~1.5% less time, ~2% less energy (energy repeats are noisy, +-4%), errors identical to 4 digits.
More emulation loses (the FMA pipe also carries the softmax / dS math).

Forward re-check by energy (attn_fwd_energy.py via fwd_emu_runner.py, job 45383, 1-CTA FA4 FP8, N=1000): cuDNN
1.945 / 1.900 J, FA4 default 1.881 / 1.885 J, emulation freq 0 / 32 / 16 / 10 / 8 / 4: 1.924 / 1.961 / 1.888 /
2.033 / 1.979 / 2.063 J. No split beats cuDNN beyond noise; forward stays cuDNN. (The probe's O-vs-SDPA check is
mis-scaled: FA4 was called with unit descales; not needed since nothing was adopted.)

4-layer smoke 45386: iteration 10 loss 12.36290 (cs68 12.36293). A/B (4xB200 node-002, GBS 516, MBS 3, seq 8192,
jobs 45387-45392 alternating, FA4 build v9 for both):

| run | jobs | step s | data tok/s/GPU | full-model TF/GPU | MFU vs FP8 | performed TF/GPU |
|---|---|---|---|---|---|---|
| cs68 | 45387, 45389, 45391 | 29.68 / 29.65 / 29.61 | 35,606 / 35,636 / 35,691 | 2060.4 / 2062.2 / 2065.4 | 45.8-45.9% | 1979.5-1984.3 |
| **cs69** | 45388, 45390, 45392 | **29.51 / 29.40 / 29.43** | **35,812 / 35,942 / 35,905** | **2072.4 / 2079.9 / 2077.8** | **46.1-46.2%** | 1991.0-1998.2 |

Mean +0.68% tokens/s (35,886 vs 35,644); every cs69 run beats every cs68 run.

Loss (job 45457, train_iters=200; ran to 200), mean gap vs cs54 job 44458:

| iterations | cs54 repeat 44544 | cs68 45287 | cs68 repeat 45333 | cs69 45457 |
|---|---|---|---|---|
| 1-60 | -0.00% | -0.06% | -0.07% | -0.06% |
| 61-80 | +0.29% | +0.47% | -0.47% | -0.44% |
| 81-100 | +1.47% | +1.79% | +0.68% | -0.41% |
| 101-150 | +1.83% | - | - | -1.09% |
| 151-200 | +1.37% | - | - | -0.51% |
| loss at iteration 100 / 200 (cs54: 8.5430 / -) | 8.7071 / 4.8629 | 8.7663 / - | 8.7105 / - | 8.5562 / 4.7931 |

## llada-v1-qkv-delayed-v2 (2026-12-24) - attention Q/K/V FP8 cast on delayed scaling, on cs69 (cs71)

From a profile of cs69 (job 45654, GBS 48, step 3): GEMM 53.2%, attention 36.0% (FA4 backward 25.4%, cuDNN forward
10.3%), FP8 casts / amax 5.2%, RMSNorm 1.4%, elementwise + copies 1.5%. The largest remaining non-GEMM item is the
RoPE forward: an amax pass over mixed QKV (0.6%) then the RoPE + cast pass (0.8%). cs71 turns on the cs53 kernel
(`LLADA_QKV_DELAYED=1`, `rope_fp8._rope_cast_delayed_kernel`): the cast takes its scale from the layer's amax history
and records this call's amax in the same pass, so the amax pre-pass and one read of mixed QKV go away. Numerics
change (scale from history instead of the current tensor); cs55 had shown loss inside the noise band over 200
iterations but was left undecided.

Not adopted, same day: cs70 (local branch llada-v1-dv-fp8, FA4 build fp8bwd_v11) writes dV as FP8 straight from the
FA4 backward epilogue (smem + TMA, fused amax) so the RoPE backward skips V. Bit-exact vs bf16-then-cast, but the
attention backward costs +1.3% J/call and +5.5% time; A/B 45469-45474: 35,260 vs cs69 35,871 tok/s/GPU (-1.7%).

4x B200, GBS 516, 10 iterations, alternating, FA4 build fp8bwd_v9:

| run | jobs | step s | data tok/s/GPU | full-model TF/GPU | MFU (FP8 4.5 PF) | performed TF/GPU |
|---|---|---|---|---|---|---|
| cs69 | 45663, 45665, 45667 | 29.39 / 29.42 / 29.41 | 35,962 / 35,918 / 35,932 | 2081.1 / 2078.5 / 2079.4 | 46.2% | 1996.9-1999.4 |
| **cs71** | 45664, 45666, 45668 | **29.32 / 29.32 / 29.31** | **36,046 / 36,037 / 36,050** | **2086.0 / 2085.4 / 2086.2** | **46.4%** | 2003.5-2004.2 |

Mean +0.30% tokens/s (36,044 vs 35,937); every cs71 run beats every cs69 run.

Loss (job 45691, train_iters=200, cancelled at 100), mean gap vs cs69 job 45457; noise floor from identical-config
repeats at iterations 81-100 is +0.68% to +1.79% (table above):

| iterations | loss gap | grad norm ratio |
|---|---|---|
| 1-20 | -0.00% | 1.004 |
| 21-40 | -0.00% | 1.004 |
| 41-60 | +0.01% | 0.981 |
| 61-80 | +0.38% | 1.148 |
| 81-100 | +0.95% | 0.972 |
| loss at iteration 100 | 8.6381 (cs69: 8.5562) | |

## cs72 (2026-12-24, same branch) - attention output O written as FP8 by cuDNN

`o_fp8.py` (`LLADA_O_FP8=1`, FA4 build fp8bwd_v12 = `fa4_fp8_bwd.patch` now): for every layer except the last
(masked-row attention), TE's `fused_attn_fwd` gets linear_proj's delayed-scaling input quantizer as `o_quantizer`, so
cuDNN writes O as E4M3 with the projection's scale and records amax(O) in its slot; DPA runs with `fp8_output=True`
and `NVTE_DPA_FP8CS_O_in_F16` off for that call, so TE returns and saves the FP8 O. The O-projection (residual_fwd_add's
fused GEMM + add) consumes it without its input cast, and FA4's backward preprocess reads O as 8-bit (64-bit loads,
same thread layout as dO) with o_descale folded into the dPsum multiplier. About 500 MB less traffic per layer per
micro-batch (bf16 O write, cast read + write, bf16 O read in the preprocess).

`test_o_fp8.py` (job 45704): dV bit-identical; dK / dQ move from the bf16-O run exactly as much as when the backward
is fed bf16(dequant(O8)) (dK 5.77e-3 both), i.e. the only change is O's FP8 rounding in dPsum.

4x B200, GBS 516, 10 iterations, alternating, both arms on FA4 fp8bwd_v12:

| run | jobs | step s | data tok/s/GPU | full-model TF/GPU | MFU (FP8 4.5 PF) | performed TF/GPU |
|---|---|---|---|---|---|---|
| cs71 | 45706, 45708, 45710 | 29.31 / 29.38 / 29.29 | 36,060 / 35,966 / 36,084 | 2086.7 / 2081.3 / 2088.1 | 46.3-46.4% | 1999.6-2006.2 |
| **cs72** | 45707, 45709, 45711 | **29.23 / 29.19 / 29.21** | **36,152 / 36,208 / 36,182** | **2092.1 / 2095.3 / 2093.8** | **46.5-46.6%** | 2009.9-2013.0 |

Mean +0.40% tokens/s (36,181 vs 36,037); every cs72 run beats every cs71 run.

Loss (job 45745, train_iters=200, cancelled at 100):

| iterations | gap vs cs69 45457 | grad norm ratio | gap vs cs71 45691 |
|---|---|---|---|
| 1-20 | -0.00% | 1.004 | +0.00% |
| 21-40 | -0.00% | 1.004 | -0.00% |
| 41-60 | -0.02% | 0.963 | -0.03% |
| 61-80 | -0.03% | 0.990 | -0.40% |
| 81-100 | +0.01% | 1.005 | -0.93% |
| loss at iteration 100 | 8.5480 (cs69: 8.5562, cs71: 8.6381) | | |

Inside the cs54-vs-cs54 spread through 200 iterations: loss not compromised. cs69 is the new best.

## llada-v1-rank-rebalance (2026-12-25) - masked-token load steered away from the slowest GPU, on cs72 (cs73)

Gradients are reduced once per step, so the step ends when the slowest DP rank finishes; the others idle. A cs72 run
with `LLADA_STEP_PROBE=1` and a 200 ms power sampler (job 45877) shows one GPU finishing ~250 ms after the other three
every step (compute 29.10 s vs 28.85-28.88 s; same ~975 W average, lowest SM clock): slower silicon, not load.
cs64's mask balance gives every rank the same masked-token load, which is only right for equally fast GPUs.

`rank_rebalance.py` (preset flag `rank_rebalance`, needs `mask_balance`): each rank records the wall-clock time its
compute stream finishes the step (one compute-stream sync), the ranks exchange the times (one 4-element all_reduce),
and an integral controller (gain 0.6, 11.5 ms per unit of sum(t)) offsets each rank's target sum of noise levels;
the step's globally drawn, sorted t values are dealt greedily to the rank furthest below its target (equal counts).
Every t is still an i.i.d. U(0, 1) draw paired with a sequence independently of the data, so the global batch's
(sequence, t) pairs are unchanged; only which rank processes which pair changes. The finish-time spread falls from
~370 ms to 5-40 ms within 6 steps (job 45878); the slowest GPU settles at about half the masked rows of the fastest.

4x B200, GBS 516, 11 iterations (first 6 excluded so the controller has settled), alternating:

| run | jobs | step s | data tok/s/GPU | full-model TF/GPU | MFU (FP8 4.5 PF) | performed TF/GPU |
|---|---|---|---|---|---|---|
| cs72 | 45908, 45910, 45912 | 29.19 / 29.27 / 29.29 | 36,203 / 36,104 / 36,073 | 2095.0 / 2089.3 / 2087.5 | 46.4-46.6% | 2005.3-2012.6 |
| **cs73** | 45909, 45911, 45913 | **28.98 / 29.07 / 29.04** | **36,464 / 36,356 / 36,385** | **2110.1 / 2103.9 / 2105.6** | **46.8-46.9%** | 2021.0-2027.1 |

Mean +0.76% tokens/s (36,402 vs 36,127); every cs73 run beats every cs72 run. The gain depends on how unequal the
node's GPUs are; with equal GPUs it reduces to cs64.

Loss (job 45923, train_iters=200, cancelled at 100) vs cs72 45745, 20-iteration mean lm loss:

| iterations | cs72 | cs73 | gap |
|---|---|---|---|
| 1-20 | 11.4801 | 11.4806 | +0.00% |
| 21-40 | 10.9506 | 10.9465 | -0.04% |
| 41-60 | 10.5285 | 10.5375 | +0.09% |
| 61-80 | 9.7726 | 9.7802 | +0.08% |
| 81-100 | 8.9859 | 8.9736 | -0.14% |

## llada-v1-do-delayed (2026-12-25) - attention dO cast without the amax scan, on cs73 (cs77, cs78)

The FA4 backward takes dO as E4M3. Until cs73 it was quantized with TE's current scaling: an amax scan over the
201 MB bf16 tensor, then the cast. `fa4_fp8_bwd.py` with `LLADA_DO_DELAYED=1` does one Triton pass that casts and
collects amax.

A plain delayed scale (the layer's previous amax) does not work: dO's amax swings 10-100x from one micro-batch to the
next, following the batch's noise levels through the 1/t loss weights, and up to 4% of dO saturated (job 46096).
What is stable is a layer's amax relative to the layer above it, which has just run in the same backward pass:

    amax_pred[L] = amax_prev[L] / amax_prev[L+1] * amax_now[L+1]

Over the first 5 iterations the actual amax is within 0.75-1.68x of the prediction on all 30 covered layers (job
46099). The top layer (nothing above it), layer 1 (off by up to 11x, job 46098) and each layer's first call keep
current scaling: 14,160 of 15,136 casts per rank take the new path.

Headroom matters. cs77 scales the predicted amax to 224 of E4M3's 448 (x2 headroom) and its loss drifts up from
iteration 60, reproducibly; cs78 scales it to 28 (x16) and is back on cs73's curve. E4M3 is floating point, so the
headroom costs range, not precision. 20-iteration mean lm loss (train_iters=200, cancelled at 100) vs cs73 45923:

| iterations | cs73 | cs77 (46122) | cs77 (46128) | cs78 (46130) |
|---|---|---|---|---|
| 1-20 | 11.4806 | +0.00% | +0.02% | +0.00% |
| 21-40 | 10.9465 | +0.02% | +0.01% | +0.01% |
| 41-60 | 10.5375 | +0.03% | -0.06% | -0.02% |
| 61-80 | 9.7802 | +0.43% | +0.56% | -0.02% |
| 81-100 | 8.9736 | +1.69% | +1.71% | +0.17% |

4x B200, GBS 516, 11 iterations (first 6 excluded), alternating:

| run | jobs | step s | data tok/s/GPU | full-model TF/GPU | MFU (FP8 4.5 PF) | performed TF/GPU |
|---|---|---|---|---|---|---|
| cs73 | 46149, 46151, 46153 | 28.89 / 28.93 / 28.94 | 36,574 / 36,529 / 36,513 | 2116.5 / 2113.9 / 2113.0 | 46.95-47.03% | 2029.9-2033.2 |
| **cs78** | 46150, 46152, 46154 | **28.90 / 28.87 / 28.87** | **36,563 / 36,603 / 36,608** | **2115.9 / 2118.2 / 2118.5** | **47.02-47.08%** | 2032.6-2035.1 |

Mean +0.14% tokens/s (36,591 vs 36,539); the first pair is level (-0.03%), the other two are +0.2%. cs77 (same kernel,
x2 headroom; jobs 46100-46105) measured 36,585 vs 36,549 (+0.10%). The gain is at the edge of run-to-run noise;
cs77 is not recommended because of its loss drift. (cs73 reads ~2115 TF/GPU here against ~2106 in its own section:
the node was less shared during these runs.)

## llada-v1-qkv-rope-epi-mufu (2026-12-26) - RoPE + FP8 cast in the QKV GEMM epilogue, sin/cos in the kernel, on cs78 (cs79, cs80, cs81)

cs78 runs the QKV projection as a cuBLAS FP8 GEMM that writes the mixed QKV in bf16 (604 MB), then one Triton pass
that reads it, applies RoPE and writes FP8 Q / K / V on the delayed scale. `qkv_rope_epi.py` runs the GEMM in quack
(CuTe-DSL, SM100) and does the rotation and the FP8 store in its epilogue; the bf16 mixed QKV is never written. RoPE
pairs columns (j, j + 64), the epilogue pairs adjacent accumulator columns, so Q and K reach the attention with their
head dim in pair order and `rope_bwd_fp8.py`'s pair-order kernel maps dQ / dK back. The last layer and each layer's
first call keep the unfused path (14,695 fused / 505 unfused QKV calls per rank in an 11-iteration run).

Single-GPU energy per call under sustained load (job 46016; M 24576, N 12288, K 4096):

| arm | ms | J | vs cuBLAS + pass |
|---|---|---|---|
| cuBLAS GEMM + delayed RoPE / cast pass (cs78) | 1.148 | 1.134 | ref |
| table epilogue, exact, 256x192 tiles (cs79) | 1.026 | 1.025 | -9.6%, FP8 Q / K / V bit-identical |
| in-kernel sincos, 256x256 tiles (cs80) | 0.956 | 0.938 | -17.3%, 2.9% of Q / K codes differ by one |

cs79 reproduces the unfused arithmetic exactly (bf16 rounding of the GEMM output and of the rotated value, cos / sin
from a table). cs80 (`LLADA_QKV_ROPE_EPI_MUFU=1`) computes cos / sin in the epilogue with quack's sincos, drops the two
bf16 rounding steps and uses 256x256 tiles (no table to load, so the wider tile fits). cs81 is unrelated to the
epilogue: cs78 with layer 1's dO on the predicted scale as well.

4x B200, GBS 516, 11 iterations (first 6 excluded), four arms alternating over three rounds:

| run | jobs | step s | data tok/s/GPU | full-model TF/GPU | MFU (FP8 4.5 PF) |
|---|---|---|---|---|---|
| cs78 | 46205, 46209, 46213 | 29.01 / 28.97 / 29.01 | 36,427 / 36,476 / 36,426 | 2108.0 / 2110.8 / 2108.0 | 46.84-46.91% |
| **cs80** | 46206, 46210, 46214 | **28.86 / 28.87 / 28.88** | **36,616 / 36,605 / 36,597** | **2118.9 / 2118.3 / 2117.8** | **47.06-47.09%** |
| cs79 | 46207, 46211, 46215 | 28.97 / 28.99 / 28.97 | 36,479 / 36,449 / 36,472 | 2111.0 / 2109.3 / 2110.6 | 46.87-46.91% |
| cs81 | 46208, 46212, 46216 | 28.98 / 29.00 / 29.01 | 36,470 / 36,442 / 36,423 | 2110.5 / 2108.8 / 2107.7 | 46.84-46.90% |

cs80: mean +0.45% tokens/s over cs78 (36,606 vs 36,443); every cs80 run beats every run of the other arms. cs79 +0.07%
(the pair-order RoPE backward costs +0.019 J per call, job 46021, and eats most of the table variant's saving). cs81
+0.01%: not adopted. The node was more shared than during cs78's own A/B (cs78 ~2109 here vs ~2118 there).

Loss (job 46248, train_iters=200, cancelled at 100), 20-iteration mean lm loss:

| iterations | cs73 (45923) | cs78 (46130) | cs80 | cs80 vs cs78 |
|---|---|---|---|---|
| 1-20 | 11.4806 | 11.4810 | 11.4821 | +0.01% |
| 21-40 | 10.9465 | 10.9477 | 10.9463 | -0.01% |
| 41-60 | 10.5375 | 10.5349 | 10.5351 | +0.00% |
| 61-80 | 9.7802 | 9.7778 | 9.7813 | +0.04% |
| 81-100 | 8.9736 | 8.9887 | 8.9961 | +0.08% |

## Training speed in tokens/s across the study (2026-12-16)
Data tokens/s/GPU = GBS x 8192 / step time / 4 GPUs (every run's log also prints it in the dllm_flops.py summary).
It is the wall-clock training speed: every preset runs the same LLaDA objective on the same data, so a step takes
the same number of optimizer updates to reach a given loss. TF/GPU only tracks it while FLOPs/step stay fixed
(true for p0-cs11; cs13 removes FLOPs, so its TF/GPU barely moves while tokens/s rises 3%).

Full-model TF/GPU counts every position through every layer, which is what p0-cs11 performed: 4.7406e14 FLOPs
per sample (5.787e10 per token, bidirectional attention), so it is tokens/s x 5.787e10 and moves with tokens/s.
It is the headline number: running the LM head / CE and the last layer only at masked positions (cs13, cs44,
cs45) is an optimization of the stack, and full-model TF/GPU credits it the way tokens/s does. Performed TF/GPU is
the matmul work actually executed (lower from cs13 on). MFU is reported against FP8 dense peak (4.5 PF/GPU), the
precision the GEMMs run in. Both counts are matmul FLOPs only (norms, softmax, casts, optimizer excluded).

| run | job | GBS | step s | data tok/s/GPU | vs p0 | full-model TF/GPU | MFU vs FP8 4.5 PF | performed TF/GPU |
|---|---|---|---|---|---|---|---|---|
| p0 baseline (TP4, MXFP8) | 43279 | 512 | 73.02 | 14,360 | 1.00x | 831.0 | 18.5% | 831.0 |
| p9 best config-only (MXFP8) | 43303 | 512 | 38.00 | 27,594 | 1.92x | 1596.8 | 35.5% | 1596.9 |
| cs3 FP8 current scaling | 43341 | 512 | 37.78 | 27,755 | 1.93x | 1606.1 | 35.7% | 1606.2 |
| cs4 MBS 4 | 43359 | 512 | 37.57 | 27,910 | 1.94x | 1615.1 | 35.9% | 1615.2 |
| cs6 MBS 3 | 43370 | 516 | 37.96 | 27,839 | 1.94x | 1611.0 | 35.8% | 1611.2 |
| cs7 + TE op-fuser MLP | 43371 | 516 | 37.07 | 28,507 | 1.99x | 1649.7 | 36.7% | 1649.7 |
| cs9 + fused QKV RoPE | 43378 | 516 | 36.93 | 28,615 | 1.99x | 1655.9 | 36.8% | 1655.7 |
| cs10 + Triton RoPE+FP8 | 43392 | 516 | 36.18 | 29,209 | 2.03x | 1690.3 | 37.6% | 1690.2 |
| cs11 + local attention amax | 43408 | 516 | 35.72 | 29,585 | 2.06x | 1712.0 | 38.0% | 1712.1 |
| cs13 + masked logits | 43452 | 516 | 34.65 | 30,498 | 2.12x | 1764.9 | 39.2% | 1717.8 (masked-logit count) |
| cs14 + FP8 LM head | 43453 | 516 | 34.14 | 30,955 | 2.16x | 1791.3 | 39.8% | 1743.7 (masked-logit count) |
| cs18 + single-pass FA4 FP8 attention backward | 43480 | 516 | 33.62 | 31,432 | 2.19x | 1818.9 | 40.4% | 1770.4 (masked-logit count) |
| cs21 + delayed scaling for linears (amax history 16) | 43500 | 516 | 32.35 | 32,662 | 2.27x | 1890.1 | 42.0% | 1839.6 (masked-logit count) |
| cs22 + Triton SwiGLU/dSwiGLU + FP8 cast | 43511 | 516 | 32.23 | 32,785 | 2.28x | 1897.2 | 42.2% | 1846.8 (masked-logit count) |
| cs23 + amax(dS) on every 8th attention backward | 43521 | 516 | 32.02 | 33,002 | 2.30x | 1909.8 | 42.4% | 1858.9 (masked-logit count) |
| cs33 + fused RoPE backward + dQKV FP8 cast | 43862 | 516 | 31.45 | 33,599 | 2.34x | 1944.3 | 43.2% | 1892.6 (masked-logit count) |
| cs37 + fc1 GEMM with SwiGLU + FP8 cast epilogue (and cs35 LM head current scaling) | 44030 | 516 | 31.29 | 33,768 | 2.35x | 1954.1 | 43.4% | 1902.1 (masked-logit count) |
| cs39 + fc2 dgrad GEMM with dSwiGLU + FP8 cast epilogue | 44099 | 516 | 30.95 | 34,145 | 2.38x | 1975.9 | 43.9% | 1923.3 (masked-logit count) |
| cs43 + CE-side LM-head padding, embedding without layout copy / dense wgrad | 44110 | 516 | 30.84 | 34,261 | 2.39x | 1982.6 | 44.1% | 1929.9 (masked-logit count) |
| cs44 + last layer's MLP / final norm / LM head on masked rows only | 44108 | 516 | 30.65 | 34,478 | 2.40x | 1995.2 | 44.3% | 1926.6 (performed FLOPs) |
| cs45 + last layer's attention queries / O-proj / residual on masked rows only | 44145 | 516 | 30.55 | 34,595 | 2.41x | 2002.0 | 44.5% | 1924.5 (performed FLOPs) |
| cs46 + residual add folded into the O-proj / fc2 forward GEMMs (on cs44, not cs45) | 44137 | 516 | 30.64 | 34,492 | 2.40x | 1996.0 | 44.4% | 1927.4 (performed FLOPs) |
| cs48 = cs45 + cs46 | 44153 | 516 | 30.45 | 34,701 | 2.42x | 2008.1 | 44.6% | 1930.4 (performed FLOPs) |
| cs50 = cs48 + gradient NaN/Inf check without host syncs | 44165 | 516 | 30.35 | 34,824 | 2.43x | 2015.2 | 44.8% | 1937.3 (performed FLOPs) |
| cs54 = cs50 + dQ accumulator into the RoPE backward, fewer scale launches | 44448 | 516 | 30.24 | 34,948 | 2.43x | 2022.4 | 44.9% | 1944.1 (performed FLOPs) |
| cs60 = cs54 + residual-gradient add in the RMSNorm backward, Triton RMSNorm forward -> FP8 | 44507 | 516 | 30.00 | 35,224 | 2.45x | 2038.4 | 45.3% | 1959.5 (performed FLOPs) |
| cs66 = cs60 + FP8 CE gradient, sync-free masked-row selection, fast scan, masked-token load balance | 45151 | 516 | 29.97 | 35,257 | 2.46x | 2040.3 | 45.3% | 1959.8 (performed FLOPs) |
| cs68 = cs66 + FA4 FP8 backward dQ partial sums reduce-added in bf16 | 45230 | 516 | 29.63 | 35,666 | 2.48x | 2063.9 | 45.9% | 1982.7 (performed FLOPs) |
| cs69 = cs68 + every 4th exp2 pair of the FA4 backward on the FMA pipe | 45392 | 516 | 29.43 | 35,905 | 2.50x | 2077.8 | 46.2% | 1996.2 (performed FLOPs) |
| cs71 = cs69 + attention Q/K/V FP8 cast on delayed scaling (no RoPE amax pre-pass) | 45668 | 516 | 29.31 | 36,050 | 2.51x | 2086.2 | 46.4% | 2004.2 (performed FLOPs) |
| cs72 = cs71 + attention output O written as FP8 by cuDNN (no O-proj input cast) | 45709 | 516 | 29.19 | 36,208 | 2.52x | 2095.3 | 46.6% | 2013.0 (performed FLOPs) |
| **cs73 = cs72 + rank load rebalance (noise levels dealt by measured finish time)** | 45909 | 516 | 28.98 | **36,464** | **2.54x** | **2110.1** | **46.9%** | 2027.1 (performed FLOPs) |
| **cs78 = cs73 + attention dO cast without the amax scan (scale predicted from the layer above, x16 headroom)** | 46154 | 516 | 28.87 | **36,608** | **2.55x** | **2118.5** | **47.1%** | 2035.1 (performed FLOPs) |
| **cs80 = cs78 + RoPE and FP8 cast in the QKV GEMM epilogue, sin/cos in the kernel (shared node; +0.45% over cs78 measured alongside)** | 46206 | 516 | 28.86 | **36,616** | **2.55x** | **2118.9** | **47.1%** | 2035.5 (performed FLOPs) |

cs66 was measured on a day the node ran ~0.7% slower (cs60 35,081 in the same batch); scaled to cs60's 44507 run it would be ~35,395 tok/s/GPU, 2048 full-model TF/GPU.

Llama 3 8B reference: 29,521 tok/s/GPU at 1,519 TF/GPU, i.e. 5.15e10 FLOPs per token (causal attention, GQA,
FFN 14336, vocab 128256). LLaDA does 5.79e10 per token (bidirectional attention; 5.63e10 with masked logits),
so equal tokens/s means LLaDA sustains more FLOPs; tokens/s across different models is a time-to-train-per-token
comparison, not a hardware-efficiency one.
