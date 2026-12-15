# llada-v0-param-optimization: config-only tuning of LLaDA-8B on 4x B200

This branch tunes LLaDA-8B masked-diffusion training on one 4x B200 node using **only configuration
settings**. No model math, kernels or library code were changed: compared with its base `dllm/baseline`,
this branch touches only files in `lambda/dllm/`, and nothing under `src/` or `3rdparty/Megatron-LM`. Every
setting below is an existing field in Megatron-Core or Megatron-Bridge, and each one turns on code that
already ships in the NeMo 26.10.01 container.

**Result:** 831 → **1,597 TFLOP/s/GPU (1.92x)**. That is 1.05x the published Llama 3 8B MXFP8 number
(1,519 TFLOP/s/GPU, 8x B200). Without the two settings that change numerics, the result is 1,542 (1.86x),
which is 1.015x the Llama number.

## Fixed for every run

- **Model:** LLaDA-8B: 32 layers, hidden 4096, 32 heads, FFN 12288, vocab 126,464. Fully bidirectional
  attention, MDLM loss, random init, mock data.
- **Shape and precision:** sequence length 8192, global batch size 512, MXFP8 (`bf16_with_mxfp8_mixed`).
- **Activation recompute:** off in every run. It was already off in the recipe, and TP1 fits without it.

## How the numbers were measured

- Short throughput ablations, not training runs: 5 iterations, median step time of iterations 3–5 (step time is
  flat from iteration 2). The CUDA-graph run used 7 iterations and the median of 5–7, because iteration 4 is
  the graph capture.
- "Corrected" TFLOP/s counts the bidirectional attention LLaDA actually computes. Megatron's built-in formula
  assumes causal attention and undercounts LLaDA by 1.125x at seq 8192.
- The Llama reference uses Megatron's causal count, which is exact for an AR model.

## What changed

Each preset is defined in `train_llada_mdlm.py` (`PRESETS`) and adds one change to the preset above it.

| Preset | Setting | Config field (Megatron-Core unless noted) | Corrected TF/GPU | Change |
|---|---|---|---|---|
| p0_baseline | Recipe layout: TP4, MBS 1 | – | 831.0 | – |
| p1_tp1 | No tensor parallelism: DP4 | `model.tensor_model_parallel_size=1` | 1,231.9 | **+48.2%** |
| p2_tp1_mbs2 | Micro-batch 2 (Llama's value) | `train.micro_batch_size=2` | 1,246.4 | +1.2% |
| p3_dp_overlap | Overlap DP grad reduce and param gather | `ddp.overlap_grad_reduce`, `ddp.overlap_param_gather`, `ddp.align_param_gather`, `ddp.average_in_collective` (`distributed_data_parallel_config.py:22,25,28,78`) | 1,247.1 | +0.1% |
| p4_fusions | Fused RoPE and fused SwiGLU kernels | `model.apply_rope_fusion` (`transformer_config.py:583`), `model.bias_activation_fusion` (`:566`) | 1,505.7 | **+20.7%** |
| p5_lmhead_mxfp8 | LM-head GEMM in MXFP8 | `model.fp8_output_proj` (`transformer_config.py:712`) | 1,542.0 | +2.4% |
| p6_bf16_grad_reduce | Reduce gradients in BF16 ⚠ | `mixed_precision.grad_reduce_in_fp32=False` (Bridge `mixed_precision.py:47`) | 1,551.3 | +0.6% |
| **p9_fp8_attention** | FP8 core attention ⚠ | `mixed_precision.fp8_dot_product_attention=True` (Bridge `mixed_precision.py:60`) | **1,596.9** | +2.9% |

⚠ = changes training numerics compared with the baseline. Leave these off where numerics have to match.

### Notes on each change

- **TP4 → DP4 (+48%).** At 8B, the model, the gradients and the sharded optimizer state fit on one B200.
  Tensor parallelism only split every GEMM four ways and added per-layer communication. Memory went from 54 to
  121 GB.
- **MBS 2 (+1%) and DP overlap (+0.1%).** GBS 512 on 4 GPUs is 128 sequences per GPU per step. That
  amortizes kernel launches and gradient communication, which runs once at the end of the step, so neither
  change matters much here. Both match Llama's published recipe, so they stay on. MBS 4 runs out of memory.
- **Fusions (+21%).** This was the largest win after TP. When tested separately on top of p3, RoPE fusion gave
  +13.6% and SwiGLU fusion +5.7%. Unfused RoPE on 32 heads × 8192 tokens is a long chain of elementwise kernels.
  The fusions also cut peak memory from 167 to 141 GB.
- **MXFP8 LM head (+2.4%).** The 4096 × 126,464 output projection is about 7% of the model's GEMM FLOPs and
  was still running in BF16. With this setting every GEMM except core attention runs in MXFP8.
- **BF16 gradient reduce (+0.6%, numerics).** Halves the reduce traffic and the gradient buffer: peak memory
  fell from 146 to 130 GB. NVIDIA's large-model recipes (e.g. Llama 3.1 405B GB200) use it.
- **FP8 attention (+2.9%, numerics).** Q/K/V and the attention matmuls run in FP8 through cuDNN. LLaDA's
  bidirectional attention is about 22% of the model's FLOPs at 8k, more than in a causal model, so it gains
  more from this than an AR model would.

### Tried and not adopted

| Preset | Setting | Result |
|---|---|---|
| p7_mbs4 | MBS 4 | Out of memory (168 of 178 GB allocated) |
| p8_cudagraph_te | TE CUDA graphs over the whole layer (`model.cuda_graph_impl="transformer_engine"`, `transformer_config.py:1222`) | 1,543.3, −0.5% vs p6, and +9 GB. Every layer already runs 16K-token GEMMs, so launch overhead is negligible. |

## Recommended presets

- **p9_fp8_attention:** fastest, 1,597 TF/GPU. Use it when FP8 attention and BF16 gradient reduction are
  acceptable for the run.
- **p5_lmhead_mxfp8:** 1,542 TF/GPU. Use it when numerics must match the baseline recipe exactly.

```
PRESET=p9_fp8_attention NGPU=4 sbatch -w ml-16-b200-node-002 --gpus-per-node=4 lambda/dllm/baseline_llada.sbatch
```

Every run, with job IDs, peak memory and tokens/s: [BASELINES.md](BASELINES.md).

## Next (not on this branch)

These are code changes, so they belong on separate branches:

- Profile p9 to see where the remaining time goes. The likely candidates are attention, the masking and loss
  path in `MDLMStep`, and the dataloader.
- Kernel and math changes, such as a fused LLaDA loss or attention tuning.
