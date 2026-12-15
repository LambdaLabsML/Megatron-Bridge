# dLLM throughput baselines (Megatron-Bridge, 1 node B200)

Study goal: show an optimized dense masked-diffusion LM (LLaDA-8B) reaching training efficiency that
rivals / beats a dense AR reference of the same size (Llama 3 8B).

Model: **LLaDA-8B** (GSAI-ML/LLaDA-8B-Base architecture: 32 layers, d 4096, 32 heads MHA, FFN 12288 SwiGLU,
vocab 126464). Pure masked diffusion (MDLM): fully bidirectional attention, single pass over the noised
sequence, LLaDA loss (CE on masked tokens / p_mask, normalised by batch*seq). Random init, mock data.

TFLOP/s/GPU "corrected" = Megatron's formula conventions with bidirectional attention (n^2 pairs instead of
the causal n^2/2 Megatron counts): x1.125 at seq 8192. MFU quoted vs BF16 2.25 PF and FP8/MXFP8 4.5 PF dense.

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

## Scrapped
Nemotron-Labs-Diffusion 8B (BF16 job 43064, 612 corrected TF/GPU): dropped 2026-12-14 because it is a hybrid
(block diffusion + 1.0x AR loss over a doubled [x_t|x_0] sequence), not a pure dLLM.
