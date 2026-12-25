#!/usr/bin/env python3
"""LLaDA-8B masked-diffusion (MDLM) pretraining throughput on Megatron-Bridge.

Model:  GSAI-ML/LLaDA-8B-Base architecture via AutoBridge (config only, random init; no weights loaded).
Step:   megatron.bridge.diffusion.models.common.mdlm_step.MDLMStep (pure LLaDA objective,
        fully bidirectional attention, single pass over the noised sequence).
Config: built with the same generic dLLM pretrain builder the earlier dLLM baselines used
        (_nemotron_labs_diffusion_common: optimizer, DDP, dataset, logging, CE fusion), so every
        non-model setting matches those runs. Only the model provider and the forward step differ.

    torchrun --nproc_per_node=4 train_llada_mdlm.py --hf-path <LLaDA-8B-Base dir> \
        --tp 4 --mbs 1 --gbs 512 --seq 8192 --precision bf16_with_mxfp8_mixed  [hydra overrides...]
"""

import argparse
import logging
import os

import torch
from omegaconf import OmegaConf

from megatron.bridge import AutoBridge
from megatron.bridge.diffusion.conversion.llada15 import llada15_bridge  # noqa: F401  (registers LLaDAModelLM with AutoBridge)
from megatron.bridge.diffusion.models.common.mdlm_step import MDLMStep
from megatron.bridge.diffusion.recipes.nemotron_labs_diffusion.ar_to_dlm import _nemotron_labs_diffusion_common
from megatron.bridge.training.mixed_precision import get_mixed_precision_config
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.utils.omegaconf_utils import (
    apply_overrides,
    create_omegaconf_dict_config,
    parse_hydra_overrides,
)
from megatron.bridge.utils.common_utils import get_rank_safe


logger = logging.getLogger(__name__)


# Named parameter presets for the llada-v0-param-optimization sweep. Config knobs only: no math or
# kernel-code changes. Each preset is cumulative on the one before it. Once a preset has been
# measured, never edit it; add a new one instead (BASELINES.md records which job measured which).
# "tp"/"mbs" pick the layout; "set" holds dotted attributes applied to the ConfigContainer after the
# recipe is built (mixed_precision.* is applied to the precision recipe, which is what pushes the
# value into model/ddp/optimizer at validate time). GBS 512 and seq 8192 are fixed for every preset.
_P0 = {"tp": 4, "mbs": 1, "set": {}}  # job 43279: recipe layout, 831 corrected TF/GPU
_P1 = {"tp": 1, "mbs": 1, "set": {}}  # DP4, no tensor parallelism
_P2 = {**_P1, "mbs": 2}  # Llama 3 8B B200 published MBS
_P3 = {
    **_P2,
    "set": {
        **_P2["set"],
        # DP comm overlap (Llama 3 8B low-precision recipe values)
        "ddp.overlap_grad_reduce": True,
        "ddp.overlap_param_gather": True,
        "ddp.average_in_collective": True,
        "ddp.align_param_gather": True,
    },
}
_P4 = {
    **_P3,
    "set": {
        **_P3["set"],
        # existing fused kernels, switched on by config: fused RoPE, fused SwiGLU
        "model.apply_rope_fusion": True,
        "model.bias_activation_fusion": True,
    },
}
_P5 = {**_P4, "set": {**_P4["set"], "model.fp8_output_proj": True}}  # LM head GEMM in MXFP8 (TE)
_P6 = {**_P5, "set": {**_P5["set"], "mixed_precision.grad_reduce_in_fp32": False}}  # bf16 grad reduce
# Attribution for p4 (+20.7%): each fusion alone on top of p3.
_P4A = {**_P3, "set": {**_P3["set"], "model.apply_rope_fusion": True}}
_P4B = {**_P3, "set": {**_P3["set"], "model.bias_activation_fusion": True}}
_P7 = {**_P6, "mbs": 4}  # p6 peaked at 130 GB with MBS 2
# CUDA graphs: TE per-layer graphs over the whole transformer layer (cuda_graph_modules=[]), the
# implementation NVIDIA's GB200 recipes use; TE graphs require the TE RNG tracker.
_P8 = {
    **_P6,
    "set": {
        **_P6["set"],
        "model.cuda_graph_impl": "transformer_engine",
        "model.cuda_graph_modules": [],
        "model.use_te_rng_tracker": True,
        "rng.te_rng_tracker": True,
    },
}
# FP8 core attention (numerics change: Q/K/V and the attention GEMMs run in FP8 instead of BF16).
_P9 = {**_P6, "set": {**_P6["set"], "mixed_precision.fp8_dot_product_attention": True}}

# --- llada-v1-fp8-current-scaling: per-tensor FP8 current scaling instead of MXFP8 (side comparison). ---
# Breaks the MXFP8 precision match with the Llama reference; NVIDIA publishes Llama 3 8B FP8-CS at 1,576 TF/GPU.
# fp8_output_proj is MXFP8-only, so it is dropped. "precision" overrides --precision.
_CS_SET = {k: v for k, v in _P9["set"].items() if k != "model.fp8_output_proj"}
_CS1 = {**_P9, "precision": "bf16_with_fp8_current_scaling_mixed", "set": _CS_SET}  # recipe as-is: layers 1 and 32 in BF16
_CS2 = {**_CS1, "set": {**_CS_SET, "mixed_precision.first_last_layers_bf16": False}}  # every layer FP8 (MXFP8 coverage)
_CS3 = {**_CS2, "set": {**_CS2["set"], "mixed_precision.fp8_param_gather": True}}  # + FP8 param storage/gather

# Saturate HBM: FP8 current scaling peaks at 111 GB at MBS 2 (19 GB under MXFP8), so try MBS 4 without recompute.
# Submit with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (less fragmentation at high occupancy).
_CS4 = {**_CS3, "mbs": 4}
_CS5 = {**_CS3, "mbs": 4, "set": {**_CS3["set"],  # + BF16 Adam moments (-8 GB in llada-v1-bf16-optimizer)
    "optimizer.use_precision_aware_optimizer": True,
    "optimizer.main_grads_dtype": torch.bfloat16,
    "optimizer.exp_avg_dtype": torch.bfloat16,
    "optimizer.exp_avg_sq_dtype": torch.bfloat16,
}}

# Between MBS 2 and 4 (llada-v1-fp8cs-mbs3-fused-mlp). MBS 3 needs GBS divisible by 3*DP=12: run it at GBS 516.
_CS6 = {**_CS3, "mbs": 3}
_CS7 = {**_CS6, "set": {**_CS6["set"], "model.use_transformer_engine_op_fuser": True}}  # + TE op-fuser MLP
_CS8 = {**_CS4, "set": {**_CS4["set"], "model.use_transformer_engine_op_fuser": True}}  # cs4 + TE op-fuser MLP

# Fuse QKV split + RoPE into one TE kernel each way (llada-v1-fused-qkv-rope). Backward writes one dQKV buffer,
# removing the SplitWithSizesBackward concat copy.
_CS9 = {**_CS7, "set": {**_CS7["set"], "model.fused_single_qkv_rope": True}}

# Triton RoPE + FP8 quantize of Q/K/V for TE FP8 attention (lambda/dllm/rope_fp8.py); needs cs9's fused_single_qkv_rope.
_CS10 = {**_CS9, "rope_fp8": True}

# cs10 without the per-layer, per-micro-batch DP all-reduce of the delayed-scaling amax that TE keeps for the
# attention-internal S/dP tensors (~0.2 ms each, on the compute stream). Each rank scales S/dP from its own amax;
# Q/K/V/O/dO/dQKV stay current-scaled. 4-GPU: 1690.2 -> 1708.8 corrected TF/GPU (jobs 43392/43394), loss matches.
_CS11 = {**_CS10, "env": {"NVTE_DPA_FP8DS_REDUCE_AMAX": "0"}}

# Vocabulary projection + CE only at masked positions (llada-v1-masked-logits; MDLMStep masked_logits_only).
# Same loss/gradients; skips ~half of the BF16 LM-head GEMMs and CE. FLOPs: dllm_flops.py --masked-logits.
_CS13 = {**_CS11, "masked_logits": True}

# LM head (vocabulary projection) in FP8 under the active recipe, here per-tensor current scaling
# (llada-v1-fp8-lm-head). MCore only builds its TE LM head (TELMHeadColumnParallelLinear) for MXFP8
# (fp8_output_proj is validated as MXFP8-only), so _enable_fp8_lm_head() widens that gate from Bridge code.
_CS14 = {**_CS13, "fp8_lm_head": True}

# Attention backward on the single-pass FA4 SM100 kernel patched for FP8 (llada-v1-fa4-fp8-bwd; fa4_fp8_bwd.py +
# fa4_fp8_bwd.patch) instead of cuDNN's two-kernel FP8 bprop. Needs EXTRA_PYTHONPATH=<patched flash_attn dir>.
_CS18 = {**_CS14, "fa4_fp8_bwd": True}

# cs18 with TE DelayedScaling for the linears / SwiGLU / LM head (llada-v1-fp8-cast-fuse): each cast takes its scale
# from the amax history and records the new amax in the same kernel, so the separate amax pass that per-tensor
# current scaling runs before every cast goes away. Attention (rope_fp8 + FP8 DPA + FA4 FP8 bwd) stays on current
# scaling via a nested autocast (attn_cs_nested.py). Activation/grad amaxes are rank-local (tp_only_amax_red; TP=1)
# instead of a DP all-reduce per layer per micro-batch; FP8 weights still reduce amax over DP when cast from the
# master weights. Recipe: Bridge's bf16_with_fp8_delayed_scaling_mixed (HYBRID, history 1024, max).
_CS20 = {
    **_CS18,
    "precision": "bf16_with_fp8_delayed_scaling_mixed",
    "set": {**_CS18["set"], "model.tp_only_amax_red": True},
    "attn_cs_nested": True,
}
# cs20 with a 16-step amax history (Bridge's delayed recipe keeps 1024): scales follow the shrinking early-training
# gradients instead of the largest amax of the last 1024 micro-batches.
_CS21 = {**_CS20, "set": {**_CS20["set"], "mixed_precision.fp8_amax_history_len": 16}}

# cs21 + Triton SwiGLU / dSwiGLU fused with the delayed-scaling FP8 cast (llada-v1-swiglu-fp8; swiglu_fp8.py):
# bit-identical output to TE's cast_fp8_gated_kernel, 228 vs 324 us forward and 380 vs 420 us backward (1 B200).
_CS22 = {**_CS21, "swiglu_fp8": True}

# cs22 + FA4 FP8 backward scanning amax(dS) on 1 of every 8 calls per layer (llada-v1-attn-bwd-energy). Power-capped
# single-GPU bench: 5.475 vs 5.59 ms per call. Needs this branch's fa4_fp8_bwd.patch (fp8_ds_amax argument).
_CS23 = {**_CS22, "env": {**_CS22["env"], "FA4_DS_AMAX_EVERY": "8"}}

# cs23 + RoPE backward fused with linear_qkv's delayed-scaling FP8 grad cast (llada-v1-rope-bwd-fp8; rope_bwd_fp8.py):
# one Triton kernel replaces TE fused_qkv_rope_backward (~512 us, recomputes sin/cos per element) + the dQKV cast (~138 us).
_CS33 = {**_CS23, "rope_bwd_fp8": True}

# cs33 with only the LM head back on per-tensor current scaling (llada-v1-lm-head-cs). Under delayed scaling the head's
# dlogits scale comes from the amax history, but MDLM weights each sequence's loss by 1/t, so dlogits can jump ~100x
# between micro-batches. Fidelity harness (48 C4 seqs, pretrained LLaDA-8B, vs BF16): head-gradient rel error 1.23 ->
# 0.87, whole-model 0.867 -> 0.764, masked CE +0.0203 -> +0.0184 (as cs32 on cs23, jobs 43850; speed 43846-43849 = cs23).
# The head's GEMMs run under a nested Float8CurrentScaling autocast (_lm_head_current_scaling); everything else as cs33.
_CS35 = {**_CS33, "lm_head_cs": True, "env": {**_CS33["env"], "LLADA_LM_HEAD_RECIPE": "current"}}

# cs35 + fc1 GEMM with the SwiGLU + FP8 cast in its epilogue (llada-v1-fc1-swiglu; fc1_swiglu_fp8.py +
# fc1_swiglu_quack.py): quack CuTe-DSL FP8 GEMM (cuBLAS-speed mainloop) whose epilogue writes h (bf16, gate/up
# interleaved), y = silu(gate) * up as FP8 with fc2's delayed scale, and amax(|y|), so the bf16 fc1 output is not
# re-read by a separate SwiGLU kernel. TE op-fuser forward fusion; the dSwiGLU backward reads the interleaved h
# (swiglu_fp8.dswiglu_interleaved) and writes the usual [gate | up] gradient.
_CS37 = {**_CS35, "fc1_swiglu": True}
# cs37 with quack's fc1 config pinned to 256x256 tiles, cluster 2x1 (2-CTA MMA), static persistent
# (sweep_fc1_quack.py job 44016: fastest of 35 configs, ~0.82x of cuBLAS + SwiGLU in a noisy run)
_CS38 = {**_CS37, "env": {**_CS37.get("env", {}), "LLADA_FC1_QUACK_CFG": "256,256,2,1,0"}}
# cs37 + fc2 dgrad GEMM with dSwiGLU + FP8 cast of fc1's grad in its epilogue (llada-v1-fc2-dswiglu;
# fc2_dswiglu_fp8.py + fc2_dswiglu_quack.py): the epilogue reads the interleaved h as C, so the bf16 fc2 dgrad output
# and the separate dSwiGLU kernel go away. TE op-fuser backward fusion (SwiGLU + fc2); fc2 wgrad unchanged.
# dSwiGLU in fp32 from the fp32 dgrad accumulator (quack's dswiglu).
_CS39 = {**_CS37, "fc2_dswiglu": True}
# cs39 + LM head: slice the padded per-token CE instead of the padded logits (llada-v1-lmhead-pad-ce; MDLMStep
# masked_logits_pad_ce): drops a logits-sized zero-fill (~3 GB) from every micro-batch's backward.
_CS41 = {**_CS39, "masked_logits_pad_ce": True}
# cs41 + word embedding lookup on the transposed ids (llada-v1-embed-fast; embed_fast.install_ids_t): the [s, b, h]
# output comes straight from the gather, so the layout copy (forward) and its backward copy go away.
_CS42 = {**_CS41, "embed_ids_t": True}
# cs42 + embedding wgrad added sparsely into main_grad at 24576 tokens per micro-batch (embed_fast.install_sparse_wgrad:
# [MASK] as one row sum, other rows by atomic add) instead of a 1 GB dense gradient + full-table add.
_CS43 = {**_CS42, "embed_sparse_wgrad": True}
# cs43 + the last layer's MLP, final norm and LM head on the masked rows only (llada-v1-last-layer-masked;
# last_layer_masked.py + MDLMStep masked_last_layer): unmasked rows of the last layer's output are never read.
_CS44 = {**_CS43, "masked_last_layer": True}
# cs44 + the last layer's attention queries, O-projection and residual on the masked rows only
# (llada-v1-last-layer-attn-masked; last_layer_attn_masked.py): q reordered per sequence (masked first), FP8 attention
# with a query padding mask (cuDNN forward, FA4 backward with seqused_q), keys / values full.
_CS45 = {**_CS44, "masked_last_attn": True}
# cs44 + the residual add folded into the o_proj / fc2 forward GEMM epilogues (llada-v1-residual-fwd-add;
# residual_fwd_add.py, quack gemm_add): no separate bias-dropout-add kernel per sublayer.
_CS46 = {**_CS44, "residual_fwd_add": True}
# cs45 + cs46 (llada-v1-attn-masked-resid-add): the last layer's masked-row O-proj also adds the (gathered) residual
# in its GEMM epilogue.
_CS48 = {**_CS45, "residual_fwd_add": True}
# cs48 without the per-bucket gradient NaN/Inf check (llada-v1-grad-nan-check; grad_nan_check.py): cs49 turns it off
# (MCore's default), cs50 keeps it but defers the 198 per-step host syncs to one flag read before the optimizer update.
_CS49 = {**_CS48, "grad_nan_check": "off", "set": {**_CS48["set"], "ddp.check_for_nan_in_grad": False}}
_CS50 = {**_CS48, "grad_nan_check": "deferred"}
# cs50 with less cast / scale glue (llada-v1-cast-trim; needs EXTRA_PYTHONPATH=ref/fa4_probe/fp8bwd_v5 for FA4's
# return_dq_accum): the RoPE backward reads dQ straight from FA4's fp32 accumulator (FA4's dQ postprocess and the bf16
# dQ round trip are gone), the FA4 FP8 scale vector is one launch instead of ~12, and the fused-MLP amax/scale_inv
# finalize is one launch instead of 3 / 5. Same float32 operations as cs50 (bit-exact, test_cast_trim.py).
_CS52 = {**_CS50, "env": {**_CS50.get("env", {}), "LLADA_DQ_ACCUM_ROPE": "1", "LLADA_FA4_FUSED_SCALES": "1",
                          "LLADA_AMAX_FINALIZE": "1"}}
# cs52 + delayed scaling for the attention Q/K/V FP8 cast: scale from this layer's amax history (like the linears),
# amax recorded inside the cast kernel; drops the separate amax pass over Q/K/V. Numerics change (stale scale,
# saturating cast).
_CS53 = {**_CS52, "env": {**_CS52["env"], "LLADA_QKV_DELAYED": "1"}}
# cs52 / cs53 with the accumulator read in its native 16-byte runs (rope_bwd_fp8._rope_bwd_cast_acc2_kernel): cs52's
# per-element gather made the fused kernel slower than the two kernels it replaced (493 vs 310 us); this one is 193 us.
_CS54 = {**_CS52, "env": {**_CS52["env"], "LLADA_DQ_ACC_V2": "1"}}
_CS55 = {**_CS53, "env": {**_CS53["env"], "LLADA_DQ_ACC_V2": "1"}}
# cs54 with each residual-stream gradient add folded into the RMSNorm backward of the same tensor, and the producer
# GEMM's FP8 E5M2 grad cast done in that kernel too (resid_grad_fold.py + rmsnorm_bwd_fused.py); cs58 without the cast.
_CS57 = {**_CS54, "resid_grad_fold": True}
_CS58 = {**_CS57, "env": {**_CS57["env"], "LLADA_RESID_GRAD_CAST": "0"}}
# cs54 with TE's RMSNorm forward -> FP8 (linear_qkv's norm and the MLP's) replaced by a pipelined Triton kernel with the
# same math (rmsnorm_fwd_fp8.py; 52 vs 88 us standalone).
_CS59 = {**_CS54, "rmsnorm_fwd_fp8": True}
# cs58 (fold, no cast) + cs59 (Triton RMSNorm forward -> FP8): the two winners of the 2026-12-20 A/Bs stacked.
_CS60 = {**_CS58, "rmsnorm_fwd_fp8": True}
# cs60 with the LM-head cross entropy writing the logit gradient directly in FP8 E5M2 (ce_fp8.py): replaces TE's CE
# forward / backward and the gradient's separate amax + cast passes; same scale, ~3e-7 of FP8 bytes differ.
_CS65 = {**_CS60, "ce_fp8": True}
# cs60 with the last layer's masked-row rank computed by a cumsum along the contiguous dim (exact; llada-v1-scan-fix).
_CS62 = {**_CS60, "fast_scan": True}
# cs60 without per-micro-batch host syncs around the masked rows and loss (sync_free_select.py; same values).
_CS63 = {**_CS60, "sync_free_select": True}
# cs60 with the step's per-sequence noise levels drawn globally and snake-dealt to the DP ranks so masked-token work
# is balanced across ranks (mask_balance.py; same batch distribution, not bit-identical).
_CS64 = {**_CS60, "mask_balance": True}
# Stack of the nsys-guided changes on cs60: cs62 + cs63 + cs64 + cs65.
_CS66 = {**_CS65, "fast_scan": True, "sync_free_select": True, "mask_balance": True}
# cs66 without the mask balance (cs64 changes the random masks; the others keep cs60's numerics or ~3e-7 of FP8 bytes).
_CS67 = {**_CS65, "fast_scan": True, "sync_free_select": True}
# cs66 with FA4's dQ partial sums reduce-added in bf16 instead of fp32 (FA4 build fp8bwd_v7, FA4_DQ_BF16=1): halves
# the backward's L2 reduce traffic; ~1% extra relative dQ error under the FP8 backward's own ~7%. Numerics change.
_CS68 = {**_CS66, "env": {**_CS66["env"], "FA4_DQ_BF16": "1"}}
# cs68 with every 4th exp2 pair of the FA4 backward's P recompute on the FMA pipe (degree-3 polynomial, as FA4's
# forward does; FA4 build fp8bwd_v9, FA4_BWD_EX2_EMU=4). Probe 45382: ~1.5% less backward time, same dQ/dK/dV error.
_CS69 = {**_CS68, "env": {**_CS68["env"], "FA4_BWD_EX2_EMU": "4"}}
# cs71: cs69 + attention Q/K/V FP8 cast on delayed scaling (cs53 kernel: one RoPE pass, no amax pre-pass)
_CS71 = {**_CS69, "env": {**_CS69["env"], "LLADA_QKV_DELAYED": "1"}}
# cs72: cs71 + attention output O written as FP8 by cuDNN with linear_proj's delayed input scale (o_fp8.py): no O-proj
# input cast, FA4 backward reads the E4M3 O. Needs EXTRA_PYTHONPATH=ref/fa4_probe/fp8bwd_v12.
_CS72 = {**_CS71, "o_fp8": True, "env": {**_CS71["env"], "LLADA_O_FP8": "1"}}
# cs76: cs72 + RoPE and the delayed FP8 cast of Q / K / V in the QKV GEMM's epilogue (qkv_rope_epi.py; quack exact
# cos / sin table epilogue, bit-identical FP8 Q / K / V). The bf16 mixed QKV is no longer written and re-read; Q / K
# reach the attention with their head dim in RoPE-pair order and rope_bwd_fp8's pair-order kernel maps dQ / dK back.
_CS76 = {**_CS72, "qkv_rope_epi": True}
# cs73: cs72 + rank load rebalance (rank_rebalance.py): the per-step noise levels are dealt unevenly across DP ranks,
# steered by each rank's measured finish time, so the slowest GPU gets fewer masked rows and the others wait less.
_CS73 = {**_CS72, "rank_rebalance": True}
# cs77: cs73 + attention dO quantized without TE's amax scan (fa4_fp8_bwd.py LLADA_DO_DELAYED): one cast pass that also
# collects amax; the scale is predicted from the layer above (see fa4_fp8_bwd.py). Changes dO rounding.
_CS77 = {**_CS73, "env": {**_CS73["env"], "LLADA_DO_DELAYED": "1"}}
# cs78: cs77 with x16 headroom on the predicted dO scale (target 28 of 448). At x2 (cs77) the loss drifts up from
# iteration 60 (+1.7% at 81-100, jobs 46122/46128: the prediction error grows as training moves on and dO saturates);
# at x16 it is back on cs73's curve (job 46130). E4M3 is floating point, so the headroom costs range, not precision.
_CS78 = {**_CS77, "env": {**_CS77["env"], "LLADA_DO_TARGET": "28"}}
# cs79: cs78 + cs76's QKV epilogue (exact table variant), restacked.
_CS79 = {**_CS78, "qkv_rope_epi": True}
# cs80: cs79 with cos / sin computed in the epilogue (quack MUFU sincos, 256x256 tiles) instead of loaded from a table,
# and without the bf16 rounding steps: -17% J per call vs GEMM + pass in probe 46016, but ~2.9% of Q / K FP8 codes
# differ by one from cs72's.
_CS80 = {**_CS79, "env": {**_CS79["env"], "LLADA_QKV_ROPE_EPI_MUFU": "1"}}
# cs81: cs78 with layer 1's dO also on the predicted scale (only the top layer stays on current scaling).
_CS81 = {**_CS78, "env": {**_CS78["env"], "LLADA_DO_CS_LAYERS": ""}}

PRESETS = {
    "p0_baseline": _P0,
    "p1_tp1": _P1,
    "p2_tp1_mbs2": _P2,
    "p3_dp_overlap": _P3,
    "p4_fusions": _P4,
    "p5_lmhead_mxfp8": _P5,
    "p6_bf16_grad_reduce": _P6,
    "p4a_rope_fusion_only": _P4A,
    "p4b_swiglu_fusion_only": _P4B,
    "p7_mbs4": _P7,
    "p8_cudagraph_te": _P8,
    "p9_fp8_attention": _P9,
    "cs4_fp8cs_mbs4": _CS4,
    "cs6_fp8cs_mbs3": _CS6,
    "cs7_fp8cs_mbs3_fused_mlp": _CS7,
    "cs9_fp8cs_mbs3_fused_mlp_qkv_rope": _CS9,
    "cs10_fp8cs_mbs3_rope_fp8_triton": _CS10,
    "cs11_fp8cs_rope_fp8_local_dpa_amax": _CS11,
    "cs13_cs11_masked_logits": _CS13,
    "cs14_cs13_fp8_lm_head": _CS14,
    "cs18_cs14_fa4_fp8_bwd": _CS18,
    "cs20_cs18_delayed_scaling": _CS20,
    "cs21_cs20_amax_hist16": _CS21,
    "cs22_cs21_triton_swiglu": _CS22,
    "cs23_cs22_ds_amax_every8": _CS23,
    "cs8_fp8cs_mbs4_fused_mlp": _CS8,
    "cs5_fp8cs_bf16_moments_mbs4": _CS5,
    "cs1_fp8cs_recipe": _CS1,
    "cs2_fp8cs_all_layers": _CS2,
    "cs3_fp8cs_all_layers_fp8_params": _CS3,
    "cs33_cs23_rope_bwd_fp8": _CS33,
    "cs35_cs33_lm_head_cs": _CS35,
    "cs37_cs35_fc1_swiglu": _CS37,
    "cs38_cs37_quack_256x256": _CS38,
    "cs39_cs37_fc2_dswiglu": _CS39,
    "cs41_cs39_lmhead_pad_ce": _CS41,
    "cs42_cs41_embed_ids_t": _CS42,
    "cs43_cs42_embed_sparse_wgrad": _CS43,
    "cs44_cs43_masked_last_layer": _CS44,
    "cs45_cs44_masked_last_attn": _CS45,
    "cs46_cs44_residual_fwd_add": _CS46,
    "cs48_cs45_residual_fwd_add": _CS48,
    "cs49_cs48_grad_nan_check_off": _CS49,
    "cs50_cs48_grad_nan_check_deferred": _CS50,
    "cs52_cs50_cast_trim": _CS52,
    "cs53_cs52_qkv_delayed": _CS53,
    "cs54_cs52_dq_acc_v2": _CS54,
    "cs55_cs53_dq_acc_v2": _CS55,
    "cs57_cs54_resid_grad_fold": _CS57,
    "cs58_cs57_no_cast": _CS58,
    "cs59_cs54_rmsnorm_fwd_fp8": _CS59,
    "cs60_cs58_cs59": _CS60,
    "cs65_cs60_ce_fp8": _CS65,
    "cs62_cs60_fast_scan": _CS62,
    "cs63_cs60_sync_free_select": _CS63,
    "cs64_cs60_mask_balance": _CS64,
    "cs66_cs65_cs62_cs63_cs64": _CS66,
    "cs67_cs65_cs62_cs63": _CS67,
    "cs68_cs66_dq_bf16": _CS68,
    "cs69_cs68_bwd_ex2_emu4": _CS69,
    "cs71_cs69_qkv_delayed": _CS71,
    "cs72_cs71_o_fp8": _CS72,
    "cs76_cs72_qkv_rope_epi": _CS76,
    "cs73_cs72_rank_rebalance": _CS73,
    "cs77_cs73_do_delayed": _CS77,
    "cs78_cs77_do_headroom16": _CS78,
    "cs79_cs78_qkv_rope_epi": _CS79,
    "cs80_cs79_qkv_rope_epi_mufu": _CS80,
    "cs81_cs78_do_layer1": _CS81,
}


def _apply_preset_env(preset) -> None:
    """Set a preset's env vars. TE is already imported here, so also update module globals it read at import."""
    import os

    env = preset.get("env", {})
    os.environ.update(env)
    if "NVTE_DPA_FP8DS_REDUCE_AMAX" in env:
        from transformer_engine.pytorch.attention.dot_product_attention import dot_product_attention as te_dpa

        te_dpa._dpa_fp8ds_reduce_amax = env["NVTE_DPA_FP8DS_REDUCE_AMAX"] == "1"


def _apply_preset(cfg, preset) -> None:
    for path, value in preset["set"].items():
        obj = cfg
        *parents, leaf = path.split(".")
        for name in parents:
            obj = getattr(obj, name)
        if not hasattr(obj, leaf):
            raise AttributeError(f"preset key {path!r} does not exist on {type(obj).__name__}")
        setattr(obj, leaf, value)


def _enable_fp8_lm_head() -> None:
    """Build the LM head as TE's FP8 linear for any FP8 recipe, not only MXFP8 (MCore is not modified).

    GPTModel picks TELMHeadColumnParallelLinear when megatron.core.fp8_utils.is_mxfp8_output_proj_active(config)
    is true (gpt_model.py imports the name; the TE class re-imports it from fp8_utils to validate). Both
    references are replaced with a check that only needs FP8 enabled. The TE head runs its GEMMs under
    get_fp8_context(config), i.e. the configured recipe.
    """
    import megatron.core.fp8_utils as fp8_utils
    import megatron.core.models.gpt.gpt_model as gpt_model

    def fp8_lm_head_active(config) -> bool:
        return bool(getattr(config, "fp8", False))

    fp8_utils.is_mxfp8_output_proj_active = fp8_lm_head_active
    gpt_model.is_mxfp8_output_proj_active = fp8_lm_head_active


def _lm_head_current_scaling() -> None:
    """Run the TE LM head under per-tensor current scaling while the rest of the model keeps the outer recipe.

    TELMHeadColumnParallelLinear.forward enters `get_fp8_context(self.config)` (imported from fp8_utils at call
    time), which builds the configured (delayed) recipe. While the head's forward runs, that name returns a
    Float8CurrentScaling autocast instead; the backward GEMMs use the recipe captured in the forward. Active only
    when LLADA_LM_HEAD_RECIPE=current (preset env), so one process can build presets with and without it.
    """
    import functools
    import os

    import megatron.core.fp8_utils as fp8_utils
    import transformer_engine.pytorch as te
    from megatron.core.extensions.transformer_engine import TELMHeadColumnParallelLinear
    from transformer_engine.common.recipe import Float8CurrentScaling, Format

    if getattr(TELMHeadColumnParallelLinear.forward, "_lm_head_cs", False):
        return
    recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
    orig_fwd = TELMHeadColumnParallelLinear.forward
    stats = {"calls": 0}

    def cs_context(config, *args, **kwargs):
        if not getattr(config, "fp8", False):
            return orig_ctx(config, *args, **kwargs)
        return te.fp8_autocast(enabled=True, fp8_recipe=recipe, fp8_group=None)

    orig_ctx = fp8_utils.get_fp8_context

    @functools.wraps(orig_fwd)
    def forward(self, *args, **kwargs):
        if os.environ.get("LLADA_LM_HEAD_RECIPE") != "current":
            return orig_fwd(self, *args, **kwargs)
        stats["calls"] += 1
        if stats["calls"] == 1:
            print("[lm_head_cs] LM head under nested Float8CurrentScaling (HYBRID)", flush=True)
        saved = fp8_utils.get_fp8_context
        fp8_utils.get_fp8_context = cs_context
        try:
            return orig_fwd(self, *args, **kwargs)
        finally:
            fp8_utils.get_fp8_context = saved

    forward._lm_head_cs = True
    TELMHeadColumnParallelLinear.forward = forward


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hf-path", required=True)
    p.add_argument("--preset", default="p0_baseline", choices=sorted(PRESETS))
    p.add_argument("--tp", type=int, default=None, help="override the preset's TP")
    p.add_argument("--mbs", type=int, default=None, help="override the preset's MBS")
    p.add_argument("--gbs", type=int, default=512)
    p.add_argument("--seq", type=int, default=8192)
    p.add_argument("--precision", default="bf16_with_mxfp8_mixed")
    p.add_argument("--mask-token-id", type=int, default=126336)
    args, cli_overrides = p.parse_known_args()
    preset = PRESETS[args.preset]
    args.precision = preset.get("precision", args.precision)
    args.tp = preset["tp"] if args.tp is None else args.tp
    args.mbs = preset["mbs"] if args.mbs is None else args.mbs

    def provider():
        prov = AutoBridge.from_hf_pretrained(args.hf_path, trust_remote_code=True).to_megatron_provider(
            load_weights=False
        )
        prov.perform_initialization = True  # random init (throughput run)
        return prov

    # Same hyperparameters as nemotron_labs_diffusion_8b_pretrain_config, which the earlier dLLM
    # baselines used, except the model and sequence length.
    cfg = _nemotron_labs_diffusion_common(
        model_provider=provider,
        tensor_parallelism=args.tp,
        micro_batch_size=args.mbs,
        global_batch_size=args.gbs,
        seq_length=args.seq,
        train_iters=12500,
        lr=1e-5,
        min_lr=1e-6,
        lr_decay_style="WSD",
        lr_warmup_fraction=0.01,
        lr_wsd_decay_iters=2500,
        eval_interval=5000,
        save_interval=5000,
        tokenizer_model=None,  # NullTokenizer; vocab set below
        # Object, not the recipe name, so presets/overrides can reach mixed_precision.* fields.
        precision_config=get_mixed_precision_config(args.precision),
    )
    _apply_preset(cfg, preset)
    _apply_preset_env(preset)
    if preset.get("fp8_lm_head"):
        _enable_fp8_lm_head()
    if preset.get("lm_head_cs"):
        _lm_head_current_scaling()
    if preset.get("rope_fp8"):
        import rope_fp8  # lambda/dllm/rope_fp8.py (script dir is on sys.path)

        rope_fp8.install()
    if preset.get("fa4_fp8_bwd"):
        import fa4_fp8_bwd  # lambda/dllm/fa4_fp8_bwd.py

        fa4_fp8_bwd.install()
    if preset.get("attn_cs_nested"):
        import attn_cs_nested  # lambda/dllm/attn_cs_nested.py; wraps what rope_fp8.install() patched

        attn_cs_nested.install()
    if preset.get("swiglu_fp8"):
        import swiglu_fp8  # lambda/dllm/swiglu_fp8.py

        swiglu_fp8.install()
    if preset.get("fc1_swiglu"):
        import fc1_swiglu_fp8  # lambda/dllm/fc1_swiglu_fp8.py

        fc1_swiglu_fp8.install()
    if preset.get("fc2_dswiglu"):
        import fc2_dswiglu_fp8  # lambda/dllm/fc2_dswiglu_fp8.py; needs fc1_swiglu's interleaved h

        fc2_dswiglu_fp8.install()
    if preset.get("residual_fwd_add"):
        import residual_fwd_add  # lambda/dllm/residual_fwd_add.py; before the masked-row hooks,
        # which wrap its forward_post_core_attn and pass it the gathered residual

        residual_fwd_add.install()
        if preset.get("resid_grad_fold"):
            import resid_grad_fold  # lambda/dllm/resid_grad_fold.py; hooks residual_fwd_add's fused GEMM + add

            resid_grad_fold.install()
    if preset.get("o_fp8"):
        import o_fp8  # lambda/dllm/o_fp8.py; after residual_fwd_add (reads its linear_proj op sequence)

        o_fp8.install()
    if preset.get("rmsnorm_fwd_fp8"):
        import rmsnorm_fwd_fp8  # lambda/dllm/rmsnorm_fwd_fp8.py

        rmsnorm_fwd_fp8.install()
    if os.environ.get("LLADA_STEP_PROBE"):
        import step_probe  # lambda/dllm/step_probe.py (measurement only)

        step_probe.install()
    if preset.get("grad_nan_check") or os.environ.get("LLADA_INJECT_NAN_GRAD_ITER"):
        import grad_nan_check  # lambda/dllm/grad_nan_check.py

        grad_nan_check.install(preset.get("grad_nan_check"))  # None: injector only (Megatron check as configured)
    if preset.get("masked_last_attn"):
        import last_layer_attn_masked  # lambda/dllm/last_layer_attn_masked.py; installs last_layer_masked too

        last_layer_attn_masked.install()
        last_layer_attn_masked.FAST_SCAN = bool(preset.get("fast_scan"))
    elif preset.get("masked_last_layer"):
        import last_layer_masked  # lambda/dllm/last_layer_masked.py

        last_layer_masked.install()
    if preset.get("ce_fp8"):
        import ce_fp8  # lambda/dllm/ce_fp8.py

        ce_fp8.install()
    if preset.get("mask_balance"):
        import mask_balance  # lambda/dllm/mask_balance.py; before sync_free_select, which wraps its masking

        if preset.get("rank_rebalance"):
            import rank_rebalance  # lambda/dllm/rank_rebalance.py (cs73)

            rank_rebalance.install()
            mask_balance.install(deal=rank_rebalance.deal)
        else:
            mask_balance.install()
    if preset.get("sync_free_select"):
        import sync_free_select  # lambda/dllm/sync_free_select.py; after grad_nan_check and last_layer_attn_masked

        sync_free_select.install()
    if preset.get("embed_ids_t"):
        import embed_fast  # lambda/dllm/embed_fast.py

        embed_fast.install_ids_t()
    if preset.get("embed_sparse_wgrad"):
        import embed_fast

        embed_fast.install_sparse_wgrad(args.mask_token_id)
    if preset.get("rope_bwd_fp8"):
        import rope_bwd_fp8  # lambda/dllm/rope_bwd_fp8.py; hooks rope_fp8's backward (after rope_fp8.install)

        rope_bwd_fp8.install()
    if preset.get("qkv_rope_epi"):
        import qkv_rope_epi  # lambda/dllm/qkv_rope_epi.py; after rope_fp8.install() and rope_bwd_fp8.install()

        qkv_rope_epi.install()
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    # LLaDA is bidirectional: never build/ship the dataset's causal mask (MDLMStep passes attention_mask=None).
    cfg.dataset.skip_getting_attention_mask_from_dataset = True

    merged, excluded = create_omegaconf_dict_config(cfg)
    if cli_overrides:
        merged = parse_hydra_overrides(merged, cli_overrides)
    apply_overrides(cfg, OmegaConf.to_container(merged, resolve=True), excluded)
    if get_rank_safe() == 0:
        print(f"preset={args.preset} tp={args.tp} mbs={args.mbs} set={preset['set']}"
              f" masked_logits_only={bool(preset.get('masked_logits'))}"
              f" masked_last_layer={bool(preset.get('masked_last_layer'))}"
              f" masked_last_attn={bool(preset.get('masked_last_attn'))}", flush=True)
        cfg.print_yaml()

    pretrain(config=cfg, forward_step_func=MDLMStep(mask_token_id=args.mask_token_id,
                                                       masked_logits_only=bool(preset.get("masked_logits")),
                                                       masked_logits_pad_ce=bool(preset.get("masked_logits_pad_ce")),
                                                       masked_last_layer=bool(preset.get("masked_last_layer"))))

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
