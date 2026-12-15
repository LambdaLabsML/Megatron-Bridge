#!/bin/bash
#SBATCH -J dllm-attn-bench
#SBATCH -p b200_1
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 00:30:00
#SBATCH -o /data/dj-dllms-optimization/logs/%x-%j.out
# usage: MB=<worktree> sbatch -w ml-16-b200-node-002 $MB/lambda/dllm/attn_bench.sbatch
srun --container-image=/data/dj-dllms-optimization/containers/nemo_26.10.01.sqsh \
     --container-mounts=/data:/data --no-container-mount-home \
     bash -c "
source $MB/lambda/dllm/env.sh
cd $MB/lambda/dllm
python -c 'import torch; print(\"cudnn\", torch.backends.cudnn.version())'
python attn_bench.py fp8cs_default fp8cs
NVTE_DPA_FP8_RECIPE=DelayedScaling python attn_bench.py fp8_delayed fp8cs
NVTE_DPA_FP8CS_O_in_F16=0 python attn_bench.py fp8cs_O_fp8 fp8cs
NVTE_FP8_DPA_BWD=0 python attn_bench.py fp8_fwd_bf16_bwd fp8cs
NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 python attn_bench.py fp8cs_deterministic fp8cs
python attn_bench.py mxfp8 mxfp8
python attn_bench.py bf16 bf16
NVTE_FUSED_ATTN=0 NVTE_FLASH_ATTN=1 python attn_bench.py bf16_flash_attn bf16
"
