#!/bin/bash
#SBATCH -J dllm-gpu1
#SBATCH -p b200_1
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 00:20:00
#SBATCH -o /data/dj-dllms-optimization/logs/%x-%j.out
# usage: MB=<worktree> [SCRIPT=other.py] [PREFIX="ncu ..."] [ARGS=...] sbatch -w ml-16-b200-node-002 $MB/lambda/dllm/gpu1_script.sbatch
srun --container-image=/data/dj-dllms-optimization/containers/nemo_26.10.01.sqsh \
     --container-mounts=/data:/data --no-container-mount-home \
     bash -c "source $MB/lambda/dllm/env.sh && ${PREFIX:-} python $MB/lambda/dllm/${SCRIPT:-test_rope_fp8.py} ${ARGS:-}"
