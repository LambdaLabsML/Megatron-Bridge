#!/bin/bash
#SBATCH -J dllm-envcheck
#SBATCH -p b200_1
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 00:20:00
#SBATCH -o /data/dj-dllms-optimization/logs/%x-%j.out
srun --container-image=/data/dj-dllms-optimization/containers/nemo_26.10.01.sqsh \
     --container-mounts=/data:/data --no-container-mount-home \
     bash -c 'source /data/dj-dllms-optimization/Megatron-Bridge-v0.7.1/lambda/dllm/env.sh && python -I -c "import sys" && python /data/dj-dllms-optimization/Megatron-Bridge-v0.7.1/lambda/dllm/check_env.py && python /data/dj-dllms-optimization/Megatron-Bridge-v0.7.1/lambda/dllm/lock_drift.py'
