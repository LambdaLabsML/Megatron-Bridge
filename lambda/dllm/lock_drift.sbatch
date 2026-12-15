#!/bin/bash
#SBATCH -J dllm-drift
#SBATCH -p cpu_1
#SBATCH --qos=cpu
#SBATCH --cpus-per-task=4
#SBATCH -t 00:15:00
#SBATCH -o /data/dj-dllms-optimization/logs/%x-%j.out
srun --container-image=/data/dj-dllms-optimization/containers/nemo_26.10.01.sqsh --container-mounts=/data:/data --no-container-mount-home \
  bash -c 'python -c "import sys;print(sys.executable)"; python /data/dj-dllms-optimization/Megatron-Bridge-v0.7.1/lambda/dllm/lock_drift.py'
