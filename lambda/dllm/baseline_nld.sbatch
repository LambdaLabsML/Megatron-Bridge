#!/bin/bash
# Baseline: Nemotron-Labs-Diffusion ar_to_dlm (sbd_block_diff) throughput on one node.
# Stock recipe from Megatron-Bridge v0.7.1 (nemotron_labs_diffusion_<size>_pretrain_config); deviations are
# only what a throughput run with no checkpoint/data needs (listed in OVERRIDES).
#   sbatch --gpus-per-node=8 scripts/baseline_nld.sbatch                  # 8B, TP4 x DP2 (recipe layout)
#   NGPU=4 sbatch --gpus-per-node=4 scripts/baseline_nld.sbatch   # 8B, TP4 x DP1 (do NOT use --export=: env retrieval fails on this cluster)
#SBATCH -J dllm-nld-baseline
#SBATCH -p b200_1
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH -t 01:30:00
#SBATCH -o /data/dj-dllms-optimization/logs/%x-%j.out

SIZE=${SIZE:-8b}
NGPU=${NGPU:-8}
GBS=${GBS:-512}          # recipe default
ITERS=${ITERS:-7}         # 1-3 = compile/warmup; 4-7 steady (8B: +-0.05%). Enough to read TFLOP/s, not a training run
HF=mistralai/Ministral-3-${SIZE^^}-Base-2512
RUN=/data/dj-dllms-optimization/runs/nld${SIZE}_g${NGPU}_gbs${GBS}${TAG:+_$TAG}_${SLURM_JOB_ID}   # TAG e.g. mxfp8
mkdir -p $RUN

CFG=$(ls /data/dj-dllms-optimization/hf/hub/models--mistralai--Ministral-3-${SIZE^^}-Base-2512/snapshots/*/config.json | head -1)
VOCAB=$(python3 -c "import json;c=json.load(open('$CFG'));print(c.get('text_config',c)['vocab_size'])")

OVERRIDES=(
  model.perform_initialization=true   # recipe sets False (expects a checkpoint); random init for throughput
  # Ministral-3 HF tokenizer loads as MistralCommonBackend (transformers 5.17), which MCore's HF wrapper
  # can't handle (no sep_token). Mock data needs no text tokenizer; NullTokenizer with the model's exact
  # vocab keeps vocab_size/padding identical (setup.py::_validate_and_set_vocab_size).
  tokenizer.tokenizer_type=NullTokenizer
  tokenizer.tokenizer_model=null
  tokenizer.vocab_size=$VOCAB
  train.train_iters=$ITERS
  train.global_batch_size=$GBS
  train.eval_iters=0                  # no validation
  checkpoint.save=null                # no checkpoint writes
  checkpoint.load=null
  logger.log_interval=1
  logger.tensorboard_dir=$RUN/tb
)
# Extra one-off overrides, space-separated (e.g. EXTRA='model.cross_entropy_fusion_impl=native')
OVERRIDES+=( ${EXTRA:-} )

echo "job=$SLURM_JOB_ID node=$(hostname) size=$SIZE ngpu=$NGPU gbs=$GBS iters=$ITERS hf=$HF run=$RUN"
echo "overrides: ${OVERRIDES[*]}"

srun --container-image=/data/dj-dllms-optimization/containers/nemo_26.10.01.sqsh \
     --container-mounts=/data:/data --no-container-mount-home \
     bash -c "
source /data/dj-dllms-optimization/Megatron-Bridge-v0.7.1/lambda/dllm/env.sh
export HF_HUB_OFFLINE=1           # config + tokenizer pre-fetched to \$HF_HOME
cd $RUN
nvidia-smi --query-gpu=index,name,memory.used --format=csv
cd \$MB && echo bridge=\$(git rev-parse --short HEAD) mcore=\$(git -C 3rdparty/Megatron-LM rev-parse --short HEAD) && cd $RUN
python -m torch.distributed.run --nproc_per_node=$NGPU \
  \$MB/examples/models/nemotron_labs_diffusion/ar_to_dlm.py \
  --model-size $SIZE --hf-path $HF ${OVERRIDES[*]}
"
rc=$?
python3 /data/dj-dllms-optimization/Megatron-Bridge-v0.7.1/lambda/dllm/dllm_flops.py --config $CFG --log /data/dj-dllms-optimization/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out \
  --ngpu $NGPU --gbs $GBS --skip 3 | tee $RUN/summary.txt
exit $rc
