#!/bin/bash
# LLaDA-8B masked-diffusion (MDLM) throughput baseline on one node.
#   NGPU=4 sbatch --gpus-per-node=4 lambda/dllm/baseline_llada.sbatch                       # p0_baseline: TP4, GBS512, seq 8192, MXFP8
#   PRESET=p3_dp_overlap NGPU=4 sbatch --gpus-per-node=4 lambda/dllm/baseline_llada.sbatch  # a named preset (train_llada_mdlm.py PRESETS)
#   NGPU=1 TP=1 GBS=8 ITERS=10 LAYERS=8 sbatch -J dllm-llada-smoke --gpus-per-node=1 lambda/dllm/baseline_llada.sbatch
# TP / MBS default to the preset's values; set them only to override it.
# Pass variables via the shell environment, never `sbatch --export=` (jobs get held on this cluster).
#SBATCH -J dllm-llada
#SBATCH -p b200_1
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=48
#SBATCH -t 01:00:00
#SBATCH -o /data/dj-dllms-optimization/logs/%x-%j.out

# MB: which checkout (git worktree) to run; set it to run a branch other than the main checkout's.
export MB=${MB:-/data/dj-dllms-optimization/Megatron-Bridge-v0.7.1}
BRANCH=$(git -C $MB branch --show-current)
NGPU=${NGPU:-4}
PRESET=${PRESET:-p0_baseline}
GBS=${GBS:-512}
SEQ=${SEQ:-8192}
ITERS=${ITERS:-5}            # throughput ablation, not training: iter 1 = warmup, step time is flat from iter 2 (<0.1% spread)
SKIP=${SKIP:-2}              # iterations excluded from the steady-state median (iters 3-5 measured)
PREC=${PREC:-bf16_with_mxfp8_mixed}
HFDIR=$(ls -d /data/dj-dllms-optimization/hf/hub/models--GSAI-ML--LLaDA-8B-Base/snapshots/* | head -1)
RUN=/data/dj-dllms-optimization/runs/${BRANCH//\//_}/llada8b_${PRESET}_g${NGPU}${TP:+_tp$TP}${MBS:+_mbs$MBS}_gbs${GBS}_s${SEQ}_${PREC}${LAYERS:+_L$LAYERS}_${SLURM_JOB_ID}
mkdir -p $RUN

OVERRIDES=(
  train.train_iters=$ITERS
  train.eval_iters=0
  checkpoint.save=null
  checkpoint.load=null
  logger.log_interval=1
  logger.tensorboard_dir=$RUN/tb
)
[ -n "${LAYERS:-}" ] && OVERRIDES+=( model.num_layers=$LAYERS )   # smoke only
OVERRIDES+=( ${EXTRA:-} )

echo "job=$SLURM_JOB_ID node=$(hostname) branch=$BRANCH mb=$MB ngpu=$NGPU preset=$PRESET tp=${TP:-preset} mbs=${MBS:-preset} gbs=$GBS seq=$SEQ prec=$PREC iters=$ITERS run=$RUN"
echo "overrides: ${OVERRIDES[*]}"

srun --container-image=/data/dj-dllms-optimization/containers/nemo_26.10.01.sqsh \
     --container-mounts=/data:/data --no-container-mount-home \
     bash -c "
source $MB/lambda/dllm/env.sh
export HF_HUB_OFFLINE=1
${EXTRA_PYTHONPATH:+export PYTHONPATH=$EXTRA_PYTHONPATH:\$PYTHONPATH}
cd \$MB && echo bridge=\$(git rev-parse --short HEAD) branch=\$(git branch --show-current) mcore=\$(git -C \$MCORE rev-parse --short HEAD) mcore_dirty=\$(git -C \$MCORE status --short --untracked-files=no | wc -l) && cd $RUN
python -m torch.distributed.run --nproc_per_node=$NGPU ${MASTER_PORT:+--master_port=$MASTER_PORT} $MB/lambda/dllm/train_llada_mdlm.py \
  --hf-path $HFDIR --preset $PRESET ${TP:+--tp $TP} ${MBS:+--mbs $MBS} --gbs $GBS --seq $SEQ --precision $PREC ${OVERRIDES[*]}
"
rc=$?
python3 $MB/lambda/dllm/dllm_flops.py --mode mdlm --config $HFDIR/config.json \
  --seq $SEQ ${LAYERS:+--layers $LAYERS} --log /data/dj-dllms-optimization/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out \
  --ngpu $NGPU --gbs $GBS --skip $SKIP $([[ $PRESET == *masked_logits* ]] && echo --masked-logits) | tee $RUN/summary.txt
exit $rc
