#!/bin/bash
#SBATCH -J dllm-import
#SBATCH -p cpu_1
#SBATCH --qos=cpu
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH -t 01:00:00
#SBATCH -o /data/dj-dllms-optimization/logs/%x-%j.out
# Login node can't convert whiteouts (aufs2ovlfs caps) and has 31 GB RAM; do it on the compute node in /dev/shm.
set -x
R=/data/dj-dllms-optimization
OUT=$R/containers/nemo_26.10.01.sqsh
export ENROOT_CONFIG_PATH=$R/.enroot-anon            # anonymous NGC pull; ~/.config/enroot/.credentials is rejected (401)
export ENROOT_CACHE_PATH=$R/.enroot-cache             # 20 GB of layers already downloaded here
export ENROOT_DATA_PATH=/dev/shm/enroot-data-$USER-$SLURM_JOB_ID
export ENROOT_TEMP_PATH=/dev/shm/enroot-tmp-$USER-$SLURM_JOB_ID
export TMPDIR=$ENROOT_TEMP_PATH
mkdir -p $ENROOT_DATA_PATH $ENROOT_TEMP_PATH
trap 'rm -rf $ENROOT_DATA_PATH $ENROOT_TEMP_PATH' EXIT
free -g; df -h /dev/shm
rm -f $OUT
enroot import -o $OUT 'docker://nvcr.io#nvidia/nemo:26.10.01'
rc=$?
echo "enroot import rc=$rc"
ls -la $OUT && unsquashfs -l $OUT | head -3
[ $rc -eq 0 ] && unsquashfs -l $OUT >/dev/null 2>&1
