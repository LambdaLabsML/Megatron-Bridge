# Lambda dLLM training-efficiency study (Megatron-Bridge v0.7.1)

Goal: tune dense masked-diffusion LM training (LLaDA-8B) on B200 and compare TFLOP/s/GPU against a dense
AR reference of the same size (Llama 3 8B MXFP8, 1,519 TFLOP/s/GPU published). Results: [BASELINES.md](BASELINES.md).

## Branches (fork: LambdaLabsML/Megatron-Bridge)
Stacked on NVIDIA's `v0.7.1` tag, each branch on the one before it:
- `dllm/v0.7.1-fixes`: DGPTStep loss-buffer fix; Megatron-LM submodule pinned to 0a558ef7f (MCore in NeMo 26.10.01).
- `dllm/llada-mdlm`: `MDLMStep`, the LLaDA masked-diffusion training step (`src/megatron/bridge/diffusion/models/common/mdlm_step.py`).
- `dllm/baseline`: this folder (launchers, FLOP accounting, results).
- `llada-v0-param-optimization`: config-only tuning on 4x B200, 831 -> 1,597 TFLOP/s/GPU. See
  [README-param-optimization.md](README-param-optimization.md).
- `dllm/opt-NN-<name>`: one optimization per branch, stacked; review each with a PR against the branch below it
  (base repository LambdaLabsML/Megatron-Bridge, never NVIDIA-NeMo).
- `lambda/dllm`: integration branch with the best combination so far.

## Environment
Container `nvcr.io/nvidia/nemo:26.10.01` (Bridge v0.7.1, torch 2.14 nv26.09, TE 2.21), imported with
`import_container.sbatch`. `env.sh` puts this checkout's `src/` and `3rdparty/Megatron-LM` first on PYTHONPATH,
so the container runs this branch's code. Paths in these scripts assume the checkout lives at
`/data/dj-dllms-optimization/Megatron-Bridge-v0.7.1`.

## Running
    # smoke: 1 GPU, 8 layers
    NGPU=1 TP=1 GBS=8 ITERS=10 LAYERS=8 sbatch -J dllm-llada-smoke --gpus-per-node=1 --cpus-per-task=16 lambda/dllm/baseline_llada.sbatch
    # baseline: 4 GPUs, TP4, GBS512, MBS1, seq 8192, MXFP8
    NGPU=4 sbatch --gpus-per-node=4 lambda/dllm/baseline_llada.sbatch

Pass variables through the shell environment, not `sbatch --export=` (jobs get held with
user_env_retrieval_failed on this cluster). Each run's summary (step time, Megatron and corrected
TFLOP/s/GPU, MFU, tok/s/GPU) is printed by `dllm_flops.py` at the end of the job log.

`baseline_nld.sbatch` (Nemotron-Labs-Diffusion) is kept for reference only; that model is a hybrid AR +
diffusion model and its results are scrapped.
