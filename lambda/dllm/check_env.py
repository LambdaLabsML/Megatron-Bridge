"""Verify the dLLM training environment: versions, import paths, lockfile drift, GPU."""
import importlib, importlib.metadata as md, re, sys, tomllib
from pathlib import Path

MB = Path("/data/dj-dllms-optimization/Megatron-Bridge-v0.7.1")
print("python", sys.version.split()[0], sys.executable)
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
for mod in ["megatron.core", "megatron.bridge"]:
    m = importlib.import_module(mod)
    print(f"{mod:16s} from {Path(m.__file__).parent}")
    assert str(MB) in m.__file__, f"{mod} is NOT our checkout"

# Every dLLM training entry point must import.
fails = []
for mod in [
    "megatron.bridge.diffusion.common.dllm",
    "megatron.bridge.diffusion.models.common.dgpt_step",
    "megatron.bridge.diffusion.models.nemotron_labs_diffusion",
    "megatron.bridge.diffusion.recipes.nemotron_labs_diffusion.ar_to_dlm",
    "megatron.bridge.diffusion.recipes.nemotron_labs_diffusion.continuous_pretraining",
    "megatron.bridge.diffusion.conversion.nemotron_labs_diffusion",
    "megatron.bridge.diffusion.models.llada15",
    "megatron.bridge.diffusion.conversion.llada15",
    "megatron.bridge.models.diffusion_gemma",
    "megatron.bridge.recipes.diffusion_gemma",
    "megatron.bridge.training.diffusion_gemma_step",
    "megatron.bridge.training.pretrain",
    "transformer_engine.pytorch",
]:
    try:
        importlib.import_module(mod); print("OK  ", mod)
    except Exception as e:
        fails.append(mod); print("FAIL", mod, "->", type(e).__name__, str(e)[:300])

# Lockfile drift for the packages that matter.
lock = tomllib.loads((MB / "uv.lock").read_text())
want = {p["name"]: p.get("version") for p in lock["package"]}
print("\npackage                     locked            installed")
for name in ["torch", "transformer-engine", "transformer-engine-torch", "transformers", "flash-attn",
             "flash-attn-4", "nvidia-resiliency-ext", "megatron-energon", "triton", "numpy", "flashinfer-python",
             "nvidia-modelopt", "accelerate", "safetensors", "einops", "hydra-core", "omegaconf"]:
    try: have = md.version(name)
    except md.PackageNotFoundError: have = "-"
    lk = want.get(name, "-")
    flag = "" if lk in ("-", None) or have.split("+")[0] == str(lk).split("+")[0] else "   <-- differs"
    print(f"{name:27s} {str(lk):17s} {have}{flag}")
print("\nRESULT:", "ALL IMPORTS OK" if not fails else f"{len(fails)} IMPORT FAILURES: {fails}")
