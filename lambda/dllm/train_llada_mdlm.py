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

import torch
from omegaconf import OmegaConf

from megatron.bridge import AutoBridge
from megatron.bridge.diffusion.conversion.llada15 import llada15_bridge  # noqa: F401  (registers LLaDAModelLM with AutoBridge)
from megatron.bridge.diffusion.models.common.mdlm_step import MDLMStep
from megatron.bridge.diffusion.recipes.nemotron_labs_diffusion.ar_to_dlm import _nemotron_labs_diffusion_common
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.utils.omegaconf_utils import (
    apply_overrides,
    create_omegaconf_dict_config,
    parse_hydra_overrides,
)
from megatron.bridge.utils.common_utils import get_rank_safe


logger = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hf-path", required=True)
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--mbs", type=int, default=1)
    p.add_argument("--gbs", type=int, default=512)
    p.add_argument("--seq", type=int, default=8192)
    p.add_argument("--precision", default="bf16_with_mxfp8_mixed")
    p.add_argument("--mask-token-id", type=int, default=126336)
    args, cli_overrides = p.parse_known_args()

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
        precision_config=args.precision,
    )
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    # LLaDA is bidirectional: never build/ship the dataset's causal mask (MDLMStep passes attention_mask=None).
    cfg.dataset.skip_getting_attention_mask_from_dataset = True

    merged, excluded = create_omegaconf_dict_config(cfg)
    if cli_overrides:
        merged = parse_hydra_overrides(merged, cli_overrides)
    apply_overrides(cfg, OmegaConf.to_container(merged, resolve=True), excluded)
    if get_rank_safe() == 0:
        cfg.print_yaml()

    pretrain(config=cfg, forward_step_func=MDLMStep(mask_token_id=args.mask_token_id))

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
