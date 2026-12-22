# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""Backbone loading — single source of truth for the public package.

Consolidates the N private copies of "load DINOv2 ViT-B/14 + optional LoRA"
into one parameterized function. Behavior is bit-identical to the private
train_one_split.load_model when called with the paper-protocol defaults.
"""
import numpy as np
from collections import OrderedDict

import torch

from primatid.dinov2.models.vision_transformer import vit_base
from primatid.dinov2.utils.train_lora_util import activate_lora

LORA_TARGET_MODULES = ("attn",)
LORA_INCLUDE_ATTN_KEY = False
LORA_INCLUDE_ATTN_PROJ = False


def load_backbone(checkpoint_path, lora_rank=64, with_lora=True, freeze_backbone=True):
    """Load a DINOv2 ViT-B/14 checkpoint, optionally activate LoRA, optionally freeze.

    Accepts either a raw state dict or a DINOv2 training checkpoint with a
    "teacher" entry (backbone.* keys are extracted, prefix stripped).
    img_size is inferred from pos_embed when present (224 otherwise).

    Args:
        checkpoint_path: path to .pth
        lora_rank: LoRA rank (paper protocol: 64)
        with_lora: activate LoRA adapters on attention
        freeze_backbone: freeze everything except LoRA params (if with_lora)
    Returns:
        nn.Module on CPU
    """
    sd_raw = torch.load(checkpoint_path, map_location="cpu")
    if "teacher" in sd_raw:
        sd = OrderedDict()
        for k, v in sd_raw["teacher"].items():
            if k.startswith("backbone."):
                sd[k.replace("backbone.", "")] = v
    else:
        sd = sd_raw
    img_size = 224
    if "pos_embed" in sd:
        n_patches = sd["pos_embed"].shape[1] - 1
        img_size = int(np.sqrt(n_patches)) * 14
    model = vit_base(patch_size=14, num_register_tokens=0, img_size=img_size,
                     block_chunks=0, init_values=1e-5)
    model.load_state_dict(sd, strict=False)
    if with_lora:
        activate_lora(model, LORA_TARGET_MODULES, lora_rank=lora_rank,
                      include_attn_key=LORA_INCLUDE_ATTN_KEY,
                      include_attn_proj=LORA_INCLUDE_ATTN_PROJ)
    if freeze_backbone:
        for n, p in model.named_parameters():
            if with_lora:
                p.requires_grad_("lora_A" in n or "lora_B" in n)
            else:
                p.requires_grad_(False)
    return model


def load_frozen_backbone(checkpoint_path, num_register_tokens=0, img_size_fallback=518):
    """Load a frozen DINOv2 ViT-B/14 backbone for zero-shot / linear-probe eval.

    Unlike load_backbone: no LoRA, and the register-token count is explicit
    (0 = "noreg" checkpoints, 4 = "reg4" checkpoints). img_size is inferred
    from pos_embed when present, else img_size_fallback.
    All parameters frozen; model on CPU (caller moves it to the device).
    """
    sd_raw = torch.load(checkpoint_path, map_location="cpu")
    if "teacher" in sd_raw:
        sd = OrderedDict()
        for k, v in sd_raw["teacher"].items():
            if k.startswith("backbone."):
                sd[k.replace("backbone.", "")] = v
    else:
        sd = sd_raw
    if "pos_embed" in sd:
        n_patches = sd["pos_embed"].shape[1] - 1 - num_register_tokens
        img_size = int(np.sqrt(n_patches)) * 14
    else:
        img_size = img_size_fallback
    model = vit_base(patch_size=14, num_register_tokens=num_register_tokens,
                     img_size=img_size, block_chunks=0, init_values=1e-5)
    msg = model.load_state_dict(sd, strict=False)
    if len(msg.missing_keys) > 0 or len(msg.unexpected_keys) > 0:
        print(f"  Load WARNING: missing={len(msg.missing_keys)} "
              f"unexpected={len(msg.unexpected_keys)}", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model
