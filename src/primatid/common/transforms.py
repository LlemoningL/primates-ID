# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""Data augmentation / evaluation transforms — single source of truth.

ImageNet normalization, fixed by design (not parameterized).
Train: RandomResizedCrop(224, scale=(0.8, 1.0)) + RandomHorizontalFlip.
Eval:  Resize(256) -> CenterCrop(224).
"""
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TFM_CROP_SIZE = 224
TFM_EVAL_RESIZE = 256
TFM_TRAIN_RRC_SCALE = [0.8, 1.0]
TFM_FLIP_P = 0.5

TFM_TRAIN = transforms.Compose([
    transforms.RandomResizedCrop(TFM_CROP_SIZE, scale=tuple(TFM_TRAIN_RRC_SCALE)),
    transforms.RandomHorizontalFlip(p=TFM_FLIP_P),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

TFM_EVAL = transforms.Compose([
    transforms.Resize(TFM_EVAL_RESIZE),
    transforms.CenterCrop(TFM_CROP_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
