# Attribution & Licenses

PrimateID is released under Creative Commons Attribution-NonCommercial 4.0
International (**CC BY-NC 4.0**; see `LICENSE`) — non-commercial use only.
It builds on the following upstream projects:

## ExPLoRA (primary source)

The PrimateID pipeline is a derived, parameterized release of the PrimateID
work developed in the ExPLoRA research codebase (Apache-2.0). All training
scripts, evaluation protocols, and metric definitions preserve the behavior of
that codebase.

## DINOv2 (Meta AI)

`src/primatid/dinov2/` is derived from
[DINOv2](https://github.com/facebookresearch/dinov2)
(Emberson et al., 2021; Oquab et al., 2023), Copyright (c) Meta Platforms, Inc.

> **License notice (non-commercial):** the DINOv2 codebase is licensed under
> **CC-BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0
> International). The `src/primatid/dinov2/` subtree inherits that license,
> so use of the DINOv2-derived components is restricted to **non-commercial,
> research use**. The rest of this repository (the data / adaptation / fewshot
> / eval / common utilities) is released under the same CC BY-NC 4.0 terms.

## Other components

- **MAE** (He et al., 2022) — referenced within the DINOv2 codebase (Apache-2.0).
- **SupCon** — supervised contrastive loss adapted from the official
  [SupContrast](https://github.com/HobbitLong/SupContrast) implementation
  (Yonglong Tian, 2020; MIT license), in `src/primatid/fewshot/losses.py`.
- **CircleLoss** — adapted from the official
  [CircleLoss](https://github.com/TinyZeaMays/CircleLoss) implementation
  (Sun et al., CVPR 2020), in `src/primatid/fewshot/losses.py`.


