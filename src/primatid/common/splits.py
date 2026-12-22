# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""Split utilities — single source of truth for the public package.

The private codebase contained 7 near-identical copies of kshot_split
(train_one_split.py / train_one_split_metric.py / train_one_split_baseline.py /
run_exp2.py / reeval_kshot_micro.py / eval_baselines.py / eval_feature_retrieval.py).
Audit of the copies (2026-09-20) found three variants that differ ONLY in:

  * eval_baselines: an extra k == -1 mode (50/50 gallery/query: n_gallery = max(1, n//2));
  * eval_feature_retrieval: an extra n_gallery_indivs parameter (open-set: a random
    subset of individuals forms the gallery, the rest stay in query as 同域新个体).

The unified function below reproduces every copy bit-for-bit for all call
shapes actually used:

    kshot_split(labels, k, seed)                  # k >= 1  — training protocol
    kshot_split(labels, -1, seed)                 # linear-probe "all" (50/50)
    kshot_split(labels, k, seed, n_gallery_indivs=N)  # feature-retrieval open-set

All modules import kshot_split from here — drift by construction is eliminated.
"""
import numpy as np


def kshot_split(labels, k, seed, n_gallery_indivs=None):
    """k-shot gallery/query split (deterministic per seed).

    For each (gallery) individual: n_gallery = min(k, n-1) images (or
    max(1, n//2) when k == -1 → 50/50), leaving >=1 query image. Individuals
    whose query side ended up empty get one gallery image demoted back to
    query. Individuals with no gallery image are excluded from the query side
    entirely (a class the classifier never saw in the gallery would guarantee
    0% and unfairly drag macro down).

    With n_gallery_indivs set, only a random subset of individuals (seeded by
    the same RNG, drawn before the per-image choices) may form the gallery;
    non-gallery individuals remain in the query side as the unknown set.

    Args:
        labels: 1D int array of individual/class labels
        k: gallery size per individual; -1 = 50/50 split
        seed: RNG seed
        n_gallery_indivs: optional open-set mode (see above)
    Returns:
        (gallery_mask, query_mask): two boolean arrays of len(labels)
    """
    rng = np.random.RandomState(seed)
    unique_labels = np.unique(labels)
    if n_gallery_indivs is not None:
        rng.shuffle(unique_labels)
        gallery_indivs = unique_labels[:n_gallery_indivs]
    else:
        gallery_indivs = unique_labels
    gallery_mask = np.zeros(len(labels), dtype=bool)
    for lbl in gallery_indivs:
        idx = np.where(labels == lbl)[0]
        n = len(idx)
        if k == -1:
            n_gallery = max(1, n // 2)
        else:
            n_gallery = min(k, n - 1)
        if n_gallery < 1:
            continue
        chosen = rng.choice(idx, size=n_gallery, replace=False)
        gallery_mask[chosen] = True
    query_mask = ~gallery_mask
    # Ensure every gallery individual has at least 1 query image
    for lbl in gallery_indivs:
        idx = np.where(labels == lbl)[0]
        if query_mask[idx].sum() == 0:
            gallery_idx = idx[gallery_mask[idx]]
            if len(gallery_idx) > 0:
                gallery_mask[gallery_idx[0]] = False
                query_mask[gallery_idx[0]] = True
    # Exclude individuals with no gallery image from the query side
    for lbl in gallery_indivs:
        idx = np.where(labels == lbl)[0]
        if gallery_mask[idx].sum() == 0:
            query_mask[idx] = False
    return gallery_mask, query_mask
