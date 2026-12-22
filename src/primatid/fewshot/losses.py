"""
SupConLoss and CircleLoss — extracted from official implementations.
- SupCon: github.com/HobbitLong/SupContrast (MIT License, Yonglong Tian 2020)
- Circle: github.com/TinyZeaMays/CircleLoss (Sun et al., CVPR 2020)

Usage in train_one_split_metric.py:
  from losses import SupConLoss, CircleLoss, convert_label_to_similarity
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def individual_split(labels, open_seed, open_frac=1.0 / 3.0, min_known=4, min_unknown=2):
    """Deterministic individual-level split into known/unknown (disjoint).

    Strict open-set protocol helper: 训练个体(known) 与 开集未知个体(unknown) 完全不相交。
    同一 (labels, open_seed, open_frac) 总是产生同一划分 —— 训练脚本与评估脚本必须调用本函数。

    Args:
        labels: 1D int array of individual labels (0..N-1 连续即可)
        open_seed: 随机种子，决定个体划分
        open_frac: unknown 个体比例（默认 ~1/3）
        min_known / min_unknown: 保底个体数
    Returns:
        (known_set, unknown_set): 两个 sorted set of int labels，互不相交且并集=全个体
    """
    unique = np.unique(labels)
    rng = np.random.RandomState(open_seed)
    perm = rng.permutation(len(unique))
    n_unknown = max(min_unknown, int(round(len(unique) * open_frac)))
    n_known = len(unique) - n_unknown
    if n_known < min_known:
        n_known = min_known
        n_unknown = len(unique) - n_known
    n_unknown = max(min_unknown, n_unknown)
    n_known = len(unique) - n_unknown
    known = set(unique[perm[:n_known]].tolist())
    unknown = set(unique[perm[n_known:]].tolist())
    assert known.isdisjoint(unknown), "known/unknown 必须不相交"
    assert len(known) + len(unknown) == len(unique), "known+unknown 必须覆盖全部个体"
    return known, unknown


# ── SupConLoss — from HobbitLong/SupContrast ─────────────────────────────────

class SupConLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    Also supports the unsupervised contrastive loss in SimCLR.

    Adapted from the official implementation by Yonglong Tian (2020).
    """
    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss. features: [bsz, n_views, dim]; labels: [bsz].

        For single-view training (our case): pass features.unsqueeze(1) → [bsz, 1, dim].
        """
        device = features.device

        if len(features.shape) < 3:
            raise ValueError('features needs to be [bsz, n_views, ...], at least 3 dims')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both labels and mask')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1.0, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


# ── CircleLoss — from TinyZeaMays/CircleLoss ────────────────────────────────

class CircleLoss(nn.Module):
    """Circle Loss: https://arxiv.org/abs/2002.10857
    Adapted from the official implementation (Sun et al., CVPR 2020).
    """
    def __init__(self, m: float = 0.25, gamma: float = 256):
        super().__init__()
        self.m = m
        self.gamma = gamma
        self.soft_plus = nn.Softplus()

    def forward(self, sp: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
        """sp: positive similarities, sn: negative similarities (both 1D)."""
        ap = torch.clamp_min(-sp.detach() + 1 + self.m, min=0.)
        an = torch.clamp_min(sn.detach() + self.m, min=0.)

        delta_p = 1 - self.m
        delta_n = self.m

        logit_p = -ap * (sp - delta_p) * self.gamma
        logit_n = an * (sn - delta_n) * self.gamma

        loss = self.soft_plus(torch.logsumexp(logit_n, dim=0) + torch.logsumexp(logit_p, dim=0))
        return loss


def convert_label_to_similarity(normed_feature: torch.Tensor, label: torch.Tensor):
    """Convert labeled, L2-normalized features into (sp, sn) for CircleLoss.

    Args:
        normed_feature: [N, D] L2-normalized embeddings
        label: [N] integer class labels
    Returns:
        sp: positive pair similarities (1D)
        sn: negative pair similarities (1D)
    """
    similarity_matrix = normed_feature @ normed_feature.T
    label_matrix = label.unsqueeze(1) == label.unsqueeze(0)

    positive_matrix = label_matrix.triu(diagonal=1)
    negative_matrix = label_matrix.logical_not().triu(diagonal=1)

    sp = similarity_matrix[positive_matrix]
    sn = similarity_matrix[negative_matrix]
    return sp, sn
