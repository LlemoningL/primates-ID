# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Train ONE split of ONE (dataset, k-shot) with metric learning
(SupCon or Circle Loss). Evaluation: KNN retrieval (Top-1 macro +
Recall@k) — consistent with the paper's main metric.

Data contract:
  --dataset is a path to a two-column CSV:  label,image_path
  (individual level: label = integer individual id). Relative image paths
  are resolved against the directory containing the CSV.

Saves:
  {output}/{dataset}/k{k}/split{s}/results.json   — per-split metrics
  {output}/{dataset}/k{k}/split{s}/checkpoint.pth — best LoRA weights

Usage:
  python -m primatid.fewshot.train_metric --loss supcon \
    --checkpoint /path/to/backbone.pth \
    --dataset /path/to/dataset.csv --k-shot 5 --split 0
"""
import argparse, copy, json, os, sys, time, warnings

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader

import torch
import torch.nn as nn
import torch.nn.functional as F

from primatid.common.models import load_backbone
from primatid.common.splits import kshot_split
from primatid.common.transforms import TFM_TRAIN, TFM_EVAL
from primatid.fewshot.losses import SupConLoss, CircleLoss, convert_label_to_similarity, individual_split

warnings.filterwarnings("ignore")

# ── Image IO mode (--io) ──
RAM_PRELOAD_MAX_IMAGES = 40000  # --io auto: total images < this → RAM preload; ≥ → lazy per-image disk read
LAZY_NUM_WORKERS = 8            # lazy mode DataLoader workers (dataset stays in page cache after first pass)


def _resolve_path(p, csv_dir):
    """Relative image paths resolve against the CSV's directory; absolute paths are used as-is."""
    return p if os.path.isabs(p) else os.path.join(csv_dir, p)


class ImagePathDataset(Dataset):
    """PIL images — RAM preload (small datasets) or lazy per-image read (large)."""
    def __init__(self, paths, labels, transform, label_map=None, preload=True):
        self.transform = transform
        self.labels = np.array(labels, dtype=np.int64)
        if label_map is not None:
            self.label_map = label_map
            self.n_classes = len(label_map)
            self.labels = np.array([self.label_map[l] for l in self.labels])
        else:
            unique = sorted(np.unique(self.labels))
            self.label_map = {l: i for i, l in enumerate(unique)}
            self.n_classes = len(unique)
            self.labels = np.array([self.label_map[l] for l in self.labels])
        if preload:
            # Pre-load into RAM: avoids disk I/O and eliminates need for DataLoader workers
            self._images = []
            for p in paths:
                self._images.append(Image.open(p).convert("RGB"))
        else:
            # lazy: preloading a large dataset at native resolution into RAM risks OOM.
            # Per-image Image.open is bit-identical to preload mode (same decode, same
            # transform); only the I/O timing differs.
            self._images = None
            self.paths = list(paths)
    def __len__(self):
        return len(self.paths) if self._images is None else len(self._images)
    def __getitem__(self, i):
        img = self._images[i] if self._images is not None else Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


@torch.no_grad()
def extract_features_loader(model, loader, device):
    """Extract L2-normalized CLS token embeddings from a DataLoader."""
    model.eval()
    all_feats, all_labels_list = [], []
    for images, labels in loader:
        images = images.to(device)
        cls_token = model(images)
        feats = F.normalize(cls_token.float(), p=2, dim=1)
        all_feats.append(feats.cpu().numpy())
        all_labels_list.append(labels.numpy())
    return np.concatenate(all_feats), np.concatenate(all_labels_list)


def knn_retrieval(gallery_feats, gallery_labels, query_feats, query_labels, k=20):
    """KNN retrieval evaluation — same protocol as eval_all.py.
    Returns top1_macro, recall_at_1/5/10/20 (macro).
    """
    # Normalize
    gallery_feats = gallery_feats / (np.linalg.norm(gallery_feats, axis=1, keepdims=True) + 1e-8)
    query_feats = query_feats / (np.linalg.norm(query_feats, axis=1, keepdims=True) + 1e-8)

    # Cosine similarity
    sim = query_feats @ gallery_feats.T  # [Q, G]

    # Get top-k gallery indices
    k_eff = min(k, gallery_feats.shape[0])
    topk_idx = np.argsort(-sim, axis=1)[:, :k_eff]

    # Classification via torch.mode voting
    gallery_labels_t = torch.as_tensor(gallery_labels)
    query_labels_t = torch.as_tensor(query_labels)

    topk_labels = gallery_labels_t[topk_idx]  # [Q, k]
    pred, _ = torch.mode(topk_labels, dim=1)   # [Q]

    # Per-class macro accuracy
    unique = np.unique(query_labels)
    per_class_top1 = []
    per_class_recall = {r: [] for r in [1, 5, 10, 20]}
    for c in unique:
        q_mask = query_labels == c
        if q_mask.sum() == 0:
            continue
        # Top-1
        per_class_top1.append(float((pred[q_mask] == c).float().mean()))
        # Recall@r: is the correct class in top-r?
        for r in [1, 5, 10, 20]:
            r_eff = min(r, k_eff)
            correct_in_topr = np.any(
                gallery_labels[topk_idx[q_mask][:, :r_eff]] == c, axis=1
            )
            per_class_recall[r].append(float(np.mean(correct_in_topr)))

    top1_macro = float(np.mean(per_class_top1) * 100) if per_class_top1 else 0.0
    recall_macro = {}
    for r in [1, 5, 10, 20]:
        recall_macro[r] = float(np.mean(per_class_recall[r]) * 100) if per_class_recall[r] else 0.0

    return top1_macro, recall_macro


def main():
    parser = argparse.ArgumentParser(
        description="Metric learning few-shot training (SupCon / Circle Loss), "
                    "one (dataset, k-shot, split)")
    # Data / model paths (required, no defaults)
    parser.add_argument("--loss", required=True, choices=["supcon", "circle"])
    parser.add_argument("--checkpoint", required=True,
                        help="DINOv2 ViT-B/14 backbone checkpoint (.pth)")
    parser.add_argument("--dataset", required=True,
                        help="path to individual-level CSV (two columns: label,image_path)")
    parser.add_argument("--k-shot", type=int, required=True)
    parser.add_argument("--split", type=int, required=True)
    # Protocol
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed (default: = --split)")
    parser.add_argument("--split-mode", choices=["kshot", "individual"], default="kshot",
                        help="individual = strict open-set: individual-level split, train on known individuals only")
    parser.add_argument("--open-frac", type=float, default=1.0 / 3.0,
                        help="unknown individual fraction (paper protocol defaults)")
    parser.add_argument("--open-seed", type=int, default=None,
                        help="individual split seed (default: = seed)")
    # Training hyperparameters (paper protocol defaults)
    parser.add_argument("--epochs", type=int, default=100, help="paper protocol defaults")
    parser.add_argument("--lr", type=float, default=1e-4, help="paper protocol defaults")
    parser.add_argument("--patience", type=int, default=15, help="paper protocol defaults")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="paper protocol defaults")
    parser.add_argument("--betas", type=str, default="0.9,0.999",
                        help="AdamW betas, comma-separated (paper protocol defaults)")
    parser.add_argument("--batch-size", type=int, default=32, help="paper protocol defaults")
    parser.add_argument("--lora-rank", type=int, default=64, help="paper protocol defaults")
    # Metric-loss parameters (paper protocol defaults)
    parser.add_argument("--supcon-temp", type=float, default=0.1, help="paper protocol defaults")
    parser.add_argument("--circle-m", type=float, default=0.25, help="paper protocol defaults")
    parser.add_argument("--circle-gamma", type=float, default=256.0, help="paper protocol defaults")
    parser.add_argument("--knn-k", type=int, default=20, help="paper protocol defaults")
    # IO / device
    parser.add_argument("--io", choices=["auto", "ram", "lazy"], default="auto",
                        help="image IO: ram = full native preload / lazy = per-image disk read; "
                             f"auto = RAM when total images < {RAM_PRELOAD_MAX_IMAGES}, else lazy")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="auto = cuda when available, else cpu")
    parser.add_argument("--output", default="results/fewshot_exp4")
    args = parser.parse_args()

    betas = tuple(float(x) for x in args.betas.split(",") if x.strip())
    seed = args.seed if args.seed is not None else args.split
    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
        else "cpu")
    device_str = device.type

    # ── Data ──
    csv_path = args.dataset
    if not os.path.exists(csv_path):
        print(f"ERROR: {csv_path} not found")
        sys.exit(1)
    csv_dir = os.path.dirname(os.path.abspath(csv_path))
    ds_name = os.path.splitext(os.path.basename(csv_path))[0]
    out_dir = os.path.join(args.output, ds_name, f"k{args.k_shot}", f"split{args.split}")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    all_labels = df.iloc[:, 0].values.astype(np.int64)
    all_paths = [_resolve_path(p, csv_dir) for p in df.iloc[:, 1].tolist()]

    # ── Strict open-set: disjoint individual-level split, train on known individuals only ──
    split_info = {"split_mode": args.split_mode}
    if args.split_mode == "individual":
        open_seed = args.open_seed if args.open_seed is not None else seed
        known_set, unknown_set = individual_split(all_labels, open_seed, args.open_frac)
        keep = np.isin(all_labels, list(known_set))
        all_labels = all_labels[keep]
        all_paths = [p for p, k in zip(all_paths, keep) if k]
        split_info.update({
            "open_seed": open_seed,
            "open_frac": args.open_frac,
            "n_known": len(known_set),
            "n_unknown": len(unknown_set),
            "known_labels": sorted(known_set),
            "unknown_labels": sorted(unknown_set),
        })

    gmask, qmask = kshot_split(all_labels, args.k_shot, seed)
    g_paths = [all_paths[i] for i in np.where(gmask)[0]]
    g_labels = all_labels[gmask]
    q_paths = [all_paths[i] for i in np.where(qmask)[0]]
    q_labels = all_labels[qmask]

    base_config = {
        "checkpoint": args.checkpoint,
        "loss": args.loss,
        "lora_rank": args.lora_rank,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "betas": list(betas),
        "batch_size": args.batch_size,
        "io_mode": None,
        "device": device_str,
        "epochs_max": args.epochs,
        "patience": args.patience,
        "supcon_temperature": args.supcon_temp if args.loss == "supcon" else None,
        "circle_m": args.circle_m if args.loss == "circle" else None,
        "circle_gamma": args.circle_gamma if args.loss == "circle" else None,
        "knn_k": args.knn_k,
    }

    if len(np.unique(g_labels)) < 2 or len(q_paths) < 1:
        print("SKIP: too few samples", flush=True)
        result = {"status": "skipped", "reason": "too_few_samples", "dataset": ds_name,
                  "k_shot": args.k_shot, "split": args.split, "config": base_config}
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(result, f, indent=2)
        return

    all_classes = sorted(set(np.unique(g_labels)) | set(np.unique(q_labels)))
    global_label_map = {l: i for i, l in enumerate(all_classes)}
    n_classes = len(all_classes)

    print(f"{ds_name} k={args.k_shot} split={args.split}  "
          f"loss={args.loss}  {len(g_paths)} gallery, {len(q_paths)} query, "
          f"{n_classes} classes", flush=True)

    # ── IO mode: auto → small datasets RAM preload (bit-identical); large datasets lazy disk read ──
    io_mode = "ram" if (args.io == "ram" or
                        (args.io == "auto" and len(all_paths) < RAM_PRELOAD_MAX_IMAGES)) else "lazy"
    preload = io_mode == "ram"
    n_workers = 0 if preload else LAZY_NUM_WORKERS
    base_config["io_mode"] = io_mode
    print(f"  IO mode: {io_mode} (total images={len(all_paths)}, preload={preload}, workers={n_workers})", flush=True)

    # ── DataLoaders (CPU, before CUDA) ──
    train_ds = ImagePathDataset(g_paths, g_labels, TFM_TRAIN, label_map=global_label_map, preload=preload)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=n_workers, drop_last=False)

    # ── Model ──
    model = load_backbone(args.checkpoint, lora_rank=args.lora_rank)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    model = model.to(device)

    # ── Loss ──
    if args.loss == "supcon":
        criterion = SupConLoss(temperature=args.supcon_temp, contrast_mode='all',
                               base_temperature=args.supcon_temp)
    elif args.loss == "circle":
        criterion = CircleLoss(m=args.circle_m, gamma=args.circle_gamma)
    else:
        raise ValueError(f"Unknown loss: {args.loss}")

    lora_params = [p for n, p in model.named_parameters() if "lora_A" in n or "lora_B" in n]
    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay, betas=betas)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # ── Train ──
    best_loss = float("inf")
    stall = 0
    best_lora_state = None
    epochs_done = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        n_batches = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    cls_token = model(images)           # [B, 768]
                    features = F.normalize(cls_token, p=2, dim=1)  # L2 norm
                    if args.loss == "supcon":
                        # SupCon requires ≥2 distinct labels per batch.
                        # If all samples share one class, there are no negative
                        # pairs → SupCon loss becomes NaN.
                        if labels.unique().numel() < 2:
                            continue
                        # SupCon expects [bsz, n_views, dim]
                        features_3d = features.unsqueeze(1)  # [B, 1, 768]
                        loss = criterion(features_3d, labels)
                    elif args.loss == "circle":
                        sp, sn = convert_label_to_similarity(features, labels)
                        if sp.numel() == 0 or sn.numel() == 0:
                            # No positive or negative pairs in this batch → skip
                            continue
                        loss = criterion(sp, sn)
            else:
                cls_token = model(images)
                features = F.normalize(cls_token, p=2, dim=1)
                if args.loss == "supcon":
                    if labels.unique().numel() < 2:
                        continue
                    features_3d = features.unsqueeze(1)  # [B, 1, 768]
                    loss = criterion(features_3d, labels)
                elif args.loss == "circle":
                    sp, sn = convert_label_to_similarity(features, labels)
                    if sp.numel() == 0 or sn.numel() == 0:
                        continue
                    loss = criterion(sp, sn)

            optimizer.zero_grad()
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        epochs_done = epoch + 1

        if avg_loss < best_loss:
            best_loss = avg_loss
            stall = 0
            best_lora_state = copy.deepcopy(
                {k: v for k, v in model.state_dict().items()
                 if "lora_A" in k or "lora_B" in k}
            )
        else:
            stall += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  ep {epoch+1:3d}/{args.epochs}: loss={avg_loss:.4f} "
                  f"best={best_loss:.4f} stall={stall}/{args.patience}", flush=True)

        if stall >= args.patience:
            print(f"  Early stop @ ep {epoch+1}", flush=True)
            break

    train_time = time.time() - t0

    # ── Evaluate: KNN retrieval ──
    if best_lora_state is not None:
        model.load_state_dict(best_lora_state, strict=False)

    model.eval()

    # Build gallery feature bank
    gallery_ds = ImagePathDataset(g_paths, g_labels, TFM_EVAL, label_map=global_label_map, preload=preload)
    gallery_loader = DataLoader(gallery_ds, batch_size=args.batch_size, shuffle=False, num_workers=n_workers)
    gal_feats, gal_labels_remapped = extract_features_loader(model, gallery_loader, device)

    # Build query features
    query_ds = ImagePathDataset(q_paths, q_labels, TFM_EVAL, label_map=global_label_map, preload=preload)
    query_loader = DataLoader(query_ds, batch_size=args.batch_size, shuffle=False, num_workers=n_workers)
    qry_feats, qry_labels_remapped = extract_features_loader(model, query_loader, device)

    top1_macro, recall_macro = knn_retrieval(
        gal_feats, gal_labels_remapped, qry_feats, qry_labels_remapped, k=args.knn_k)

    print(f"  top1_macro={top1_macro:.2f}%  R@1={recall_macro[1]:.1f}%  "
          f"R@5={recall_macro[5]:.1f}%  ({train_time:.0f}s)", flush=True)

    # ── Save results ──
    result = {
        "status": "ok",
        "dataset": ds_name,
        "k_shot": args.k_shot,
        "split": args.split,
        "seed": seed,
        "split_info": split_info,
        "loss": args.loss,
        "n_classes": n_classes,
        "n_gallery": len(g_paths),
        "n_query": len(q_paths),
        "epochs_trained": epochs_done,
        "best_loss": round(float(best_loss), 4) if best_loss != float("inf") else None,
        "train_time_seconds": round(train_time),
        "top1_macro": round(top1_macro, 2),
        "recall_1_macro": round(recall_macro[1], 2),
        "recall_5_macro": round(recall_macro[5], 2),
        "recall_10_macro": round(recall_macro[10], 2),
        "recall_20_macro": round(recall_macro[20], 2),
        "config": {
            **base_config,
            "model_params_total": n_total,
            "model_params_trainable": n_trainable,
        },
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2)

    # Save LoRA weights only
    if best_lora_state is not None:
        torch.save({
            "lora_weights": best_lora_state,
            "config": result["config"],
            "metrics": {"top1_macro": result["top1_macro"]},
        }, os.path.join(out_dir, "checkpoint.pth"))

    print(f"  Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
