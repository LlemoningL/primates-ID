# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Train ONE split of ONE (dataset, k-shot) combination — LoRA + CE loss
(Experiment 2 protocol). Each invocation is a fresh process; the scheduler
(primatid.fewshot.run_ce) spawns one per (dataset, k-shot, split).

Data contract:
  --dataset is a path to a two-column CSV:  label,image_path
  (individual level: label = integer individual id). Relative image paths
  are resolved against the directory containing the CSV.

Saves:
  {output}/{dataset}/k{k}/split{s}/results.json   — per-split metrics
  {output}/{dataset}/k{k}/split{s}/checkpoint.pth — best LoRA + head weights

Usage:
  python -m primatid.fewshot.train_ce \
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
from primatid.fewshot.losses import individual_split

warnings.filterwarnings("ignore")

# ── Image IO mode (--io) ──
RAM_PRELOAD_MAX_IMAGES = 40000  # --io auto: total images < this → RAM preload; ≥ → lazy per-image disk read
LAZY_NUM_WORKERS = 8            # lazy mode DataLoader workers (dataset stays in page cache after first pass)


def _resolve_path(p, csv_dir):
    """Relative image paths resolve against the CSV's directory; absolute paths are used as-is."""
    return p if os.path.isabs(p) else os.path.join(csv_dir, p)


class ImagePathDataset(Dataset):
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


def main():
    parser = argparse.ArgumentParser(
        description="Few-shot LoRA + CE training, one (dataset, k-shot, split)")
    # Data / model paths (required, no defaults)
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
    parser.add_argument("--patience", type=int, default=15, help="paper protocol defaults")
    parser.add_argument("--lr", type=float, default=1e-4, help="paper protocol defaults")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="paper protocol defaults")
    parser.add_argument("--betas", type=str, default="0.9,0.999",
                        help="AdamW betas, comma-separated (paper protocol defaults)")
    parser.add_argument("--batch-size", type=int, default=32, help="paper protocol defaults")
    parser.add_argument("--lora-rank", type=int, default=64, help="paper protocol defaults")
    parser.add_argument("--io", choices=["auto", "ram", "lazy"], default="auto",
                        help="image IO: ram = full native preload / lazy = per-image disk read; "
                             f"auto = RAM when total images < {RAM_PRELOAD_MAX_IMAGES}, else lazy")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="auto = cuda when available, else cpu")
    parser.add_argument("--output", default="results/fewshot_exp2")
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
    n_total_classes = len(np.unique(all_labels))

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
    n_total_classes = len(np.unique(all_labels))

    # ── IO mode: auto → small datasets RAM preload (bit-identical); large datasets lazy disk read ──
    io_mode = "ram" if (args.io == "ram" or
                        (args.io == "auto" and len(all_paths) < RAM_PRELOAD_MAX_IMAGES)) else "lazy"
    preload = io_mode == "ram"
    n_workers = 0 if preload else LAZY_NUM_WORKERS
    print(f"  IO mode: {io_mode} (total images={len(all_paths)}, preload={preload}, workers={n_workers})", flush=True)

    gmask, qmask = kshot_split(all_labels, args.k_shot, seed)
    g_paths = [all_paths[i] for i in np.where(gmask)[0]]
    g_labels = all_labels[gmask]
    q_paths = [all_paths[i] for i in np.where(qmask)[0]]
    q_labels = all_labels[qmask]

    base_config = {
        "checkpoint": args.checkpoint,
        "lora_rank": args.lora_rank,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "betas": list(betas),
        "epochs_max": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "io_mode": io_mode,
        "device": device_str,
    }

    if len(np.unique(g_labels)) < 2 or len(q_paths) < 1:
        print("SKIP: too few samples")
        result = {"status": "skipped", "reason": "too_few_samples", "dataset": ds_name,
                  "k_shot": args.k_shot, "split": args.split, "config": base_config}
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(result, f, indent=2)
        return

    # Global label map for train+eval consistency
    all_classes = sorted(set(np.unique(g_labels)) | set(np.unique(q_labels)))
    global_label_map = {l: i for i, l in enumerate(all_classes)}
    n_classes = len(all_classes)

    print(f"{ds_name} k={args.k_shot} split={args.split}  "
          f"{n_total_classes} classes, gallery={len(g_paths)}, query={len(q_paths)}",
          flush=True)

    # ── DataLoaders (CPU, before CUDA) ──
    train_ds = ImagePathDataset(g_paths, g_labels, TFM_TRAIN, label_map=global_label_map, preload=preload)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=n_workers)

    eval_ds = ImagePathDataset(q_paths, q_labels, TFM_EVAL, label_map=global_label_map, preload=preload)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=n_workers)

    # ── Model ──
    model = load_backbone(args.checkpoint, lora_rank=args.lora_rank)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    model = model.to(device)
    head = nn.Linear(768, n_classes).to(device)

    lora_params = [p for n, p in model.named_parameters() if "lora_A" in n or "lora_B" in n]
    optimizer = torch.optim.AdamW(
        [{"params": head.parameters()}, {"params": lora_params}],
        lr=args.lr, weight_decay=args.weight_decay, betas=betas,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # ── Train ──
    best_loss = float("inf")
    stall = 0
    best_state = None
    epochs_done = 0

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        head.train()
        total_loss = 0
        n_batches = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    cls_token = model(images)
                    outputs = head(cls_token)
                    loss = F.cross_entropy(outputs, labels)
            else:
                cls_token = model(images)
                outputs = head(cls_token)
                loss = F.cross_entropy(outputs, labels)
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

        avg_loss = total_loss / n_batches
        epochs_done = epoch + 1

        if avg_loss < best_loss:
            best_loss = avg_loss
            stall = 0
            best_state = {
                "model": copy.deepcopy(model.state_dict()),
                "head": copy.deepcopy(head.state_dict()),
                "epoch": epoch,
                "loss": avg_loss,
            }
        else:
            stall += 1
            if stall >= args.patience:
                print(f"  Early stop @ ep {epoch+1}", flush=True)
                break

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  ep {epoch+1:3d}/{args.epochs}: loss={avg_loss:.4f} best={best_loss:.4f}", flush=True)

    train_time = time.time() - t0

    # ── Evaluate ──
    if best_state is None:
        print("  No improvement — eval skipped", flush=True)
        result = {"status": "no_improvement", "dataset": ds_name, "k_shot": args.k_shot,
                  "split": args.split, "n_classes": n_classes, "n_gallery": len(g_paths),
                  "n_query": len(q_paths), "epochs": epochs_done,
                  "train_time_seconds": round(train_time), "config": base_config}
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(result, f, indent=2)
        return

    model.load_state_dict(best_state["model"])
    head.load_state_dict(best_state["head"])
    model.eval()
    head.eval()

    all_preds, all_labels_list = [], []
    with torch.no_grad():
        for images, labels in eval_loader:
            images = images.to(device)
            cls_token = model(images)
            outputs = head(cls_token)
            preds = outputs.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels_list.append(labels)

    preds = torch.cat(all_preds).numpy()
    labels_tensor = torch.cat(all_labels_list).numpy()

    # Macro accuracy
    classes = np.unique(labels_tensor)
    per_class = []
    for c in classes:
        mask = labels_tensor == c
        if mask.sum() == 0:
            continue
        per_class.append(float((preds[mask] == c).mean()))
    macro = float(np.mean(per_class) * 100) if per_class else 0.0
    micro = float((preds == labels_tensor).mean() * 100)

    print(f"  macro={macro:.2f}% micro={micro:.2f}%  ({train_time:.0f}s)", flush=True)

    # ── Save results ──
    result = {
        "status": "ok",
        "dataset": ds_name,
        "k_shot": args.k_shot,
        "split": args.split,
        "seed": seed,
        "split_info": split_info,
        "n_classes": n_classes,
        "n_gallery": len(g_paths),
        "n_query": len(q_paths),
        "epochs_trained": best_state["epoch"] + 1,
        "best_loss": round(float(best_loss), 4),
        "train_time_seconds": round(train_time),
        "macro_accuracy": round(macro, 2),
        "micro_accuracy": round(micro, 2),
        "config": {
            **base_config,
            "model_params_total": n_total,
            "model_params_trainable": n_trainable,
        }
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2)

    # Save ONLY LoRA + head weights (backbone is frozen, reload from original ckpt).
    # ~9 MB instead of 352 MB per split. Drop-in reproducible:
    #   backbone = load_original_ckpt() → activate_lora() → load lora+head weights → eval
    lora_state = {k: v for k, v in best_state["model"].items()
                  if "lora_A" in k or "lora_B" in k}
    torch.save({
        "lora_weights": lora_state,
        "head_weights": best_state["head"],
        "config": result["config"],
        "metrics": {"macro": result["macro_accuracy"], "micro": result["micro_accuracy"]},
    }, os.path.join(out_dir, "checkpoint.pth"))
    print(f"  Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
