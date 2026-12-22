# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Species-level KNN evaluation (Layer 1: train→test; Layer 2: heldout genera).

Frozen backbone zero-shot: extract L2-normalized CLS features, KNN vote
(torch.mode over top-k neighbors), report macro/micro Top-1 + Top-5 and a
per-sample-count tier breakdown.

Data contract:
  --train-csv / --test-csv: two-column label,image_path CSVs (species level:
  label = integer species id). Relative image paths resolve against the CSV's
  directory. Optional --heldout-csv adds the heldout-genera layer (same
  train csv, different test csv).

Usage:
  python -m primatid.eval.species_knn --checkpoint /path/to/backbone.pth \
    --train-csv /path/to/train.csv --test-csv /path/to/test.csv --output OUT
"""
import argparse, json, os, sys, time, warnings

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from primatid.common.models import load_frozen_backbone
from primatid.common.transforms import TFM_EVAL

warnings.filterwarnings("ignore")

# Tier thresholds: min train images for each tier
TIER_THRESHOLDS = [
    ("extreme_few_shot", 0, 10, "train < 10"),
    ("few_shot", 10, 50, "train 10-50"),
    ("medium", 50, 200, "train 50-200"),
    ("well_sampled", 200, 1000, "train 200-1000"),
    ("abundant", 1000, float("inf"), "train >= 1000"),
]
K_LIST_DEFAULT = [10, 20, 100, 200]


def _resolve_path(p, csv_dir):
    """Relative image paths resolve against the CSV's directory; absolute paths are used as-is."""
    return p if os.path.isabs(p) else os.path.join(csv_dir, p)


def _read_labels_paths(csv_path):
    csv_dir = os.path.dirname(os.path.abspath(csv_path))
    df = pd.read_csv(csv_path)
    labels = torch.tensor(df.iloc[:, 0].values, dtype=torch.long)
    paths = [_resolve_path(p, csv_dir) for p in df.iloc[:, 1].tolist()]
    return labels, paths


class ImageDataset(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return TFM_EVAL(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def extract(loader, model, device):
    model.eval()
    all_feats = []
    for x in loader:
        all_feats.append(model(x.to(device)).to(device))
    return torch.nn.functional.normalize(torch.cat(all_feats), p=2, dim=1)


def macro_micro(preds, targets, num_classes=None):
    """Return (macro_top1, micro_top1) from prediction vector and target vector."""
    correct = (preds == targets)
    micro = correct.float().mean().item() * 100
    # Per-class accuracy
    targets_np = targets.cpu().numpy() if torch.is_tensor(targets) else targets
    preds_np = preds.cpu().numpy() if torch.is_tensor(preds) else preds
    classes = np.unique(targets_np)
    per_class = []
    for c in classes:
        mask = targets_np == c
        if mask.sum() == 0:
            continue
        per_class.append((preds_np[mask] == c).mean() * 100)
    macro = np.mean(per_class) if per_class else 0.0
    return macro, micro


def eval_species_knn(model, device, train_csv, test_csv, k_list, batch_size,
                     cached_train=None):
    """Full species-level KNN with macro/micro + tier breakdown.
    cached_train: optional (train_feats, train_counts) to avoid re-extraction."""
    train_labels, train_paths = _read_labels_paths(train_csv)
    test_labels, test_paths = _read_labels_paths(test_csv)

    if cached_train is not None:
        train_feats, train_counts = cached_train
    else:
        train_counts = pd.Series(train_labels.numpy()).value_counts()
        print(f"  Extract train features ({len(train_paths)} imgs)...", flush=True)
        train_loader = DataLoader(ImageDataset(train_paths), batch_size=batch_size,
                                  shuffle=False, num_workers=4)
        train_feats = extract(train_loader, model, device)

    print(f"  Extract test features ({len(test_paths)} imgs)...", flush=True)
    test_loader = DataLoader(ImageDataset(test_paths), batch_size=batch_size,
                             shuffle=False, num_workers=4)
    test_feats = extract(test_loader, model, device)

    print(f"  Train: {len(train_paths)} imgs, {train_labels.unique().size(0)} classes", flush=True)
    print(f"  Test:  {len(test_paths)} imgs", flush=True)
    sim = test_feats @ train_feats.T
    train_labels_dev = train_labels.to(device)
    test_labels_dev = test_labels.to(device)

    results = {}
    # Precompute tier species sets (invariant across k values)
    tier_species_sets = {}
    for tier_name, lo, hi, _ in TIER_THRESHOLDS:
        species_in_tier = train_counts[(train_counts >= lo) & (train_counts < hi)].index
        if len(species_in_tier) > 0:
            tier_species_sets[tier_name] = set(species_in_tier)

    for k in k_list:
        if k > train_feats.size(0):
            print(f"    k={k:>4}: skipped (train features {train_feats.size(0)} < k)", flush=True)
            continue
        _, idx = sim.topk(k, dim=1)
        knn_lbl = train_labels_dev[idx]              # [N_test, k]
        preds = torch.mode(knn_lbl, dim=1).values    # [N_test]

        # Macro + Micro
        macro_top1, micro_top1 = macro_micro(preds, test_labels_dev)

        # Top-5: true label in top-k neighbors
        correct5 = (test_labels_dev.unsqueeze(1) == knn_lbl).any(dim=1)
        micro_top5 = correct5.float().mean().item() * 100
        # Macro top-5: per-class
        per_class5 = {}
        for i in range(len(test_labels)):
            lbl = int(test_labels[i].item())
            per_class5.setdefault(lbl, []).append(correct5[i].item())
        macro_top5 = np.mean([np.mean(v) for v in per_class5.values()]) * 100

        # Tier breakdown (using precomputed species sets)
        tiers = {}
        for tier_name, species_set in tier_species_sets.items():
            tier_mask = torch.tensor([l.item() in species_set for l in test_labels], dtype=torch.bool)
            n_test_tier = tier_mask.sum().item()
            if n_test_tier == 0:
                continue
            t_macro, t_micro = macro_micro(preds[tier_mask], test_labels_dev[tier_mask])
            tiers[tier_name] = {
                "n_species": len(species_set),
                "n_test_imgs": n_test_tier,
                "macro_top1": round(t_macro, 2),
                "micro_top1": round(t_micro, 2),
            }

        # Per-species detail
        species_detail = {}
        for lbl in train_counts.index:
            test_mask = test_labels == lbl
            n_test = test_mask.sum().item()
            if n_test == 0:
                continue
            acc = (preds[test_mask] == test_labels_dev[test_mask]).float().mean().item() * 100
            species_detail[int(lbl)] = {
                "train_count": int(train_counts[lbl]),
                "test_count": n_test,
                "top1": round(acc, 1),
            }

        results[f"k{k}"] = {
            "macro_top1": round(macro_top1, 2),
            "micro_top1": round(micro_top1, 2),
            "macro_top5": round(macro_top5, 2),
            "micro_top5": round(micro_top5, 2),
            "tiers": tiers,
            "species_detail": species_detail,
        }
        print(f"    k={k:>4}: macro={macro_top1:.2f}% micro={micro_top1:.2f}%  "
              f"(top5: macro={macro_top5:.2f}% micro={micro_top5:.2f}%)", flush=True)
        for tn, tv in tiers.items():
            if tv["n_species"] > 0:
                print(f"      {tn:25s}: {tv['n_species']:3d} species, "
                      f"{tv['n_test_imgs']:5d} tests -> macro={tv['macro_top1']:.1f}%", flush=True)

    if cached_train is None:
        return results, (train_feats, train_counts)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Species-level KNN evaluation (frozen backbone, zero-shot)")
    parser.add_argument("--checkpoint", required=True,
                        help="DINOv2 ViT-B/14 backbone checkpoint (.pth)")
    parser.add_argument("--train-csv", required=True,
                        help="species-level CSV (two columns: label,image_path)")
    parser.add_argument("--test-csv", required=True,
                        help="species-level CSV (two columns: label,image_path)")
    parser.add_argument("--heldout-csv", default=None,
                        help="optional heldout-genera test CSV (Layer 2); "
                             "skipped when not given")
    parser.add_argument("--model", choices=["noreg", "reg4"], default="noreg",
                        help="register-token variant of the backbone")
    parser.add_argument("--k-list", default="10,20,100,200",
                        help="comma-separated KNN k values (paper protocol defaults)")
    parser.add_argument("--n-splits", type=int, default=10,
                        help="paper protocol constant (eval_all N_SPLITS); "
                             "not used by species KNN itself — exposed for protocol audit")
    parser.add_argument("--batch-size", type=int, default=256, help="paper protocol defaults")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="auto = cuda when available, else cpu")
    parser.add_argument("--output", required=True, help="output directory for report.json")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
        else "cpu")
    num_reg = 4 if args.model == "reg4" else 0
    k_list = [int(x) for x in args.k_list.split(",") if x.strip()]

    print(f"\n{'='*70}", flush=True)
    print(f"  Model: dinov2_{args.model} ({device.type})", flush=True)
    print(f"  Checkpoint: {args.checkpoint}", flush=True)
    print(f"{'='*70}", flush=True)

    model = load_frozen_backbone(args.checkpoint, num_register_tokens=num_reg)
    model = model.to(device)
    os.makedirs(args.output, exist_ok=True)

    t0 = time.time()
    print(f"\n  -- Layer 1: Species KNN --", flush=True)
    sp, train_cache = eval_species_knn(model, device, args.train_csv, args.test_csv,
                                       k_list, args.batch_size)

    if args.heldout_csv:
        print(f"\n  -- Layer 2: Heldout Genera KNN --", flush=True)
        hg = eval_species_knn(model, device, args.train_csv, args.heldout_csv,
                              k_list, args.batch_size, cached_train=train_cache)
    else:
        print(f"\n  -- Layer 2: Heldout Genera KNN — skipped (no heldout csv) --", flush=True)
        hg = {}

    report = {
        "model": f"dinov2_{args.model}",
        "checkpoint": args.checkpoint,
        "species_knn": sp,
        "heldout_knn": hg,
        "config": {
            "checkpoint": args.checkpoint,
            "model": args.model,
            "train_csv": args.train_csv,
            "test_csv": args.test_csv,
            "heldout_csv": args.heldout_csv,
            "k_list": k_list,
            "n_splits": args.n_splits,
            "batch_size": args.batch_size,
            "device": device.type,
        },
    }
    with open(os.path.join(args.output, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved to {args.output}/report.json  ({time.time()-t0:.0f}s)", flush=True)

    # Quick summary
    k10 = sp.get("k10", {})
    if k10:
        print(f"\n  === SUMMARY ===", flush=True)
        print(f"  Species KNN k=10: macro={k10.get('macro_top1', 0):.2f}% "
              f"micro={k10.get('micro_top1', 0):.2f}%", flush=True)
        tiers = k10.get("tiers", {})
        for tn in ["abundant", "well_sampled", "medium", "few_shot", "extreme_few_shot"]:
            if tn in tiers:
                t = tiers[tn]
                print(f"    {tn:25s}: {t['n_species']:3d} species -> {t['macro_top1']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
