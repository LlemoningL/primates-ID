# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Individual-level retrieval evaluation (Layer 3) — zero-shot, frozen backbone.

For each dataset CSV: exclude individuals with < MIN_INDIVIDUAL_IMAGES images,
then over N splits draw a GALLERY_RATIO gallery per individual, retrieve with
KNN vote (k = min(KNN_VOTE_K, gallery_size)), and report KNN Top-1 +
Recall@{1,5,10,20} (macro/micro, mean±std over splits).

Data contract:
  --datasets-csv: comma-separated "name:csv_path" pairs; each csv is
  two-column label,image_path with label = integer individual id
  (individual = CSV label). Relative image paths resolve against the CSV's
  directory.

Usage:
  python -m primatid.eval.retrieval --checkpoint /path/to/backbone.pth \
    --datasets-csv "alpha:/path/alpha.csv" --output OUT
"""
import argparse, json, os, time, warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from primatid.common.models import load_frozen_backbone
from primatid.common.transforms import TFM_EVAL

warnings.filterwarnings("ignore")

# ── Protocol constants (paper protocol — not parameterized, documented) ────
GALLERY_RATIO = 0.5            # per-individual gallery fraction per split
MIN_INDIVIDUAL_IMAGES = 2      # individuals with < 2 images are excluded
KNN_VOTE_K = 20                # KNN vote k = min(20, gallery_size)
RECALL_KS = [1, 5, 10, 20]


def _resolve_path(p, csv_dir):
    """Relative image paths resolve against the CSV's directory; absolute paths are used as-is."""
    return p if os.path.isabs(p) else os.path.join(csv_dir, p)


def load_retrieval_dataset(csv_path):
    """Individual-level CSV → (image_paths, individual_ids).

    The public contract: the individual IS the CSV label (integer), so no
    directory/filename parsing is needed.
    """
    csv_dir = os.path.dirname(os.path.abspath(csv_path))
    df = pd.read_csv(csv_path)
    ims = [_resolve_path(p, csv_dir) for p in df.iloc[:, 1].tolist()]
    ids = [str(int(l)) for l in df.iloc[:, 0].tolist()]
    return ims, ids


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


def eval_retrieval(model, device, datasets, n_splits, batch_size):
    """Retrieval evaluation with macro/micro. datasets: [(name, csv_path)]."""
    results = {}
    for dname, csv_path in datasets:
        imgs, ids = load_retrieval_dataset(csv_path)
        cnt = Counter(ids)
        valid = {k for k, v in cnt.items() if v >= MIN_INDIVIDUAL_IMAGES}
        filtered = [(i, id_) for i, id_ in zip(imgs, ids) if id_ in valid]
        if len(filtered) < 2:
            continue
        imgs_list, ids_list = zip(*filtered)
        uniq = sorted(set(ids_list))
        lab2id = {n: i for i, n in enumerate(uniq)}
        labels = torch.tensor([lab2id[n] for n in ids_list], dtype=torch.long)

        loader = DataLoader(ImageDataset(imgs_list), batch_size=batch_size,
                            shuffle=False, num_workers=4)
        feats = extract(loader, model, device)

        macro_all, micro_all = [], []
        recall_all = {k: [] for k in RECALL_KS}
        recall_macro_all = {k: [] for k in RECALL_KS}
        for seed in range(n_splits):
            torch.manual_seed(seed)
            gmask = torch.zeros(len(labels), dtype=torch.bool)
            for lbl in torch.unique(labels):
                idxs = torch.where(labels == lbl)[0]
                perm = torch.randperm(len(idxs))
                gmask[idxs[perm[:max(1, int(len(idxs) * GALLERY_RATIO))]]] = True

            qf, gf = feats[~gmask], feats[gmask]
            ql, gl = labels[~gmask].to(device), labels[gmask].to(device)
            kk = min(KNN_VOTE_K, len(gl))
            _, idx = (qf @ gf.T).topk(kk, dim=1)
            preds = torch.mode(gl[idx], dim=1).values

            # Top-1 accuracy (KNN classification)
            macro, micro = macro_micro(preds, ql)
            macro_all.append(macro)
            micro_all.append(micro)

            # recall@k: is the correct individual in the top-k retrieved?
            for rk in RECALL_KS:
                rk_val = min(rk, kk)
                correct_at_k = (ql.unsqueeze(1) == gl[idx][:, :rk_val]).any(dim=1)
                # Micro recall@k
                recall_all[rk].append(correct_at_k.float().mean().item() * 100)
                # Macro recall@k: per-individual
                per_indiv_recall = []
                for lbl in torch.unique(ql):
                    mask = ql == lbl
                    if mask.sum() == 0:
                        continue
                    per_indiv_recall.append(correct_at_k[mask].float().mean().item() * 100)
                recall_macro_all[rk].append(np.mean(per_indiv_recall) if per_indiv_recall else 0.0)

        m_macro, s_macro = np.mean(macro_all), np.std(macro_all)
        m_micro, s_micro = np.mean(micro_all), np.std(micro_all)
        results[dname] = {
            "images": len(imgs_list), "individuals": len(uniq),
            "knn_top1_macro_mean": round(m_macro, 2), "knn_top1_macro_std": round(s_macro, 2),
            "knn_top1_micro_mean": round(m_micro, 2), "knn_top1_micro_std": round(s_micro, 2),
        }
        for rk in RECALL_KS:
            results[dname][f"recall@{rk}_micro_mean"] = round(np.mean(recall_all[rk]), 2)
            results[dname][f"recall@{rk}_micro_std"] = round(np.std(recall_all[rk]), 2)
            results[dname][f"recall@{rk}_macro_mean"] = round(np.mean(recall_macro_all[rk]), 2)
            results[dname][f"recall@{rk}_macro_std"] = round(np.std(recall_macro_all[rk]), 2)
        print(f"    {dname:8s}: top1={m_macro:.1f}%  recall@1={np.mean(recall_all[1]):.1f}%  "
              f"recall@5={np.mean(recall_all[5]):.1f}%  recall@20={np.mean(recall_all[20]):.1f}%  "
              f"({len(uniq):2d} indiv)", flush=True)
    return results


def parse_datasets(spec):
    """'name:csv,name:csv' → [(name, abs_csv_path)]"""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SystemExit(f'ERROR: --datasets-csv entry must be "name:csv_path": {part!r}')
        name, csv_path = part.split(":", 1)
        csv_path = os.path.abspath(csv_path)
        if not os.path.exists(csv_path):
            raise SystemExit(f"ERROR: csv not found: {csv_path}")
        out.append((name.strip(), csv_path))
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Individual-level retrieval evaluation (frozen backbone, zero-shot)")
    parser.add_argument("--checkpoint", required=True,
                        help="DINOv2 ViT-B/14 backbone checkpoint (.pth)")
    parser.add_argument("--datasets-csv", required=True,
                        help='comma-separated "name:csv_path" pairs (individual-level CSVs)')
    parser.add_argument("--model", choices=["noreg", "reg4"], default="noreg",
                        help="register-token variant of the backbone")
    parser.add_argument("--n-splits", type=int, default=10,
                        help="number of gallery/query splits (paper protocol defaults)")
    parser.add_argument("--batch-size", type=int, default=256, help="paper protocol defaults")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="auto = cuda when available, else cpu")
    parser.add_argument("--output", required=True, help="output directory for report.json")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
        else "cpu")
    num_reg = 4 if args.model == "reg4" else 0
    datasets = parse_datasets(args.datasets_csv)

    print(f"\n{'='*70}", flush=True)
    print(f"  Model: dinov2_{args.model} ({device.type})", flush=True)
    print(f"  Checkpoint: {args.checkpoint}", flush=True)
    print(f"{'='*70}", flush=True)

    model = load_frozen_backbone(args.checkpoint, num_register_tokens=num_reg)
    model = model.to(device)
    os.makedirs(args.output, exist_ok=True)

    t0 = time.time()
    print(f"\n  -- Retrieval --", flush=True)
    rt = eval_retrieval(model, device, datasets, args.n_splits, args.batch_size)

    report = {
        "model": f"dinov2_{args.model}",
        "checkpoint": args.checkpoint,
        "retrieval": rt,
        "config": {
            "checkpoint": args.checkpoint,
            "model": args.model,
            "datasets_csv": args.datasets_csv,
            "n_splits": args.n_splits,
            "batch_size": args.batch_size,
            "gallery_ratio": GALLERY_RATIO,
            "min_individual_images": MIN_INDIVIDUAL_IMAGES,
            "knn_vote_k": KNN_VOTE_K,
            "device": device.type,
        },
    }
    with open(os.path.join(args.output, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved to {args.output}/report.json  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
