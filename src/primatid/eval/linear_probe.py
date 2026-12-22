# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Linear-probe few-shot individual-ID evaluation.

For each (dataset, model, k): k-shot gallery/query splits (k=-1 → 50/50),
L2-normalized features → StandardScaler → RidgeClassifier (alpha overridable,
random_state=seed), report macro/micro accuracy mean±std over splits.

Models:
  dinov2   — DINOv2 ViT-B/14 (224), frozen, --checkpoint required
  resnet50 — torchvision ResNet-50 (ImageNet-1K V2), 224
  vit_sup  — torchvision ViT-B/16 (ImageNet-1K SWAG), 384

Data contract:
  --datasets-csv: comma-separated "name:csv_path" pairs; each csv is
  two-column label,image_path with label = integer individual id.
  Relative image paths resolve against the CSV's directory.

Usage:
  python -m primatid.eval.linear_probe --model dinov2 \
    --checkpoint /path/to/backbone.pth --datasets-csv "alpha:/path/alpha.csv"
"""
import argparse, json, os, sys, warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from primatid.common.splits import kshot_split
from primatid.common.transforms import (TFM_EVAL, IMAGENET_MEAN, IMAGENET_STD)

warnings.filterwarnings("ignore")

VALID_MODELS = ("dinov2", "resnet50", "vit_sup")

# ViT supervised uses 384x384 (SWAG weights)
TFM_384 = transforms.Compose([
    transforms.Resize(384), transforms.CenterCrop(384), transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def _resolve_path(p, csv_dir):
    """Relative image paths resolve against the CSV's directory; absolute paths are used as-is."""
    return p if os.path.isabs(p) else os.path.join(csv_dir, p)


class ImageDataset(Dataset):
    def __init__(self, paths, transform=TFM_EVAL):
        self.paths = list(paths)
        self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


# ── Feature extraction ────────────────────────────────────────────────────
@torch.no_grad()
def extract_features(loader, model, device):
    """Extract L2-normalized features from any model.
    Handles DINOv2 (returns dict or tensor), ResNet (returns tensor), ViT (returns tensor).
    """
    model.eval()
    all_feats = []
    for x in loader:
        x = x.to(device)
        out = model(x)
        if isinstance(out, dict):
            # DINOv2 with is_training=True returns dict — take CLS token
            f = out["x_norm_clstoken"]
        elif isinstance(out, (tuple, list)):
            f = out[0]
        else:
            f = out
        all_feats.append(f.cpu())
    feats = torch.cat(all_feats)
    # Handle unexpected dimensionalities
    if feats.dim() == 4:
        feats = feats.mean(dim=[2, 3])  # global avg pool
    if feats.dim() != 2:
        raise RuntimeError(f"Expected 2D features, got shape {feats.shape}")
    return nn.functional.normalize(feats.float(), p=2, dim=1).numpy()


# ── Model loading ─────────────────────────────────────────────────────────
def load_dinov2(checkpoint, device):
    """Load DINOv2 ViT-B/14 with auto-detected img_size (frozen)."""
    from primatid.dinov2.models.vision_transformer import vit_base

    ckpt_path = checkpoint
    sd_raw = torch.load(ckpt_path, map_location="cpu")
    # Handle teacher checkpoint format: {"teacher": {"backbone.xxx": ...}}
    if "teacher" in sd_raw:
        sd = {k.replace("backbone.", ""): v for k, v in sd_raw["teacher"].items()}
    else:
        sd = sd_raw

    # Auto-detect img_size from pos_embed
    num_reg = 0
    if "pos_embed" in sd:
        n_tokens = sd["pos_embed"].shape[1]
        n_patches = n_tokens - 1 - num_reg
        img_size = int(np.sqrt(n_patches)) * 14
    else:
        img_size = 224  # fallback

    model = vit_base(patch_size=14, num_register_tokens=num_reg, img_size=img_size,
                     block_chunks=0, init_values=1e-5)

    # Interpolate pos_embed if needed (e.g., 518->224)
    if "pos_embed" in sd:
        pe = sd["pos_embed"]
        model_n = model.pos_embed.shape[1]
        if pe.shape[1] != model_n:
            et = pe[:, :1, :]
            pt = pe[:, 1:, :]
            orig_size = int(np.sqrt(pt.shape[1]))
            new_size = int(np.sqrt(model_n - 1 - num_reg))
            pt = pt.reshape(1, orig_size, orig_size, -1).permute(0, 3, 1, 2)
            pt = torch.nn.functional.interpolate(pt, size=(new_size, new_size),
                                                  mode='bicubic', align_corners=False)
            pt = pt.permute(0, 2, 3, 1).reshape(1, -1, pe.shape[-1])
            sd["pos_embed"] = torch.cat([et, pt], dim=1)

    msg = model.load_state_dict(sd, strict=False)
    if len(msg.missing_keys) > 0:
        print(f"  DINOv2 load: {len(msg.missing_keys)} missing keys, "
              f"{len(msg.unexpected_keys)} unexpected")

    # Monkey-patch forward so model(x) returns CLS token dict for feature extraction
    _orig_forward = model.forward
    model.forward = lambda *a, **kw: _orig_forward(*a, is_training=True, **kw)

    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval()


def load_resnet50(device):
    from torchvision.models import resnet50, ResNet50_Weights
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Identity()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval()


def load_vit_sup(device):
    """Supervised ViT-B/16 (ImageNet-1K SWAG, 384x384)."""
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    weights = ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1
    model = vit_b_16(weights=weights)
    model.heads = nn.Identity()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval()


# ── Evaluation ────────────────────────────────────────────────────────────
def evaluate_dataset(feats, labels, k_values, n_splits=10, ridge_alpha=1.0):
    """Evaluate few-shot classification on a single dataset.

    Returns dict: {k_label: {macro_mean, macro_std, micro_mean, micro_std, valid_splits, n_classes, ...}}
    """
    results = {}
    for k in k_values:
        k_label = "all" if k == -1 else str(k)
        per_split_macro = []
        per_split_micro = []
        n_gallery_list = []
        n_query_list = []
        n_classes_list = []
        valid_splits = 0

        for seed in range(n_splits):
            gmask, qmask = kshot_split(labels, k, seed)
            X_train, y_train = feats[gmask], labels[gmask]
            X_test, y_test = feats[qmask], labels[qmask]

            if len(np.unique(y_train)) < 2 or len(y_test) < 1:
                continue

            scaler = StandardScaler()
            Xt = scaler.fit_transform(X_train)
            Xe = scaler.transform(X_test)

            clf = RidgeClassifier(alpha=ridge_alpha, random_state=seed)
            clf.fit(Xt, y_train)
            preds = clf.predict(Xe)

            # Per-class (macro) accuracy
            classes = np.unique(y_test)
            per_class = []
            for c in classes:
                mask = y_test == c
                if mask.sum() == 0:
                    continue
                per_class.append((preds[mask] == c).mean())
            macro = np.mean(per_class) * 100 if per_class else 0.0
            micro = (preds == y_test).mean() * 100

            per_split_macro.append(macro)
            per_split_micro.append(micro)
            n_gallery_list.append(len(X_train))
            n_query_list.append(len(X_test))
            n_classes_list.append(len(classes))
            valid_splits += 1

        if valid_splits > 0:
            results[k_label] = {
                "macro_mean": round(float(np.mean(per_split_macro)), 2),
                "macro_std": round(float(np.std(per_split_macro)), 2),
                "micro_mean": round(float(np.mean(per_split_micro)), 2),
                "micro_std": round(float(np.std(per_split_micro)), 2),
                "n_classes": int(np.mean(n_classes_list)),
                "n_gallery": int(np.mean(n_gallery_list)),
                "n_query": int(np.mean(n_query_list)),
                "valid_splits": valid_splits,
            }
        else:
            results[k_label] = {"macro_mean": 0, "macro_std": 0, "micro_mean": 0,
                               "micro_std": 0, "n_classes": 0, "valid_splits": 0}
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
        description="Linear-probe few-shot individual-ID evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="dinov2",
                        help="model name(s), comma-separated: dinov2, resnet50, vit_sup")
    parser.add_argument("--checkpoint", default=None,
                        help="backbone checkpoint path (required when dinov2 is in --model)")
    parser.add_argument("--datasets-csv", required=True,
                        help='comma-separated "name:csv_path" pairs (individual-level CSVs)')
    parser.add_argument("--output", required=True, help="output directory")
    parser.add_argument("--n-splits", type=int, default=10,
                        help="random gallery/query splits (paper protocol defaults)")
    parser.add_argument("--k-shots", default="1,3,5,10,all",
                        help="k-shot values, comma-separated, 'all' = 50/50 split "
                             "(paper protocol defaults)")
    parser.add_argument("--batch-size", type=int, default=256, help="paper protocol defaults")
    parser.add_argument("--ridge-alpha", type=float, default=1.0,
                        help="Ridge regularizer (paper protocol defaults: 1.0)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="auto = cuda when available, else cpu")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
        else "cpu")

    # Parse model list
    model_names = [m.strip() for m in args.model.split(",")]
    for m in model_names:
        if m not in VALID_MODELS:
            parser.error(f"Unknown model '{m}'. Valid: {', '.join(VALID_MODELS)}")

    if "dinov2" in model_names and not args.checkpoint:
        parser.error("--checkpoint is required when dinov2 is in --model")

    datasets = parse_datasets(args.datasets_csv)

    # Parse K-shot values
    k_shots = []
    for ks in args.k_shots.split(","):
        ks = ks.strip()
        if ks == "all":
            k_shots.append(-1)
        else:
            k_shots.append(int(ks))

    os.makedirs(args.output, exist_ok=True)

    # ── Load models ──
    models = {}
    model_transforms = {}
    for name in model_names:
        print(f"\n{'='*60}")
        print(f"Loading model: {name} ({device.type})")
        print(f"{'='*60}")

        if name == "dinov2":
            print(f"  Weights: {args.checkpoint}")
            models[name] = load_dinov2(args.checkpoint, device)
            model_transforms[name] = TFM_EVAL
        elif name == "resnet50":
            models[name] = load_resnet50(device)
            model_transforms[name] = TFM_EVAL
            print(f"  ResNet-50 (ImageNet-1K V2), 2048-dim")
        elif name == "vit_sup":
            models[name] = load_vit_sup(device)
            model_transforms[name] = TFM_384
            print(f"  ViT-B/16 (ImageNet-1K SWAG), 384x384, 768-dim")

    # ── Evaluate ──
    all_results = {}
    for ds_name, csv_path in datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}")
        print(f"{'='*60}")

        csv_dir = os.path.dirname(csv_path)
        df = pd.read_csv(csv_path)
        labels = df.iloc[:, 0].values.astype(np.int64)
        paths = [_resolve_path(p, csv_dir) for p in df.iloc[:, 1].tolist()]
        n_classes = len(np.unique(labels))
        print(f"  {n_classes} individuals, {len(paths)} images")

        ds_results = {}
        for model_name in model_names:
            print(f"  -- {model_name} --")
            model = models[model_name]
            tfm = model_transforms[model_name]

            loader = DataLoader(
                ImageDataset(paths, transform=tfm),
                batch_size=args.batch_size, shuffle=False, num_workers=4,
            )
            feats = extract_features(loader, model, device)
            print(f"    Features: {feats.shape}")

            results = evaluate_dataset(feats, labels, k_shots, args.n_splits,
                                       ridge_alpha=args.ridge_alpha)
            ds_results[model_name] = results

            # Print results
            for k in k_shots:
                kl = "all" if k == -1 else f"K={k}"
                rk = "all" if k == -1 else str(k)
                r = results.get(rk, {})
                if r.get("valid_splits", 0) > 0:
                    print(f"    {kl:>4s}: macro={r['macro_mean']:5.1f}%±{r['macro_std']:.1f}  "
                          f"micro={r['micro_mean']:5.1f}%±{r['micro_std']:.1f}  "
                          f"({r['n_classes']} indivs, {r['n_gallery']} gal, {r['n_query']} qry)")
                else:
                    print(f"    {kl:>4s}: no valid splits")

        all_results[ds_name] = ds_results

    # ── Summary table ──
    print(f"\n{'='*80}")
    print("SUMMARY (K=5, Macro Accuracy ± Std)")
    print(f"{'='*80}")

    header = f"  {'Dataset':<14s}"
    for m in model_names:
        header += f"  {m:>20s}"
    print(header)
    print(f"  {'-' * (14 + 22 * len(model_names))}")

    for ds_name, _ in datasets:
        if ds_name not in all_results:
            continue
        row = f"  {ds_name:<14s}"
        for m in model_names:
            r = all_results[ds_name].get(m, {}).get("5", {})
            if r.get("valid_splits", 0) > 0:
                row += f"  {r['macro_mean']:5.1f}%±{r['macro_std']:4.1f}"
            else:
                row += f"  {'N/A':>10s}"
        print(row)

    # ── Save ──
    model_desc = {}
    for name in model_names:
        if name == "dinov2":
            model_desc[name] = {
                "type": "dinov2_vitb14",
                "checkpoint": args.checkpoint or "pretrained",
            }
        elif name == "resnet50":
            model_desc[name] = {"type": "resnet50_imagenet1k_v2"}
        elif name == "vit_sup":
            model_desc[name] = {"type": "vit_b16_swag_384"}

    report = {
        "config": {
            "models": model_desc,
            "datasets": [n for n, _ in datasets],
            "k_shots": ["all" if k == -1 else k for k in k_shots],
            "n_splits": args.n_splits,
            "batch_size": args.batch_size,
            "ridge_alpha": args.ridge_alpha,
            "device": device.type,
        },
        "results": all_results,
    }

    report_path = os.path.join(args.output, "baselines_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to: {report_path}")

    # Also save a human-readable summary
    summary_path = os.path.join(args.output, "summary.md")
    with open(summary_path, "w") as f:
        f.write(f"# Few-Shot Individual ID Evaluation\n\n")
        f.write(f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"## Models\n\n")
        for name, desc in model_desc.items():
            f.write(f"- **{name}**: {desc}\n")
        f.write(f"\n## Results (K=5, Macro Accuracy ± Std)\n\n")
        f.write(f"| Dataset | N Indiv | N Images |")
        for m in model_names:
            f.write(f" {m} |")
        f.write(f"\n|---------|:-----:|:-----:|")
        for m in model_names:
            f.write(f":------:|")
        f.write(f"\n")
        for ds_name, _ in datasets:
            if ds_name not in all_results:
                continue
            r = all_results[ds_name]
            base = r[model_names[0]].get("5")
            if not base or base.get("valid_splits", 0) == 0:
                continue
            n_indiv = base["n_classes"]
            n_imgs = base["n_gallery"] + base["n_query"]
            f.write(f"| **{ds_name}** | {n_indiv} | {n_imgs:,} |")
            for m in model_names:
                v = r.get(m, {}).get("5", {})
                if v.get("valid_splits", 0) > 0:
                    f.write(f" {v['macro_mean']:.1f}±{v['macro_std']:.1f} |")
                else:
                    f.write(f" N/A |")
            f.write(f"\n")

    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
