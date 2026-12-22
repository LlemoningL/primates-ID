# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Prepare species-level PrimateID CSVs from a directory of cropped face images.

Input:
  --images-dir  cropped face images organized one folder per species
                (folder name = species name; images are scanned from each folder)

Output (all in --output-dir):
  train.csv, val.csv, test.csv       — species-stratified train/val/test split
  train_full.csv, val_full.csv, test_full.csv — same rows plus metadata columns
  test_heldout_genera.csv, test_heldout_genera_full.csv — zero-shot held-out genera
  species_map.json                   — integer label <-> species folder name
  stats.json                         — dataset statistics

CSV contract: two columns label,image_path (label = integer species id);
image_path is relative to the directory containing the CSV.

Usage:
  python -m primatid.data.prepare_species \
    --images-dir /path/to/images --output-dir /path/to/csvs
"""
import argparse, hashlib, json, os, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tiff", ".tif"}


def md5_dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicates (MD5 hash) across the entire dataset."""
    records = []
    seen_hashes = {}
    removed = 0
    for _, row in df.iterrows():
        path = row["image_path"]
        try:
            h = hashlib.md5(open(path, "rb").read()).hexdigest()
        except OSError:
            continue
        if h in seen_hashes:
            removed += 1
            continue
        seen_hashes[h] = path
        records.append(row)
    new_df = pd.DataFrame(records).reset_index(drop=True)
    print(f"  MD5 dedup removed {removed} exact duplicates")
    return new_df


def feature_dedup(df: pd.DataFrame, model, threshold: float = 0.95, batch_size: int = 128) -> pd.DataFrame:
    """Remove near-duplicates using DINOv2 feature cosine similarity.
    For each species, compares features pairwise and removes duplicates.
    """
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
    import torch

    TFM = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    class _D(Dataset):
        def __init__(self, paths): self.paths = list(paths)
        def __len__(self): return len(self.paths)
        def __getitem__(self, i): return TFM(Image.open(self.paths[i]).convert("RGB"))

    model.cuda().eval()
    removed_total = 0
    keep_mask = [True] * len(df)

    for species in df["species"].unique():
        idxs = df[df["species"] == species].index.tolist()
        if len(idxs) < 2:
            continue
        paths = df.iloc[idxs]["image_path"].tolist()
        loader = DataLoader(_D(paths), batch_size=batch_size, shuffle=False, num_workers=0)
        feats = []
        with torch.no_grad():
            for x in loader:
                f = model(x.cuda()).cpu()
                feats.append(f)
        feats = torch.nn.functional.normalize(torch.cat(feats), p=2, dim=1)
        sim = feats @ feats.T

        to_remove = set()
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                if sim[i, j].item() > threshold:
                    to_remove.add(j)
        for j in to_remove:
            keep_mask[idxs[j]] = False
            removed_total += 1

    new_df = df[keep_mask].reset_index(drop=True)
    print(f"  Feature dedup removed {removed_total} near-duplicates (threshold={threshold})")
    return new_df


def compute_blur_score(image_path: str) -> float:
    """Compute Laplacian variance as a blur/sharpness metric.

    Higher = sharper (more edges). Lower = blurrier.
    Uses OpenCV for speed (~200 img/s on CPU).
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return -1.0  # unreadable
    return cv2.Laplacian(img, cv2.CV_64F).var()


def filter_by_quality(df: pd.DataFrame, min_size: int, blur_threshold: float) -> tuple:
    """Remove low-quality images by size and blur.

    Args:
        df: DataFrame with 'image_path' column.
        min_size: Minimum image dimension (width or height) in pixels.
        blur_threshold: Minimum Laplacian variance. Images below this are too blurry.

    Returns:
        (filtered_df, stats_dict)
    """
    initial = len(df)
    size_removed = 0
    blur_removed = 0
    unreadable = 0
    blur_scores = []
    keep_mask = [True] * len(df)

    for i, row in df.iterrows():
        path = row["image_path"]
        try:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                keep_mask[i] = False
                unreadable += 1
                continue
            h, w = img.shape[:2]
            if min(h, w) < min_size:
                keep_mask[i] = False
                size_removed += 1
                continue
            score = cv2.Laplacian(img, cv2.CV_64F).var()
            blur_scores.append(score)
            if score < blur_threshold:
                keep_mask[i] = False
                blur_removed += 1
        except Exception:
            keep_mask[i] = False
            unreadable += 1

    new_df = df[keep_mask].reset_index(drop=True)

    blur_scores = np.array(blur_scores) if blur_scores else np.array([0])
    stats = {
        "initial": initial,
        "kept": len(new_df),
        "removed_size": size_removed,
        "removed_blur": blur_removed,
        "removed_unreadable": unreadable,
        "total_removed": initial - len(new_df),
        "blur_scores": {
            "min": float(blur_scores.min()),
            "p5": float(np.percentile(blur_scores, 5)),
            "p25": float(np.percentile(blur_scores, 25)),
            "median": float(np.median(blur_scores)),
            "p75": float(np.percentile(blur_scores, 75)),
            "p95": float(np.percentile(blur_scores, 95)),
            "max": float(blur_scores.max()),
            "mean": float(blur_scores.mean()),
        },
    }
    return new_df, stats


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare PrimateID dataset from cropped face images")
    # Data paths (required, no defaults)
    parser.add_argument("--images-dir", type=str, required=True,
                        help="Directory containing cropped face images organized by species folders")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for CSV files")
    # Protocol (paper protocol defaults)
    parser.add_argument("--train-ratio", type=float, default=0.8,
                        help="Train fraction of the species-stratified split (paper protocol defaults)")
    parser.add_argument("--val-ratio", type=float, default=0.1,
                        help="Val fraction of the species-stratified split (paper protocol defaults)")
    parser.add_argument("--test-ratio", type=float, default=0.1,
                        help="Test fraction of the species-stratified split (paper protocol defaults)")
    parser.add_argument("--min-samples", type=int, default=5,
                        help="Minimum samples per species to include")
    parser.add_argument("--held-out-genera", type=str, nargs="*",
                        default=["rhinopithecus"],
                        help="Genera to hold out. Pass empty to include all: --held-out-genera")
    parser.add_argument("--no-holdout", action="store_true",
                        help="Skip genus hold-out (use all data for training)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dedup", type=str, default="none",
                        choices=["none", "md5", "feature"],
                        help="Deduplication method: md5 (exact) or feature (cosine similarity)")
    parser.add_argument("--dedup-threshold", type=float, default=0.95,
                        help="Cosine similarity threshold for feature dedup")
    parser.add_argument("--dedup-checkpoint", type=str, default=None,
                        help="DINOv2 ViT-B/14 checkpoint (.pth); required only with --dedup feature")
    parser.add_argument("--min-size", type=int, default=84,
                        help="Minimum image dimension (px). Images below this are removed. "
                             "DINOv2 patch_size=14; min_size should be ≥6×14=84 for local crops.")
    parser.add_argument("--blur-threshold", type=float, default=100.0,
                        help="Minimum Laplacian variance. Images below this are considered "
                             "too blurry. 0 disables blur filtering.")
    return parser.parse_args()


def scan_images(images_dir: str) -> pd.DataFrame:
    """Scan the images directory and return a DataFrame with species and image_path."""
    records = []
    images_path = Path(images_dir)
    if not images_path.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    for species_dir in sorted(images_path.iterdir()):
        if not species_dir.is_dir():
            continue
        species = species_dir.name
        for img_file in species_dir.iterdir():
            if img_file.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({
                    "species": species,
                    "image_path": str(img_file.resolve()),
                })

    df = pd.DataFrame(records)
    print(f"\nScanned {images_dir}")
    print(f"  Total images: {len(df)}")
    print(f"  Species: {df['species'].nunique()}")
    return df


def filter_rare_species(df: pd.DataFrame, min_samples: int) -> pd.DataFrame:
    """Remove species with fewer than min_samples images."""
    counts = df["species"].value_counts()
    rare = set(counts[counts < min_samples].index)
    if rare:
        print(f"\nFiltering {len(rare)} rare species (< {min_samples} samples):")
        for sp in sorted(rare):
            print(f"  {sp}: {counts[sp]}")
        df = df[~df["species"].isin(rare)]
        print(f"  After filtering: {len(df)} images, {df['species'].nunique()} species")
    return df


def map_species_to_labels(df: pd.DataFrame, output_dir: Path):
    """Create and save integer label mapping."""
    species_list = sorted(df["species"].unique())
    species_to_idx = {s: i for i, s in enumerate(species_list)}
    df["label"] = df["species"].map(species_to_idx)
    with open(output_dir / "species_map.json", "w") as f:
        json.dump(species_to_idx, f, indent=2)
    print(f"\nSpecies map: {len(species_list)} entries → saved to species_map.json")
    return df


def split_dataset(df: pd.DataFrame, train_ratio: float, val_ratio: float,
                  test_ratio: float, seed: int) -> tuple:
    """Species-stratified train/val/test split."""
    temp_ratio = val_ratio + test_ratio

    # First: train vs temp (val+test)
    df_train, df_temp = train_test_split(
        df, test_size=temp_ratio,
        stratify=df["label"], random_state=seed
    )

    # Second: handle rare-in-temp species gracefully
    temp_counts = df_temp["species"].value_counts()
    rare_in_temp = set(temp_counts[temp_counts < 2].index)
    if rare_in_temp:
        df_rare = df_temp[df_temp["species"].isin(rare_in_temp)]
        df_common = df_temp[~df_temp["species"].isin(rare_in_temp)]
        df_val_c, df_test_c = train_test_split(
            df_common, test_size=test_ratio / temp_ratio,
            stratify=df_common["label"], random_state=seed
        )
        df_val = pd.concat([df_val_c, df_rare]).reset_index(drop=True)
        df_test = df_test_c.reset_index(drop=True)
    else:
        df_val, df_test = train_test_split(
            df_temp, test_size=test_ratio / temp_ratio,
            stratify=df_temp["label"], random_state=seed
        )

    return (df_train.reset_index(drop=True),
            df_val.reset_index(drop=True),
            df_test.reset_index(drop=True))


def hold_out_genera(df: pd.DataFrame, genera: list[str]) -> tuple:
    """Remove specified genera from df and return them as held-out set."""
    held_out_parts = []
    for genus in genera:
        mask = df["species"].str.startswith(genus + "_")
        held_out_parts.append(df[mask])
        df = df[~mask]
        n = mask.sum()
        print(f"  Held out genus '{genus}': {n} images")
    df_heldout = pd.concat(held_out_parts).reset_index(drop=True) if held_out_parts else None
    return df, df_heldout


def _rel_image_path(p: str, csv_dir: str) -> str:
    """Write image paths relative to the CSV's directory (absolute input → relative output)."""
    if not os.path.isabs(p):
        return p
    csv_abs = os.path.abspath(csv_dir)
    if os.path.commonpath([p, csv_abs]) == csv_abs:
        return os.path.relpath(p, csv_abs)
    return p  # image tree outside the CSV dir: keep absolute (no brittle ../../..)


def _relativize(df: pd.DataFrame, csv_dir: str) -> pd.DataFrame:
    df = df.copy()
    df["image_path"] = [_rel_image_path(p, csv_dir) for p in df["image_path"]]
    return df


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = str(output_dir)

    if not (args.train_ratio > 0 and args.val_ratio > 0 and args.test_ratio > 0):
        print("ERROR: --train-ratio/--val-ratio/--test-ratio must all be positive")
        sys.exit(1)
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        print(f"ERROR: split ratios must sum to 1.0, got {args.train_ratio + args.val_ratio + args.test_ratio}")
        sys.exit(1)

    # 1. Scan images directory
    df = scan_images(args.images_dir)

    # 1b. Quality filter (size + blur)
    print(f"\nQuality filter: min_size={args.min_size}px, blur_threshold={args.blur_threshold}")
    df, quality_stats = filter_by_quality(df, args.min_size, args.blur_threshold)
    print(f"  Kept: {quality_stats['kept']:,} / {quality_stats['initial']:,} "
          f"({quality_stats['kept']/quality_stats['initial']*100:.1f}%)")
    print(f"  Removed: {quality_stats['total_removed']:,} "
          f"(size={quality_stats['removed_size']:,}, blur={quality_stats['removed_blur']:,}, "
          f"unreadable={quality_stats['removed_unreadable']:,})")
    bs = quality_stats['blur_scores']
    print(f"  Blur scores of kept images: median={bs['median']:.0f}, "
          f"P5={bs['p5']:.0f}, P25={bs['p25']:.0f}, P75={bs['p75']:.0f}")

    # 1c. Deduplication
    if args.dedup == "md5":
        print("\nRunning MD5 exact dedup...")
        df = md5_dedup(df)
    elif args.dedup == "feature":
        if not args.dedup_checkpoint:
            print("ERROR: --dedup feature requires --dedup-checkpoint (DINOv2 ViT-B/14 .pth)")
            sys.exit(1)
        print("\nRunning feature-based dedup...")
        try:
            import torch
            from primatid.dinov2.models.vision_transformer import vit_base
        except ImportError as e:
            print(f"ERROR: feature dedup needs the heavy model stack (torch + primatid.dinov2): {e}")
            print("       Re-run with --dedup none or --dedup md5 to skip it.")
            sys.exit(1)
        model = vit_base(patch_size=14)
        sd = torch.load(args.dedup_checkpoint, map_location="cpu")
        model.load_state_dict(sd, strict=False)
        df = feature_dedup(df, model, threshold=args.dedup_threshold)
    if args.dedup != "none":
        print(f"  After dedup: {len(df)} images, {df['species'].nunique()} species")

    # 2. Filter rare species
    df = filter_rare_species(df, args.min_samples)

    # 3. Map species to labels
    df = map_species_to_labels(df, output_dir)

    # 4. Hold out genera for zero-shot evaluation (skip if --no-holdout)
    if args.no_holdout:
        print("\nSkipping genus hold-out (--no-holdout) — all data used for training")
        df_heldout = None
    else:
        df, df_heldout = hold_out_genera(df, args.held_out_genera)

    # 5. Stratified split
    df_train, df_val, df_test = split_dataset(df, args.train_ratio, args.val_ratio,
                                              args.test_ratio, args.seed)

    print(f"\nDataset splits:")
    print(f"  Train: {len(df_train)} ({len(df_train)/len(df)*100:.1f}%)")
    print(f"  Val:   {len(df_val)} ({len(df_val)/len(df)*100:.1f}%)")
    print(f"  Test:  {len(df_test)} ({len(df_test)/len(df)*100:.1f}%)")
    if df_heldout is not None:
        print(f"  Held-out (zero-shot): {len(df_heldout)}")

    # 6. Save CSVs (image_path relative to the CSV's directory)
    df_train = _relativize(df_train, csv_dir)
    df_val = _relativize(df_val, csv_dir)
    df_test = _relativize(df_test, csv_dir)
    df_train[["label", "image_path"]].to_csv(output_dir / "train.csv", index=False)
    df_val[["label", "image_path"]].to_csv(output_dir / "val.csv", index=False)
    df_test[["label", "image_path"]].to_csv(output_dir / "test.csv", index=False)
    if df_heldout is not None:
        df_heldout = _relativize(df_heldout, csv_dir)
        df_heldout[["label", "image_path"]].to_csv(
            output_dir / "test_heldout_genera.csv", index=False)
        df_heldout.to_csv(output_dir / "test_heldout_genera_full.csv", index=False)

    # Save full-info CSVs
    df_train.to_csv(output_dir / "train_full.csv", index=False)
    df_val.to_csv(output_dir / "val_full.csv", index=False)
    df_test.to_csv(output_dir / "test_full.csv", index=False)

    # 7. Stats
    species_counts = df["species"].value_counts()
    stats = {
        "source": str(args.images_dir),
        "total_images": len(df),
        "total_species": df["species"].nunique(),
        "total_genera": len(set(s.split("_")[0] for s in df["species"].unique())),
        "split": {
            "train": len(df_train),
            "val": len(df_val),
            "test": len(df_test),
        },
        "held_out_genera": {
            g: int(df_heldout["species"].str.startswith(g + "_").sum())
            for g in args.held_out_genera
        } if df_heldout is not None else {},
        "species_distribution": {
            "mean": float(species_counts.mean()),
            "median": float(species_counts.median()),
            "min": int(species_counts.min()),
            "max": int(species_counts.max()),
            "std": float(species_counts.std()),
        },
        "filter_rare": {"min_samples": args.min_samples},
        "quality_filter": quality_stats,
    }
    with open(output_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nAll files saved to {output_dir}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
