# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Prepare a dataset-agnostic individual-level PrimateID CSV.

Input:
  --base  one-level directory tree of individuals:
              base/<individual name>/<images...>
          Images are collected recursively inside each individual folder;
          non-image files and __MACOSX entries are ignored.

Output:
  {--output}/individual.csv — two columns: label,image_path
      label       integer id 0..N-1 assigned in sorted individual-name order
      image_path  relative to the directory containing the CSV

Prints per-individual image counts and a summary.

Usage:
  python -m primatid.data.prepare_individual \
    --base /path/to/individuals --output /path/to/csv_dir
"""
import argparse, os, sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def _rel_image_path(p: str, csv_dir: str) -> str:
    """Relative to the CSV's directory when the image is under it; absolute otherwise
    (an output dir outside the image tree would produce brittle ../../.. paths)."""
    if not os.path.isabs(p):
        return p
    csv_abs = os.path.abspath(csv_dir)
    if os.path.commonpath([p, csv_abs]) == csv_abs:
        return os.path.relpath(p, csv_abs)
    return p


def scan_individuals(base_dir: Path) -> dict:
    """base/<individual name>/... → {individual name: [image paths]}.

    Recursively finds images inside each individual folder (handles nesting);
    non-image extensions and __MACOSX entries are ignored.
    """
    paths_by_id = defaultdict(list)
    for subd in sorted(base_dir.iterdir()):
        if not subd.is_dir():
            continue
        iid = subd.name
        imgs = [p for p in subd.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                and "__MACOSX" not in str(p)]
        if imgs:
            paths_by_id[iid].extend(str(p.resolve()) for p in sorted(imgs, key=lambda x: x.name))
    return paths_by_id


def save_individual_csv(paths_by_id, output_dir: Path) -> tuple:
    """{individual: [paths]} → {output}/individual.csv (label,image_path).

    label = 0..N-1 in sorted individual-name order; image_path relative to the CSV's directory.
    """
    ids = sorted(paths_by_id.keys())
    id_to_label = {iid: idx for idx, iid in enumerate(ids)}
    csv_dir = str(output_dir)
    records = []
    for iid in ids:
        for p in paths_by_id[iid]:
            records.append({"label": id_to_label[iid], "image_path": _rel_image_path(p, csv_dir)})
    df = pd.DataFrame(records)
    csv_path = output_dir / "individual.csv"
    df.to_csv(csv_path, index=False)

    # Per-individual stats (sorted by image count, desc)
    print(f"\nPer-individual ({len(ids)} individuals):")
    for iid in sorted(ids, key=lambda k: -len(paths_by_id[k])):
        print(f"  {iid[:40]:40s}: {len(paths_by_id[iid]):5d} imgs")
    single_img = sum(1 for v in paths_by_id.values() if len(v) == 1)
    if single_img > 0:
        singles = [k for k, v in sorted(paths_by_id.items()) if len(v) == 1]
        print(f"  ⚠ {single_img} individual(s) with only 1 image: {singles}")

    total_imgs = sum(len(v) for v in paths_by_id.values())
    print(f"\n{'='*60}")
    print(f"Summary ({output_dir}/)")
    print(f"  {'individual':12s}: {len(ids):4d} indivs, {total_imgs:6d} imgs → {csv_path}")
    return len(ids), total_imgs


def main():
    parser = argparse.ArgumentParser(description="Prepare an individual-level CSV from base/<individual>/<images>")
    # Data paths (required, no defaults)
    parser.add_argument("--base", type=str, required=True,
                        help="One-level individual directory tree: base/<individual name>/<images...>")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory for individual.csv")
    # Protocol
    parser.add_argument("--min-images", type=int, default=1,
                        help="Minimum images per individual")
    args = parser.parse_args()

    base_dir = Path(args.base)
    if not base_dir.is_dir():
        print(f"ERROR: base directory not found: {args.base}")
        sys.exit(1)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== individual (subdir=individual, recursive) ===")
    paths_by_id = scan_individuals(base_dir)
    if not paths_by_id:
        print(f"ERROR: no individuals with images found under {args.base}")
        sys.exit(1)

    n_before = len(paths_by_id)
    paths_by_id = {k: v for k, v in paths_by_id.items() if len(v) >= args.min_images}
    n_dropped = n_before - len(paths_by_id)
    if n_dropped:
        print(f"  Dropped {n_dropped} individual(s) with < {args.min_images} image(s)")

    n_indivs, n_imgs = save_individual_csv(paths_by_id, output_dir)
    if n_indivs < 2:
        print(f"ERROR: only {n_indivs} individual(s) remain after filtering; need ≥ 2")
        sys.exit(1)


if __name__ == "__main__":
    main()
