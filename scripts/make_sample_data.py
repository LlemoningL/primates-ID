#!/usr/bin/env python3
# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Generate a small SYNTHETIC sample dataset (no real data) so the full pipeline
runs end-to-end on a fresh machine:

    python scripts/make_sample_data.py [--output data/sample] [--seed 42]

Layout (under --output):
  species/<sp_i>/*.jpg                    one-level tree: species -> images
                                           (input for primatid.data.prepare_species --images-dir)
  flat_individual/<indiv>/*.jpg           one-level tree: individual -> images
                                           (input for primatid.data.prepare_individual --base)
  flat_individual/individual.csv          label,image_path (individual level);
                                           image_path relative to the CSV's directory

Deterministic for a fixed --seed. Images are 128x128 synthetic patterns
(unique color + geometry per individual) with high Laplacian variance, so
the default quality filters (min_size=84, blur_threshold=100) keep them.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw

N_SPECIES = 4
N_INDIVS_PER_SPECIES = 2
N_IMAGES_PER_INDIV = 6
IMAGE_SIZE = 128


def _individual_color(rng):
    # distinct vivid base color per individual
    return tuple(int(c) for c in rng.randint(60, 230, 3))


def _make_image(rng, base_color, pattern_id, img_size=IMAGE_SIZE):
    """Sharp geometric pattern: high-frequency edges => high Laplacian variance."""
    img = Image.new("RGB", (img_size, img_size), base_color)
    d = ImageDraw.Draw(img)
    accent = tuple(255 - c for c in base_color)
    s = img_size
    variant = pattern_id % 4
    if variant == 0:
        d.ellipse([s*0.15, s*0.15, s*0.85, s*0.85], outline=accent, width=8)
        d.line([0, 0, s, s], fill=accent, width=6)
        d.line([s, 0, 0, s], fill=accent, width=6)
    elif variant == 1:
        for i in range(0, s, 16):
            d.line([i, 0, i + s, s], fill=accent, width=5)
        d.rectangle([s*0.3, s*0.3, s*0.7, s*0.7], outline=(0, 0, 0), width=6)
    elif variant == 2:
        for r in range(int(s*0.1), int(s*0.95), 18):
            d.ellipse([s/2-r, s/2-r, s/2+r, s/2+r], outline=accent, width=4)
        d.rectangle([0, 0, s, 12], fill=(0, 0, 0))
    else:
        d.polygon([(s/2, 0), (s, s), (0, s)], outline=accent, width=8)
        for i in range(0, s, 24):
            d.line([0, i, s, i], fill=(0, 0, 0), width=3)
    # corner marker (unique per pattern index, adds sharp detail)
    d.rectangle([0, 0, 16 + (pattern_id % 5) * 4, 16 + (pattern_id % 5) * 4], fill=(0, 0, 0))
    # fine edge grid (keeps Laplacian variance far above the 100 blur threshold)
    for i in range(0, s, 8):
        d.line([i, 0, i, s], fill=(0, 0, 0), width=1)
        d.line([0, i, s, i], fill=(0, 0, 0), width=1)
    return img


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic sample data")
    parser.add_argument("--output", default="data/sample",
                        help="output directory (relative to CWD)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    out_root = os.path.abspath(args.output)
    species_root = os.path.join(out_root, "species")
    flat_root = os.path.join(out_root, "flat_individual")

    individual_csv_rows = []
    n_written = 0
    for si in range(N_SPECIES):
        for ii in range(N_INDIVS_PER_SPECIES):
            indiv = f"indiv_{si}_{ii}"
            color = _individual_color(rng)
            species_dir = os.path.join(species_root, f"species_{si}")
            flat_dir = os.path.join(flat_root, indiv)
            os.makedirs(species_dir, exist_ok=True)
            os.makedirs(flat_dir, exist_ok=True)
            for j in range(N_IMAGES_PER_INDIV):
                img = _make_image(rng, color, pattern_id=si * 8 + ii * 3 + j)
                for d in (species_dir, flat_dir):
                    p = os.path.join(d, f"{indiv}_{j:02d}.jpg")
                    img.save(p, quality=92)
                individual_csv_rows.append((indiv, f"{indiv}/{indiv}_{j:02d}.jpg"))
                n_written += 1

    # individual CSV (label = sorted-individual-name integer 0..N-1)
    names = sorted({r[0] for r in individual_csv_rows})
    lab2id = {n: i for i, n in enumerate(names)}
    csv_path = os.path.join(flat_root, "individual.csv")
    with open(csv_path, "w") as f:
        f.write("label,image_path\n")
        for name, rel in individual_csv_rows:
            f.write(f"{lab2id[name]},{rel}\n")

    meta = {
        "n_species": N_SPECIES,
        "n_individuals": len(names),
        "n_images_per_individual": N_IMAGES_PER_INDIV,
        "image_size": IMAGE_SIZE,
        "seed": args.seed,
        "total_images_written": n_written * 2,
        "note": "synthetic sample data — no real images",
    }
    with open(os.path.join(out_root, "sample_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Sample data written to {out_root}")
    print(f"  species tree:  {species_root}  (prepare_species --images-dir)")
    print(f"  flat tree:     {flat_root}  (prepare_individual --base)")
    print(f"  individual CSV: {csv_path}  ({len(names)} individuals x "
          f"{N_IMAGES_PER_INDIV} imgs)")
    print(f"  images written: {meta['total_images_written']} "
          f"({n_written} unique patterns, mirrored in both trees)")


if __name__ == "__main__":
    main()
