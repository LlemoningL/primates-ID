# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
"""
Domain-adaptation training entry (DINOv2 ViT-B/14 + LoRA, config-driven).

Thin wrapper around primatid.dinov2.train.train: no training logic is
duplicated here. The published configs (configs/adapt/*.yaml) ship with
machine-specific paths emptied — pass them at runtime:

Usage:
  python -m primatid.adaptation.train \\
    --config configs/adapt/recommended.yaml \\
    --output /path/to/output_dir \\
    [--pretrained-weights /path/to/teacher_checkpoint.pth] \\
    [KEY=VAL ...]

  KEY=VAL overrides are forwarded verbatim to the underlying DINOv2
  trainer (e.g. optim.epochs=100 train.batch_size_per_gpu=16).
  Distributed: torchrun --nproc_per_node N -m primatid.adaptation.train ...
"""
import argparse
import os
import sys

import yaml


def _config_gets_empty_pretrained(config_path):
    try:
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    except Exception:
        return False
    return not (data.get("student", {}) or {}).get("pretrained_weights", "")


def main():
    parser = argparse.ArgumentParser(
        description="PrimateID domain-adaptation training (thin entry to the "
                    "DINOv2 LoRA trainer)")
    parser.add_argument("--config", required=True,
                        help="training config yaml (e.g. configs/adapt/recommended.yaml)")
    parser.add_argument("--output", required=True,
                        help="output directory for checkpoints/logs (configs ship with "
                             "an empty output_dir by design)")
    parser.add_argument("--pretrained-weights", default=None,
                        help="pretrained backbone checkpoint (.pth); required when the "
                             "config's student.pretrained_weights is empty")
    parser.add_argument("opts", nargs=argparse.REMAINDER,
                        help="KEY=VAL config overrides forwarded to the DINOv2 trainer")
    args, unknown = parser.parse_known_args()

    if not os.path.exists(args.config):
        raise SystemExit(f"ERROR: config not found: {args.config}")
    if _config_gets_empty_pretrained(args.config) and not args.pretrained_weights:
        raise SystemExit("ERROR: --pretrained-weights is required (the published "
                         "configs ship with an empty student.pretrained_weights)")

    # Build the underlying trainer's argv
    inner_argv = [
        "--config-file", args.config,
        "--output-dir", args.output,
    ]
    if args.pretrained_weights:
        inner_argv += ["--load_weights", args.pretrained_weights]
    # Forward everything else (KEY=VAL overrides, --no-resume, --eval-only, ...)
    inner_argv += [a for a in sys.argv[1:]
                   if not a.startswith(("--config", "--output", "--pretrained-weights"))
                   and a != args.config and a != args.output
                   and a != "--pretrained-weights" and a != args.pretrained_weights]

    from primatid.dinov2.train.train import get_args_parser, main as dinov2_main
    inner = get_args_parser(add_help=False).parse_args(inner_argv)
    dinov2_main(inner)


if __name__ == "__main__":
    main()
