# PrimateID User Guide

**English** | [中文](USER_GUIDE.zh.md)

PrimateID provides 12 command-line tools for domain adaptation, few-shot
training, and evaluation on DINOv2 ViT-B/14 features. Each tool is a Python
module (`python -m primatid.<module>`); after `pip install -e .` the same tools
are installed as console commands (`primatid-<name>`, dots become dashes). Data
and checkpoint paths are required and have no defaults. Hyperparameter defaults
are the paper protocol values and are echoed in every output file.

## Installation

```bash
bash scripts/setup_env.sh     # venv + torch + package + test suite
# manual alternative:
pip install -e .
```

## Quickstart

```bash
# domain adaptation (produces the backbone used by the tools below)
primatid-adapt --config configs/adapt/recommended.yaml --output run_dir \
  --pretrained-weights /path/to/dinov2_vitb14_pretrain.pth

# one few-shot run (LoRA + cross-entropy, single dataset / k / split)
primatid-train-ce --checkpoint backbone.pth --dataset individual.csv \
  --k-shot 5 --split 0 --output results/

# full experiment matrix (all dataset × k × split; resumable)
primatid-run-ce --checkpoint backbone.pth --datasets "alpha:individual.csv" \
  --k-shots 5,10,15,20 --n-splits 5 --output results/fewshot_exp2

# zero-shot individual retrieval (frozen backbone)
primatid-retrieval --checkpoint backbone.pth --datasets-csv "alpha:individual.csv" \
  --output results/retrieval
```

## Commands

| Command | Required arguments | Key optional arguments | Output |
|:--|:--|:--|:--|
| `primatid-prepare-species` | `--images-dir`, `--output-dir` | split ratios, `--min-size`, `--blur-threshold`, `--dedup {none,md5,feature}`, `--dedup-checkpoint`, held-out genera, `--seed` | per-split species CSVs |
| `primatid-prepare-individual` | `--base`, `--output` | `--min-images` | `individual.csv` |
| `primatid-adapt` | `--config`, `--output` | `--pretrained-weights` (required when the config ships it empty), positional `KEY=VAL` config overrides | `teacher_checkpoint.pth` |
| `primatid-train-ce` | `--checkpoint`, `--dataset`, `--k-shot`, `--split`, `--output` | `--split-mode {kshot,individual}`, `--open-frac`, `--open-seed`, protocol hyperparameters | `results.json`, `checkpoint.pth` |
| `primatid-train-metric` | as `train-ce` plus `--loss {supcon,circle}` | `--supcon-temp`, `--circle-m`, `--circle-gamma`, `--knn-k` | as `train-ce` |
| `primatid-train-baseline` | `--model {rn50,vit_sup}`, `--checkpoint` (ignored), `--dataset`, `--k-shot`, `--split`, `--output` | protocol hyperparameters | as `train-ce` |
| `primatid-run-ce` | `--checkpoint`, `--datasets`, `--output` | `--k-shots`, `--n-splits`, `--device` | per-cell tree under `--output` |
| `primatid-run-metric` | as `run-ce` plus `--loss {supcon,circle,all}` | as `run-ce` | as `run-ce` |
| `primatid-species-knn` | `--checkpoint`, `--train-csv`, `--test-csv`, `--output` | `--heldout-csv`, `--model {noreg,reg4}`, `--k-list`, `--n-splits`, `--batch-size` | `report.json` |
| `primatid-retrieval` | `--checkpoint`, `--datasets-csv`, `--output` | `--model {noreg,reg4}`, `--n-splits`, `--batch-size` | `report.json` |
| `primatid-linear-probe` | `--datasets-csv`, `--output` | `--model dinov2,resnet50,vit_sup`, `--checkpoint` (required when `dinov2` listed), `--n-splits`, `--k-shots`, `--ridge-alpha` | `report.json` |
| `primatid-feature-retrieval` | `--checkpoint`, `--datasets-csv`, `--output` | mode: `--frozen-knn` / `--frozen-openset` / `--openset`; `--ce-dir`, `--supcon-dir`, `--open-frac`, `--open-seeds`, `--k-shot(s)`, `--fpr-target`, `--knn-k` | `report.json` |

Full argument semantics: `primatid-<command> --help`.

## Common arguments

- `--checkpoint` — DINOv2 ViT-B/14 backbone `.pth`: a `teacher_checkpoint.pth`
  produced by `primatid-adapt`, or upstream DINOv2 pretrained weights.
- `--dataset` / `--datasets` — individual-level CSV (`label,image_path`);
  schedulers take comma-separated `name:csv_path` pairs.
- `--io auto|ram|lazy` (trainers) — image loading; `auto` = `ram` below 40 000
  images, otherwise `lazy` (per-image disk reads).
- `--device auto|cuda|cpu` — `auto` selects CUDA when available.
- `--seed` defaults to `--split`; runs are deterministic per split.
- `--epochs`, `--lr`, `--batch-size`, `--weight-decay`, `--betas`,
  `--lora-rank` — paper defaults; any override is recorded in the outputs.

## Outputs

- Training cell: `{output}/{dataset}/k{k}/split{s}/results.json` (status,
  accuracy, and the effective `config`) plus `checkpoint.pth` (best LoRA and
  head weights).
- Schedulers add `train.log` per cell; a cell whose `results.json` reports
  `status: ok` is skipped on re-run; every cell runs in its own subprocess with
  a 7200 s timeout.
- Evaluation tools write `report.json` with the same config echo.
- Scheduler output directories derive from the `name:` in `--datasets`, workers
  from the CSV file stem; keep the two equal or resume will not line up.

## Notes

- Comparability: only compare runs with identical protocol settings; verify
  against the `config` echo in the outputs.
- Scheduler child processes run with `XFORMERS_DISABLED=1`.
- Distributed adaptation: `torchrun --nproc_per_node N -m primatid.adaptation.train …`.