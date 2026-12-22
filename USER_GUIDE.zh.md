# PrimateID 用户指南

[English](USER_GUIDE.md) | **中文**

PrimateID 提供 12 个命令行工具，用于 DINOv2 ViT-B/14 特征上的域适应、少样本训练
与评估。每个工具都是 Python 模块（`python -m primatid.<module>`）；
`pip install -e .` 后同一工具同时安装为控制台命令（`primatid-<name>`，
点号变连字符）。数据与 checkpoint 路径一律必填、无默认值。超参默认值取论文协议值，
并回显在每一份输出文件中。

## 安装

```bash
bash scripts/setup_env.sh     # venv + torch + 包 + 测试套件
# 手动替代：
pip install -e .
```

## 快速上手

```bash
# 域适应（产出下面各工具所用的骨干）
primatid-adapt --config configs/adapt/recommended.yaml --output run_dir \
  --pretrained-weights /path/to/dinov2_vitb14_pretrain.pth

# 单次少样本运行（LoRA + 交叉熵，单 dataset / k / split）
primatid-train-ce --checkpoint backbone.pth --dataset individual.csv \
  --k-shot 5 --split 0 --output results/

# 完整实验矩阵（全部 dataset × k × split；可断点续跑）
primatid-run-ce --checkpoint backbone.pth --datasets "alpha:individual.csv" \
  --k-shots 5,10,15,20 --n-splits 5 --output results/fewshot_exp2

# 零样本个体检索（冻结骨干）
primatid-retrieval --checkpoint backbone.pth --datasets-csv "alpha:individual.csv" \
  --output results/retrieval
```

## 命令

| 命令 | 必填参数 | 关键可选参数 | 产物 |
|:--|:--|:--|:--|
| `primatid-prepare-species` | `--images-dir`、`--output-dir` | 划分比例、`--min-size`、`--blur-threshold`、`--dedup {none,md5,feature}`、`--dedup-checkpoint`、留出属、`--seed` | per-split 物种 CSV |
| `primatid-prepare-individual` | `--base`、`--output` | `--min-images` | `individual.csv` |
| `primatid-adapt` | `--config`、`--output` | `--pretrained-weights`（配置内为空时必填）、位置参数 `KEY=VAL` 配置覆盖 | `teacher_checkpoint.pth` |
| `primatid-train-ce` | `--checkpoint`、`--dataset`、`--k-shot`、`--split`、`--output` | `--split-mode {kshot,individual}`、`--open-frac`、`--open-seed`、协议超参 | `results.json`、`checkpoint.pth` |
| `primatid-train-metric` | 同 `train-ce` 加 `--loss {supcon,circle}` | `--supcon-temp`、`--circle-m`、`--circle-gamma`、`--knn-k` | 同 `train-ce` |
| `primatid-train-baseline` | `--model {rn50,vit_sup}`、`--checkpoint`（忽略）、`--dataset`、`--k-shot`、`--split`、`--output` | 协议超参 | 同 `train-ce` |
| `primatid-run-ce` | `--checkpoint`、`--datasets`、`--output` | `--k-shots`、`--n-splits`、`--device` | `--output` 下 per-cell 目录树 |
| `primatid-run-metric` | 同 `run-ce` 加 `--loss {supcon,circle,all}` | 同 `run-ce` | 同 `run-ce` |
| `primatid-species-knn` | `--checkpoint`、`--train-csv`、`--test-csv`、`--output` | `--heldout-csv`、`--model {noreg,reg4}`、`--k-list`、`--n-splits`、`--batch-size` | `report.json` |
| `primatid-retrieval` | `--checkpoint`、`--datasets-csv`、`--output` | `--model {noreg,reg4}`、`--n-splits`、`--batch-size` | `report.json` |
| `primatid-linear-probe` | `--datasets-csv`、`--output` | `--model dinov2,resnet50,vit_sup`、`--checkpoint`（列表含 `dinov2` 时必填）、`--n-splits`、`--k-shots`、`--ridge-alpha` | `report.json` |
| `primatid-feature-retrieval` | `--checkpoint`、`--datasets-csv`、`--output` | 模式：`--frozen-knn` / `--frozen-openset` / `--openset`；`--ce-dir`、`--supcon-dir`、`--open-frac`、`--open-seeds`、`--k-shot(s)`、`--fpr-target`、`--knn-k` | `report.json` |

完整参数语义：`primatid-<command> --help`。

## 公共参数

- `--checkpoint` —— DINOv2 ViT-B/14 骨干 `.pth`：`primatid-adapt` 产出的
  `teacher_checkpoint.pth`，或上游 DINOv2 预训练权重。
- `--dataset` / `--datasets` —— 个体级 CSV（`label,image_path`）；调度器接受
  逗号分隔的 `name:csv_path` 对。
- `--io auto|ram|lazy`（训练器）—— 图像加载方式；`auto` = 总量低于 40 000 张时
  `ram`，否则 `lazy`（逐图读盘）。
- `--device auto|cuda|cpu` —— `auto` 有 CUDA 时用 CUDA。
- `--seed` 默认等于 `--split`；每 split 运行确定可复现。
- `--epochs`、`--lr`、`--batch-size`、`--weight-decay`、`--betas`、
  `--lora-rank` —— 论文默认值；任何覆盖都会记录进输出。

## 产物

- 训练格：`{output}/{dataset}/k{k}/split{s}/results.json`（status、准确率、
  生效 `config`）+ `checkpoint.pth`（最优 LoRA 与头权重）。
- 调度器额外为每格写 `train.log`；`results.json` 为 `status: ok` 的格在重跑时
  跳过；每格独立子进程运行，超时 7200 s。
- 评估工具写 `report.json`，同样的 config 回显纪律。
- 调度器输出目录名取自 `--datasets` 的 `name:`，工作层取自 CSV 文件名；
  两者保持一致，否则断点续跑的对齐会失效。

## 注意

- 可比性：只比较协议设置完全相同的运行；以输出中的 `config` 回显为准。
- 调度器子进程带 `XFORMERS_DISABLED=1` 运行。
- 分布式域适应：`torchrun --nproc_per_node N -m primatid.adaptation.train …`。