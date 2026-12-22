# PrimateID

[English](README.md) | **中文**

基于域适应 **DINOv2**（ViT-B/14 + LoRA）特征的**少样本灵长类个体识别**，
并配有评估协议套件：k-shot gallery/query 划分、零样本 KNN/检索、线性探测、
开集拒识。每个工具都是 Python 模块（`python -m primatid.<module>`），
`pip install -e .` 后亦为控制台命令（`primatid-<name>`）。

> **许可：** CC BY-NC 4.0——须署名，**仅限非商业使用**。
> `src/primatid/dinov2/` 子树源自 Meta 的 DINOv2（CC-BY-NC 4.0）。
> 详见 [ATTRIBUTION.md](ATTRIBUTION.md)。

---

## 流程总览

<img src="assets/pipeline.jpg" alt="PrimateID 端到端管线：数据整理、面部域适应与三个少样本任务" width="780" height="345" style="max-width:100%; height:auto;">

**图 1 —— 管线总览。** ① 数据整理：LA-3B 面部框 + Qwen3-VL-4B 复核，由配套工具
[VlmAutoLabel](https://github.com/LlemoningL/primates-vlmautolabel) 执行
（不在本仓库；本仓库从已接受裁片开始）。② 面部域适应：DINOv2 ViT-B/14，
Q/K/V 冻结、LoRA 只训 Q 和 V。③ 少样本任务：闭集分类、个体检索、开集拒识；面板为示意。

---

## 快速上手

```bash
bash scripts/setup_env.sh              # venv + torch（GPU 自动探测）+ 包 + 测试
source .venv/bin/activate
python scripts/make_sample_data.py     # 合成样例数据（无真实图像）

primatid-prepare-species --images-dir data/sample/species --output-dir /tmp/primateid_demo
primatid-linear-probe --model resnet50 \
  --datasets-csv "demo:data/sample/flat_individual/individual.csv" \
  --k-shots 1,2 --n-splits 2 --batch-size 64 \
  --device cpu --output /tmp/primateid_demo/probe   # 冒烟运行；CPU 即可
```

使用真实数据需要 DINOv2 ViT-B/14 骨干 checkpoint：域适应 teacher checkpoint
（`primatid-adapt`）或上游预训练权重
（[ViT-B/14 下载](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth)）。
随后例如：

```bash
primatid-run-ce --checkpoint /path/to/backbone.pth \
  --datasets "alpha:/path/alpha.csv,beta:/path/beta.csv" \
  --k-shots 5,10,15,20 --n-splits 5 --output results/fewshot_exp2
```

---

## 数据格式

每个数据集是**单个两列 CSV**：`label,image_path`。

| 层级 | `label` | 说明 |
|:--|:--|:--|
| species（物种） | 整数物种 id | 可附带 `species_map.json`（id ↔ 物种名） |
| individual（个体） | 整数个体 id | 每数据集一个 CSV |

- `image_path`：绝对路径原样使用；相对路径相对 CSV 所在目录解析。
- 图像：JPG/PNG（BMP/GIF/TIFF/WebP 亦接受），任意尺寸；管线应用
  Resize 256 → CenterCrop 224（训练：RandomResizedCrop 224 (0.8–1.0) +
  水平翻转；ImageNet 归一化）。
- 辅助工具：`primatid-prepare-species`（物种目录树 → per-split CSV + 质量过滤）、
  `primatid-prepare-individual`（个体目录树 → `individual.csv`）。
- 面部检测/裁切/质量复核为可选上游步骤，由
  [VlmAutoLabel](https://github.com/LlemoningL/primates-vlmautolabel) 执行；
  输入已是裁好面部时可跳过。

## 命令行接口

完整参考见[用户指南](USER_GUIDE.zh.md)——12 条命令、参数、默认值与产物。
每条命令亦可作为 `python -m primatid.<module>` 运行。

## 样例数据与数据集

`data/sample/`（由 `scripts/make_sample_data.py` 生成）是小型**合成**数据集
（4 物种 × 2 个体 × 6 图），供测试套件使用；不含真实图像。

数据集发布：
[PrimateID-datasets](https://www.modelscope.cn/datasets/mixertruck/PrimateID-datasets)，
Hugging Face 镜像：[primateid-datasets](https://huggingface.co/datasets/DogzzogD/primateid-datasets)。

## 模型权重

论文结果所用的域适应骨干以 release 附件发布：
[primateid_ckpt.pth](https://github.com/LlemoningL/primates-ID/releases/download/models-v1/primateid_ckpt.pth)
（457 MB；校验和与加载方法见 [release notes](https://github.com/LlemoningL/primates-ID/releases/tag/models-v1)）。
任意工具经 `--checkpoint` 传入，或代码中用 `primatid.common.models.load_backbone` 加载。

## 测试

```bash
python -m pytest tests/ -x
```

- `test_kshot_determinism.py` —— split 确定性 + 不变量
- `test_openset_split.py` —— 个体已知/未知划分不变量
- `test_smoke_pipeline.py` —— 合成样例数据上的端到端（CPU）

## 许可

- **CC BY-NC 4.0** —— 本仓库整体（见 `LICENSE`）：须署名，**仅限非商业使用**。
- `src/primatid/dinov2/` 子树源自 Meta 的 DINOv2（CC-BY-NC 4.0）；
  适用相同条款。上游归属见 [ATTRIBUTION.md](ATTRIBUTION.md)。