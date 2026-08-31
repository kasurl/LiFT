# LiFT

<a href="https://openreview.net/forum?id=ds3gmBwsR2"><img src="https://img.shields.io/badge/OpenReview-LiFT-b31b1b.svg" height="22.5"></a>
<img src="https://img.shields.io/badge/Findings%20of%20EMNLP-2026-4c72b0.svg" height="22.5">

**Language-Informed Flow Matching for Trend-Guided Structure-Based 3D Molecular Generation** 的官方实现。作者：Tianyu Gao、Zhikai Su、Jiashu Li、Wenjun Gao、Zichuan Ying、Zhe Zhao、Fei Zhang、Ye Wei。

**论文已被 Findings of EMNLP 2026 接收。**

## 项目简介

LiFT 是一个面向结构基础药物设计（SBDD）的语言引导跨模态三维分子生成框架。Sense-Evolve-Assemble 智能体将蛋白质口袋描述、任务偏好以及可选参考分子转换为目标感知的 SMILES 条件；冻结的 SMI-TED 编码器进一步将这些条件映射为连续化学语义先验，并通过轻量级投影器与 Self-Conditioned Decoupled Router（SCDR）注入基于 DrugFlow 的三维 Flow Matching 生成器。

```text
蛋白质口袋 + 任务偏好（+ 可选参考分子）
    -> Sense-Evolve-Assemble 智能体
    -> 目标感知 SMILES
    -> RDKit 校验 / 修复
    -> 冻结的 SMI-TED embedding（768 维）
    -> 语义投影器 + SCDR 条件化 DrugFlow
    -> 蛋白质口袋条件下的三维配体候选
```

三维生成器仍然以蛋白质口袋为条件并保持等变性；语言得到的化学信息用于提供趋势级语义引导，而不是直接作为最终分子输出。

## 安装

```bash
conda env create -f environment.yaml
conda activate lift
```

如需进行 docking 评测，请单独安装 [GNINA](https://github.com/gnina/gnina)，并确保 `gnina` 可执行文件位于 `PATH` 中。

### SMI-TED

LiFT 使用 [SMI-TED](https://github.com/IBM/materials/tree/main/models/smi_ted) 作为冻结的分子语言编码器。本仓库不重新分发 SMI-TED 的源码与权重。

如果需要重新生成 embedding，请设置：

```bash
export SMITED_FOLDER=/path/to/smi_ted/inference/smi_ted_light
```

`SMITED_FOLDER` 中应包含 `load.py` 和 `smi-ted-Light_40.pt`。

如果直接使用我们发布的预计算 condition embedding，则推理阶段不需要额外配置 SMI-TED。

## 下载 checkpoint、conditions 与数据

大文件不直接存放在 GitHub 仓库中。

| 资源 | 下载地址 | 放置 / 解压位置 |
|---|---|---|
| LiFT checkpoint（`lift.ckpt`，epoch 399） | [Google Drive](https://drive.google.com/file/d/1gcj5H7cY25KWZZ0FYWVQ7k4z-PozaHdi/view?usp=sharing) | `checkpoints/lift.ckpt` |
| 已发布的 condition JSON + 预计算 embeddings | [Google Drive](https://drive.google.com/file/d/1M_ycmBpPKMkaCygVj3e3-Eptua5VUKB1/view?usp=sharing) | 仓库根目录 |
| 处理后的 CrossDocked2020 数据 | [DrugFlow Zenodo](https://zenodo.org/records/14919171/files/processed_crossdocked.zip) | 仓库根目录 |

可以直接使用下面的命令下载：

```bash
pip install gdown

mkdir -p checkpoints
gdown 1gcj5H7cY25KWZZ0FYWVQ7k4z-PozaHdi -O checkpoints/lift.ckpt

gdown 1M_ycmBpPKMkaCygVj3e3-Eptua5VUKB1 -O lift_conditions_v1.0.0.zip
unzip lift_conditions_v1.0.0.zip

wget https://zenodo.org/records/14919171/files/processed_crossdocked.zip
unzip processed_crossdocked.zip
```

发布的 condition 压缩包包含 Balanced / Distribution / QED / Vina 四类任务在 Ref 与 NoRef 设置下的 8 个 JSON，以及 Balanced-NoRef 和 Balanced-Ref 的预计算 embedding。

解压完成后，主要推理文件结构应类似：

```text
LiFT/
├── checkpoints/
│   └── lift.ckpt
├── processed_crossdocked/
│   ├── test.pt
│   ├── size_distribution.npy
│   └── ...
├── stage1/
│   ├── balanced-noref.json
│   ├── balanced-ref.json
│   ├── distribution-noref.json
│   ├── distribution-ref.json
│   ├── qed-noref.json
│   ├── qed-ref.json
│   ├── vina-noref.json
│   └── vina-ref.json
└── artifacts/
    └── embeddings/
        ├── balanced-noref/
        │   └── smiles_features_test_LLM.pt
        └── balanced-ref/
            └── smiles_features_test_LLM.pt
```

## 快速开始

默认采样配置使用已发布的 **Balanced-NoRef** embedding：

```bash
python scripts/validation/check_checkpoint.py checkpoints/lift.ckpt

python src/sample_and_evaluate.py   --config configs/sampling/lift.yml
```

论文使用的 checkpoint 为 epoch 399。正式训练配置使用 `virtual_nodes: [0, 10]`，正式 sampling 配置使用 `virtual_nodes: [0, 5]`。

默认配置为每个测试口袋生成 100 个样本。checkpoint、样本数量、输出目录以及 condition embedding 均可在 `configs/sampling/lift.yml` 中修改。

如需按 pocket 并行采样，可沿用 DrugFlow 的接口：

```bash
python src/sample_and_evaluate.py   --config configs/sampling/lift.yml   --job_id 0   --n_jobs 4
```

## 生成语言引导 conditions

如果只希望复现实验，可以直接使用已发布的 JSON。若要重新运行语言智能体，请根据 `.env.example` 设置环境变量：

```bash
export LLM_API_KEY=your_key
export LLM_BASE_URL=https://api.openai.com/v1
export LLM_MODEL=gpt-4o
export LIFT_TEST_DIR=./processed_crossdocked/test
export LIFT_TEST_SMILES_CSV=./test_smiles.csv
export LIFT_CONDITIONS_DIR=./stage1

python scripts/conditions/generate_balanced_noref.py
python scripts/embeddings/encode_condition_smiles.py
```

默认 Balanced-NoRef 流程为：

```text
stage1/balanced-noref.json
    -> artifacts/embeddings/balanced-noref/smiles_features_test_LLM.pt
```

可以使用下面的脚本检查 condition 与 embedding：

```bash
python scripts/validation/check_condition_json.py   --json-dir stage1   --csv test_smiles.csv

python scripts/validation/check_embeddings.py   artifacts/embeddings/balanced-noref   --expected-count 100
```

Balanced、Distribution、QED、Vina，以及 Ref / NoRef 条件生成脚本均位于 `scripts/conditions/`；消融实验脚本位于 `scripts/ablations/`。

## 训练

论文公开配置使用 5 层 GVP、batch size 48、学习率 `8e-4`、500 个训练 epoch、训练时 5,000 个 flow step，以及采样时 500 个 step。

准备好处理后的 CrossDocked 数据与 SMI-TED 训练 embedding 后运行：

```bash
python src/train.py --config configs/training/lift.yml
```

默认训练输出写入 `runs/lift/`。

## 评测

生成分子后，可以使用与 DrugFlow 兼容的评测流程：

```bash
SAMPLES_DIR=./outputs/samples/lift/test/lift_T=500
EVALUATED_DATA_ALL=./outputs/evaluation/raw
EVALUATED_DATA=./outputs/evaluation/summary

python scripts/python/evaluate_baselines.py   --in_dir "$SAMPLES_DIR"   --out_dir "$EVALUATED_DATA_ALL"   --reference_smiles ./processed_crossdocked/train_smiles.npy   --n_samples 100

python scripts/python/postprocess_metrics.py   --in_dir "$EVALUATED_DATA_ALL"   --out_dir "$EVALUATED_DATA"   --reference_smiles ./processed_crossdocked/train_smiles.npy
```

## 仓库结构

```text
configs/
  training/lift.yml       LiFT 训练配置
  sampling/lift.yml       条件采样配置
scripts/
  conditions/             语言引导 condition 生成
  embeddings/             SMI-TED embedding 准备
  ablations/              condition / 模块消融
  evaluation/             condition 与样本评测工具
  validation/             发布资源完整性检查
  python/                 评测与后处理脚本
src/                      DrugFlow 主干 + LiFT 条件模块
```

## 致谢

LiFT 基于 [DrugFlow](https://github.com/LPDI-EPFL/DrugFlow) 开发。DrugFlow 是 *Multi-domain Distribution Learning for De Novo Drug Design* 的官方实现。感谢 DrugFlow 作者与贡献者公开模型、数据预处理流程、评测代码、处理后的 CrossDocked 数据及预训练资源。使用相关上游组件时，请同时引用 DrugFlow。

## 引用

论文页面：[OpenReview](https://openreview.net/forum?id=ds3gmBwsR2)

```bibtex
@inproceedings{gao2026lift,
  title     = {Language-Informed Flow Matching for Trend-Guided Structure-Based 3D Molecular Generation},
  author    = {Gao, Tianyu and Su, Zhikai and Li, Jiashu and Gao, Wenjun and Ying, Zichuan and Zhao, Zhe and Zhang, Fei and Wei, Ye},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026},
  url       = {https://openreview.net/forum?id=ds3gmBwsR2}
}
```

## 许可证

本仓库采用 MIT License。上游组件与外部依赖的说明见 `THIRD_PARTY_NOTICES.md`。
