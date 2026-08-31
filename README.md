# LiFT

<a href="https://openreview.net/forum?id=ds3gmBwsR2"><img src="https://img.shields.io/badge/OpenReview-LiFT-b31b1b.svg" height="22.5"></a>
<img src="https://img.shields.io/badge/Findings%20of%20EMNLP-2026-4c72b0.svg" height="22.5">

Official implementation of **Language-Informed Flow Matching for Trend-Guided Structure-Based 3D Molecular Generation** by Tianyu Gao, Zhikai Su, Jiashu Li, Wenjun Gao, Zichuan Ying, Zhe Zhao, Fei Zhang, and Ye Wei.

**Accepted to Findings of EMNLP 2026.**

## Overview

LiFT is a language-informed cross-modal framework for structure-based 3D molecular generation. A Sense-Evolve-Assemble agent converts a protein-pocket description, task preference, and optional reference molecule into target-aware SMILES conditions. A frozen SMI-TED encoder maps these conditions to continuous chemical priors, which are injected into a DrugFlow-based 3D Flow Matching generator through a lightweight projector and the Self-Conditioned Decoupled Router (SCDR).

```text
protein pocket + task preference (+ optional reference)
    -> Sense-Evolve-Assemble agent
    -> target-aware SMILES
    -> RDKit validation / repair
    -> frozen SMI-TED embedding (768-D)
    -> semantic projector + SCDR-conditioned DrugFlow
    -> pocket-conditioned 3D ligand candidates
```

The 3D generator remains pocket-conditioned and equivariant; language-derived chemistry is used as trend-level semantic guidance rather than as the final molecular output.

## Installation

```bash
conda env create -f environment.yaml
conda activate lift
```

For docking-based evaluation, install [GNINA](https://github.com/gnina/gnina) separately and make the `gnina` executable available on `PATH`.

### SMI-TED

LiFT uses [SMI-TED](https://github.com/IBM/materials/tree/main/models/smi_ted) as a frozen molecular-language encoder. SMI-TED source code and weights are not redistributed here.

If you want to regenerate embeddings, set:

```bash
export SMITED_FOLDER=/path/to/smi_ted/inference/smi_ted_light
```

`SMITED_FOLDER` should contain `load.py` and `smi-ted-Light_40.pt`.

If you use the released precomputed condition embeddings, SMI-TED is not required for inference.

## Download checkpoint, conditions, and data

Large artifacts are hosted outside GitHub.

| Resource | Download | Place / extract to |
|---|---|---|
| LiFT checkpoint (`lift.ckpt`, epoch 399) | [Google Drive](https://drive.google.com/file/d/1gcj5H7cY25KWZZ0FYWVQ7k4z-PozaHdi/view?usp=sharing) | `checkpoints/lift.ckpt` |
| Released condition JSONs + precomputed embeddings | [Google Drive](https://drive.google.com/file/d/1M_ycmBpPKMkaCygVj3e3-Eptua5VUKB1/view?usp=sharing) | repository root |
| Processed CrossDocked2020 data | [DrugFlow Zenodo](https://zenodo.org/records/14919171/files/processed_crossdocked.zip) | repository root |

A convenient download path is:

```bash
pip install gdown

mkdir -p checkpoints
gdown 1gcj5H7cY25KWZZ0FYWVQ7k4z-PozaHdi -O checkpoints/lift.ckpt

gdown 1M_ycmBpPKMkaCygVj3e3-Eptua5VUKB1 -O lift_conditions_v1.0.0.zip
unzip lift_conditions_v1.0.0.zip

wget https://zenodo.org/records/14919171/files/processed_crossdocked.zip
unzip processed_crossdocked.zip
```

The released condition archive contains the eight Balanced / Distribution / QED / Vina condition JSONs for Ref and NoRef settings, together with the released Balanced-NoRef and Balanced-Ref embeddings.

After extraction, the main inference files should look like:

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

## Quick start

The default sampling configuration uses the released **Balanced-NoRef** embedding:

```bash
python scripts/validation/check_checkpoint.py checkpoints/lift.ckpt

python src/sample_and_evaluate.py   --config configs/sampling/lift.yml
```

The paper checkpoint is epoch 399. The released training configuration uses `virtual_nodes: [0, 10]`, while the official sampling configuration uses `virtual_nodes: [0, 5]`.

The default sampling configuration generates 100 samples per test target. You can change the checkpoint, number of samples, output path, or condition embedding in `configs/sampling/lift.yml`.

Parallel pocket-level sampling follows the DrugFlow interface:

```bash
python src/sample_and_evaluate.py   --config configs/sampling/lift.yml   --job_id 0   --n_jobs 4
```

## Generate language-informed conditions

The released JSONs can be used directly. To regenerate conditions, copy the relevant variables from `.env.example` into your shell environment:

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

The default Balanced-NoRef chain is:

```text
stage1/balanced-noref.json
    -> artifacts/embeddings/balanced-noref/smiles_features_test_LLM.pt
```

Validate released or regenerated artifacts with:

```bash
python scripts/validation/check_condition_json.py   --json-dir stage1   --csv test_smiles.csv

python scripts/validation/check_embeddings.py   artifacts/embeddings/balanced-noref   --expected-count 100
```

Condition-generation scripts for Balanced, Distribution, QED, Vina, Ref, and NoRef settings are in `scripts/conditions/`. Ablations are in `scripts/ablations/`.

## Training

The released paper configuration uses five GVP layers, batch size 48, learning rate `8e-4`, 500 training epochs, 5,000 flow steps during training, and 500 sampling steps.

After preparing the processed CrossDocked data and SMI-TED training embeddings:

```bash
python src/train.py --config configs/training/lift.yml
```

Training outputs are written under `runs/lift/` by default.

## Evaluation

To evaluate generated molecules with the DrugFlow-compatible evaluation pipeline:

```bash
SAMPLES_DIR=./outputs/samples/lift/test/lift_T=500
EVALUATED_DATA_ALL=./outputs/evaluation/raw
EVALUATED_DATA=./outputs/evaluation/summary

python scripts/python/evaluate_baselines.py   --in_dir "$SAMPLES_DIR"   --out_dir "$EVALUATED_DATA_ALL"   --reference_smiles ./processed_crossdocked/train_smiles.npy   --n_samples 100

python scripts/python/postprocess_metrics.py   --in_dir "$EVALUATED_DATA_ALL"   --out_dir "$EVALUATED_DATA"   --reference_smiles ./processed_crossdocked/train_smiles.npy
```

## Repository layout

```text
configs/
  training/lift.yml       LiFT training configuration
  sampling/lift.yml       conditioned sampling configuration
scripts/
  conditions/             language-informed condition generation
  embeddings/             SMI-TED embedding preparation
  ablations/              condition and component ablations
  evaluation/             condition/sample evaluation utilities
  validation/             artifact health checks
  python/                 evaluation/post-processing scripts
src/                      DrugFlow backbone + LiFT conditioning modules
```

## Acknowledgements

LiFT is developed on top of [DrugFlow](https://github.com/LPDI-EPFL/DrugFlow), the implementation of *Multi-domain Distribution Learning for De Novo Drug Design*. We thank the DrugFlow authors and contributors for releasing their model, preprocessing pipeline, evaluation code, processed CrossDocked data, and pretrained artifacts. Please cite DrugFlow when using these upstream components.

## Citation

Paper page: [OpenReview](https://openreview.net/forum?id=ds3gmBwsR2)

```bibtex
@inproceedings{gao2026lift,
  title     = {Language-Informed Flow Matching for Trend-Guided Structure-Based 3D Molecular Generation},
  author    = {Gao, Tianyu and Su, Zhikai and Li, Jiashu and Gao, Wenjun and Ying, Zichuan and Zhao, Zhe and Zhang, Fei and Wei, Ye},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026},
  url       = {https://openreview.net/forum?id=ds3gmBwsR2}
}
```

## License

This repository is released under the MIT License. See `THIRD_PARTY_NOTICES.md` for upstream components and external dependencies.
