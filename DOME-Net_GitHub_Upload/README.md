# DOME-Net: A Dual-Modal Encoder–Decoder Network for Open-Set Gait Recognition With Millimeter-Wave Radar

Official PyTorch implementation of **DOME-Net**, a dual-branch open-set micro-Doppler encoder–decoder network for millimeter-wave (mmWave) radar open-set gait recognition.

## Overview

DOME-Net processes paired single-step (`5 × 227 × 99`) and multi-step (`5 × 227 × 495`) micro-Doppler tensors extracted from a shared mmWave radar data cube through two parallel branches:

- **U-Shaped Spatial Pyramid Fusion (U-SPF)**: Each branch uses a structurally identical, parameter-independent encoder–decoder U-SPF module with branch-specific alignment lattices (`14 × 14` for single-step, `28 × 28` for multi-step) to retain shallow high-resolution micro-motion detail alongside multi-step periodic rhythm.
- **Joint Hyperspherical Metric Learning + EMA Prototypes**: Combines cross-entropy, supervised contrastive loss, and EMA-anchored prototype pull–push constraints with a hard margin (`m = 1.4`, `T = 0.1`, `η = 0.95`) on the 64-D unit hypersphere.
- **Non-Parametric Open-Set Rejection**: Uses training-set L2-normalized class-mean prototypes and minimum Euclidean distance calibrated strictly on known-class validation scores (`95%` known recall).

## Repository Structure

```text
DOME-Net/
├── resnet_pyramid_s8.py     # Dual-branch DOME-Net (U-SPF + joint metric loss & EMA prototypes)
├── train_eval_dome_s8.py    # Training and leak-free open-set evaluation across five class splits
├── requirements.txt         # Python dependencies
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Preparation (CGDS-20)

Organize the preprocessed CGDS-20 `.mat` files (each containing `heatmaps` of shape `227 × 99 × 5` and `heatmaps5` of shape `227 × 495 × 5`) as:

```text
data/CGDS_20/
├── train/
│   ├── 0/ ... 19/
└── val/
    ├── 0/ ... 19/
```

For access to the CGDS-20 dataset, please contact the corresponding author (liuliu@hfut.edu.cn).

## Training and Evaluation

Train and evaluate DOME-Net on one of the five subject-level class partitions (`--split` in `{0, 2, 3, 4, 5}`):

```bash
python train_eval_dome_s8.py \
  --split 0 \
  --exp-name Fold_s8_0 \
  --data-root ./data/CGDS_20 \
  --output-root ./outputs \
  --batch-size 4 \
  --start-lr 1e-2 \
  --max-epochs 100 \
  --warmup-epochs 30 \
  --patience 10
```

To run open-set evaluation only from a saved checkpoint:

```bash
python train_eval_dome_s8.py \
  --split 0 \
  --exp-name Fold_s8_0_eval \
  --data-root ./data/CGDS_20 \
  --output-root ./outputs \
  --eval-only-checkpoint ./outputs/Fold_s8_0/best_model.pth
```

## Main Results on CGDS-20 (5-Split Mean, 10 Known / 10 Unknown)

| Method | Params (M) | Closed-Set ACC (%) | AUROC (%) | FPR95 (%) |
| :--- | :---: | :---: | :---: | :---: |
| **DOME-Net** | **7.66** | **99.02 ± 0.42** | **96.09 ± 1.96** | **21.64 ± 9.67** |
