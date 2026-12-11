# AGL-RetNet: Anatomy-Guided Global-Local Attention Network for Fundus Disease Classification

AGL-RetNet classifies colour fundus photographs into **9 retinal classes**. It looks at the whole retina first, finds the most informative regions, zooms into them at full resolution, and fuses the global and local views with attention.

![Architecture](results/figures/fig8_architecture.png)

## Highlights

- **Global branch**: a ConvNeXt V2-T backbone reads a 384×384 view of the image. The input is RGB plus a **Frangi vessel map** as a 4th channel.
- **Saliency head**: learns a spatial attention map over the global features.
- **Anatomy-Guided Zoom (AGZ)**: the top-2 attention peaks select regions. Each region is cropped from the 768 px input with RoIAlign and encoded by the *same* backbone (shared weights).
- **Global-Local Attention Fusion (GLAF)**: the global token queries itself and the two local tokens through 8-head attention.
- **Class-balanced focal loss** with deep supervision on the global and local auxiliary heads.
- **Explainability**: Grad-CAM++, Score-CAM, LIME and AGZ zoom-box visualisations, plus an analysis of where the model attends anatomically.

## Classes

| Abbr. | Class | Clean images |
|---|---|---|
| CSCR | Central Serous Chorioretinopathy | 76 |
| DR | Diabetic Retinopathy | 1408 |
| DE | Disc Edema | 106 |
| GL | Glaucoma | 932 |
| HE | Healthy | 782 |
| MS | Macular Scar | 332 |
| MY | Myopia | 300 |
| RD | Retinal Detachment | 118 |
| RP | Retinitis Pigmentosa | 124 |
| | **Total** | **4178** (train 2924 / val 627 / test 627) |

Pterygium is an anterior-segment photo, not a fundus image, so it is excluded. Exact duplicates, near duplicates and images that appear under more than one class are removed before the stratified 70/15/15 split (see `meta/cleaning_summary.csv`).

## Results (test set)

| Group | Model | Acc (%) | F1 (%) | AUC | Kappa | MCC | Params (M) | GFLOPs |
|---|---|---|---|---|---|---|---|---|
| CNN | ConvNeXt V2-T | 89.00 | 89.55 | 0.968 | 0.860 | 0.861 | 27.9 | 13.1 |
| CNN | InceptionNeXt-T | 89.63 | **90.28** | 0.972 | 0.868 | 0.869 | 25.8 | 12.3 |
| CNN | MobileNetV4-M | 88.52 | 88.95 | 0.976 | 0.854 | 0.854 | 8.4 | 2.4 |
| Transformer | Hiera-T | 88.04 | 85.47 | 0.969 | 0.848 | 0.848 | 27.7 | 15.5 |
| Transformer | DINOv2 ViT-S/14 | 87.40 | 86.14 | 0.975 | 0.840 | 0.840 | 21.8 | 22.5 |
| **Proposed** | **AGL-RetNet** | **90.27** | 90.25 | **0.983** | **0.877** | **0.878** | 32.8 | 22.1 |

### Ablation

| Variant | Acc (%) | F1 (%) | AUC |
|---|---|---|---|
| Global branch only (ConvNeXt V2-T) | 88.68 | 88.32 | 0.976 |
| + Vessel map, AGZ and GLAF | 90.91 | 90.42 | 0.966 |
| + Class-balanced focal loss (full model) | 90.27 | 90.25 | 0.983 |

Full tables (per-class metrics, 95% confidence intervals, McNemar and paired-bootstrap significance tests, calibration) are in [`results/tables`](results/tables). Figures are in [`results/figures`](results/figures).

## Repository structure

```
.
├── src/
│   ├── config.py            # paths, class list, hyperparameters
│   ├── clean.py             # Step 2: duplicate removal + stratified split
│   ├── preprocess.py        # Step 3: ROI crop, CLAHE, Frangi vessel maps -> cache/
│   ├── data.py              # Steps 4-5: augmentation + class-balanced sampling
│   ├── aglretnet.py         # AGL-RetNet model and ablation variants
│   ├── models.py            # model registry (baselines + AGL-RetNet)
│   ├── train.py             # training / evaluation
│   ├── metrics.py           # evaluation metrics
│   ├── report.py            # comparison, per-class and ablation tables
│   ├── stats_report.py      # confidence intervals + significance tests
│   ├── fig_*.py             # paper figures
│   ├── analysis_anatomy.py  # anatomical attention analysis
│   ├── xai.py               # Grad-CAM++, Score-CAM, LIME, AGZ visualisations
│   ├── run_all.sh           # train every model, then run the analysis
│   └── run_analysis.sh      # build every table and figure
├── meta/                    # cleaning reports and the train/val/test split
├── results/
│   ├── figures/
│   └── tables/
├── data/                    # dataset (not included, see below)
├── cache/                   # preprocessed images (generated)
└── runs/                    # checkpoints and logs (generated)
```

## Setup

```bash
git clone https://github.com/kowshir-bitto/aglretnet-fundus-classification.git
cd aglretnet-fundus-classification
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA version first; see [pytorch.org](https://pytorch.org/get-started/locally/).

## Dataset

The dataset is **not** included in this repository. Download the fundus eye-disease dataset and put one folder per class in `data/`:

```
data/
├── Central Serous Chorioretinopathy/
├── Diabetic Retinopathy/
├── Disc Edema/
├── Glaucoma/
├── Healthy/
├── Macular Scar/
├── Myopia/
├── Pterygium/
├── Retinal Detachment/
└── Retinitis Pigmentosa/
```

## Usage

Run every command from `src/`:

```bash
cd src

# 1. Clean the data and make the split
python clean.py

# 2. Preprocess: crop, CLAHE, vessel maps -> cache/
python preprocess.py

# 3. Train one model
python train.py --model aglretnet --epochs 20 --batch 32

# Or train every baseline, AGL-RetNet and the ablations, then build all tables and figures
./run_all.sh

# Build the tables and figures again from finished runs
./run_analysis.sh

# Explainability figures
python xai.py --model aglretnet
```

Model names for `--model`: `aglretnet`, `agl_global`, `agl_glaf`, `convnextv2_tiny`, `inceptionnext_tiny`, `mobilenetv4_medium`, `hiera_tiny`, `dinov2_vits14`.

Default hyperparameters (`src/config.py`): 20 epochs, batch size 32, AdamW with lr 1e-4 and weight decay 0.05, 1 warm-up epoch, 800 images sampled per class per epoch, seed 42.

## Citation

If you use this code, please cite our paper:

```bibtex
@article{aglretnet,
  title   = {AGL-RetNet: Anatomy-Guided Global-Local Attention Network for Multi-Disease Fundus Classification},
  author  = {},
  journal = {},
  year    = {}
}
```
