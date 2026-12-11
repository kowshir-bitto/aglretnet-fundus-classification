"""Shared paths, class list, and hyperparameters for the AGL-RetNet project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"          # preprocessed images (1024px RGB + vessel maps)
META_DIR = ROOT / "meta"            # cleaning reports, splits
RUNS_DIR = ROOT / "runs"            # one sub-folder per trained model
FIG_DIR = ROOT / "results" / "figures"   # figures only
TABLE_DIR = ROOT / "results" / "tables"   # tables only (CSV / LaTeX)

# 9 retinal classes (Pterygium is an anterior-segment photo and is excluded)
CLASSES = [
    "Central Serous Chorioretinopathy",
    "Diabetic Retinopathy",
    "Disc Edema",
    "Glaucoma",
    "Healthy",
    "Macular Scar",
    "Myopia",
    "Retinal Detachment",
    "Retinitis Pigmentosa",
]
SHORT = {
    "Central Serous Chorioretinopathy": "CSCR",
    "Diabetic Retinopathy": "DR",
    "Disc Edema": "DE",
    "Glaucoma": "GL",
    "Healthy": "HE",
    "Macular Scar": "MS",
    "Myopia": "MY",
    "Retinal Detachment": "RD",
    "Retinitis Pigmentosa": "RP",
}
EXCLUDED_CLASSES = ["Pterygium"]

SEED = 42
CACHE_SIZE = 1024          # side of the cached square retina image
SPLIT = (0.70, 0.15, 0.15)  # train / val / test
BALANCE_PER_CLASS = 800     # images drawn per class per training epoch

EPOCHS = 20
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 0.05
WARMUP_EPOCHS = 1
NUM_WORKERS = 12

# Baselines: timm name, input size
BASELINES = {
    "convnextv2_tiny": ("convnextv2_tiny.fcmae_ft_in22k_in1k_384", 384),
    "inceptionnext_tiny": ("inception_next_tiny.sail_in1k", 384),
    "mobilenetv4_medium": ("mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k", 384),
    "hiera_tiny": ("hiera_tiny_224.mae_in1k_ft_in1k", 384),
    "dinov2_vits14": ("vit_small_patch14_dinov2.lvd142m", 392),
}
DISPLAY_NAMES = {
    "convnextv2_tiny": "ConvNeXt V2-T",
    "inceptionnext_tiny": "InceptionNeXt-T",
    "mobilenetv4_medium": "MobileNetV4-M",
    "hiera_tiny": "Hiera-T",
    "dinov2_vits14": "DINOv2 ViT-S/14",
    "aglretnet": "AGL-RetNet (Ours)",
}
