"""Central configuration for the plant disease detection project.

All paths are resolved relative to the project root so the code works
identically on a laptop, in Colab and on Streamlit Community Cloud.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# Path to the PlantVillage folder (one sub-folder per class, images inside).
# Override with the PLANTVILLAGE_DIR environment variable if needed.
DATASET_DIR = Path(
    os.environ.get("PLANTVILLAGE_DIR", "/Users/adityaanilpatil/Downloads/PlantVillage")
).expanduser()

# Folder names that are dataset metadata rather than classes are skipped.
IGNORE_DIRS = {"PlantVillage", ".ipynb_checkpoints", "__MACOSX"}

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / val / test

# Near-duplicate detection: two images whose dHash (256-bit) differs by at
# most this many bits are treated as the same leaf / frame and kept in one
# split to avoid train-test leakage.
DHASH_SIZE = 16  # 16x16 -> 256-bit hash
DHASH_MAX_DISTANCE = 24

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
SPLIT_CSV = DATA_DIR / "splits.csv"
AUDIT_JSON = DATA_DIR / "dataset_audit.json"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
RECOMMENDATIONS_JSON = PROJECT_ROOT / "data" / "recommendations.json"

BEST_MODEL_PATH = MODELS_DIR / "best_model.pt"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"

# Public assets used by the Streamlit app
SAMPLES_DIR = PROJECT_ROOT / "samples"

# Fallback known class names (used only when the dataset is unavailable at
# app runtime, e.g. on Streamlit Cloud where the dataset is not shipped).
DEFAULT_CLASSES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Tomato__Target_Spot",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
]
