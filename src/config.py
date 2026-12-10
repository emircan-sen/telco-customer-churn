"""Project-wide configuration, paths, constants, and visual styling."""

import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Prevent loky/joblib from calling deprecated Windows `wmic` subprocess
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

# Directory structure
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Ensure output directories exist
for _dir in (FIGURES_DIR, MODELS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Reproducibility & split settings
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Raw feature groups (after dropping customerID & Churn)
RAW_NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
RAW_CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Risk tiers for Streamlit Decision Support System
RISK_THRESHOLDS = {
    "low_max": 0.30,
    "medium_max": 0.70,
}

# Literature / Kaggle benchmark reference values (IBM Telco Customer Churn)
LITERATURE_BENCHMARKS = [
    {
        "Kaynak": "Kaggle Baseline (Lojistik Regresyon, Dengesiz)",
        "Accuracy": 0.803,
        "Precision": 0.650,
        "Recall": 0.545,
        "F1": 0.593,
        "ROC_AUC": 0.842,
    },
    {
        "Kaynak": "Literatür Ortalaması (XGBoost / RF, Varsayılan Eşik)",
        "Accuracy": 0.798,
        "Precision": 0.642,
        "Recall": 0.530,
        "F1": 0.581,
        "ROC_AUC": 0.840,
    },
    {
        "Kaynak": "Literatür (SMOTE + Ağaç Modelleri, Recall Odaklı)",
        "Accuracy": 0.765,
        "Precision": 0.545,
        "Recall": 0.740,
        "F1": 0.628,
        "ROC_AUC": 0.836,
    },
]

# Visual palette (professional navy / coral / teal)
PALETTE = {
    "primary": "#1B365D",      # Deep Navy
    "secondary": "#2E86AB",    # Ocean Blue
    "accent": "#E63946",       # Alert Coral Red (Churn = Yes)
    "safe": "#2A9D8F",         # Teal Green (Churn = No)
    "warning": "#F4A261",      # Amber Orange
    "neutral": "#6C757D",      # Slate Gray
    "light_bg": "#F8F9FA",
    "grid": "#DEE2E6",
}


def setup_plot_style() -> None:
    """Configure consistent publication-quality matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
