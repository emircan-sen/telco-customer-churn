"""Stage 2: 28+ Controlled Experiments (Groups A-E), Hyperparameter & Threshold Tuning.

Strictly leak-free architecture:
- 80% Train+Val / 20% Holdout Test (Stratified, random_state=42)
- 5-Fold Stratified Cross-Validation on Train+Val
- All preprocessing, feature engineering, and resampling live inside Pipelines
- Threshold optimization uses Out-Of-Fold (OOF) CV probabilities (never test set!)
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Any, Dict, List, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    LITERATURE_BENCHMARKS,
    MODELS_DIR,
    PALETTE,
    RANDOM_STATE,
    REPORTS_DIR,
    setup_plot_style,
)
from src.data_loader import TelcoFeatureEngineer, build_preprocessor, get_train_test_data

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> Dict[str, float]:
    """Compute core binary classification metrics at a given decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
    }


def make_pipeline(
    estimator: Any,
    X_sample: pd.DataFrame,
    scale_numeric: bool = True,
    add_features: bool = False,
    drop_weak: bool = False,
    sampler: Any = None,
) -> Pipeline:
    """Build a leak-free sklearn or imblearn pipeline."""
    fe = TelcoFeatureEngineer(add_features=add_features, drop_weak=drop_weak)
    X_preview = fe.transform(X_sample.head(20))
    preprocessor = build_preprocessor(X_preview, scale_numeric=scale_numeric)

    steps: List[Tuple[str, Any]] = [
        ("fe", fe),
        ("prep", preprocessor),
    ]
    if sampler is not None:
        steps.append(("sampler", sampler))
        steps.append(("model", estimator))
        return ImbPipeline(steps)

    steps.append(("model", estimator))
    return Pipeline(steps)


def evaluate_experiment(
    exp_id: str,
    group: str,
    model_name: str,
    description: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
    threshold: float = 0.50,
) -> Tuple[Dict[str, Any], Pipeline, np.ndarray, np.ndarray]:
    """Run 5-fold Stratified CV (OOF probabilities) + fit on full train + evaluate on holdout test."""
    # Capture convergence warnings count (useful for Group B unscaled LR proof!)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        oof_prob = cross_val_predict(
            clone(pipeline),
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        fitted = clone(pipeline).fit(X_train, y_train)
        train_prob = fitted.predict_proba(X_train)[:, 1]
        test_prob = fitted.predict_proba(X_test)[:, 1]

    conv_warnings = sum(1 for w in caught if "Convergence" in w.category.__name__)

    train_m = compute_metrics(y_train.values, train_prob, threshold)
    cv_m = compute_metrics(y_train.values, oof_prob, threshold)
    test_m = compute_metrics(y_test.values, test_prob, threshold)

    record = {
        "Exp_ID": exp_id,
        "Grup": group,
        "Model": model_name,
        "Aciklama": description,
        "Esik": round(threshold, 3),
        "Train_Acc": round(train_m["Accuracy"], 4),
        "Train_F1": round(train_m["F1"], 4),
        "CV_Acc": round(cv_m["Accuracy"], 4),
        "CV_Prec": round(cv_m["Precision"], 4),
        "CV_Rec": round(cv_m["Recall"], 4),
        "CV_F1": round(cv_m["F1"], 4),
        "CV_AUC": round(cv_m["ROC_AUC"], 4),
        "Test_Acc": round(test_m["Accuracy"], 4),
        "Test_Prec": round(test_m["Precision"], 4),
        "Test_Rec": round(test_m["Recall"], 4),
        "Test_F1": round(test_m["F1"], 4),
        "Test_AUC": round(test_m["ROC_AUC"], 4),
        "Overfit_Gap_Acc": round(train_m["Accuracy"] - test_m["Accuracy"], 4),
        "Yakinsama_Uyarisi": int(conv_warnings),
    }
    return record, fitted, oof_prob, test_prob


def plot_baseline_accuracy_trap(exp_df: pd.DataFrame) -> None:
    """Figure 5: Expose the Accuracy Trap in Group A Baseline models."""
    base = exp_df[exp_df["Grup"] == "A_Baseline"].copy()
    base = base.sort_values("Test_AUC", ascending=True)

    y_pos = np.arange(len(base))
    h = 0.34

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    bars_acc = ax.barh(y_pos + h / 2, base["Test_Acc"] * 100, height=h,
                       color=PALETTE["secondary"], label="Accuracy (%) — Yanıltıcı Yüksek Görünüm")
    bars_rec = ax.barh(y_pos - h / 2, base["Test_Rec"] * 100, height=h,
                       color=PALETTE["accent"], label="Churn Recall (%) — Yakalanan Kayıp Müşteri")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(base["Model"], fontweight="bold")
    ax.set_xlabel("Skor (%)")
    ax.set_xlim(0, 96)
    ax.set_title("Deney Grubu A (Baseline): Accuracy Tuzağı — Yüksek Doğruluk, Düşük Recall!")
    ax.axvline(73.5, color=PALETTE["neutral"], linestyle=":", linewidth=1.3,
               label="Saf 'Herkes Kalır' Tahmini (%73.5)")
    ax.legend(loc="lower right", frameon=True)

    for b in bars_acc:
        w = b.get_width()
        ax.text(w + 0.8, b.get_y() + b.get_height() / 2, f"%{w:.1f}", va="center", fontsize=9.2, fontweight="bold")
    for b in bars_rec:
        w = b.get_width()
        ax.text(w + 0.8, b.get_y() + b.get_height() / 2, f"%{w:.1f}", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["accent"])

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig05_baseline_accuracy_trap.png")
    plt.close(fig)


def plot_bad_vs_good_models(exp_df: pd.DataFrame) -> None:
    """Figure 6: Overfitting proof (Decision Tree) & Scaling failure proof (SVM, KNN, LR)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: Decision Tree Unpruned vs Pruned (Train vs Test Accuracy & Test Recall)
    dt_bad = exp_df.loc[exp_df["Exp_ID"] == "B1_DT_Unpruned_Overfit"].iloc[0]
    dt_good = exp_df.loc[exp_df["Exp_ID"] == "B2_DT_Pruned_Depth5"].iloc[0]

    labels_l = ["Budanmamış Ağaç\n(max_depth=None)\n[KÖTÜ - OVERFITTING]",
                "Budanmış + Dengeli\n(max_depth=5)\n[İYİ GENELLEME]"]
    x_l = np.arange(2)
    w = 0.25
    b1 = axes[0].bar(x_l - w, [dt_bad["Train_Acc"] * 100, dt_good["Train_Acc"] * 100], w,
                     color=PALETTE["primary"], label="Eğitim Accuracy (%)")
    b2 = axes[0].bar(x_l, [dt_bad["Test_Acc"] * 100, dt_good["Test_Acc"] * 100], w,
                     color=PALETTE["secondary"], label="Test Accuracy (%)")
    b3 = axes[0].bar(x_l + w, [dt_bad["Test_Rec"] * 100, dt_good["Test_Rec"] * 100], w,
                     color=PALETTE["accent"], label="Test Churn Recall (%)")

    axes[0].set_xticks(x_l)
    axes[0].set_xticklabels(labels_l, fontweight="bold")
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Skor (%)")
    axes[0].set_title("Karar Ağacı: Aşırı Öğrenme (Overfitting) Kanıtı")
    axes[0].legend(loc="upper right", fontsize=9)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"%{h:.1f}",
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Right: Unscaled vs Scaled (SVM, KNN, LR) on Test Recall & ROC-AUC
    pairs = [
        ("SVM", "B4_SVM_NoScaling", "A6_SVM_Base"),
        ("KNN", "B5_KNN_NoScaling", "A7_KNN_Base"),
        ("Lojistik Reg.", "B3_LR_NoScaling", "A1_LR_Base"),
    ]
    bad_rec = [exp_df.loc[exp_df["Exp_ID"] == bad_id, "Test_Rec"].iloc[0] * 100 for _, bad_id, _ in pairs]
    good_rec = [exp_df.loc[exp_df["Exp_ID"] == good_id, "Test_Rec"].iloc[0] * 100 for _, _, good_id in pairs]
    bad_auc = [exp_df.loc[exp_df["Exp_ID"] == bad_id, "Test_AUC"].iloc[0] * 100 for _, bad_id, _ in pairs]
    good_auc = [exp_df.loc[exp_df["Exp_ID"] == good_id, "Test_AUC"].iloc[0] * 100 for _, _, good_id in pairs]

    x_r = np.arange(len(pairs))
    w_r = 0.20
    r1 = axes[1].bar(x_r - 1.5 * w_r, bad_rec, w_r, color="#E76F51", label="Ölçeklemesiz Recall (%)")
    r2 = axes[1].bar(x_r - 0.5 * w_r, good_rec, w_r, color=PALETTE["accent"], label="Ölçekli Recall (%)")
    r3 = axes[1].bar(x_r + 0.5 * w_r, bad_auc, w_r, color="#ADB5BD", label="Ölçeklemesiz ROC-AUC (%)")
    r4 = axes[1].bar(x_r + 1.5 * w_r, good_auc, w_r, color=PALETTE["safe"], label="Ölçekli ROC-AUC (%)")

    axes[1].set_xticks(x_r)
    axes[1].set_xticklabels([p[0] for p in pairs], fontweight="bold")
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Skor (%)")
    axes[1].set_title("Ölçekleme (StandardScaler) Olmadan vs. Ölçekli Performans")
    axes[1].legend(loc="upper left", fontsize=8.5, ncol=2)
    for bars in (r1, r2, r3, r4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig.suptitle("Deney Grubu B: Kötü Uygulamalar → Doğru Uygulamalar Kıyaslaması", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig06_bad_vs_good_models.png")
    plt.close(fig)


def plot_imbalance_methods(exp_df: pd.DataFrame) -> None:
    """Figure 7: Compare Baseline vs class_weight='balanced' vs SMOTE vs Undersampling."""
    models = ["Lojistik Regresyon", "Rastgele Orman", "XGBoost"]
    methods = [
        ("Dengesiz (Baseline)", ["A1_LR_Base", "A3_RF_Base", "A4_XGB_Base"]),
        ("class_weight='balanced'", ["C1_LR_Balanced", "C4_RF_Balanced", "C7_XGB_Balanced"]),
        ("SMOTE (Oversampling)", ["C2_LR_SMOTE", "C5_RF_SMOTE", "C8_XGB_SMOTE"]),
        ("Random Undersampling", ["C3_LR_Under", "C6_RF_Under", "C9_XGB_Under"]),
    ]

    rows = []
    for method_name, exp_ids in methods:
        sub = exp_df[exp_df["Exp_ID"].isin(exp_ids)]
        rows.append({
            "Yontem": method_name,
            "Recall": sub["Test_Rec"].mean() * 100,
            "Precision": sub["Test_Prec"].mean() * 100,
            "F1": sub["Test_F1"].mean() * 100,
            "ROC_AUC": sub["Test_AUC"].mean() * 100,
        })
    avg_df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    # Left: Average across the 3 model families
    x = np.arange(len(avg_df))
    w = 0.20
    metrics = [
        ("Recall", PALETTE["accent"]),
        ("Precision", PALETTE["warning"]),
        ("F1", PALETTE["secondary"]),
        ("ROC_AUC", PALETTE["primary"]),
    ]
    for i, (m_col, color) in enumerate(metrics):
        bars = axes[0].bar(x + (i - 1.5) * w, avg_df[m_col], w, color=color, label=m_col)
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(avg_df["Yontem"], rotation=12, ha="right", fontweight="bold")
    axes[0].set_ylim(0, 102)
    axes[0].set_ylabel("Ortalama Test Skoru (%)")
    axes[0].set_title("Dengesizlik Yöntemlerinin Ortalama Etkisi (LR, RF, XGB)")
    axes[0].legend(loc="upper right", ncol=2, fontsize=9)

    # Right: F1 vs Recall scatter/grouped by model for Group C
    c_sub = exp_df[exp_df["Grup"] == "C_Dengesizlik"].copy()
    c_sub["Yontem"] = c_sub["Exp_ID"].apply(
        lambda s: "class_weight" if "Balanced" in s else ("SMOTE" if "SMOTE" in s else "Undersampling")
    )
    sns.barplot(
        data=c_sub,
        x="Model",
        y=c_sub["Test_F1"] * 100,
        hue="Yontem",
        palette=[PALETTE["safe"], PALETTE["secondary"], PALETTE["warning"]],
        ax=axes[1],
    )
    axes[1].set_ylim(45, 72)
    axes[1].set_ylabel("Test F1-Skoru (%)")
    axes[1].set_xlabel("")
    axes[1].set_title("Model Bazında Dengesizlik Yöntemi F1 Kıyaslaması")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f", fontsize=8.5, fontweight="bold", padding=2)

    fig.suptitle("Deney Grubu C: Sınıf Dengesizliği Çözümlerinin Karşılaştırması", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig07_imbalance_methods.png")
    plt.close(fig)


def plot_7model_benchmark(model_summary_df: pd.DataFrame) -> None:
    """Figure 8: Expanded 7-Model pool comparison (Balanced / Best config per model)."""
    df_p = model_summary_df.sort_values("Test_AUC", ascending=False).reset_index(drop=True)
    x = np.arange(len(df_p))
    w = 0.20

    fig, ax = plt.subplots(figsize=(13.5, 6.0))
    cols = [
        ("Test_AUC", "ROC-AUC", PALETTE["primary"]),
        ("Test_Rec", "Churn Recall", PALETTE["accent"]),
        ("Test_F1", "F1-Skoru", PALETTE["safe"]),
        ("Test_Acc", "Accuracy", PALETTE["secondary"]),
    ]
    for i, (col, label, color) in enumerate(cols):
        bars = ax.bar(x + (i - 1.5) * w, df_p[col] * 100, w, color=color, label=label)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df_p["Model_Etiket"], rotation=15, ha="right", fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_ylabel("Bağımsız Test Skoru (%)")
    ax.set_title("Genişletilmiş 7 Model Havuzu — Bağımsız Test Seti Performans Kıyaslaması")
    ax.legend(loc="upper right", ncol=4, frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig08_model_comparison_7models.png")
    plt.close(fig)


def plot_threshold_optimization(
    thresholds: np.ndarray,
    oof_metrics_list: List[Dict[str, float]],
    best_threshold: float,
    champion_name: str,
) -> None:
    """Figure 9: OOF CV Threshold sweep curve showing trade-off & optimal operating point."""
    t_df = pd.DataFrame(oof_metrics_list)
    t_df["Threshold"] = thresholds

    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.plot(t_df["Threshold"], t_df["Recall"] * 100, marker="o", linewidth=2.4,
            color=PALETTE["accent"], label="Churn Recall (%)")
    ax.plot(t_df["Threshold"], t_df["Precision"] * 100, marker="s", linewidth=2.2,
            color=PALETTE["warning"], label="Precision (%)")
    ax.plot(t_df["Threshold"], t_df["F1"] * 100, marker="^", linewidth=2.6,
            color=PALETTE["safe"], label="F1-Skoru (%)")
    ax.plot(t_df["Threshold"], t_df["Accuracy"] * 100, marker="d", linewidth=2.0, linestyle="--",
            color=PALETTE["secondary"], label="Accuracy (%)")

    ax.axvline(0.50, color=PALETTE["neutral"], linestyle=":", linewidth=1.6, label="Varsayılan Eşik (0.50)")
    ax.axvline(best_threshold, color=PALETTE["primary"], linestyle="-.", linewidth=2.2,
               label=f"Optimize Edilmiş Eşik ({best_threshold:.2f})")

    opt_row = t_df.loc[(t_df["Threshold"] - best_threshold).abs().idxmin()]
    ax.annotate(
        f"En İyi F1: %{opt_row['F1']*100:.1f}\nRecall: %{opt_row['Recall']*100:.1f}\nPrecision: %{opt_row['Precision']*100:.1f}",
        xy=(best_threshold, opt_row["F1"] * 100),
        xytext=(min(best_threshold + 0.08, 0.62), opt_row["F1"] * 100 + 9),
        fontsize=9.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["primary"], "lw": 1.6},
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FFF9E6", "edgecolor": PALETTE["primary"]},
    )

    ax.set_xlabel("Karar Eşiği (Decision Threshold)")
    ax.set_ylabel("5-Katlı Stratified CV OOF Skoru (%)")
    ax.set_ylim(25, 100)
    ax.set_title(f"{champion_name} — Karar Eşiği (Threshold) Optimizasyonu (Veri Sızıntısız OOF CV)")
    ax.legend(loc="lower left", frameon=True, ncol=2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig09_threshold_optimization.png")
    plt.close(fig)


def plot_iteration_and_literature(
    journey_rows: List[Dict[str, Any]],
    champion_metrics: Dict[str, float],
    champion_label: str,
) -> None:
    """Figure 10: Step-by-step progression & comparison with Kaggle/Literature benchmarks."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    # Left: Our iterative improvement curve
    j_df = pd.DataFrame(journey_rows)
    x = np.arange(len(j_df))
    axes[0].plot(x, j_df["Test_Rec"] * 100, marker="o", linewidth=2.6, markersize=8,
                 color=PALETTE["accent"], label="Churn Recall (%)")
    axes[0].plot(x, j_df["Test_F1"] * 100, marker="^", linewidth=2.6, markersize=8,
                 color=PALETTE["safe"], label="F1-Skoru (%)")
    axes[0].plot(x, j_df["Test_AUC"] * 100, marker="s", linewidth=2.4, markersize=7,
                 color=PALETTE["primary"], label="ROC-AUC (%)")
    for idx, row in j_df.iterrows():
        rec_v = row["Test_Rec"] * 100
        f1_v = row["Test_F1"] * 100
        if rec_v < f1_v:
            axes[0].text(idx, rec_v - 4.0, f"%{rec_v:.1f}",
                         ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["accent"])
            axes[0].text(idx, f1_v + 2.2, f"%{f1_v:.1f}",
                         ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["safe"])
        else:
            axes[0].text(idx, rec_v + 2.2, f"%{rec_v:.1f}",
                         ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["accent"])
            axes[0].text(idx, f1_v - 4.2, f"%{f1_v:.1f}",
                         ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["safe"])

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(j_df["Adim"], rotation=15, ha="right", fontweight="bold")
    axes[0].set_ylim(45, 95)
    axes[0].set_ylabel("Bağımsız Test Skoru (%)")
    axes[0].set_title("İteratif Gelişim: Ham Modelden Şampiyon Modele")
    axes[0].legend(loc="lower right", frameon=True)

    # Right: Comparison with Kaggle / Literature benchmarks
    comp_rows = list(LITERATURE_BENCHMARKS) + [{
        "Kaynak": f"Bizim Final Modelimiz\n({champion_label})",
        "Accuracy": champion_metrics["Accuracy"],
        "Precision": champion_metrics["Precision"],
        "Recall": champion_metrics["Recall"],
        "F1": champion_metrics["F1"],
        "ROC_AUC": champion_metrics["ROC_AUC"],
    }]
    c_df = pd.DataFrame(comp_rows)
    y_pos = np.arange(len(c_df))
    h = 0.25
    b_auc = axes[1].barh(y_pos + h, c_df["ROC_AUC"] * 100, h, color=PALETTE["primary"], label="ROC-AUC (%)")
    b_rec = axes[1].barh(y_pos, c_df["Recall"] * 100, h, color=PALETTE["accent"], label="Recall (%)")
    b_f1 = axes[1].barh(y_pos - h, c_df["F1"] * 100, h, color=PALETTE["safe"], label="F1 (%)")

    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(c_df["Kaynak"], fontweight="bold", fontsize=9)
    axes[1].set_xlim(40, 102)
    axes[1].set_xlabel("Skor (%)")
    axes[1].set_title("Kaggle / Literatür Kıyaslaması", pad=26)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True, fontsize=8.8)
    for bars in (b_auc, b_rec, b_f1):
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 0.6, bar.get_y() + bar.get_height() / 2, f"%{w:.1f}",
                         va="center", fontsize=8.3, fontweight="bold")

    fig.suptitle("Önceki Denemeler ve Literatür ile Karşılaştırma", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig10_iteration_progression_and_literature.png")
    plt.close(fig)


def run_stage2() -> Dict[str, Any]:
    """Run all 28+ controlled experiments (Groups A-E) and save champion artifacts."""
    setup_plot_style()
    X_train, X_test, y_train, y_test, ids_train, ids_test = get_train_test_data()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_w = neg_count / pos_count  # ~2.768

    records: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    oof_store: Dict[str, np.ndarray] = {}
    test_store: Dict[str, np.ndarray] = {}

    def register(exp_id, group, model_name, desc, pipe, threshold=0.50):
        rec, fit_m, oof_p, test_p = evaluate_experiment(
            exp_id, group, model_name, desc, pipe,
            X_train, y_train, X_test, y_test, cv, threshold=threshold,
        )
        records.append(rec)
        fitted_models[exp_id] = fit_m
        oof_store[exp_id] = oof_p
        test_store[exp_id] = test_p
        print(
            f"[{exp_id:<24}] CV AUC={rec['CV_AUC']:.4f} F1={rec['CV_F1']:.4f} Rec={rec['CV_Rec']:.4f} | "
            f"Test AUC={rec['Test_AUC']:.4f} F1={rec['Test_F1']:.4f} Rec={rec['Test_Rec']:.4f} Acc={rec['Test_Acc']:.4f}"
        )

    print("\n--- DENEY GRUBU A: HAM / BASELINE (7 MODEL, DENGESİZ) ---")
    baseline_specs = [
        ("A1_LR_Base", "Lojistik Regresyon", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("A2_DT_Base", "Karar Ağacı", DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)),
        ("A3_RF_Base", "Rastgele Orman", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=1)),
        ("A4_XGB_Base", "XGBoost", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1)),
        ("A5_LGBM_Base", "LightGBM", LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1, n_jobs=1)),
        ("A6_SVM_Base", "SVM (RBF)", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
        ("A7_KNN_Base", "KNN (k=11)", KNeighborsClassifier(n_neighbors=11)),
    ]
    for exp_id, m_name, est in baseline_specs:
        pipe = make_pipeline(est, X_train, scale_numeric=True, add_features=False)
        register(exp_id, "A_Baseline", m_name, "Varsayılan dengesiz baseline (eşik=0.50)", pipe)

    print("\n--- DENEY GRUBU B: HATALI MODEL ÖRNEKLERİ (KÖTÜ -> İYİ KANITI) ---")
    register(
        "B1_DT_Unpruned_Overfit", "B_Hatali_Ornek", "Karar Ağacı",
        "KÖTÜ: Budanmamış (max_depth=None) -> Aşırı Öğrenme (Overfitting)",
        make_pipeline(DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE), X_train, scale_numeric=True),
    )
    register(
        "B2_DT_Pruned_Depth5", "B_Hatali_Ornek", "Karar Ağacı",
        "İYİ: Budanmış (max_depth=5, min_samples_leaf=20) + class_weight='balanced'",
        make_pipeline(
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_STATE),
            X_train, scale_numeric=True,
        ),
    )
    register(
        "B3_LR_NoScaling", "B_Hatali_Ornek", "Lojistik Regresyon",
        "KÖTÜ: StandardScaler olmadan (max_iter=100) -> Yakınsama hatası / düşük stabilite",
        make_pipeline(LogisticRegression(max_iter=100, random_state=RANDOM_STATE), X_train, scale_numeric=False),
    )
    register(
        "B4_SVM_NoScaling", "B_Hatali_Ornek", "SVM (RBF)",
        "KÖTÜ: StandardScaler olmadan RBF SVM -> TotalCharges baskınlığı, Recall çöküşü",
        make_pipeline(SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE), X_train, scale_numeric=False),
    )
    register(
        "B5_KNN_NoScaling", "B_Hatali_Ornek", "KNN (k=11)",
        "KÖTÜ: StandardScaler olmadan KNN -> Öklid mesafesi bozulması",
        make_pipeline(KNeighborsClassifier(n_neighbors=11), X_train, scale_numeric=False),
    )

    print("\n--- DENEY GRUBU C: SINIF DENGESİZLİĞİ ÇÖZÜMLERİ (class_weight vs SMOTE vs Undersampling) ---")
    # Logistic Regression
    register(
        "C1_LR_Balanced", "C_Dengesizlik", "Lojistik Regresyon",
        "class_weight='balanced'",
        make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE), X_train),
    )
    register(
        "C2_LR_SMOTE", "C_Dengesizlik", "Lojistik Regresyon",
        "SMOTE (Pipeline içi, sızıntısız)",
        make_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), X_train, sampler=SMOTE(random_state=RANDOM_STATE)),
    )
    register(
        "C3_LR_Under", "C_Dengesizlik", "Lojistik Regresyon",
        "RandomUnderSampler (Pipeline içi)",
        make_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), X_train, sampler=RandomUnderSampler(random_state=RANDOM_STATE)),
    )

    # Random Forest
    register(
        "C4_RF_Balanced", "C_Dengesizlik", "Rastgele Orman",
        "class_weight='balanced' (max_depth=10)",
        make_pipeline(RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1), X_train),
    )
    register(
        "C5_RF_SMOTE", "C_Dengesizlik", "Rastgele Orman",
        "SMOTE (Pipeline içi)",
        make_pipeline(RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=1), X_train, sampler=SMOTE(random_state=RANDOM_STATE)),
    )
    register(
        "C6_RF_Under", "C_Dengesizlik", "Rastgele Orman",
        "RandomUnderSampler (Pipeline içi)",
        make_pipeline(RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=1), X_train, sampler=RandomUnderSampler(random_state=RANDOM_STATE)),
    )

    # XGBoost
    register(
        "C7_XGB_Balanced", "C_Dengesizlik", "XGBoost",
        f"scale_pos_weight={scale_pos_w:.2f}",
        make_pipeline(XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_w, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1), X_train),
    )
    register(
        "C8_XGB_SMOTE", "C_Dengesizlik", "XGBoost",
        "SMOTE (Pipeline içi)",
        make_pipeline(XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1), X_train, sampler=SMOTE(random_state=RANDOM_STATE)),
    )
    register(
        "C9_XGB_Under", "C_Dengesizlik", "XGBoost",
        "RandomUnderSampler (Pipeline içi)",
        make_pipeline(XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1), X_train, sampler=RandomUnderSampler(random_state=RANDOM_STATE)),
    )

    # Also balanced LightGBM & SVM for complete 7-model fair benchmark
    register(
        "C10_LGBM_Balanced", "C_Dengesizlik", "LightGBM",
        "class_weight='balanced'",
        make_pipeline(LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, class_weight="balanced", random_state=RANDOM_STATE, verbose=-1, n_jobs=1), X_train),
    )
    register(
        "C11_SVM_Balanced", "C_Dengesizlik", "SVM (RBF)",
        "class_weight='balanced' + StandardScaler",
        make_pipeline(SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE), X_train),
    )

    print("\n--- DENEY GRUBU D: ÖZNİTELİK MÜHENDİSLİĞİ & SEÇİMİ ---")
    register(
        "D1_LR_FE", "D_Oznitelik_Muh", "Lojistik Regresyon",
        "class_weight='balanced' + 10 Yeni Domain Özniteliği",
        make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE), X_train, add_features=True, drop_weak=False),
    )
    register(
        "D2_LR_FE_Pruned", "D_Oznitelik_Muh", "Lojistik Regresyon",
        "class_weight='balanced' + Yeni Öznitelikler + Zayıf Sütun Çıkarma (gender, PhoneService)",
        make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE), X_train, add_features=True, drop_weak=True),
    )
    register(
        "D3_XGB_FE", "D_Oznitelik_Muh", "XGBoost",
        "scale_pos_weight + 10 Yeni Domain Özniteliği",
        make_pipeline(XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_w, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1), X_train, add_features=True, drop_weak=False),
    )
    register(
        "D4_LGBM_FE", "D_Oznitelik_Muh", "LightGBM",
        "class_weight='balanced' + 10 Yeni Domain Özniteliği",
        make_pipeline(LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, class_weight="balanced", random_state=RANDOM_STATE, verbose=-1, n_jobs=1), X_train, add_features=True, drop_weak=False),
    )

    print("\n--- DENEY GRUBU E: HİPERPARAMETRE OPTİMİZASYONU (GridSearchCV + 5-Fold Stratified CV) ---")
    tuned_candidates: List[Tuple[str, str, Pipeline, Dict[str, Any]]] = [
        (
            "E1_LR_Tuned",
            "Lojistik Regresyon",
            make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE), X_train, add_features=True, drop_weak=True),
            {"model__C": [0.05, 0.1, 0.5, 1.0, 3.0], "model__solver": ["lbfgs", "liblinear"]},
        ),
        (
            "E2_RF_Tuned",
            "Rastgele Orman",
            make_pipeline(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1), X_train, add_features=True, drop_weak=True),
            {"model__n_estimators": [200, 350], "model__max_depth": [6, 8, 12], "model__min_samples_leaf": [5, 10]},
        ),
        (
            "E3_XGB_Tuned",
            "XGBoost",
            make_pipeline(XGBClassifier(scale_pos_weight=scale_pos_w, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1), X_train, add_features=True, drop_weak=True),
            {"model__n_estimators": [150, 250], "model__max_depth": [3, 4], "model__learning_rate": [0.03, 0.05], "model__min_child_weight": [3, 7]},
        ),
        (
            "E4_LGBM_Tuned",
            "LightGBM",
            make_pipeline(LGBMClassifier(class_weight="balanced", subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1, n_jobs=1), X_train, add_features=True, drop_weak=True),
            {"model__n_estimators": [150, 250], "model__max_depth": [3, 5], "model__learning_rate": [0.03, 0.05], "model__num_leaves": [15, 31]},
        ),
    ]

    best_params_log: Dict[str, Dict[str, Any]] = {}
    tuned_ids: List[str] = []
    for exp_id, m_name, base_pipe, param_grid in tuned_candidates:
        gs = GridSearchCV(
            base_pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
            refit=True,
        )
        gs.fit(X_train, y_train)
        clean_params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        best_params_log[exp_id] = clean_params
        register(
            exp_id,
            "E_Hiperparametre",
            m_name,
            f"GridSearchCV (5-Fold CV ROC-AUC) | {clean_params}",
            gs.best_estimator_,
            threshold=0.50,
        )
        tuned_ids.append(exp_id)

    # Select champion strictly by CV ROC-AUC (no test set peeking!)
    exp_df_temp = pd.DataFrame(records)
    tuned_df = exp_df_temp[exp_df_temp["Exp_ID"].isin(tuned_ids)].copy()
    champion_row = tuned_df.sort_values(["CV_AUC", "CV_F1"], ascending=False).iloc[0]
    champion_exp_id = str(champion_row["Exp_ID"])
    champion_name = str(champion_row["Model"])
    champion_pipe = fitted_models[champion_exp_id]
    champion_oof = oof_store[champion_exp_id]
    champion_test_prob = test_store[champion_exp_id]

    print(f"\n>>> CV ŞAMPİYON MODEL SEÇİLDİ: {champion_exp_id} ({champion_name}) | CV ROC-AUC = {champion_row['CV_AUC']:.4f}")

    # Leak-free Threshold Optimization on OOF CV predictions!
    thresholds = np.round(np.arange(0.20, 0.76, 0.02), 2)
    oof_sweep = [compute_metrics(y_train.values, champion_oof, float(t)) for t in thresholds]
    sweep_df = pd.DataFrame(oof_sweep)
    sweep_df["Threshold"] = thresholds

    # Optimal F1 threshold & high-recall business threshold (Recall >= 0.80 max F1)
    best_f1_idx = int(sweep_df["F1"].idxmax())
    best_threshold = float(sweep_df.loc[best_f1_idx, "Threshold"])

    # Also log a recall-priority threshold (~0.40 or Recall >= 0.82)
    high_rec_candidates = sweep_df[sweep_df["Recall"] >= 0.82]
    high_rec_threshold = float(high_rec_candidates.sort_values("F1", ascending=False).iloc[0]["Threshold"]) if len(high_rec_candidates) > 0 else 0.40

    # Log Threshold experiments in Group E
    for t_id, t_val, t_desc in [
        ("E5_Champion_OptF1", best_threshold, f"Şampiyon ({champion_name}) + OOF CV En İyi F1 Eşiği (t={best_threshold:.2f})"),
        ("E6_Champion_HighRec", high_rec_threshold, f"Şampiyon ({champion_name}) + Yüksek Recall İş Eşiği (t={high_rec_threshold:.2f})"),
    ]:
        train_prob = champion_pipe.predict_proba(X_train)[:, 1]
        tr_m = compute_metrics(y_train.values, train_prob, t_val)
        cv_m = compute_metrics(y_train.values, champion_oof, t_val)
        te_m = compute_metrics(y_test.values, champion_test_prob, t_val)
        rec = {
            "Exp_ID": t_id,
            "Grup": "E_Esik_Optimizasyonu",
            "Model": champion_name,
            "Aciklama": t_desc,
            "Esik": round(t_val, 3),
            "Train_Acc": round(tr_m["Accuracy"], 4),
            "Train_F1": round(tr_m["F1"], 4),
            "CV_Acc": round(cv_m["Accuracy"], 4),
            "CV_Prec": round(cv_m["Precision"], 4),
            "CV_Rec": round(cv_m["Recall"], 4),
            "CV_F1": round(cv_m["F1"], 4),
            "CV_AUC": round(cv_m["ROC_AUC"], 4),
            "Test_Acc": round(te_m["Accuracy"], 4),
            "Test_Prec": round(te_m["Precision"], 4),
            "Test_Rec": round(te_m["Recall"], 4),
            "Test_F1": round(te_m["F1"], 4),
            "Test_AUC": round(te_m["ROC_AUC"], 4),
            "Overfit_Gap_Acc": round(tr_m["Accuracy"] - te_m["Accuracy"], 4),
            "Yakinsama_Uyarisi": 0,
        }
        records.append(rec)
        print(
            f"[{t_id:<24}] Eşik={t_val:.2f} | CV F1={rec['CV_F1']:.4f} Rec={rec['CV_Rec']:.4f} | "
            f"Test F1={rec['Test_F1']:.4f} Rec={rec['Test_Rec']:.4f} Prec={rec['Test_Prec']:.4f} Acc={rec['Test_Acc']:.4f}"
        )

    # Master experiments DataFrame
    exp_df = pd.DataFrame(records)
    exp_df.to_csv(REPORTS_DIR / "stage2_all_experiments.csv", index=False, encoding="utf-8-sig")
    sweep_df.to_csv(REPORTS_DIR / "stage2_threshold_sweep.csv", index=False, encoding="utf-8-sig")

    # Build 7-model fair comparison table (best balanced/tuned version of each of the 7 models)
    seven_model_ids = [
        ("E1_LR_Tuned", "Lojistik Regresyon (Tuned)"),
        ("B2_DT_Pruned_Depth5", "Karar Ağacı (Budanmış+Dengeli)"),
        ("E2_RF_Tuned", "Rastgele Orman (Tuned)"),
        ("E3_XGB_Tuned", "XGBoost (Tuned)"),
        ("E4_LGBM_Tuned", "LightGBM (Tuned)"),
        ("C11_SVM_Balanced", "SVM RBF (Ölçekli+Dengeli)"),
        ("A7_KNN_Base", "KNN (k=11, Ölçekli)"),
    ]
    seven_rows = []
    for eid, label in seven_model_ids:
        r = exp_df.loc[exp_df["Exp_ID"] == eid].iloc[0].to_dict()
        r["Model_Etiket"] = label
        seven_rows.append(r)
    seven_df = pd.DataFrame(seven_rows)
    seven_df.to_csv(REPORTS_DIR / "stage2_7models_summary.csv", index=False, encoding="utf-8-sig")

    # Iterative improvement journey
    journey_specs = [
        ("1. Ham Baseline\n(Dengesiz LR)", "A1_LR_Base"),
        ("2. Dengeli\n(class_weight)", "C1_LR_Balanced"),
        ("3. Öznitelik Müh.\n(+10 Özellik)", "D2_LR_FE_Pruned"),
        (f"4. GridSearchCV\n({champion_name})", champion_exp_id),
        (f"5. Eşik Opt.\n(t={best_threshold:.2f})", "E5_Champion_OptF1"),
    ]
    journey_rows = []
    for step_label, eid in journey_specs:
        r = exp_df.loc[exp_df["Exp_ID"] == eid].iloc[0]
        journey_rows.append({
            "Adim": step_label,
            "Exp_ID": eid,
            "Test_Acc": float(r["Test_Acc"]),
            "Test_Prec": float(r["Test_Prec"]),
            "Test_Rec": float(r["Test_Rec"]),
            "Test_F1": float(r["Test_F1"]),
            "Test_AUC": float(r["Test_AUC"]),
        })

    # Save champion model & companion baseline/tree models for Stage 3, 4, and Streamlit
    joblib.dump(champion_pipe, MODELS_DIR / "best_model_pipeline.joblib")
    joblib.dump(fitted_models["E1_LR_Tuned"], MODELS_DIR / "lr_tuned_pipeline.joblib")
    joblib.dump(fitted_models["E2_RF_Tuned"], MODELS_DIR / "rf_tuned_pipeline.joblib")
    joblib.dump(fitted_models["E3_XGB_Tuned"], MODELS_DIR / "xgb_tuned_pipeline.joblib")
    joblib.dump(fitted_models["E4_LGBM_Tuned"], MODELS_DIR / "lgbm_tuned_pipeline.joblib")
    joblib.dump(fitted_models["B2_DT_Pruned_Depth5"], MODELS_DIR / "dt_pruned_pipeline.joblib")

    # Save test predictions for Stage 3 Error Analysis & ROC/PR curves
    preds_df = X_test.copy()
    preds_df.insert(0, "customerID", ids_test.values)
    preds_df["Churn_True"] = y_test.values
    preds_df["Prob_Champion"] = champion_test_prob
    preds_df["Pred_Default_050"] = (champion_test_prob >= 0.50).astype(int)
    preds_df["Pred_Opt"] = (champion_test_prob >= best_threshold).astype(int)
    for eid, col_name in [
        ("E1_LR_Tuned", "Prob_LR"),
        ("B2_DT_Pruned_Depth5", "Prob_DT"),
        ("E2_RF_Tuned", "Prob_RF"),
        ("E3_XGB_Tuned", "Prob_XGB"),
        ("E4_LGBM_Tuned", "Prob_LGBM"),
        ("C11_SVM_Balanced", "Prob_SVM"),
        ("A7_KNN_Base", "Prob_KNN"),
    ]:
        preds_df[col_name] = test_store[eid]
    preds_df.to_csv(REPORTS_DIR / "stage2_test_predictions.csv", index=False, encoding="utf-8-sig")

    final_opt_metrics = compute_metrics(y_test.values, champion_test_prob, best_threshold)
    metadata = {
        "champion_exp_id": champion_exp_id,
        "champion_model_name": champion_name,
        "best_params": best_params_log,
        "default_threshold": 0.50,
        "optimal_f1_threshold": best_threshold,
        "high_recall_threshold": high_rec_threshold,
        "total_experiments": int(len(exp_df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "champion_test_metrics_opt": {k: round(v, 4) for k, v in final_opt_metrics.items()},
        "champion_test_metrics_050": {
            k: round(v, 4) for k, v in compute_metrics(y_test.values, champion_test_prob, 0.50).items()
        },
        "journey": journey_rows,
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # Generate all Stage 2 figures
    plot_baseline_accuracy_trap(exp_df)
    plot_bad_vs_good_models(exp_df)
    plot_imbalance_methods(exp_df)
    plot_7model_benchmark(seven_df)
    plot_threshold_optimization(thresholds, oof_sweep, best_threshold, champion_name)
    plot_iteration_and_literature(journey_rows, final_opt_metrics, f"{champion_name}, t={best_threshold:.2f}")

    print(f"\n=== AŞAMA 2 TAMAMLANDI: Toplam {len(exp_df)} kontrollü deney kaydedildi! ===")
    return metadata


if __name__ == "__main__":
    run_stage2()
