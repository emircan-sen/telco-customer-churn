"""Stage 3: Detailed Error Analysis (Confusion Matrix, ROC/PR Curves, FN & FP Customer Profiling)."""

from __future__ import annotations

import json
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES_DIR, MODELS_DIR, PALETTE, REPORTS_DIR, setup_plot_style


def plot_confusion_matrices(preds: pd.DataFrame, meta: Dict[str, Any]) -> None:
    """Figure 11: Confusion matrices comparing default threshold (0.50) vs optimal threshold."""
    y_true = preds["Churn_True"].values
    opt_t = meta["optimal_f1_threshold"]
    champ = meta["champion_model_name"]

    cm_050 = confusion_matrix(y_true, preds["Pred_Default_050"].values)
    cm_opt = confusion_matrix(y_true, preds["Pred_Opt"].values)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    configs = [
        (axes[0], cm_050, f"{champ} — Varsayılan Eşik (t = 0.50)", "Blues"),
        (axes[1], cm_opt, f"{champ} — Optimize Eşik (t = {opt_t:.2f})", "YlGnBu"),
    ]

    class_labels = ["Kalan (0)", "Ayrılan (1)"]
    cell_tags = [["TN\n(Doğru Kalan)", "FP\n(Yanlış Alarm)"],
                 ["FN\n(Kaçırılan Kayıp)", "TP\n(Yakalanan Kayıp)"]]

    for ax, cm, title, cmap in configs:
        row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        annot = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{cell_tags[i][j]}\n{cm[i, j]:,}\n(%{row_pct[i, j]:.1f})"

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap=cmap,
            cbar=False,
            linewidths=1.5,
            linecolor="white",
            xticklabels=class_labels,
            yticklabels=class_labels,
            annot_kws={"fontsize": 10, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(title, pad=10)
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")

    fig.suptitle(
        "Bağımsız Test Seti (n=1.409) Karmaşıklık Matrisi (Confusion Matrix)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig11_confusion_matrices.png")
    plt.close(fig)


def plot_roc_and_pr_curves(preds: pd.DataFrame, meta: Dict[str, Any]) -> None:
    """Figure 12: Multi-model ROC and Precision-Recall curves on independent test set."""
    y_true = preds["Churn_True"].values
    prevalence = y_true.mean()

    model_cols = [
        ("Prob_LR", "Lojistik Regresyon (Tuned)", "#1B365D", "-"),
        ("Prob_LGBM", "LightGBM (Tuned)", "#2A9D8F", "-"),
        ("Prob_XGB", "XGBoost (Tuned)", "#E63946", "-"),
        ("Prob_RF", "Rastgele Orman (Tuned)", "#F4A261", "-"),
        ("Prob_SVM", "SVM RBF (Dengeli)", "#6F42C1", "--"),
        ("Prob_DT", "Karar Ağacı (Budanmış)", "#2E86AB", "-."),
        ("Prob_KNN", "KNN (k=11)", "#6C757D", ":"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))

    # ROC Curves
    for col, label, color, ls in model_cols:
        prob = preds[col].values
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc_val = roc_auc_score(y_true, prob)
        lw = 2.6 if label.startswith(meta["champion_model_name"]) else 1.8
        axes[0].plot(fpr, tpr, label=f"{label} (AUC={auc_val:.3f})", color=color, linestyle=ls, linewidth=lw)

    axes[0].plot([0, 1], [0, 1], color="#AAAAAA", linestyle="--", linewidth=1.2, label="Rastgele Tahmin (AUC=0.500)")
    axes[0].set_title("ROC Eğrisi — 7 Model Kıyaslaması (Test Seti)")
    axes[0].set_xlabel("False Positive Rate (Yanlış Pozitif Oranı)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.8, frameon=True)

    # Precision-Recall Curves
    for col, label, color, ls in model_cols:
        prob = preds[col].values
        prec, rec, _ = precision_recall_curve(y_true, prob)
        ap_val = average_precision_score(y_true, prob)
        lw = 2.6 if label.startswith(meta["champion_model_name"]) else 1.8
        axes[1].plot(rec, prec, label=f"{label} (AP={ap_val:.3f})", color=color, linestyle=ls, linewidth=lw)

    axes[1].axhline(prevalence, color="#AAAAAA", linestyle="--", linewidth=1.2,
                    label=f"Rastgele Sınıf Oranı (%{prevalence*100:.1f})")
    axes[1].set_title("Precision-Recall (PR) Eğrisi — Dengesiz Veri Performansı")
    axes[1].set_xlabel("Recall (Duyarlılık)")
    axes[1].set_ylabel("Precision (Kesinlik)")
    axes[1].set_ylim(0.15, 1.02)
    axes[1].legend(loc="upper right", fontsize=8.8, frameon=True)

    fig.suptitle("7 Model İçin ROC-AUC ve Precision-Recall Eğrileri (Bağımsız Test Seti)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig12_roc_and_pr_curves.png")
    plt.close(fig)


def plot_error_profiles(preds: pd.DataFrame) -> Dict[str, Any]:
    """Figure 13: Profile TP, TN, FN, FP segments to uncover WHY the model errs."""
    df = preds.copy()

    def classify_error(row):
        y, p = row["Churn_True"], row["Pred_Opt"]
        if y == 1 and p == 1:
            return "TP (Doğru Kayıp)"
        if y == 0 and p == 0:
            return "TN (Doğru Kalan)"
        if y == 1 and p == 0:
            return "FN (Kaçırılan Kayıp)"
        return "FP (Yanlış Alarm)"

    df["Hata_Grubu"] = df.apply(classify_error, axis=1)
    order = ["TN (Doğru Kalan)", "TP (Doğru Kayıp)", "FN (Kaçırılan Kayıp)", "FP (Yanlış Alarm)"]
    colors = {
        "TN (Doğru Kalan)": PALETTE["safe"],
        "TP (Doğru Kayıp)": PALETTE["primary"],
        "FN (Kaçırılan Kayıp)": PALETTE["accent"],
        "FP (Yanlış Alarm)": PALETTE["warning"],
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))

    # Panel 1: Tenure distribution across error groups
    sns.boxplot(data=df, x="Hata_Grubu", y="tenure", order=order, hue="Hata_Grubu",
                palette=colors, legend=False, width=0.55, ax=axes[0])
    axes[0].set_title("Abonelik Süresi (tenure) — Hata Grupları")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Abonelik Süresi (Ay)")
    axes[0].tick_params(axis="x", rotation=18)

    # Panel 2: MonthlyCharges across error groups
    sns.boxplot(data=df, x="Hata_Grubu", y="MonthlyCharges", order=order, hue="Hata_Grubu",
                palette=colors, legend=False, width=0.55, ax=axes[1])
    axes[1].set_title("Aylık Ücret ($) — Hata Grupları")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Aylık Ücret ($)")
    axes[1].tick_params(axis="x", rotation=18)

    # Panel 3: Month-to-Month Contract share (%) across error groups
    m2m_share = (
        df.groupby("Hata_Grubu")["Contract"]
        .apply(lambda s: (s == "Month-to-month").mean() * 100)
        .reindex(order)
    )
    bars = axes[2].bar(order, m2m_share.values, color=[colors[k] for k in order], width=0.55)
    axes[2].set_title("Aylık Sözleşme Oranı (%) — Hata Grupları")
    axes[2].set_ylabel("Month-to-month Oranı (%)")
    axes[2].set_ylim(0, 112)
    axes[2].tick_params(axis="x", rotation=18)
    for b in bars:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 2, f"%{h:.1f}",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Yanlış Tahminlerin Kök Neden Analizi: Model Nerede ve Neden Yanılıyor?",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig13_error_analysis_profiles.png")
    plt.close(fig)

    # Detailed tabular summary
    summary: Dict[str, Any] = {}
    for grp in order:
        sub = df[df["Hata_Grubu"] == grp]
        summary[grp] = {
            "count": int(len(sub)),
            "pct_of_test": round(float(len(sub) / len(df) * 100), 2),
            "median_tenure": round(float(sub["tenure"].median()), 1) if len(sub) else 0.0,
            "mean_tenure": round(float(sub["tenure"].mean()), 1) if len(sub) else 0.0,
            "median_monthly_charges": round(float(sub["MonthlyCharges"].median()), 2) if len(sub) else 0.0,
            "month_to_month_pct": round(float((sub["Contract"] == "Month-to-month").mean() * 100), 1) if len(sub) else 0.0,
            "fiber_optic_pct": round(float((sub["InternetService"] == "Fiber optic").mean() * 100), 1) if len(sub) else 0.0,
            "avg_pred_prob": round(float(sub["Prob_Champion"].mean()), 4) if len(sub) else 0.0,
        }

    # Export concrete misclassified customers (FN and FP)
    cols_show = [
        "customerID", "tenure", "Contract", "InternetService", "PaymentMethod",
        "MonthlyCharges", "TotalCharges", "OnlineSecurity", "TechSupport",
        "Churn_True", "Prob_Champion", "Pred_Opt",
    ]
    fn_df = (
        df[df["Hata_Grubu"] == "FN (Kaçırılan Kayıp)"]
        .sort_values("Prob_Champion", ascending=True)[cols_show]
        .head(15)
    )
    fp_df = (
        df[df["Hata_Grubu"] == "FP (Yanlış Alarm)"]
        .sort_values("Prob_Champion", ascending=False)[cols_show]
        .head(15)
    )
    fn_df.to_csv(REPORTS_DIR / "stage3_fn_examples.csv", index=False, encoding="utf-8-sig")
    fp_df.to_csv(REPORTS_DIR / "stage3_fp_examples.csv", index=False, encoding="utf-8-sig")

    return summary


def run_stage3() -> Dict[str, Any]:
    """Execute Stage 3 Error Analysis pipeline."""
    setup_plot_style()
    preds = pd.read_csv(REPORTS_DIR / "stage2_test_predictions.csv")
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    plot_confusion_matrices(preds, meta)
    plot_roc_and_pr_curves(preds, meta)
    error_summary = plot_error_profiles(preds)

    with open(REPORTS_DIR / "stage3_error_summary.json", "w", encoding="utf-8") as f:
        json.dump(error_summary, f, ensure_ascii=False, indent=2)

    print("=== AŞAMA 3 TAMAMLANDI (DETAYLI HATA ANALİZİ) ===")
    for grp, stats in error_summary.items():
        print(
            f"  {grp:<22}: n={stats['count']:>4} (%{stats['pct_of_test']:>5.1f}) | "
            f"Medyan Tenure={stats['median_tenure']:>4.1f} ay | "
            f"Aylık Ücret=${stats['median_monthly_charges']:>5.2f} | "
            f"Aylık Sözleşme=%{stats['month_to_month_pct']:>5.1f}"
        )
    return error_summary


if __name__ == "__main__":
    run_stage3()
