"""Stage 4: Feature Importance & Model Explainability (LR Coefs, Tree Importance, Permutation Importance)."""

from __future__ import annotations

import json
from typing import Any, Dict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import FIGURES_DIR, MODELS_DIR, PALETTE, RANDOM_STATE, REPORTS_DIR, setup_plot_style
from src.data_loader import get_train_test_data


FEATURE_TR_MAP = {
    "Contract": "Sözleşme Türü (Contract)",
    "tenure": "Abonelik Süresi (tenure)",
    "InternetService": "İnternet Hizmeti",
    "MonthlyCharges": "Aylık Ücret ($)",
    "TotalCharges": "Toplam Ücret ($)",
    "PaymentMethod": "Ödeme Yöntemi",
    "OnlineSecurity": "Online Güvenlik",
    "TechSupport": "Teknik Destek",
    "PaperlessBilling": "Kağıtsız Fatura",
    "MultipleLines": "Çoklu Hat",
    "StreamingMovies": "Film Yayını (Streaming)",
    "StreamingTV": "TV Yayını (Streaming)",
    "SeniorCitizen": "Yaşlı Müşteri (Senior)",
    "Dependents": "Bakmakla Yükümlü",
    "Partner": "Partner Durumu",
    "OnlineBackup": "Online Yedekleme",
    "DeviceProtection": "Cihaz Koruma",
    "PhoneService": "Telefon Hizmeti",
    "gender": "Cinsiyet",
}


def run_stage4() -> Dict[str, Any]:
    """Compute and visualize LR coefficients, Tree importances, and Permutation importance."""
    setup_plot_style()
    X_train, X_test, y_train, y_test, _, _ = get_train_test_data()

    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    champ_pipe = joblib.load(MODELS_DIR / "best_model_pipeline.joblib")
    lr_pipe = joblib.load(MODELS_DIR / "lr_tuned_pipeline.joblib")
    rf_pipe = joblib.load(MODELS_DIR / "rf_tuned_pipeline.joblib")
    xgb_pipe = joblib.load(MODELS_DIR / "xgb_tuned_pipeline.joblib")

    # 1. Logistic Regression Signed Coefficients (Direction of Churn Impact!)
    lr_feature_names = lr_pipe.named_steps["prep"].get_feature_names_out()
    lr_coefs = lr_pipe.named_steps["model"].coef_[0]
    lr_df = pd.DataFrame({
        "Feature": lr_feature_names,
        "Coefficient": lr_coefs,
        "AbsCoef": np.abs(lr_coefs),
    }).sort_values("Coefficient", ascending=False)
    lr_df.to_csv(REPORTS_DIR / "stage4_lr_coefficients.csv", index=False, encoding="utf-8-sig")

    top_pos = lr_df.head(10)
    top_neg = lr_df.tail(10)
    div_df = pd.concat([top_pos, top_neg]).sort_values("Coefficient", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 7.6))
    bar_colors = [PALETTE["accent"] if v > 0 else PALETTE["safe"] for v in div_df["Coefficient"]]
    bars = ax.barh(div_df["Feature"], div_df["Coefficient"], color=bar_colors, edgecolor="white")
    ax.axvline(0, color="#333333", linewidth=1.2)
    ax.set_title("Lojistik Regresyon Katsayıları: Kaybı Artıran (+) ve Azaltan (-) Faktörler")
    ax.set_xlabel("Standartlaştırılmış Katsayı (Log-Odds Etkisi)")

    for b in bars:
        w = b.get_width()
        offset = 0.02 if w >= 0 else -0.02
        ha = "left" if w >= 0 else "right"
        ax.text(w + offset, b.get_y() + b.get_height() / 2, f"{w:+.3f}",
                va="center", ha=ha, fontsize=8.8, fontweight="bold")

    ax.set_xlim(div_df["Coefficient"].min() * 1.22, div_df["Coefficient"].max() * 1.22)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig14_lr_coefficients_direction.png")
    plt.close(fig)

    # 2. Model-Agnostic Permutation Importance on Independent Test Set (Original Business Features)
    perm = permutation_importance(
        champ_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_df = pd.DataFrame({
        "Feature_Raw": X_test.columns,
        "Feature_TR": [FEATURE_TR_MAP.get(c, c) for c in X_test.columns],
        "Importance_Mean": perm.importances_mean,
        "Importance_Std": perm.importances_std,
    }).sort_values("Importance_Mean", ascending=False)
    perm_df.to_csv(REPORTS_DIR / "stage4_permutation_importance.csv", index=False, encoding="utf-8-sig")

    # 3. Tree Ensemble Feature Importance (RF + XGBoost normalized comparison)
    rf_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    rf_imp = rf_pipe.named_steps["model"].feature_importances_
    xgb_names = xgb_pipe.named_steps["prep"].get_feature_names_out()
    xgb_imp = xgb_pipe.named_steps["model"].feature_importances_

    rf_s = pd.Series(rf_imp, index=rf_names)
    xgb_s = pd.Series(xgb_imp, index=xgb_names)
    tree_df = pd.DataFrame({
        "Feature": rf_names,
        "RF_Importance": rf_s.values,
        "XGB_Importance": xgb_s.reindex(rf_names).fillna(0).values,
    })
    tree_df["Mean_Tree_Imp"] = (tree_df["RF_Importance"] + tree_df["XGB_Importance"]) / 2
    tree_df = tree_df.sort_values("Mean_Tree_Imp", ascending=False)
    tree_df.to_csv(REPORTS_DIR / "stage4_tree_importance.csv", index=False, encoding="utf-8-sig")

    # Figure 15: Dual Panel (Permutation Importance on Left + Tree Ensemble Importance on Right)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))

    top_perm = perm_df.head(12).iloc[::-1]
    axes[0].barh(
        top_perm["Feature_TR"],
        top_perm["Importance_Mean"],
        xerr=top_perm["Importance_Std"],
        color=PALETTE["primary"],
        alpha=0.92,
        ecolor=PALETTE["neutral"],
        capsize=3,
    )
    axes[0].set_title(f"Permütasyon Önemi — {meta['champion_model_name']} (Test ROC-AUC Düşüşü)")
    axes[0].set_xlabel("Ortalama ROC-AUC Düşüşü (15 Tekrar)")

    top_tree = tree_df.head(12).iloc[::-1]
    y_pos = np.arange(len(top_tree))
    h = 0.36
    axes[1].barh(y_pos + h / 2, top_tree["RF_Importance"], height=h, color=PALETTE["safe"], label="Rastgele Orman")
    axes[1].barh(y_pos - h / 2, top_tree["XGB_Importance"], height=h, color=PALETTE["accent"], label="XGBoost")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top_tree["Feature"], fontsize=9.2)
    axes[1].set_title("Ağaç Modelleri (RF & XGBoost) Öznitelik Önemi — İlk 12")
    axes[1].set_xlabel("Göreli Önem Skoru")
    axes[1].legend(loc="lower right")

    fig.suptitle("Müşteri Kaybını En Çok Tetikleyen Faktörler (Açıklanabilir Yapay Zeka)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig15_tree_and_permutation_importance.png")
    plt.close(fig)

    summary = {
        "top_5_permutation_features": perm_df.head(5)[["Feature_Raw", "Feature_TR", "Importance_Mean"]].to_dict(orient="records"),
        "top_5_churn_risk_drivers_lr": top_pos.head(5)[["Feature", "Coefficient"]].to_dict(orient="records"),
        "top_5_retention_protectors_lr": top_neg.tail(5)[["Feature", "Coefficient"]].to_dict(orient="records"),
        "top_5_tree_features": tree_df.head(5)[["Feature", "RF_Importance", "XGB_Importance"]].to_dict(orient="records"),
    }
    with open(REPORTS_DIR / "stage4_importance_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== AŞAMA 4 TAMAMLANDI (ÖZNİTELİK ÖNEMİ) ===")
    print("En etkili 5 ham değişken (Permütasyon Önemi):")
    for r in summary["top_5_permutation_features"]:
        print(f"  - {r['Feature_TR']}: ROC-AUC düşüşü = {r['Importance_Mean']:.4f}")
    return summary


if __name__ == "__main__":
    run_stage4()
