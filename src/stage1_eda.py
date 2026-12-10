"""Stage 1: Exploratory Data Analysis (EDA), Data Quality Audit, and Cleaning."""

from __future__ import annotations

import json
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, PALETTE, REPORTS_DIR, setup_plot_style
from src.data_loader import audit_raw_data, clean_data, load_raw_data


def plot_target_distribution(df: pd.DataFrame) -> None:
    """Figure 1: Target variable distribution (Bar + Donut chart)."""
    counts = df["Churn"].value_counts().reindex([0, 1])
    labels = ["Kalan Müşteri (No)", "Ayrılan Müşteri (Yes)"]
    colors = [PALETTE["safe"], PALETTE["accent"]]
    total = counts.sum()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: Bar chart with exact counts and percentages
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.55, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Hedef Değişken (Churn) Frekans Dağılımı")
    axes[0].set_ylabel("Müşteri Sayısı")
    axes[0].set_ylim(0, counts.max() * 1.18)
    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 120,
            f"{val:,}\n(%{pct:.2f})",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#222222",
        )

    # Right: Donut chart emphasizing class imbalance
    wedges, texts, autotexts = axes[1].pie(
        counts.values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.76,
        wedgeprops={"width": 0.44, "edgecolor": "white", "linewidth": 2.5},
        textprops={"fontsize": 10.5, "fontweight": "bold"},
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontsize(11)
    axes[1].text(
        0, 0,
        f"Toplam\n{total:,}\nMüşteri\n(Oran ~2.8:1)",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["primary"],
    )
    axes[1].set_title("Sınıf Dengesizliği Oranı (~%73.5 / %26.5)")

    fig.suptitle(
        "IBM Telco Customer Churn — Hedef Değişken Analizi",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig01_target_distribution.png")
    plt.close(fig)


def plot_categorical_churn_rates(df: pd.DataFrame) -> None:
    """Figure 2: Churn rates across key categorical business drivers."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    overall_rate = df["Churn"].mean() * 100

    panels = [
        ("Contract", "Sözleşme Türüne Göre Churn Oranı", {
            "Month-to-month": "Aylık\n(Month-to-month)",
            "One year": "1 Yıllık\n(One year)",
            "Two year": "2 Yıllık\n(Two year)",
        }),
        ("InternetService", "İnternet Hizmetine Göre Churn Oranı", {
            "Fiber optic": "Fiber Optik",
            "DSL": "DSL",
            "No": "İnternet Yok",
        }),
        ("PaymentMethod", "Ödeme Yöntemine Göre Churn Oranı", {
            "Electronic check": "Elektronik Çek",
            "Mailed check": "Posta Çeki",
            "Bank transfer (automatic)": "Otomatik Banka",
            "Credit card (automatic)": "Otomatik K. Kartı",
        }),
        ("TechSupport", "Teknik Destek Durumuna Göre Churn Oranı", {
            "No": "Teknik Destek Yok",
            "Yes": "Teknik Destek Var",
            "No internet service": "İnternet Yok",
        }),
    ]

    for ax, (col, title, label_map) in zip(axes.flat, panels):
        summary = (
            df.groupby(col, observed=False)["Churn"]
            .agg(["mean", "count"])
            .sort_values("mean", ascending=False)
        )
        rates = summary["mean"] * 100
        counts = summary["count"]
        x_labels = [label_map.get(k, k) for k in summary.index]

        bar_colors = [
            PALETTE["accent"] if r > overall_rate else PALETTE["secondary"]
            for r in rates.values
        ]
        bars = ax.bar(x_labels, rates.values, color=bar_colors, width=0.58, edgecolor="white")
        ax.axhline(overall_rate, color=PALETTE["primary"], linestyle="--", linewidth=1.4,
                   label=f"Genel Ortalama (%{overall_rate:.1f})")
        ax.set_title(title)
        ax.set_ylabel("Churn Oranı (%)")
        ax.set_ylim(0, max(rates.values) * 1.25)
        ax.legend(loc="upper right", frameon=True)

        for bar, r, n in zip(bars, rates.values, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                r + 1.2,
                f"%{r:.1f}\n(n={n:,})",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#222222",
            )

    fig.suptitle(
        "Kategorik Değişkenlere Göre Müşteri Kayıp (Churn) Oranları",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig02_contract_internet_churn.png")
    plt.close(fig)


def plot_numeric_distributions(df: pd.DataFrame) -> None:
    """Figure 3: Numeric distributions (tenure, MonthlyCharges, TotalCharges) by Churn."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    features = [
        ("tenure", "Abonelik Süresi (Ay)"),
        ("MonthlyCharges", "Aylık Ücret ($)"),
        ("TotalCharges", "Toplam Ücret ($)"),
    ]
    df_plot = df.copy()
    df_plot["Durum"] = df_plot["Churn"].map({0: "Kalan (No)", 1: "Ayrılan (Yes)"})
    palette_map = {"Kalan (No)": PALETTE["safe"], "Ayrılan (Yes)": PALETTE["accent"]}

    for idx, (col, label) in enumerate(features):
        # Top row: KDE / Hist
        ax_top = axes[0, idx]
        sns.kdeplot(
            data=df_plot,
            x=col,
            hue="Durum",
            palette=palette_map,
            fill=True,
            common_norm=False,
            alpha=0.35,
            linewidth=2.0,
            ax=ax_top,
        )
        med_no = df.loc[df["Churn"] == 0, col].median()
        med_yes = df.loc[df["Churn"] == 1, col].median()
        ax_top.axvline(med_no, color=PALETTE["safe"], linestyle="--", linewidth=1.4)
        ax_top.axvline(med_yes, color=PALETTE["accent"], linestyle="--", linewidth=1.4)
        ax_top.set_title(f"{label} Yoğunluk Dağılımı")
        ax_top.set_xlabel(label)
        ax_top.set_ylabel("Yoğunluk")
        ax_top.text(
            0.97, 0.94,
            f"Medyan Kalan: {med_no:.1f}\nMedyan Ayrılan: {med_yes:.1f}",
            transform=ax_top.transAxes,
            ha="right",
            va="top",
            fontsize=8.8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.9},
        )

        # Bottom row: Boxplot
        ax_bot = axes[1, idx]
        sns.boxplot(
            data=df_plot,
            x="Durum",
            y=col,
            hue="Durum",
            palette=palette_map,
            width=0.5,
            legend=False,
            ax=ax_bot,
        )
        ax_bot.set_title(f"{label} — Kutu Grafiği")
        ax_bot.set_xlabel("")
        ax_bot.set_ylabel(label)

    fig.suptitle(
        "Sayısal Değişkenlerin Churn Durumuna Göre Karşılaştırması",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig03_numeric_distributions.png")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Figure 4: Correlation heatmap of numeric and key binary-encoded business drivers."""
    corr_df = pd.DataFrame({
        "Churn": df["Churn"],
        "Abonelik Süresi (tenure)": df["tenure"],
        "Aylık Ücret": df["MonthlyCharges"],
        "Toplam Ücret": df["TotalCharges"],
        "Yaşlı Müşteri (Senior)": df["SeniorCitizen"],
        "Aylık Sözleşme": (df["Contract"] == "Month-to-month").astype(int),
        "2 Yıllık Sözleşme": (df["Contract"] == "Two year").astype(int),
        "Fiber Optik": (df["InternetService"] == "Fiber optic").astype(int),
        "Elektronik Çek": (df["PaymentMethod"] == "Electronic check").astype(int),
        "Kağıtsız Fatura": (df["PaperlessBilling"] == "Yes").astype(int),
        "Online Güvenlik": (df["OnlineSecurity"] == "Yes").astype(int),
        "Teknik Destek": (df["TechSupport"] == "Yes").astype(int),
        "Partner Var": (df["Partner"] == "Yes").astype(int),
        "Bakmakla Yükümlü": (df["Dependents"] == "Yes").astype(int),
    })
    corr = corr_df.corr()

    fig, ax = plt.subplots(figsize=(12, 9.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.85,
        vmax=0.85,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82, "label": "Pearson Korelasyonu (r)"},
        ax=ax,
    )
    ax.set_title("Temel Değişkenler ve Churn Korelasyon Isı Haritası", pad=14)
    plt.xticks(rotation=38, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig04_correlation_heatmap.png")
    plt.close(fig)


def run_stage1() -> Dict[str, object]:
    """Execute full Stage 1 audit, cleaning, and EDA visualization pipeline."""
    setup_plot_style()
    raw_df = load_raw_data()
    audit = audit_raw_data(raw_df)

    # Save audit reports
    with open(REPORTS_DIR / "stage1_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    pd.DataFrame(audit["column_summary"]).to_csv(
        REPORTS_DIR / "stage1_column_summary.csv", index=False, encoding="utf-8-sig"
    )

    cleaned_df = clean_data(raw_df, keep_customer_id=False)
    cleaned_df.to_csv(REPORTS_DIR / "telco_churn_cleaned.csv", index=False, encoding="utf-8-sig")

    # Compute key business insights for reporting
    contract_rates = (cleaned_df.groupby("Contract")["Churn"].mean() * 100).round(2).to_dict()
    internet_rates = (cleaned_df.groupby("InternetService")["Churn"].mean() * 100).round(2).to_dict()
    payment_rates = (cleaned_df.groupby("PaymentMethod")["Churn"].mean() * 100).round(2).to_dict()
    numeric_summary = {
        col: {
            "churn_0_median": float(cleaned_df.loc[cleaned_df["Churn"] == 0, col].median()),
            "churn_1_median": float(cleaned_df.loc[cleaned_df["Churn"] == 1, col].median()),
            "churn_0_mean": round(float(cleaned_df.loc[cleaned_df["Churn"] == 0, col].mean()), 2),
            "churn_1_mean": round(float(cleaned_df.loc[cleaned_df["Churn"] == 1, col].mean()), 2),
        }
        for col in ["tenure", "MonthlyCharges", "TotalCharges"]
    }
    eda_insights = {
        "contract_churn_pct": contract_rates,
        "internet_churn_pct": internet_rates,
        "payment_churn_pct": payment_rates,
        "numeric_by_churn": numeric_summary,
    }
    with open(REPORTS_DIR / "stage1_eda_insights.json", "w", encoding="utf-8") as f:
        json.dump(eda_insights, f, ensure_ascii=False, indent=2)

    # Generate all 4 EDA figures
    plot_target_distribution(cleaned_df)
    plot_categorical_churn_rates(cleaned_df)
    plot_numeric_distributions(cleaned_df)
    plot_correlation_heatmap(cleaned_df)

    print("=== AŞAMA 1 TAMAMLANDI (EDA & VERİ DENETİMİ) ===")
    print(f"Satır x Sütun: {audit['total_rows']} x {audit['total_cols']}")
    print(f"Tekrarlayan satır: {audit['duplicate_rows']} | Tekrarlayan ID: {audit['duplicate_ids']}")
    print(f"TotalCharges gizli boşluk sayısı: {audit['blank_total_charges_count']} (tenure dağılımı: {audit['blank_total_charges_tenures']})")
    print(f"Churn dağılımı: {audit['churn_counts']} ({audit['churn_ratios_pct']})")
    print(f"Sözleşme Churn %: {contract_rates}")
    print(f"İnternet Churn %: {internet_rates}")
    print(f"Sayısal özet: {numeric_summary}")
    return {"audit": audit, "insights": eda_insights}


if __name__ == "__main__":
    run_stage1()
