"""Generate a clean, reproducible Jupyter notebook for live classroom code inspection."""

from __future__ import annotations

import json
from pathlib import Path
import nbformat as nbf

from src.config import PROJECT_ROOT


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# IBM Telco Customer Churn — Uçtan Uca Makine Öğrenmesi & Karar Destek Projesi\n\n"
        "**Ekip:** Emircan Şen, Muhammed Ali Avcı, Ali Dağ  \n"
        "**Veri Seti:** IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7.043 satır × 21 sütun)  \n"
        "**Tekrarlanabilirlik:** Tüm rastgele süreçler `RANDOM_STATE = 42` ile sabitlenmiştir ve tüm ön işleme/dengeleme adımları veri sızıntısını önlemek için `Pipeline` içerisindedir.\n\n"
        "### Notebook Akışı\n"
        "1. **Aşama 1:** Veri Künyesi, Temizleme (11 gizli boşluk) ve EDA Grafikleri\n"
        "2. **Aşama 2:** 30+ Kontrollü Deney (Gruplar A–E: Baseline, Hatalı Modeller, Dengesizlik Çözümleri, Öznitelik Mühendisliği, GridSearchCV & Eşik Optimizasyonu)\n"
        "3. **Aşama 3:** Detaylı Hata Analizi (Confusion Matrix, ROC/PR, False Negative & False Positive Müşterileri)\n"
        "4. **Aşama 4:** Öznitelik Önemi (Lojistik Regresyon Katsayıları, Ağaç Modelleri, Permütasyon Önemi)\n"
        "5. **Aşama 5:** Streamlit Karar Destek Arayüzü Başlatma Komutu"
    ))

    cells.append(nbf.v4.new_code_cell(
        "import sys\n"
        "from pathlib import Path\n"
        "import json\n"
        "import pandas as pd\n"
        "from IPython.display import Image, display\n\n"
        "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_STATE\n"
        "print(f'Proje dizini: {PROJECT_ROOT} | RANDOM_STATE = {RANDOM_STATE}')"
    ))

    cells.append(nbf.v4.new_markdown_cell("## Aşama 1: Veri Denetimi, Temizleme ve Keşifçi Veri Analizi (EDA)"))
    cells.append(nbf.v4.new_code_cell(
        "from src.stage1_eda import run_stage1\n"
        "s1 = run_stage1()\n"
        "pd.read_csv(REPORTS_DIR / 'stage1_column_summary.csv')"
    ))
    cells.append(nbf.v4.new_code_cell(
        "for fname in [\n"
        "    'fig01_target_distribution.png',\n"
        "    'fig02_contract_internet_churn.png',\n"
        "    'fig03_numeric_distributions.png',\n"
        "    'fig04_correlation_heatmap.png',\n"
        "]:\n"
        "    display(Image(filename=str(FIGURES_DIR / fname), width=880))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## Aşama 2: Kontrollü Deneyler (Gruplar A–E) — Kötü Sonuçlardan Şampiyon Modele\n"
        "- **Grup A:** Ham/Dengesiz 7 model → Accuracy Tuzağı\n"
        "- **Grup B:** Budanmamış Karar Ağacı Overfitting (%99+ eğitim vs ~%72 test) + Ölçeklemesiz LR/SVM/KNN hataları\n"
        "- **Grup C:** `class_weight='balanced'` vs `SMOTE` vs `RandomUnderSampler`\n"
        "- **Grup D:** 10 Domain Özniteliği + Zayıf Sütun Çıkarma\n"
        "- **Grup E:** 5-Katlı Stratified CV + `GridSearchCV` + Sızıntısız OOF Eşik (Threshold) Optimizasyonu"
    ))
    cells.append(nbf.v4.new_code_cell(
        "from src.stage2_experiments import run_stage2\n"
        "meta = run_stage2()\n"
        "exp_df = pd.read_csv(REPORTS_DIR / 'stage2_all_experiments.csv')\n"
        "exp_df[['Exp_ID', 'Grup', 'Model', 'Esik', 'Train_Acc', 'CV_AUC', 'Test_Acc', 'Test_Prec', 'Test_Rec', 'Test_F1', 'Test_AUC']]"
    ))
    cells.append(nbf.v4.new_code_cell(
        "for fname in [\n"
        "    'fig05_baseline_accuracy_trap.png',\n"
        "    'fig06_bad_vs_good_models.png',\n"
        "    'fig07_imbalance_methods.png',\n"
        "    'fig08_model_comparison_7models.png',\n"
        "    'fig09_threshold_optimization.png',\n"
        "    'fig10_iteration_progression_and_literature.png',\n"
        "]:\n"
        "    display(Image(filename=str(FIGURES_DIR / fname), width=900))"
    ))

    cells.append(nbf.v4.new_markdown_cell("## Aşama 3: Detaylı Hata Analizi (Yanlış Sonuçların İncelenmesi)"))
    cells.append(nbf.v4.new_code_cell(
        "from src.stage3_error_analysis import run_stage3\n"
        "err_sum = run_stage3()\n"
        "print('\\nKaçırılan Kayıplar (False Negative) — İlk 10 Müşteri:')\n"
        "display(pd.read_csv(REPORTS_DIR / 'stage3_fn_examples.csv').head(10))\n"
        "print('\\nYanlış Alarmlar (False Positive) — İlk 10 Müşteri:')\n"
        "display(pd.read_csv(REPORTS_DIR / 'stage3_fp_examples.csv').head(10))"
    ))
    cells.append(nbf.v4.new_code_cell(
        "for fname in [\n"
        "    'fig11_confusion_matrices.png',\n"
        "    'fig12_roc_and_pr_curves.png',\n"
        "    'fig13_error_analysis_profiles.png',\n"
        "]:\n"
        "    display(Image(filename=str(FIGURES_DIR / fname), width=900))"
    ))

    cells.append(nbf.v4.new_markdown_cell("## Aşama 4: Öznitelik Önemi (Müşteri Neden Gidiyor?)"))
    cells.append(nbf.v4.new_code_cell(
        "from src.stage4_feature_importance import run_stage4\n"
        "imp_sum = run_stage4()\n"
        "display(pd.read_csv(REPORTS_DIR / 'stage4_permutation_importance.csv').head(12))\n"
        "for fname in [\n"
        "    'fig14_lr_coefficients_direction.png',\n"
        "    'fig15_tree_and_permutation_importance.png',\n"
        "]:\n"
        "    display(Image(filename=str(FIGURES_DIR / fname), width=900))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## Aşama 5: Canlı Streamlit Karar Destek Arayüzü\n"
        "Terminalde proje kök dizinindeyken şu komutu çalıştırarak etkileşimli karar destek sistemini açabilirsiniz:\n\n"
        "```bash\n"
        "streamlit run app/streamlit_app.py\n"
        "```"
    ))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14",
        },
    }

    out_path = PROJECT_ROOT / "notebooks" / "telco_churn_full_walkthrough.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"=== JUPYTER NOTEBOOK OLUŞTURULDU: {out_path} ===")
    return out_path


if __name__ == "__main__":
    build_notebook()
