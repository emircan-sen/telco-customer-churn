"""Master reproducible runner: executes Stages 1 -> 4 + Presentation + Notebook with random_state=42."""

from __future__ import annotations

import time

from src.stage1_eda import run_stage1
from src.stage2_experiments import run_stage2
from src.stage3_error_analysis import run_stage3
from src.stage4_feature_importance import run_stage4
from src.build_presentation import build_presentation
from src.build_notebook import build_notebook


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("IBM TELCO CUSTOMER CHURN — TAM TEKRARLANABİLİR PROJE BORU HATTI")
    print("=" * 72)

    run_stage1()
    run_stage2()
    run_stage3()
    run_stage4()
    build_presentation()
    build_notebook()

    elapsed = time.time() - t0
    print("\n" + "=" * 72)
    print(f"TÜM AŞAMALAR BAŞARIYLA TAMAMLANDI! (Toplam süre: {elapsed:.1f} sn)")
    print("Streamlit arayüzünü başlatmak için:")
    print("  streamlit run app/streamlit_app.py")
    print("=" * 72)


if __name__ == "__main__":
    main()
