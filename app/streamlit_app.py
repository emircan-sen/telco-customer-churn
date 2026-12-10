"""Stage 5: Interactive Streamlit Decision Support System for IBM Telco Customer Churn."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, RISK_THRESHOLDS
from src.data_loader import clean_data

st.set_page_config(
    page_title="Telco Churn Karar Destek Sistemi",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom clean styling
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1B365D 0%, #2E86AB 100%);
        padding: 1.3rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.85rem; }
    .main-header p { color: #E2ECF5; margin: 0.35rem 0 0 0; font-size: 0.98rem; }
    .risk-card {
        padding: 1.1rem 1.3rem;
        border-radius: 10px;
        border-left: 6px solid;
        margin-bottom: 0.8rem;
    }
    .risk-low { background-color: #E8F8F5; border-color: #2A9D8F; color: #145A32; }
    .risk-med { background-color: #FEF5E7; border-color: #F4A261; color: #7E5109; }
    .risk-high { background-color: #FDEDEC; border-color: #E63946; color: #78281F; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    try:
        return {
            "Şampiyon Model": joblib.load(MODELS_DIR / "best_model_pipeline.joblib"),
            "Lojistik Regresyon (Tuned)": joblib.load(MODELS_DIR / "lr_tuned_pipeline.joblib"),
            "Rastgele Orman (Tuned)": joblib.load(MODELS_DIR / "rf_tuned_pipeline.joblib"),
            "XGBoost (Tuned)": joblib.load(MODELS_DIR / "xgb_tuned_pipeline.joblib"),
            "LightGBM (Tuned)": joblib.load(MODELS_DIR / "lgbm_tuned_pipeline.joblib"),
            "Karar Ağacı (Budanmış)": joblib.load(MODELS_DIR / "dt_pruned_pipeline.joblib"),
        }
    except Exception:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.tree import DecisionTreeClassifier
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier
        from src.config import RANDOM_STATE
        from src.data_loader import TelcoFeatureEngineer, build_preprocessor, get_train_test_data

        X_train, _, y_train, _, _, _ = get_train_test_data()
        scale_pos_w = float((y_train == 0).sum() / (y_train == 1).sum())
        with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
            bp = json.load(f)["best_params"]

        def _fit(est, add_fe=True, drop_w=True):
            fe = TelcoFeatureEngineer(add_features=add_fe, drop_weak=drop_w)
            prep = build_preprocessor(fe.transform(X_train.head(20)), scale_numeric=True)
            return Pipeline([("fe", fe), ("prep", prep), ("model", est)]).fit(X_train, y_train)

        lr_m = _fit(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE, **bp["E1_LR_Tuned"]))
        rf_m = _fit(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1, **bp["E2_RF_Tuned"]))
        xgb_m = _fit(XGBClassifier(scale_pos_weight=scale_pos_w, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1, **bp["E3_XGB_Tuned"]))
        lgbm_m = _fit(LGBMClassifier(class_weight="balanced", subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1, n_jobs=1, **bp["E4_LGBM_Tuned"]))
        dt_m = _fit(DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_STATE), add_fe=False, drop_w=False)

        return {
            "Şampiyon Model": xgb_m,
            "Lojistik Regresyon (Tuned)": lr_m,
            "Rastgele Orman (Tuned)": rf_m,
            "XGBoost (Tuned)": xgb_m,
            "LightGBM (Tuned)": lgbm_m,
            "Karar Ağacı (Budanmış)": dt_m,
        }


@st.cache_data
def load_reports():
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    exp_df = pd.read_csv(REPORTS_DIR / "stage2_all_experiments.csv")
    seven_df = pd.read_csv(REPORTS_DIR / "stage2_7models_summary.csv")
    preds_df = pd.read_csv(REPORTS_DIR / "stage2_test_predictions.csv")
    perm_df = pd.read_csv(REPORTS_DIR / "stage4_permutation_importance.csv")
    lr_coef_df = pd.read_csv(REPORTS_DIR / "stage4_lr_coefficients.csv")
    fn_df = pd.read_csv(REPORTS_DIR / "stage3_fn_examples.csv")
    fp_df = pd.read_csv(REPORTS_DIR / "stage3_fp_examples.csv")
    with open(REPORTS_DIR / "stage3_error_summary.json", "r", encoding="utf-8") as f:
        err_sum = json.load(f)
    return meta, exp_df, seven_df, preds_df, perm_df, lr_coef_df, fn_df, fp_df, err_sum


def classify_risk_tier(prob: float) -> tuple[str, str, str]:
    if prob < RISK_THRESHOLDS["low_max"]:
        return "Düşük Risk (%0–30)", "risk-low", "🟢"
    if prob < RISK_THRESHOLDS["medium_max"]:
        return "Orta Risk (%30–70)", "risk-med", "🟡"
    return "Yüksek Risk (%70+)", "risk-high", "🔴"


def build_recommendations(row: dict, prob: float) -> list[str]:
    recs = []
    if row["Contract"] == "Month-to-month":
        recs.append("📄 **Sözleşme Geçişi:** Aylık sözleşme en güçlü kayıp tetikleyicisidir. 12 aylık taahhütte %10–15 indirim teklif edin.")
    if row["InternetService"] == "Fiber optic" and row["TechSupport"] != "Yes":
        recs.append("🛠️ **Fiber Destek Paketi:** Fiber optik abonelerinde teknik destek eksikliği yüksek kayıp yaratıyor. 3 ay ücretsiz Teknik Destek tanımlayın.")
    if row["OnlineSecurity"] != "Yes" and row["InternetService"] != "No":
        recs.append("🛡️ **Güvenlik Eklentisi:** OnlineSecurity paketine sahip müşteriler anlamlı biçimde daha uzun kalıyor; çapraz satış paketi sunun.")
    if row["PaymentMethod"] == "Electronic check":
        recs.append("💳 **Otomatik Ödeme Teşviki:** Elektronik çek kullanıcılarında churn oranı ~%45. Otomatik ödeme talimatına tek seferlik fatura indirimi verin.")
    if row["tenure"] <= 12:
        recs.append("🌱 **İlk Yıl Hoş Geldin Programı:** İlk 12 ay kritik ayrılma dönemidir; proaktif müşteri temsilcisi araması planlayın.")
    if row["MonthlyCharges"] >= 80:
        recs.append("💰 **Tarife Optimizasyonu:** Yüksek aylık fatura ($80+) fiyat hassasiyeti yaratıyor; sadakat/paket indirimi değerlendirin.")
    if not recs:
        if prob < 0.30:
            recs.append("✅ **Sadakat Koruma:** Müşteri düşük risk profilinde; standart memnuniyet anketi ve sadakat puanı yeterlidir.")
        else:
            recs.append("📞 **Proaktif İletişim:** Müşteri memnuniyeti kontrol araması ve kişiselleştirilmiş paket gözden geçirmesi önerilir.")
    return recs


# Check artifacts exist
if not (MODELS_DIR / "best_model_pipeline.joblib").exists():
    st.error("Model dosyaları bulunamadı. Lütfen önce proje kök dizininde `python run_all.py` komutunu çalıştırın.")
    st.stop()

models = load_models()
meta, exp_df, seven_df, preds_df, perm_df, lr_coef_df, fn_df, fp_df, err_sum = load_reports()

# Header
champ_name = meta["champion_model_name"]
opt_t = meta["optimal_f1_threshold"]
champ_m = meta["champion_test_metrics_opt"]

st.markdown(
    f"""
    <div class="main-header">
        <h1>📡 IBM Telco Müşteri Kayıp (Churn) Tahmini — Karar Destek Sistemi</h1>
        <p>Şampiyon Model: <b>{champ_name}</b> | Optimize Eşik: <b>{opt_t:.2f}</b> |
        Bağımsız Test ROC-AUC: <b>{champ_m['ROC_AUC']:.4f}</b> | Recall: <b>%{champ_m['Recall']*100:.1f}</b> | F1: <b>%{champ_m['F1']*100:.1f}</b> |
        Ekip: Emircan Şen, Muhammed Ali Avcı, Ali Dağ</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar settings
with st.sidebar:
    st.header("⚙️ Model & Eşik Ayarları")
    selected_model_label = st.selectbox(
        "Tahmin Modeli Seçin",
        options=list(models.keys()),
        index=0,
        help="Varsayılan olarak 5-Katlı Stratified CV ile seçilen Şampiyon Model kullanılır.",
    )
    active_model = models[selected_model_label]

    decision_threshold = st.slider(
        "Karar Eşiği (Decision Threshold)",
        min_value=0.15,
        max_value=0.80,
        value=float(opt_t),
        step=0.01,
        help="Düşük eşik daha fazla kayıp müşteriyi yakalar (yüksek Recall), yüksek eşik yanlış alarmları azaltır.",
    )
    st.caption(f"Önerilen CV F1 Eşiği: **{opt_t:.2f}** | Yüksek Recall Eşiği: **{meta['high_recall_threshold']:.2f}**")

    st.divider()
    st.subheader("📊 Veri Seti Özeti")
    st.metric("Toplam Müşteri", "7,043")
    st.metric("Eğitim+CV / Test", f"{meta['train_size']:,} / {meta['test_size']:,}")
    st.metric("Toplam Kontrollü Deney", f"{meta['total_experiments']}")
    st.metric("Sabit Tohum (random_state)", f"{meta['random_state']}")

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Tekil Müşteri Tahmini",
    "📊 Risk Segmentasyonu & Toplu Tahmin",
    "🧪 Model Kıyaslama & Deneyler",
    "🔍 Öznitelik Önemi & Hata Analizi",
])

# ==============================================================================
# TAB 1: SINGLE CUSTOMER LIVE PREDICTION
# ==============================================================================
with tab1:
    st.subheader("Tekil Müşteri Kayıp Olasılığı Hesaplama")
    col_form, col_result = st.columns([1.15, 1.0], gap="large")

    with col_form:
        # Quick demo preset buttons
        st.caption("Hızlı Test Profilleri:")
        p1, p2, p3 = st.columns(3)
        preset = st.session_state.get("preset", "custom")
        if p1.button("🔴 Yüksek Riskli Profil", width="stretch"):
            st.session_state["preset"] = "high"
        if p2.button("🟡 Orta Riskli Profil", width="stretch"):
            st.session_state["preset"] = "medium"
        if p3.button("🟢 Sadık Müşteri Profili", width="stretch"):
            st.session_state["preset"] = "low"

        preset = st.session_state.get("preset", "high")
        defaults = {
            "high": dict(tenure=3, monthly=94.5, contract="Month-to-month", internet="Fiber optic",
                         payment="Electronic check", sec="No", tech="No", paperless="Yes", senior=1,
                         partner="No", dep="No", tv="Yes", movies="Yes", lines="Yes", backup="No", dev="No"),
            "medium": dict(tenure=16, monthly=70.0, contract="Month-to-month", internet="DSL",
                           payment="Mailed check", sec="No", tech="Yes", paperless="Yes", senior=0,
                           partner="Yes", dep="No", tv="No", movies="Yes", lines="No", backup="Yes", dev="No"),
            "low": dict(tenure=58, monthly=55.0, contract="Two year", internet="DSL",
                        payment="Credit card (automatic)", sec="Yes", tech="Yes", paperless="No", senior=0,
                        partner="Yes", dep="Yes", tv="No", movies="No", lines="No", backup="Yes", dev="Yes"),
        }[preset]

        c1, c2, c3 = st.columns(3)
        tenure = c1.slider("Abonelik Süresi (Ay)", 0, 72, defaults["tenure"])
        monthly_charges = c2.number_input("Aylık Ücret ($)", 18.0, 130.0, float(defaults["monthly"]), step=1.0)
        total_charges = c3.number_input(
            "Toplam Ücret ($)",
            0.0, 10000.0,
            float(round(tenure * monthly_charges, 2)),
            step=10.0,
        )

        c4, c5, c6 = st.columns(3)
        contract_opts = ["Month-to-month", "One year", "Two year"]
        contract = c4.selectbox("Sözleşme Türü", contract_opts, index=contract_opts.index(defaults["contract"]))

        internet_opts = ["Fiber optic", "DSL", "No"]
        internet = c5.selectbox("İnternet Hizmeti", internet_opts, index=internet_opts.index(defaults["internet"]))

        pay_opts = [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ]
        payment = c6.selectbox("Ödeme Yöntemi", pay_opts, index=pay_opts.index(defaults["payment"]))

        c7, c8, c9 = st.columns(3)
        yn_net = ["No", "Yes"] if internet != "No" else ["No internet service"]
        online_sec = c7.selectbox("Online Güvenlik", yn_net, index=yn_net.index(defaults["sec"]) if defaults["sec"] in yn_net else 0)
        tech_sup = c8.selectbox("Teknik Destek", yn_net, index=yn_net.index(defaults["tech"]) if defaults["tech"] in yn_net else 0)
        paperless = c9.selectbox("Kağıtsız Fatura", ["Yes", "No"], index=0 if defaults["paperless"] == "Yes" else 1)

        with st.expander("Diğer Demografik ve Hizmet Bilgileri", expanded=False):
            e1, e2, e3 = st.columns(3)
            gender = e1.selectbox("Cinsiyet", ["Female", "Male"])
            senior = e2.selectbox("Yaşlı Müşteri (65+)", [0, 1], index=defaults["senior"], format_func=lambda x: "Evet" if x == 1 else "Hayır")
            partner = e3.selectbox("Partner", ["Yes", "No"], index=0 if defaults["partner"] == "Yes" else 1)

            e4, e5, e6 = st.columns(3)
            dependents = e4.selectbox("Bakmakla Yükümlü", ["Yes", "No"], index=0 if defaults["dep"] == "Yes" else 1)
            phone = e5.selectbox("Telefon Hizmeti", ["Yes", "No"])
            ml_opts = ["No", "Yes"] if phone == "Yes" else ["No phone service"]
            multi_lines = e6.selectbox("Çoklu Hat", ml_opts, index=ml_opts.index(defaults["lines"]) if defaults["lines"] in ml_opts else 0)

            e7, e8, e9 = st.columns(3)
            online_backup = e7.selectbox("Online Yedekleme", yn_net, index=yn_net.index(defaults["backup"]) if defaults["backup"] in yn_net else 0)
            device_prot = e8.selectbox("Cihaz Koruma", yn_net, index=yn_net.index(defaults["dev"]) if defaults["dev"] in yn_net else 0)
            stream_tv = e9.selectbox("Streaming TV", yn_net, index=yn_net.index(defaults["tv"]) if defaults["tv"] in yn_net else 0)
            stream_movies = st.selectbox("Streaming Movies", yn_net, index=yn_net.index(defaults["movies"]) if defaults["movies"] in yn_net else 0)

    customer_record = {
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone,
        "MultipleLines": multi_lines,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_prot,
        "TechSupport": tech_sup,
        "StreamingTV": stream_tv,
        "StreamingMovies": stream_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }
    input_df = pd.DataFrame([customer_record])
    prob = float(active_model.predict_proba(input_df)[0, 1])
    pred_label = "AYRILIR (CHURN)" if prob >= decision_threshold else "KALIR (NO CHURN)"
    risk_label, risk_css, risk_icon = classify_risk_tier(prob)

    with col_result:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 42, "color": "#1B365D"}},
            title={"text": f"Kayıp Olasılığı ({selected_model_label})", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#1B365D", "thickness": 0.28},
                "steps": [
                    {"range": [0, 30], "color": "#D4EFDF"},
                    {"range": [30, 70], "color": "#FCF3CF"},
                    {"range": [70, 100], "color": "#FADBD8"},
                ],
                "threshold": {
                    "line": {"color": "#E63946", "width": 4},
                    "thickness": 0.85,
                    "value": decision_threshold * 100,
                },
            },
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=38, r=38, t=45, b=10))
        st.plotly_chart(fig_gauge, width="stretch")

        st.markdown(
            f"""
            <div class="risk-card {risk_css}">
                <b>{risk_icon} Risk Segmenti:</b> {risk_label}<br>
                <b>Model Kararı (Eşik = %{decision_threshold*100:.0f}):</b> {pred_label}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Multi-model consensus comparison for this exact customer
        st.markdown("**Diğer Modellerin Aynı Müşteri İçin Tahmini:**")
        comp_probs = []
        for m_label, m_pipe in models.items():
            p_m = float(m_pipe.predict_proba(input_df)[0, 1])
            comp_probs.append({"Model": m_label, "Kayıp Olasılığı (%)": round(p_m * 100, 1)})
        st.dataframe(pd.DataFrame(comp_probs), hide_index=True, width="stretch")

        st.markdown("**🎯 Önerilen Müşteri Elde Tutma (Retention) Aksiyonları:**")
        for rec in build_recommendations(customer_record, prob):
            st.markdown(f"- {rec}")

# ==============================================================================
# TAB 2: RISK SEGMENTATION & BATCH SCORING
# ==============================================================================
with tab2:
    st.subheader("Müşteri Risk Segmentasyonu: Düşük (%0–30) / Orta (%30–70) / Yüksek (%70+)")
    st.caption("Bağımsız %20 Test Seti (n=1.409) üzerinde Şampiyon Model olasılıklarının risk gruplarına dağılımı ve gerçek churn oranları:")

    seg_df = preds_df.copy()
    seg_df["Risk_Grubu"] = pd.cut(
        seg_df["Prob_Champion"],
        bins=[-0.01, 0.30, 0.70, 1.01],
        labels=["Düşük Risk (%0–30)", "Orta Risk (%30–70)", "Yüksek Risk (%70+)"],
    )

    tier_stats = seg_df.groupby("Risk_Grubu", observed=False).agg(
        Musteri_Sayisi=("customerID", "count"),
        Gercek_Churn_Sayisi=("Churn_True", "sum"),
        Gercek_Churn_Orani=("Churn_True", lambda s: round(s.mean() * 100, 1)),
        Ort_Aylik_Ucret=("MonthlyCharges", lambda s: round(s.mean(), 2)),
    ).reset_index()
    tier_stats["Portfoy_Payi_%"] = (tier_stats["Musteri_Sayisi"] / len(seg_df) * 100).round(1)

    m1, m2, m3 = st.columns(3)
    for col_m, idx, icon in zip((m1, m2, m3), [0, 1, 2], ["🟢", "🟡", "🔴"]):
        row_t = tier_stats.iloc[idx]
        col_m.metric(
            f"{icon} {row_t['Risk_Grubu']}",
            f"{int(row_t['Musteri_Sayisi']):,} Müşteri (%{row_t['Portfoy_Payi_%']:.1f})",
            delta=f"Gerçek Churn: %{row_t['Gercek_Churn_Orani']:.1f}",
            delta_color="inverse" if idx == 2 else "off",
        )

    c_l, c_r = st.columns(2)
    with c_l:
        fig_pie = px.pie(
            tier_stats,
            names="Risk_Grubu",
            values="Musteri_Sayisi",
            hole=0.45,
            color="Risk_Grubu",
            color_discrete_map={
                "Düşük Risk (%0–30)": "#2A9D8F",
                "Orta Risk (%30–70)": "#F4A261",
                "Yüksek Risk (%70+)": "#E63946",
            },
            title="Risk Segmentlerine Göre Müşteri Dağılımı",
        )
        st.plotly_chart(fig_pie, width="stretch")

    with c_r:
        fig_bar = px.bar(
            tier_stats,
            x="Risk_Grubu",
            y="Gercek_Churn_Orani",
            text="Gercek_Churn_Orani",
            color="Risk_Grubu",
            color_discrete_map={
                "Düşük Risk (%0–30)": "#2A9D8F",
                "Orta Risk (%30–70)": "#F4A261",
                "Yüksek Risk (%70+)": "#E63946",
            },
            title="Segmentlere Göre Gerçekleşen Churn Oranı (%) — Kalibrasyon Kanıtı",
            labels={"Gercek_Churn_Orani": "Gerçek Churn Oranı (%)", "Risk_Grubu": ""},
        )
        fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_bar.update_layout(showlegend=False, yaxis_range=[0, 100])
        st.plotly_chart(fig_bar, width="stretch")

    st.markdown("#### 🔴 Acil Müdahale Gerektiren En Yüksek Riskli Müşteriler (İlk 25)")
    high_risk_view = (
        seg_df[seg_df["Risk_Grubu"] == "Yüksek Risk (%70+)"]
        .sort_values("Prob_Champion", ascending=False)[
            ["customerID", "tenure", "Contract", "InternetService", "PaymentMethod", "MonthlyCharges", "Prob_Champion", "Churn_True"]
        ]
        .head(25)
        .rename(columns={"Prob_Champion": "Tahmini_Kayıp_Olasılığı", "Churn_True": "Gerçek_Churn"})
    )
    high_risk_view["Tahmini_Kayıp_Olasılığı"] = (high_risk_view["Tahmini_Kayıp_Olasılığı"] * 100).round(1).astype(str) + "%"
    st.dataframe(high_risk_view, hide_index=True, width="stretch")

    st.divider()
    st.markdown("#### 📂 Toplu Müşteri CSV Skorlama (Opsiyonel)")
    uploaded = st.file_uploader("IBM Telco formatında CSV yükleyerek tüm müşterileri anlık skorlayın:", type=["csv"])
    if uploaded is not None:
        raw_up = pd.read_csv(uploaded)
        cleaned_up = clean_data(raw_up, keep_customer_id=True)
        feature_cols = [c for c in cleaned_up.columns if c not in ("customerID", "Churn")]
        probs_up = active_model.predict_proba(cleaned_up[feature_cols])[:, 1]
        out_up = raw_up.copy()
        out_up["Churn_Probability"] = np.round(probs_up, 4)
        out_up["Risk_Tier"] = [classify_risk_tier(p)[0] for p in probs_up]
        st.success(f"{len(out_up):,} müşteri başarıyla skorlandı!")
        st.dataframe(out_up.head(20), width="stretch")
        st.download_button(
            "⬇️ Skorlanmış CSV İndir",
            data=out_up.to_csv(index=False).encode("utf-8-sig"),
            file_name="telco_churn_scored.csv",
            mime="text/csv",
        )

# ==============================================================================
# TAB 3: MODEL COMPARISON & 28+ CONTROLLED EXPERIMENTS
# ==============================================================================
with tab3:
    st.subheader("7 Model Kıyaslaması & 28+ Kontrollü Deney Tablosu (Gruplar A–E)")

    st.markdown("##### 🏆 Genişletilmiş 7 Model Havuzu — Bağımsız Test Seti Özeti")
    display_7 = seven_df[["Model_Etiket", "CV_AUC", "Test_AUC", "Test_Rec", "Test_Prec", "Test_F1", "Test_Acc"]].copy()
    display_7.columns = ["Model", "CV ROC-AUC", "Test ROC-AUC", "Test Recall", "Test Precision", "Test F1", "Test Accuracy"]
    st.dataframe(
        display_7.sort_values("Test ROC-AUC", ascending=False).style.format({
            "CV ROC-AUC": "{:.4f}", "Test ROC-AUC": "{:.4f}", "Test Recall": "{:.2%}",
            "Test Precision": "{:.2%}", "Test F1": "{:.2%}", "Test Accuracy": "{:.2%}",
        }),
        hide_index=True,
        width="stretch",
    )

    st.markdown("##### 🧪 Tüm Kontrollü Deneyler (Kötü Denemeler Dahil)")
    groups = ["Tümü"] + sorted(exp_df["Grup"].unique().tolist())
    sel_grp = st.selectbox("Deney Grubuna Göre Filtrele", groups)
    filt_df = exp_df if sel_grp == "Tümü" else exp_df[exp_df["Grup"] == sel_grp]
    st.dataframe(filt_df, hide_index=True, width="stretch")

    st.markdown("##### 📈 Temel Deney Grafikleri (Kod Çıktıları)")
    g1, g2 = st.columns(2)
    with g1:
        st.image(str(FIGURES_DIR / "fig05_baseline_accuracy_trap.png"), caption="Deney A: Accuracy Tuzağı")
        st.image(str(FIGURES_DIR / "fig07_imbalance_methods.png"), caption="Deney C: Dengesizlik Yöntemleri")
        st.image(str(FIGURES_DIR / "fig09_threshold_optimization.png"), caption="Deney E: Eşik Optimizasyonu")
    with g2:
        st.image(str(FIGURES_DIR / "fig06_bad_vs_good_models.png"), caption="Deney B: Overfitting & Ölçekleme Hataları")
        st.image(str(FIGURES_DIR / "fig08_model_comparison_7models.png"), caption="7 Model Bağımsız Test Kıyaslaması")
        st.image(str(FIGURES_DIR / "fig10_iteration_progression_and_literature.png"), caption="İteratif Gelişim & Literatür Kıyaslaması")

# ==============================================================================
# TAB 4: FEATURE IMPORTANCE & ERROR ANALYSIS
# ==============================================================================
with tab4:
    st.subheader("Öznitelik Önemi (Müşteri Neden Gidiyor?) ve Yanlış Tahmin Analizi")

    fi1, fi2 = st.columns(2)
    with fi1:
        top_p = perm_df.head(12).iloc[::-1]
        fig_perm = px.bar(
            top_p,
            x="Importance_Mean",
            y="Feature_TR",
            orientation="h",
            error_x="Importance_Std",
            color="Importance_Mean",
            color_continuous_scale="Blues",
            title=f"Permütasyon Önemi — {champ_name} (Test ROC-AUC Düşüşü)",
            labels={"Importance_Mean": "ROC-AUC Düşüşü", "Feature_TR": ""},
        )
        fig_perm.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_perm, width="stretch")

    with fi2:
        top_pos = lr_coef_df.head(8)
        top_neg = lr_coef_df.tail(8)
        div_lr = pd.concat([top_pos, top_neg]).sort_values("Coefficient", ascending=True)
        div_lr["Etki"] = np.where(div_lr["Coefficient"] > 0, "Kayıp Artırıcı (+)", "Elde Tutucu (-)")
        fig_lr = px.bar(
            div_lr,
            x="Coefficient",
            y="Feature",
            orientation="h",
            color="Etki",
            color_discrete_map={"Kayıp Artırıcı (+)": "#E63946", "Elde Tutucu (-)": "#2A9D8F"},
            title="Lojistik Regresyon Katsayıları (Yön ve Etki)",
            labels={"Coefficient": "Katsayı (Log-Odds)", "Feature": ""},
        )
        st.plotly_chart(fig_lr, width="stretch")

    st.divider()
    st.markdown("#### 🔎 Detaylı Hata Analizi (Confusion Matrix, ROC/PR ve Yanlış Tahminler)")
    e1, e2 = st.columns(2)
    with e1:
        st.image(str(FIGURES_DIR / "fig11_confusion_matrices.png"), caption="Karmaşıklık Matrisi (Varsayılan vs Optimize Eşik)")
    with e2:
        st.image(str(FIGURES_DIR / "fig12_roc_and_pr_curves.png"), caption="7 Model ROC-AUC ve Precision-Recall Eğrileri")

    st.image(str(FIGURES_DIR / "fig13_error_analysis_profiles.png"), caption="Yanlış Tahminlerin Kök Neden Profili (TN, TP, FN, FP)")

    t_fn, t_fp = st.columns(2)
    with t_fn:
        st.markdown("**❌ Kaçırılan Kayıplar (False Negative — İlk 10 Örnek)**")
        st.caption("Gerçekte ayrıldığı halde modelin düşük olasılık verdiği müşteriler (genellikle uzun süreli veya uzun kontratlı beklenmedik kayıplar):")
        st.dataframe(fn_df.head(10), hide_index=True, width="stretch")
    with t_fp:
        st.markdown("**⚠️ Yanlış Alarmlar (False Positive — İlk 10 Örnek)**")
        st.caption("Henüz ayrılmamış ama profili ayrılanlarla birebir örtüşen yüksek riskli adaylar:")
        st.dataframe(fp_df.head(10), hide_index=True, width="stretch")
