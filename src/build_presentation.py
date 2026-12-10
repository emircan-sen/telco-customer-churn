"""Stage 6: Generate a polished 16-slide Widescreen (16:9) PowerPoint deck with real results & figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.config import FIGURES_DIR, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR

# Theme colors (matching our matplotlib palette)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
OCEAN = RGBColor(0x2E, 0x86, 0xAB)
CORAL = RGBColor(0xE6, 0x39, 0x46)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
AMBER = RGBColor(0xE7, 0x6F, 0x51)
DARK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5A, 0x67, 0x72)
LIGHT_BG = RGBColor(0xF4, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER_GRAY = RGBColor(0xD5, 0xDD, 0xE5)
SOFT_RED = RGBColor(0xFD, 0xED, 0xEC)
SOFT_TEAL = RGBColor(0xE8, 0xF8, 0xF5)
SOFT_BLUE = RGBColor(0xEB, 0xF5, 0xFB)

FONT_NAME = "Calibri"


def _add_slide_chrome(prs: Presentation, title: str, subtitle: str, slide_num: int, total_slides: int = 16):
    """Create a blank widescreen slide with consistent header bar and footer."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Subtle background
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = WHITE

    # Header bar
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = NAVY
    hdr.line.fill.background()

    # Accent thin stripe under header
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.06))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = OCEAN
    stripe.line.fill.background()

    # Title text
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.10), Inches(11.8), Inches(0.48))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_NAME
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Subtitle text
    tb2 = slide.shapes.add_textbox(Inches(0.45), Inches(0.56), Inches(11.8), Inches(0.32))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    tf2.margin_left = tf2.margin_top = tf2.margin_right = tf2.margin_bottom = 0
    p2 = tf2.paragraphs[0]
    p2.text = subtitle
    p2.font.name = FONT_NAME
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = RGBColor(0xD6, 0xE6, 0xF5)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.16), Inches(10.5), Inches(0.26))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = ftf.margin_right = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fp.text = "IBM Telco Customer Churn Tahmini  |  Emircan Şen • Muhammed Ali Avcı • Ali Dağ  |  random_state = 42"
    fp.font.name = FONT_NAME
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED

    # Slide number
    sn = slide.shapes.add_textbox(Inches(12.1), Inches(7.16), Inches(0.8), Inches(0.26))
    snf = sn.text_frame
    snf.margin_left = snf.margin_top = snf.margin_right = snf.margin_bottom = 0
    sp = snf.paragraphs[0]
    sp.alignment = PP_ALIGN.RIGHT
    sp.text = f"{slide_num} / {total_slides}"
    sp.font.name = FONT_NAME
    sp.font.size = Pt(9.5)
    sp.font.bold = True
    sp.font.color.rgb = NAVY

    return slide


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: List[str],
    bg_color: RGBColor = LIGHT_BG,
    accent_color: RGBColor = NAVY,
    font_size: float = 11.5,
):
    """Add a crisp styled info card with a left/top accent and bullet items."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.06), Inches(0.08), Inches(height - 0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_color
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.10), Inches(width - 0.28), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT_NAME
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = accent_color
    p0.space_after = Pt(5)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = FONT_NAME
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK
        p.space_after = Pt(3.5)


def _add_kpi_box(slide, left: float, top: float, width: float, height: float, value: str, label: str, accent: RGBColor = NAVY):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_BG
    box.line.color.rgb = accent
    box.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.08), Inches(top + 0.08), Inches(width - 0.16), Inches(height - 0.14))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = value
    p1.font.name = FONT_NAME
    p1.font.size = Pt(21)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.text = label
    p2.font.name = FONT_NAME
    p2.font.size = Pt(10)
    p2.font.color.rgb = MUTED


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    """Insert an image scaled proportionally to fit inside (max_w, max_h) centered."""
    from PIL import Image as PILImage

    with PILImage.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = max_w / max_h
    if aspect > box_aspect:
        w = max_w
        h = max_w / aspect
        x = left
        y = top + (max_h - h) / 2
    else:
        h = max_h
        w = max_h * aspect
        x = left + (max_w - w) / 2
        y = top
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: List[str],
    rows: List[List[str]],
    col_widths: Optional[List[float]] = None,
    font_size: float = 10.0,
    highlight_row_idx: Optional[int] = None,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table

    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)

    # Header row
    for j, h_text in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.font.name = FONT_NAME
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    # Data rows
    for i, r_vals in enumerate(rows):
        is_hl = highlight_row_idx is not None and i == highlight_row_idx
        row_bg = SOFT_TEAL if is_hl else (WHITE if i % 2 == 0 else LIGHT_BG)
        for j, val in enumerate(r_vals):
            cell = table.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = FONT_NAME
            p.font.size = Pt(font_size)
            p.font.bold = is_hl or (j == 0)
            p.font.color.rgb = NAVY if is_hl else DARK
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT


def build_presentation() -> Path:
    """Build the 16-slide PowerPoint deck directly from saved experiment outputs."""
    with open(REPORTS_DIR / "stage1_audit.json", "r", encoding="utf-8") as f:
        s1_audit = json.load(f)
    with open(REPORTS_DIR / "stage1_eda_insights.json", "r", encoding="utf-8") as f:
        s1_eda = json.load(f)
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(REPORTS_DIR / "stage3_error_summary.json", "r", encoding="utf-8") as f:
        err_sum = json.load(f)
    with open(REPORTS_DIR / "stage4_importance_summary.json", "r", encoding="utf-8") as f:
        imp_sum = json.load(f)

    exp_df = pd.read_csv(REPORTS_DIR / "stage2_all_experiments.csv")
    seven_df = pd.read_csv(REPORTS_DIR / "stage2_7models_summary.csv").sort_values("Test_AUC", ascending=False).reset_index(drop=True)
    fn_df = pd.read_csv(REPORTS_DIR / "stage3_fn_examples.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    champ_name = meta["champion_model_name"]
    opt_t = meta["optimal_f1_threshold"]
    cm = meta["champion_test_metrics_opt"]
    cm05 = meta["champion_test_metrics_050"]
    total_exps = meta["total_experiments"]

    # =========================================================================
    # SLIDE 1: COVER
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.75), Inches(13.333), Inches(0.10))
    accent_band.fill.solid()
    accent_band.fill.fore_color.rgb = CORAL
    accent_band.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.15), Inches(11.6), Inches(1.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "IBM TELCO MÜŞTERİ KAYIP (CHURN) TAHMİNİ"
    p.font.name = FONT_NAME
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Kontrollü Makine Öğrenmesi Deneyleri, Hata Analizi ve Etkileşimli Karar Destek Sistemi"
    p2.font.name = FONT_NAME
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(0xA8, 0xD5, 0xE5)
    p2.space_before = Pt(12)

    # Cover highlights strip
    kpis_cover = [
        ("7.043 × 21", "IBM Telco Veri Seti"),
        ("7 Model", "Genişletilmiş Model Havuzu"),
        (f"{total_exps} Deney", "Kötü → İyi Kontrollü Deney"),
        (f"%{cm['Recall']*100:.1f} / {cm['ROC_AUC']:.3f}", "Final Test Recall / ROC-AUC"),
    ]
    for idx, (val, lbl) in enumerate(kpis_cover):
        bx = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85 + idx * 2.95), Inches(3.55), Inches(2.7), Inches(1.35))
        bx.adjustments[0] = 0.08
        bx.fill.solid()
        bx.fill.fore_color.rgb = RGBColor(0x24, 0x45, 0x73)
        bx.line.color.rgb = OCEAN
        bx.line.width = Pt(1.2)
        bt = bx.text_frame
        bt.word_wrap = True
        bt.vertical_anchor = MSO_ANCHOR.MIDDLE
        bp1 = bt.paragraphs[0]
        bp1.alignment = PP_ALIGN.CENTER
        bp1.text = val
        bp1.font.name = FONT_NAME
        bp1.font.size = Pt(22)
        bp1.font.bold = True
        bp1.font.color.rgb = WHITE
        bp2 = bt.add_paragraph()
        bp2.alignment = PP_ALIGN.CENTER
        bp2.text = lbl
        bp2.font.name = FONT_NAME
        bp2.font.size = Pt(11)
        bp2.font.color.rgb = RGBColor(0xD6, 0xE6, 0xF5)

    team_tb = s1.shapes.add_textbox(Inches(0.85), Inches(6.05), Inches(11.6), Inches(1.0))
    ttf = team_tb.text_frame
    tp = ttf.paragraphs[0]
    tp.text = "Proje Ekibi:  Emircan Şen   •   Muhammed Ali Avcı   •   Ali Dağ"
    tp.font.name = FONT_NAME
    tp.font.size = Pt(15)
    tp.font.bold = True
    tp.font.color.rgb = WHITE
    tp2 = ttf.add_paragraph()
    tp2.text = "Tam Tekrarlanabilir Python Pipeline (random_state=42)  +  Canlı Streamlit Karar Destek Arayüzü"
    tp2.font.name = FONT_NAME
    tp2.font.size = Pt(11.5)
    tp2.font.color.rgb = RGBColor(0xBD, 0xD3, 0xE8)
    tp2.space_before = Pt(4)

    # =========================================================================
    # SLIDE 2: PROBLEM DEFINITION & BUSINESS VALUE
    # =========================================================================
    s2 = _add_slide_chrome(prs, "1. Problem Tanımı ve İş Değeri", "Telekomünikasyon sektöründe proaktif müşteri kayıp (churn) tahmini neden kritik?", 2)
    _add_card(s2, 0.45, 1.25, 6.0, 2.65, "İş Problemi & Maliyet Gerçeği", [
        "Telekom sektöründe yeni müşteri kazanmak, mevcut müşteriyi elde tutmaktan 5–7 kat daha maliyetlidir.",
        "IBM Telco veri setinde müşterilerin %26,54'ü (1.869 kişi) hizmeti terk etmektedir.",
        "Gidecek müşteriyi önceden tespit edememek (False Negative) doğrudan yıllık gelir kaybı demektir.",
        "Amaç: Yalnızca yüksek doğruluk değil, ayrılacak müşteriyi yüksek Recall ile yakalayıp aksiyon almak.",
    ], bg_color=SOFT_BLUE, accent_color=NAVY)
    _add_card(s2, 6.85, 1.25, 6.0, 2.65, "Proje Kapsamı ve Bilimsel Yaklaşım", [
        "Önerideki 3 ana model (LR, Karar Ağacı, Rastgele Orman) + 4 güçlü model (XGBoost, LightGBM, SVM, KNN) = 7 Model.",
        f"Tek çalıştırma yerine {total_exps} kontrollü deney: Kötü/ham uygulamalar gizlenmeden şeffafça raporlandı.",
        "Veri sızıntısını önleyen tam Pipeline + 5-Katlı Stratified CV + Bağımsız %20 Test Seti.",
        "Çıktı: Tekrarlanabilir kod + Düşük / Orta / Yüksek risk segmentli Streamlit Karar Destek Arayüzü.",
    ], bg_color=SOFT_TEAL, accent_color=TEAL)

    # 3 Risk Tier boxes at bottom
    tiers = [
        ("🟢 Düşük Risk (%0–30)", "Sadık ve dengeli profil. Standart memnuniyet takibi, düşük maliyetli sadakat programları.", TEAL, SOFT_TEAL),
        ("🟡 Orta Risk (%30–70)", "Risk sinyali taşıyan grup. Proaktif teknik destek, paket incelemesi ve otomatik ödeme teşviki.", AMBER, RGBColor(0xFE, 0xF5, 0xE7)),
        ("🔴 Yüksek Risk (%70+)", "Acil ayrılma tehlikesi! 12 aylık taahhüt indirimi, fiber destek paketi ve birebir temsilci araması.", CORAL, SOFT_RED),
    ]
    for idx, (t_title, t_desc, acc, bgc) in enumerate(tiers):
        _add_card(s2, 0.45 + idx * 4.22, 4.20, 3.98, 2.65, t_title, [t_desc], bg_color=bgc, accent_color=acc, font_size=11.5)

    # =========================================================================
    # SLIDE 3: DATASET PROFILE & CLEANING
    # =========================================================================
    s3 = _add_slide_chrome(prs, "2. Veri Seti Künyesi, Türleri ve Temizleme", "IBM Telco Customer Churn (WA_Fn-UseC_-Telco-Customer-Churn.csv) — Yapısal Denetim", 3)
    _add_kpi_box(s3, 0.45, 1.20, 2.2, 1.0, f"{s1_audit['total_rows']:,}", "Toplam Satır", NAVY)
    _add_kpi_box(s3, 2.80, 1.20, 2.2, 1.0, f"{s1_audit['total_cols']}", "Ham Sütun (19 Özellik)", OCEAN)
    _add_kpi_box(s3, 5.15, 1.20, 2.2, 1.0, f"{s1_audit['blank_total_charges_count']}", "TotalCharges Gizli Boşluk", CORAL)
    _add_kpi_box(s3, 7.50, 1.20, 2.6, 1.0, "%73.5 / %26.5", "Sınıf Dengesizliği (~2.8:1)", AMBER)
    _add_kpi_box(s3, 10.25, 1.20, 2.6, 1.0, "0 / 0", "Tekrarlayan Satır / ID", TEAL)

    _add_card(s3, 0.45, 2.40, 5.35, 4.55, "Veri Kalitesi Bulguları ve Temizleme Kararları", [
        "Veri Türleri: 3 ham sayısal (SeniorCitizen int64, tenure int64, MonthlyCharges float64) + 18 metin/kategorik (object) sütun.",
        "Gizli Bozuk Veri: TotalCharges sütunu metin (object) olarak gelir ve 11 adet boşluk (' ') karakteri içerir.",
        "Alan Bilgisiyle Kesin Çözüm: 11 boş satırın TAMAMINDA tenure = 0 olduğu tespit edildi → TotalCharges = 0.0 atanarak tek satır dahi kaybedilmeden 7.043 müşteri korundu.",
        "Kimlik Sütunu: customerID benzersiz anahtardır; modelin ezberlememesi için eğitimden çıkarıldı (hata analizinde takip amaçlı saklandı).",
        "Hedef Değişken: Churn (No=0: 5.174, Yes=1: 1.869) → Belirgin dengesizlik nedeniyle özel strateji zorunludur.",
    ], font_size=11)
    _add_picture_fit(s3, FIGURES_DIR / "fig01_target_distribution.png", 6.0, 2.40, 6.9, 4.55)

    # =========================================================================
    # SLIDE 4: EDA — CATEGORICAL DRIVERS
    # =========================================================================
    s4 = _add_slide_chrome(prs, "3. Keşifçi Veri Analizi (EDA) — Kategorik Kayıp Sürücüleri", "Sözleşme türü, internet altyapısı, ödeme yöntemi ve teknik destek kırılımları", 4)
    _add_picture_fit(s4, FIGURES_DIR / "fig02_contract_internet_churn.png", 0.35, 1.15, 8.65, 5.85)
    c_rates = s1_eda["contract_churn_pct"]
    i_rates = s1_eda["internet_churn_pct"]
    p_rates = s1_eda["payment_churn_pct"]
    _add_card(s4, 9.15, 1.25, 3.80, 5.65, "Öne Çıkan İş Bulguları", [
        f"Sözleşme Etkisi: Aylık sözleşmede kayıp %{c_rates['Month-to-month']:.1f} iken 1 yıllıkta %{c_rates['One year']:.1f}, 2 yıllıkta yalnızca %{c_rates['Two year']:.1f}!",
        f"Fiber Optik Riski: Fiber abonelerinde churn %{i_rates['Fiber optic']:.1f} (DSL'de %{i_rates['DSL']:.1f}) — fiyat/kalite memnuniyetsizliği sinyali.",
        f"Ödeme Yöntemi: Elektronik çek kullananlarda kayıp %{p_rates['Electronic check']:.1f}; otomatik ödemelerde ~%15–17.",
        "Koruyucu Hizmetler: Teknik destek (TechSupport) veya Online Güvenlik almayan müşterilerde churn ~%42 seviyesinde.",
    ], bg_color=SOFT_BLUE, accent_color=NAVY, font_size=11.2)

    # =========================================================================
    # SLIDE 5: EDA — NUMERIC & CORRELATIONS
    # =========================================================================
    s5 = _add_slide_chrome(prs, "4. Keşifçi Veri Analizi — Sayısal Dağılımlar ve Korelasyon", "Abonelik süresi (tenure), aylık ücret ve değişkenler arası doğrusal ilişkiler", 5)
    _add_picture_fit(s5, FIGURES_DIR / "fig03_numeric_distributions.png", 0.35, 1.18, 7.15, 4.35)
    _add_picture_fit(s5, FIGURES_DIR / "fig04_correlation_heatmap.png", 7.60, 1.18, 5.40, 5.75)
    n_sum = s1_eda["numeric_by_churn"]
    _add_card(s5, 0.35, 5.62, 7.15, 1.38, "Sayısal Medyan Karşılaştırması (Kalan vs. Ayrılan)", [
        f"Abonelik Süresi (tenure): Kalan medyan {n_sum['tenure']['churn_0_median']:.0f} ay vs. Ayrılan medyan {n_sum['tenure']['churn_1_median']:.0f} ay → İlk 12 ay kritik ayrılma penceresi.",
        f"Aylık Ücret: Kalan medyan ${n_sum['MonthlyCharges']['churn_0_median']:.2f} vs. Ayrılan medyan ${n_sum['MonthlyCharges']['churn_1_median']:.2f} → Yüksek fatura churn riskini belirgin biçimde artırıyor.",
    ], bg_color=SOFT_RED, accent_color=CORAL, font_size=10.5)

    # =========================================================================
    # SLIDE 6: PREPROCESSING & TECHNICAL JUSTIFICATIONS
    # =========================================================================
    s6 = _add_slide_chrome(prs, "5. Ön İşleme ve 'Neden Bu Yöntem?' Gerekçeleri", "Projede verilen her teknik kararın istatistiksel ve iş odaklı gerekçesi", 6)
    headers6 = ["Karar / Yöntem", "Alternatif / Hatalı Yol", "Neden Bu Yöntemi Seçtik? (Teknik Gerekçe)"]
    rows6 = [
        ["Recall, F1 & ROC-AUC", "Sadece Accuracy", "%73.5 'Hayır' olan veride herkesi 'kalır' demek %73.5 Accuracy verir ama 0 kayıp yakalar. Kayıp müşteriyi kaçırmamak için Recall & F1 esastır."],
        ["One-Hot Encoding", "Label Encoding (0,1,2)", "PaymentMethod ve InternetService gibi sırasız kategorilerde yapay sayısal büyüklük ilişkisi kurmamak için One-Hot Encoding kullanıldı."],
        ["StandardScaler (Pipeline içi)", "Ölçeklemesiz ham veri", "TotalCharges (0–8684) ile SeniorCitizen (0–1) arasındaki ölçek farkı LR yakınsamasını ve SVM/KNN mesafe hesabını bozar (Deney B kanıtı)."],
        ["Stratified 80/20 + 5-Fold CV", "Rastgele tek bölünme", "Azınlık sınıfı (%26.5) her katmanda aynı oranda tutmak ve tek şanslı bölünmeye aldanmadan istikrarlı model seçmek için."],
        ["Pipeline içi class_weight/SMOTE", "Bölmeden önce SMOTE", "Bölmeden önce SMOTE yapmak test setine sentetik veri sızdırır (Data Leakage) ve skorları sahte şişirir. Tüm adımlar Pipeline içindedir."],
        ["OOF CV Eşik Optimizasyonu", "Sabit 0.50 eşiği", "Eşik değerini test setinde değil, yalnızca eğitim OOF CV olasılıklarında optimize ederek hem veri sızıntısını önledik hem F1/Recall'ı yükselttik."],
    ]
    _add_styled_table(s6, 0.45, 1.25, 12.43, 5.65, headers6, rows6, col_widths=[2.6, 2.3, 7.53], font_size=10.5)

    # =========================================================================
    # SLIDE 7: TRAIN / VALIDATION / TEST ARCHITECTURE
    # =========================================================================
    s7 = _add_slide_chrome(prs, "6. Eğitim / Validasyon / Test Mimarisi (Sızıntısız Pipeline)", "Model seçimi, hiperparametre ve eşik ayarında tam bilimsel izolasyon", 7)
    steps_arch = [
        ("1. Ham Veri (7.043)", "TotalCharges 11 boşluk → 0.0\ncustomerID çıkar\nrandom_state = 42", NAVY),
        ("2. Stratified Split", "%80 Eğitim+Val (5.634)\n%20 Bağımsız Test (1.409)\n(%26.5 Churn korunur)", OCEAN),
        ("3. 5-Katlı Stratified CV", "Pipeline içi:\nFeatureEng → Impute/Scale/OHE\n→ Sampler → Model", TEAL),
        ("4. GridSearch & OOF Eşik", "Model & eşik seçimi\nYALNIZCA 5-Fold CV üzerinde!\nTest setine bakılmaz", AMBER),
        ("5. Bağımsız Test (1.409)", "Kilitli test setinde tek sefer\nnihai değerlendirme +\nFN/FP hata analizi", CORAL),
    ]
    for idx, (st_t, st_d, col) in enumerate(steps_arch):
        left_x = 0.38 + idx * 2.55
        box = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left_x), Inches(1.45), Inches(2.32), Inches(2.05))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = col
        box.line.fill.background()
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        p1.text = st_t
        p1.font.name = FONT_NAME
        p1.font.size = Pt(12.5)
        p1.font.bold = True
        p1.font.color.rgb = WHITE
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.text = st_d
        p2.font.name = FONT_NAME
        p2.font.size = Pt(10)
        p2.font.color.rgb = RGBColor(0xF0, 0xF5, 0xFA)
        p2.space_before = Pt(6)

        if idx < 4:
            arr = s7.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left_x + 2.34), Inches(2.30), Inches(0.19), Inches(0.32))
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()

    _add_card(s7, 0.45, 3.85, 6.0, 3.05, "Veri Sızıntısı (Data Leakage) Önleme Garantisi", [
        "StandardScaler ortalaması ve OneHotEncoder kategorileri her CV katında yalnızca eğitim alt kümesinden öğrenilir.",
        "SMOTE ve Undersampling yalnızca eğitim katmanlarına uygulanır (imblearn.pipeline.Pipeline); validasyon ve test katmanları tamamen gerçek müşterilerden oluşur.",
        "10 yeni alan özniteliği (TotalServices, ChargePerService, TenureGroup, Fiber_NoProtection vb.) özel sklearn Transformer (TelcoFeatureEngineer) ile Pipeline içindedir.",
    ], bg_color=SOFT_TEAL, accent_color=TEAL, font_size=10.8)

    _add_card(s7, 6.85, 3.85, 6.0, 3.05, f"Kontrollü Deney Matrisi (Toplam {total_exps} Deney)", [
        "Grup A (7 Deney): Ham / Dengesiz Baseline → Accuracy tuzağının tespiti.",
        "Grup B (5 Deney): Kasıtlı hatalı uygulamalar → Budanmamış Karar Ağacı Overfitting + Ölçeklemesiz LR/SVM/KNN.",
        "Grup C (11 Deney): class_weight='balanced' vs SMOTE vs Undersampling.",
        "Grup D (4 Deney): Öznitelik Mühendisliği (+10 özellik) ve zayıf sütun eleme.",
        "Grup E (6 Deney): 4 modelde GridSearchCV + OOF CV Eşik Optimizasyonu.",
    ], bg_color=SOFT_BLUE, accent_color=NAVY, font_size=10.8)

    # =========================================================================
    # SLIDE 8: EXP 1 (GROUP A) — BASELINE & ACCURACY TRAP
    # =========================================================================
    s8 = _add_slide_chrome(prs, "7. Deney 1 (Grup A): Baseline Sonuçları ve Accuracy Tuzağı", "KÖTÜ SONUÇ ŞEFFAFLIĞI: Dengesiz veride modeller yüksek Accuracy verirken kayıpların yarısını kaçırıyor!", 8)
    _add_picture_fit(s8, FIGURES_DIR / "fig05_baseline_accuracy_trap.png", 0.35, 1.18, 7.65, 5.70)

    base_df = exp_df[exp_df["Grup"] == "A_Baseline"].sort_values("Test_AUC", ascending=False)
    b_rows = [
        [r["Model"], f"%{r['Test_Acc']*100:.1f}", f"%{r['Test_Rec']*100:.1f}", f"%{r['Test_F1']*100:.1f}", f"{r['Test_AUC']:.3f}"]
        for _, r in base_df.iterrows()
    ]
    _add_styled_table(s8, 8.15, 1.25, 4.80, 3.25, ["Baseline Model", "Acc", "Recall", "F1", "AUC"], b_rows,
                      col_widths=[1.85, 0.72, 0.75, 0.72, 0.76], font_size=9.5)
    _add_card(s8, 8.15, 4.70, 4.80, 2.20, "Neden Bu Sonuç 'Kötü'?", [
        "Accuracy ~%79–80 görünmesine rağmen modeller ayrılan müşterilerin (Churn=1) %43–50'sini KAÇIRIYOR!",
        "Karar eşiği=0.50 ve dengesiz eğitim, çoğunluk sınıfına ('No') ağırlık veriyor.",
        "Çözüm: Deney C (dengesizlik giderme) ve Deney E (eşik ayarı).",
    ], bg_color=SOFT_RED, accent_color=CORAL, font_size=10.5)

    # =========================================================================
    # SLIDE 9: EXP 2 (GROUP B) — OVERFITTING & SCALING FAILURES
    # =========================================================================
    s9 = _add_slide_chrome(prs, "8. Deney 2 (Grup B): Overfitting ve Ölçekleme Hataları (Kötü → İyi)", "Yanlış modelleme alışkanlıklarının ölçülebilir yıkıcı etkisi ve doğru yöntemle toparlanma", 9)
    _add_picture_fit(s9, FIGURES_DIR / "fig06_bad_vs_good_models.png", 0.35, 1.15, 12.60, 4.25)

    dt_bad = exp_df.loc[exp_df["Exp_ID"] == "B1_DT_Unpruned_Overfit"].iloc[0]
    dt_good = exp_df.loc[exp_df["Exp_ID"] == "B2_DT_Pruned_Depth5"].iloc[0]
    knn_bad = exp_df.loc[exp_df["Exp_ID"] == "B5_KNN_NoScaling"].iloc[0]
    knn_good = exp_df.loc[exp_df["Exp_ID"] == "A7_KNN_Base"].iloc[0]
    svm_bad = exp_df.loc[exp_df["Exp_ID"] == "B4_SVM_NoScaling"].iloc[0]
    svm_bal = exp_df.loc[exp_df["Exp_ID"] == "C11_SVM_Balanced"].iloc[0]
    lr_bad = exp_df.loc[exp_df["Exp_ID"] == "B3_LR_NoScaling"].iloc[0]

    _add_card(s9, 0.45, 5.48, 6.05, 1.55, "Kanıt 1: Budanmamış Karar Ağacı Overfitting", [
        f"max_depth=None: Eğitim Acc %{dt_bad['Train_Acc']*100:.1f} vs Test Acc %{dt_bad['Test_Acc']*100:.1f} (Fark: %{dt_bad['Overfit_Gap_Acc']*100:.1f} ezberleme!)",
        f"Budanmış + Dengeli (max_depth=5): Test Recall %{dt_bad['Test_Rec']*100:.1f} → %{dt_good['Test_Rec']*100:.1f} (+{(dt_good['Test_Rec']-dt_bad['Test_Rec'])*100:.1f} puan), AUC {dt_bad['Test_AUC']:.3f} → {dt_good['Test_AUC']:.3f}!",
    ], bg_color=SOFT_RED, accent_color=CORAL, font_size=10.2)

    _add_card(s9, 6.80, 5.48, 6.05, 1.55, "Kanıt 2: StandardScaler Olmadan Performans Kaybı", [
        f"Ölçeklemesiz KNN: Test Recall %{knn_bad['Test_Rec']*100:.1f} → Ölçekli %{knn_good['Test_Rec']*100:.1f} (+{(knn_good['Test_Rec']-knn_bad['Test_Rec'])*100:.1f} puan), AUC {knn_bad['Test_AUC']:.3f} → {knn_good['Test_AUC']:.3f}.",
        f"Ölçeklemesiz Lojistik Regresyon {int(lr_bad['Yakinsama_Uyarisi'])} ConvergenceWarning üretti; SVM ise ölçekleme+dengeleme ile AUC {svm_bad['Test_AUC']:.3f} → {svm_bal['Test_AUC']:.3f} oldu.",
    ], bg_color=SOFT_BLUE, accent_color=NAVY, font_size=10.2)

    # =========================================================================
    # SLIDE 10: EXP 3 (GROUP C) — IMBALANCE METHODS COMPARISON
    # =========================================================================
    s10 = _add_slide_chrome(prs, "9. Deney 3 (Grup C): Sınıf Dengesizliği Çözümleri Kıyaslaması", "Dengesiz Baseline vs. class_weight='balanced' vs. SMOTE vs. Random Undersampling", 10)
    _add_picture_fit(s10, FIGURES_DIR / "fig07_imbalance_methods.png", 0.35, 1.15, 12.60, 4.30)

    c_bal = exp_df[exp_df["Exp_ID"].isin(["C1_LR_Balanced", "C4_RF_Balanced", "C7_XGB_Balanced"])]
    c_smote = exp_df[exp_df["Exp_ID"].isin(["C2_LR_SMOTE", "C5_RF_SMOTE", "C8_XGB_SMOTE"])]
    c_under = exp_df[exp_df["Exp_ID"].isin(["C3_LR_Under", "C6_RF_Under", "C9_XGB_Under"])]

    _add_card(s10, 0.45, 5.52, 4.0, 1.48, "class_weight='balanced' (Kazanan)", [
        f"Ort. Recall %{c_bal['Test_Rec'].mean()*100:.1f} | F1 %{c_bal['Test_F1'].mean()*100:.1f} | AUC {c_bal['Test_AUC'].mean():.3f}.",
        "Sentetik gürültü üretmeden ve veri silmeden en iyi F1 + ROC-AUC dengesini verdi.",
    ], bg_color=SOFT_TEAL, accent_color=TEAL, font_size=10.0)

    _add_card(s10, 4.65, 5.52, 4.0, 1.48, "SMOTE (Pipeline İçi)", [
        f"Ort. Recall %{c_smote['Test_Rec'].mean()*100:.1f} | F1 %{c_smote['Test_F1'].mean()*100:.1f} | AUC {c_smote['Test_AUC'].mean():.3f}.",
        "Recall'ı belirgin artırdı ancak yüksek boyutlu One-Hot uzayında Precision'ı biraz daha düşürdü.",
    ], bg_color=SOFT_BLUE, accent_color=OCEAN, font_size=10.0)

    _add_card(s10, 8.85, 5.52, 4.0, 1.48, "Random Undersampling", [
        f"Ort. Recall %{c_under['Test_Rec'].mean()*100:.1f} | Prec %{c_under['Test_Prec'].mean()*100:.1f} | F1 %{c_under['Test_F1'].mean()*100:.1f}.",
        "En yüksek Recall'ı verse de çoğunluk sınıfının ~%64'ünü attığı için bilgi kaybı ve düşük Precision üretti.",
    ], bg_color=SOFT_RED, accent_color=AMBER, font_size=10.0)

    # =========================================================================
    # SLIDE 11: 7-MODEL EXPANDED BENCHMARK
    # =========================================================================
    s11 = _add_slide_chrome(prs, "10. Genişletilmiş 7 Model Havuzu Kıyaslaması", "Önerideki 3 ana modele eklenen 4 güçlü algoritma ile kapsamlı bağımsız test karşılaştırması", 11)
    _add_picture_fit(s11, FIGURES_DIR / "fig08_model_comparison_7models.png", 0.35, 1.15, 12.60, 3.65)

    t7_rows = []
    champ_idx = 0
    for idx, r in seven_df.iterrows():
        if r["Exp_ID"] == meta["champion_exp_id"]:
            champ_idx = idx
        t7_rows.append([
            r["Model_Etiket"],
            f"{r['CV_AUC']:.4f}",
            f"{r['Test_AUC']:.4f}",
            f"%{r['Test_Rec']*100:.1f}",
            f"%{r['Test_Prec']*100:.1f}",
            f"%{r['Test_F1']*100:.1f}",
            f"%{r['Test_Acc']*100:.1f}",
        ])
    _add_styled_table(
        s11, 0.45, 4.88, 12.43, 2.15,
        ["Model (7 Model Havuzu)", "5-Fold CV AUC", "Test ROC-AUC", "Test Recall", "Test Precision", "Test F1", "Test Accuracy"],
        t7_rows,
        col_widths=[3.63, 1.45, 1.50, 1.45, 1.50, 1.45, 1.45],
        font_size=9.5,
        highlight_row_idx=champ_idx,
    )

    # =========================================================================
    # SLIDE 12: ROC & PR CURVES (7 MODELS)
    # =========================================================================
    s12 = _add_slide_chrome(prs, "11. ROC-AUC ve Precision-Recall (PR) Eğrileri", "Tüm 7 modelin bağımsız test setindeki (n=1.409) eşikten bağımsız ayrım gücü", 12)
    _add_picture_fit(s12, FIGURES_DIR / "fig12_roc_and_pr_curves.png", 0.35, 1.15, 12.60, 4.60)
    _add_card(s12, 0.45, 5.82, 12.43, 1.20, "Eğrilerden Çıkan Temel Bilimsel Sonuç", [
        f"En yüksek ayrım gücüne sahip modeller (Lojistik Regresyon, LightGBM, XGBoost, Rastgele Orman) ~0.84–0.85 ROC-AUC bandında tutarlı performans gösterdi.",
        "Dengesiz veride ROC tek başına iyimser kalabilir; sağdaki PR eğrisi tüm modellerin rastgele %26.5 çizgisinin çok üzerinde (AP ~0.65+) çalıştığını doğrulamaktadır.",
    ], bg_color=SOFT_BLUE, accent_color=NAVY, font_size=10.5)

    # =========================================================================
    # SLIDE 13: HYPERPARAMETER & THRESHOLD OPTIMIZATION
    # =========================================================================
    s13 = _add_slide_chrome(prs, "12. Hiperparametre (GridSearchCV) ve Eşik (Threshold) Optimizasyonu", f"Şampiyon Model: {champ_name} — Veri sızıntısız OOF CV eşik taraması", 13)
    _add_picture_fit(s13, FIGURES_DIR / "fig09_threshold_optimization.png", 0.35, 1.18, 7.90, 5.65)

    best_p_str = str(meta["best_params"].get(meta["champion_exp_id"], {}))
    _add_card(s13, 8.40, 1.25, 4.55, 2.55, f"GridSearchCV Şampiyonu: {champ_name}", [
        f"Seçim Kriteri: 5-Katlı Stratified CV ROC-AUC (Test setine bakılmadan seçildi!).",
        f"En İyi Parametreler: {best_p_str}",
        "Öznitelik Mühendisliği (Grup D): 10 yeni alan özelliği + zayıf sütunların (gender, PhoneService) çıkarılması modele ek istikrar sağladı.",
    ], bg_color=SOFT_TEAL, accent_color=TEAL, font_size=10.3)

    t_rows = [
        ["Varsayılan (t=0.50)", f"%{cm05['Accuracy']*100:.1f}", f"%{cm05['Precision']*100:.1f}", f"%{cm05['Recall']*100:.1f}", f"%{cm05['F1']*100:.1f}"],
        [f"Optimize (t={opt_t:.2f})", f"%{cm['Accuracy']*100:.1f}", f"%{cm['Precision']*100:.1f}", f"%{cm['Recall']*100:.1f}", f"%{cm['F1']*100:.1f}"],
    ]
    _add_styled_table(s13, 8.40, 3.98, 4.55, 1.20, ["Eşik", "Acc", "Prec", "Rec", "F1"], t_rows,
                      col_widths=[1.55, 0.75, 0.75, 0.75, 0.75], font_size=9.5, highlight_row_idx=1)

    _add_card(s13, 8.40, 5.32, 4.55, 1.55, "İş Kararına Etkisi", [
        f"Eşik optimizasyonu OOF CV üzerinde yapıldı; bağımsız testte ROC-AUC={cm['ROC_AUC']:.4f}, F1=%{cm['F1']*100:.1f}, Recall=%{cm['Recall']*100:.1f} elde edildi.",
        f"Yüksek Recall modunda (t={meta['high_recall_threshold']:.2f}) kayıpların %82+'si yakalanabilir.",
    ], bg_color=SOFT_BLUE, accent_color=NAVY, font_size=10.0)

    # =========================================================================
    # SLIDE 14: ERROR ANALYSIS (WHERE DOES THE MODEL FAIL?)
    # =========================================================================
    s14 = _add_slide_chrome(prs, "13. Yanlış Tahmin Analizi (Model Nerede ve Neden Yanılıyor?)", "Karmaşıklık Matrisi + False Negative (Kaçırılan Kayıp) ve False Positive profil incelemesi", 14)
    _add_picture_fit(s14, FIGURES_DIR / "fig11_confusion_matrices.png", 0.35, 1.15, 6.20, 3.05)
    _add_picture_fit(s14, FIGURES_DIR / "fig13_error_analysis_profiles.png", 6.65, 1.15, 6.35, 3.05)

    fn_s = err_sum["FN (Kaçırılan Kayıp)"]
    fp_s = err_sum["FP (Yanlış Alarm)"]
    tp_s = err_sum["TP (Doğru Kayıp)"]
    _add_card(s14, 0.35, 4.32, 6.20, 2.65, f"❌ False Negative Analizi (n={fn_s['count']}) — Neden Kaçırıldı?", [
        f"Kaçırılan kayıpların medyan abonelik süresi {fn_s['median_tenure']:.0f} ay (Doğru yakalanan TP'de yalnızca {tp_s['median_tenure']:.0f} ay!).",
        f"Aylık sözleşme oranı sadece %{fn_s['month_to_month_pct']:.1f} (TP'de %{tp_s['month_to_month_pct']:.1f}).",
        "Yorum: Model, kağıt üzerinde 'sadık' görünen uzun süreli/kontratlı müşterilerin dışsal sebeplerle (rakip kampanya, taşınma, arıza) ani ayrılışlarını tahmin etmekte zorlanıyor.",
    ], bg_color=SOFT_RED, accent_color=CORAL, font_size=10.2)

    _add_card(s14, 6.65, 4.32, 6.35, 2.65, f"⚠️ False Positive Analizi (n={fp_s['count']}) — Boşa mı Gitti?", [
        f"Yanlış alarm verilen müşterilerin medyan süresi {fp_s['median_tenure']:.0f} ay, aylık ücreti ${fp_s['median_monthly_charges']:.2f} ve %{fp_s['month_to_month_pct']:.1f}'i aylık sözleşmeli!",
        "Yorum: Bu müşteriler henüz ayrılmamış olsa da profili ayrılanlarla neredeyse özdeştir; gelecek aylarda ayrılma ihtimali yüksek 'sıcak risk' grubudur.",
        f"Örnek FN Müşteri: {fn_df.iloc[0]['customerID']} (tenure={int(fn_df.iloc[0]['tenure'])} ay, {fn_df.iloc[0]['Contract']}, olasılık=%{fn_df.iloc[0]['Prob_Champion']*100:.1f}).",
    ], bg_color=RGBColor(0xFE, 0xF5, 0xE7), accent_color=AMBER, font_size=10.2)

    # =========================================================================
    # SLIDE 15: FEATURE IMPORTANCE (WHY DO CUSTOMERS CHURN?)
    # =========================================================================
    s15 = _add_slide_chrome(prs, "14. Öznitelik Önemi — Müşteri Neden Gidiyor?", "Lojistik Regresyon yönlü katsayıları + Permütasyon Önemi + Ağaç modelleri uzlaşısı", 15)
    _add_picture_fit(s15, FIGURES_DIR / "fig14_lr_coefficients_direction.png", 0.35, 1.15, 6.15, 4.45)
    _add_picture_fit(s15, FIGURES_DIR / "fig15_tree_and_permutation_importance.png", 6.60, 1.15, 6.40, 4.45)

    top3_perm = ", ".join([r["Feature_TR"] for r in imp_sum["top_5_permutation_features"][:4]])
    _add_card(s15, 0.35, 5.70, 12.60, 1.30, "3 Farklı Açıklanabilirlik Yönteminin Ortak Uzlaşısı", [
        f"Test Permütasyon Önemi İlk 4: {top3_perm}.",
        "Kayıp Tetikleyicileri (+): Aylık sözleşme, Fiber Optik (desteksiz), Elektronik Çek, yüksek aylık fatura | Koruyucular (-): 2 Yıllık sözleşme, uzun tenure, Online Güvenlik ve Teknik Destek.",
    ], bg_color=SOFT_TEAL, accent_color=TEAL, font_size=10.5)

    # =========================================================================
    # SLIDE 16: ITERATION, LITERATURE, TEAM & LIVE DEMO
    # =========================================================================
    s16 = _add_slide_chrome(prs, "15. Literatür Kıyaslaması, Ekip İş Bölümü ve Canlı Demo", "Adım adım iyileşme kanıtı + Kaggle/Literatür benchmark + Canlı Kod & Streamlit Arayüzü", 16)
    _add_picture_fit(s16, FIGURES_DIR / "fig10_iteration_progression_and_literature.png", 0.35, 1.15, 12.60, 3.65)

    _add_card(s16, 0.45, 4.92, 7.55, 2.05, "Ekip İçi İş Bölümü (Proje Önerisine Birebir Uyumlu)", [
        "Emircan Şen: Veri temizleme, EDA grafikleri, sızıntısız Pipeline kurulumu, Lojistik Regresyon + SVM/KNN kıyaslaması ve deney loglama.",
        "Muhammed Ali Avcı: Karar Ağacı (Overfitting gösterimi + budama), hiperparametre ayarları (GridSearchCV) ve detaylı FN/FP hata analizi.",
        "Ali Dağ: Rastgele Orman + XGBoost/LightGBM modelleri, 7 model kıyaslama tabloları/grafikleri ve etkileşimli Streamlit Karar Destek Arayüzü.",
    ], bg_color=SOFT_BLUE, accent_color=NAVY, font_size=10.2)

    _add_card(s16, 8.20, 4.92, 4.70, 2.05, "🚀 Canlı Demo Komutları (Tekrarlanabilir)", [
        "1) Tüm deneyleri & grafikleri canlı yeniden üret:  python run_all.py",
        "2) Notebook sunumu:  notebooks/telco_churn_full_walkthrough.ipynb",
        "3) Karar Destek Arayüzü:  streamlit run app/streamlit_app.py",
        "Sabit random_state=42 ile sunumdaki tüm skorlar birebir üretilir!",
    ], bg_color=SOFT_TEAL, accent_color=TEAL, font_size=10.2)

    out_path = OUTPUTS_DIR / "Telco_Churn_Sunum.pptx"
    prs.save(out_path)
    print(f"=== AŞAMA 6 TAMAMLANDI: 16 SLAYTLIK SUNUM KAYDEDİLDİ -> {out_path} ===")
    return out_path


if __name__ == "__main__":
    build_presentation()
