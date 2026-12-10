# IBM Telco Customer Churn — Makine Öğrenmesi & Karar Destek Sistemi

**Proje Ekibi:**
- **Emircan Şen:** Veri temizleme, EDA grafikleri, veri sızıntısız Pipeline kurulumu, Lojistik Regresyon + SVM/KNN kıyaslaması ve kontrollü deney loglama.
- **Muhammed Ali Avcı:** Karar Ağacı (Overfitting gösterimi + budama), hiperparametre optimizasyonu (`GridSearchCV`) ve detaylı hata analizi (FN/FP müşteri incelemesi).
- **Ali Dağ:** Rastgele Orman + XGBoost / LightGBM modelleri, 7 model kıyaslama tabloları/grafikleri ve etkileşimli Streamlit Karar Destek Arayüzü.

---

## 📁 Proje Klasör Yapısı

```text
Telco_Customer_Churn/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv    # IBM Telco veri seti (7.043 × 21)
├── src/
│   ├── config.py                               # Sabitler (RANDOM_STATE=42), yollar, grafik teması
│   ├── data_loader.py                          # Veri denetimi, temizleme, sızıntısız FeatureEngineer & Pipeline
│   ├── stage1_eda.py                           # Aşama 1: EDA & 4 yüksek çözünürlüklü grafik
│   ├── stage2_experiments.py                   # Aşama 2: 33 kontrollü deney (Gruplar A–E)
│   ├── stage3_error_analysis.py                # Aşama 3: Confusion Matrix, ROC/PR, FN/FP müşteri profili
│   ├── stage4_feature_importance.py            # Aşama 4: LR katsayıları, Permütasyon & Ağaç önem skorları
│   ├── build_presentation.py                   # Aşama 6: 16 slaytlık otomatik PowerPoint sunumu (.pptx)
│   └── build_notebook.py                       # Canlı sunum için tekrarlanabilir Jupyter Notebook üretici
├── app/
│   └── streamlit_app.py                        # Aşama 5: Etkileşimli Streamlit Karar Destek Arayüzü
├── notebooks/
│   └── telco_churn_full_walkthrough.ipynb      # Canlı kod kontrolü için adım adım Jupyter Notebook
├── outputs/
│   ├── figures/                                # 15 adet 300-DPI PNG grafik (sunuma gömülü)
│   ├── models/                                 # Kaydedilmiş en iyi modeller (.joblib) & model_metadata.json
│   ├── reports/                                # 33 deney CSV, 7 model özeti, FN/FP listeleri, EDA JSON
│   └── Telco_Churn_Sunum.pptx                  # 16 slaytlık profesyonel sunum dosyası
├── run_all.py                                  # Tek komutla tüm aşamaları sıfırdan üreten ana betik
└── requirements.txt
```

---

## 🚀 Kurulum ve Canlı Çalıştırma

### 1. Gerekli Paketlerin Kurulumu
```powershell
pip install -r requirements.txt
```

### 2. Tüm Aşamaları Sıfırdan Çalıştırma (Canlı Kod Kontrolü)
Sabit `RANDOM_STATE = 42` ile her çalıştırmada sunumdaki tüm grafik ve metriklerin birebir aynısını üretir:
```powershell
python run_all.py
```

İsterseniz her aşamayı tek tek de çalıştırabilirsiniz:
```powershell
python -m src.stage1_eda
python -m src.stage2_experiments
python -m src.stage3_error_analysis
python -m src.stage4_feature_importance
python -m src.build_presentation
python -m src.build_notebook
```

### 3. Etkileşimli Streamlit Karar Destek Arayüzünü Başlatma
```powershell
streamlit run app/streamlit_app.py
```
Tarayıcıda otomatik olarak açılan arayüzde:
- **Tekil Müşteri Tahmini:** Müşteri bilgilerini girip anlık kayıp olasılığı, çoklu model karşılaştırması ve kişiselleştirilmiş elde tutma (retention) aksiyonları.
- **Risk Segmentasyonu:** Müşterilerin **Düşük (%0–30)**, **Orta (%30–70)** ve **Yüksek (%70+)** risk gruplarına dağılımı + toplu CSV yükleyip skorlama.
- **Model Kıyaslama & Deneyler:** 7 model özeti ve 33 kontrollü deneyin filtrelenebilir tablosu + grafikler.
- **Öznitelik Önemi & Hata Analizi:** Müşteriyi kaybettiren faktörler, Confusion Matrix, ROC/PR eğrileri ve False Negative / False Positive müşteri örnekleri.

---

## ✅ Bilimsel Metodoloji ve Hoca Kriterleri Özeti

1. **Veri Seti Denetimi & Temizleme:** 7.043 satır, 21 sütun; `TotalCharges` sütunundaki 11 gizli boşluk (`tenure == 0`) veri kaybı olmadan `0.0` ile onarıldı; `customerID` eğitimden çıkarıldı; `%73.46 Hayır / %26.54 Evet` sınıf dengesizliği belgelendi.
2. **Sızıntısız Eğitim / Validasyon / Test Mimarisi:** `%80 Eğitim+Validasyon (5.634)` / `%20 Bağımsız Test (1.409)` Stratified Split; tüm ön işleme, öznitelik mühendisliği ve SMOTE/Undersampling adımları `Pipeline` içerisinde 5-Katlı Stratified CV ile yürütüldü; eşik (threshold) optimizasyonu test setine hiç bakılmadan yalnızca OOF CV olasılıkları üzerinde yapıldı.
3. **Genişletilmiş 7 Model Havuzu:** Lojistik Regresyon, Karar Ağacı, Rastgele Orman + **XGBoost, LightGBM, SVM (RBF), KNN**.
4. **33 Kontrollü Deney (Kötü → İyi Şeffaflığı):**
   - **Grup A (Baseline):** Accuracy Tuzağı (~%80 Accuracy ama sadece %45–57 Recall).
   - **Grup B (Hatalı Modeller):** Budanmamış Karar Ağacı Overfitting (`max_depth=None`) + Ölçeklemesiz LR/SVM/KNN performans düşüşü ve yakınsama uyarıları.
   - **Grup C (Dengesizlik Çözümleri):** `class_weight='balanced'` / `scale_pos_weight` vs `SMOTE` vs `RandomUnderSampler`.
   - **Grup D (Öznitelik Mühendisliği):** 10 domain özelliği + zayıf öznitelik eleme.
   - **Grup E (Hiperparametre & Eşik):** `GridSearchCV` (5-Fold CV ROC-AUC) + OOF CV Eşik Optimizasyonu.
