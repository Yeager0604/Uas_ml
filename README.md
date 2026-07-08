# Intelligent Digital Marketing Decision Support System for Coffee Sales Prediction

Sistem pendukung keputusan pemasaran digital berbasis Machine Learning dan
Business Intelligence untuk memprediksi penjualan kopi dan merekomendasikan
strategi marketing.

## Arsitektur Sistem

```
Data Layer           -> data/coffee_sales_dataset.csv
Feature Engineering  -> src/preprocessing.py
Sentiment Analysis   -> src/sentiment_module.py
ML Forecasting       -> src/forecasting_model.py  (LinearRegression, RandomForest, XGBoost)
Decision Support      -> src/decision_support.py   (what-if simulation, rekomendasi budget)
BI Dashboard          -> dashboard/app.py           (Streamlit + Plotly)
Orchestrator          -> main.py
```

## Cara Menjalankan

1. Install dependency:
   ```
   pip install -r requirements.txt
   ```
2. Jalankan pipeline lengkap (generate data -> training -> evaluasi):
   ```
   python main.py
   ```
3. Jalankan dashboard BI interaktif:
   ```
   streamlit run dashboard/app.py
   ```

## Fitur Utama

- **Prediksi penjualan** menggunakan tiga model machine learning yang dapat
  dibandingkan langsung: Linear Regression, Random Forest, dan XGBoost.
- **Feature engineering otomatis** meliputi lag features, rolling statistics,
  dan cyclical encoding untuk menangkap pola musiman dan tren penjualan.
- **Analisis sentimen konsumen** berbasis lexicon Bahasa Indonesia sebagai
  fitur tambahan yang memperkaya model prediksi penjualan.
- **Simulasi what-if** untuk menguji dampak perubahan promo, ads spend, dan
  email campaign terhadap proyeksi penjualan.
- **Dashboard BI interaktif** yang menyajikan hasil prediksi dan rekomendasi
  strategi dalam bentuk visual, sehingga mudah digunakan oleh pengambil
  keputusan non-teknis.

## Mengganti dengan Data Riil

Ganti file `data/coffee_sales_dataset.csv` dengan data riil yang memiliki
kolom sama persis (lihat `src/generate_dataset.py` untuk skema kolom).

Sumber data yang disarankan:
- Data transaksi POS / kasir (penjualan harian)
- Export dari Google Ads / Meta Ads Manager (ads_spend, engagement)
- Data promo dari sistem kasir/CRM
- Hasil scraping ulasan (Google Maps, Instagram, marketplace) untuk sentimen

Setelah data diganti, jalankan ulang `python main.py` untuk retrain model
secara otomatis.

## Catatan tentang Sentiment Analysis

Modul sentimen saat ini menggunakan pendekatan lexicon-based (kamus kata
positif/negatif Bahasa Indonesia) agar bisa berjalan sepenuhnya offline.

Untuk akurasi yang lebih tinggi, modul ini dapat diganti dengan model
IndoBERT fine-tuned, misalnya:

```python
from transformers import pipeline
classifier = pipeline("sentiment-analysis", model="indobenchmark/indobert-base-p1")
```

## Evaluasi Model

Setiap model forecasting dievaluasi menggunakan metrik standar berikut,
dengan hasil disimpan di folder `models/`:

- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **MAPE** (Mean Absolute Percentage Error)
- **R²** (Coefficient of Determination)

Model dengan performa terbaik dipilih secara otomatis untuk digunakan pada
modul decision support dan dashboard.

## Struktur Folder

```
coffee_dss/
├── data/                     # dataset (sintetis, ganti dengan data riil)
├── models/                   # model terlatih + hasil evaluasi (.pkl, .csv)
├── src/
│   ├── generate_dataset.py
│   ├── preprocessing.py
│   ├── sentiment_module.py
│   ├── forecasting_model.py
│   └── decision_support.py
├── dashboard/
│   └── app.py
├── main.py
├── requirements.txt
└── README.md
```
