# Intelligent Digital Marketing Decision Support System for Coffee Sales Prediction

Sistem pendukung keputusan pemasaran digital berbasis Machine Learning dan
Business Intelligence untuk memprediksi penjualan kopi dan merekomendasikan
strategi marketing.

## Arsitektur Sistem

```
Data Layer          -> data/coffee_sales_dataset.csv
Feature Engineering -> src/preprocessing.py
Sentiment Analysis  -> src/sentiment_module.py
ML Forecasting      -> src/forecasting_model.py  (LinearRegression, RandomForest, XGBoost)
Decision Support     -> src/decision_support.py   (what-if simulation, rekomendasi budget)
BI Dashboard         -> dashboard/app.py           (Streamlit + Plotly)
Orchestrator         -> main.py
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

## Mengganti dengan Data Riil

Ganti file `data/coffee_sales_dataset.csv` dengan data riil yang memiliki
kolom sama persis (lihat `src/generate_dataset.py` untuk skema kolom),
sumber data yang disarankan:
- Data transaksi POS / kasir (penjualan harian)
- Export dari Google Ads / Meta Ads Manager (ads_spend, engagement)
- Data promo dari sistem kasir/CRM
- Hasil scraping ulasan (Google Maps, Instagram, marketplace) untuk sentimen

Setelah data diganti, jalankan ulang `python main.py` untuk retrain model
secara otomatis.

## Catatan tentang Sentiment Analysis

Modul sentimen saat ini menggunakan pendekatan lexicon-based (kamus kata
positif/negatif Bahasa Indonesia) agar bisa berjalan sepenuhnya offline.
Untuk keperluan jurnal/riset akhir dengan akurasi lebih tinggi, disarankan
mengganti dengan model IndoBERT fine-tuned, misalnya:

```python
from transformers import pipeline
classifier = pipeline("sentiment-analysis", model="indobenchmark/indobert-base-p1")
```

## Metodologi untuk Penulisan Jurnal

1. **Data collection & preprocessing** — jelaskan sumber data, lag features,
   rolling statistics, cyclical encoding.
2. **Model development** — bandingkan Linear Regression, Random Forest, XGBoost;
   laporkan MAE, RMSE, MAPE, R².
3. **BI integration** — dashboard sebagai lapisan visualisasi untuk pengambil
   keputusan non-teknis.
4. **Decision support evaluation** — uji skenario what-if (promo, ads spend,
   email campaign) dan validasi terhadap logika bisnis.
5. **Sentiment integration** — sentimen konsumen sebagai fitur prediktor
   tambahan yang memperkaya model penjualan murni time-series.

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
