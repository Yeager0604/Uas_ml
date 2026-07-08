"""
generate_dataset.py
Menghasilkan dataset sintetis untuk Coffee Sales Digital Marketing DSS.
Ganti fungsi load ini dengan data riil (CSV transaksi POS, Google/Meta Ads export,
dan hasil scraping sentimen) saat data asli sudah tersedia.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)


def generate_dataset(n_days: int = 730, start_date: str = "2024-01-01") -> pd.DataFrame:
    dates = [datetime.strptime(start_date, "%Y-%m-%d") + timedelta(days=i) for i in range(n_days)]

    rows = []
    base_sales = 150  # unit terjual per hari (baseline)

    for i, date in enumerate(dates):
        day_of_week = date.weekday()          # 0=Senin
        month = date.month
        is_weekend = 1 if day_of_week >= 5 else 0

        # --- Seasonality ---
        weekly_effect = 25 if is_weekend else 0
        # Musim hujan / akhir tahun -> konsumsi kopi naik
        seasonal_effect = 20 * np.sin((month / 12) * 2 * np.pi + 1.5)

        # --- Marketing spend & channel (variabel yang bisa dikontrol marketing) ---
        ads_spend = max(0, np.random.normal(500_000, 150_000))       # Rp/hari
        promo_discount = np.random.choice([0, 5, 10, 15, 20], p=[0.5, 0.15, 0.15, 0.1, 0.1])
        social_engagement = max(0, np.random.normal(300, 80) + (100 if is_weekend else 0))
        email_campaign = np.random.choice([0, 1], p=[0.85, 0.15])

        # --- Harga & bahan baku ---
        price = np.random.normal(28000, 1500)          # harga jual per unit
        raw_material_cost = np.random.normal(9000, 800) # biaya biji kopi per unit

        # --- Sentimen konsumen (hasil olahan NLP, di sini disimulasikan) ---
        sentiment_score = np.clip(
            0.5 + 0.15 * (promo_discount / 20) + np.random.normal(0, 0.15), -1, 1
        )  # skala -1 (negatif) s.d 1 (positif)

        # --- Efek variabel marketing terhadap penjualan (dependent variable) ---
        marketing_effect = (
            0.00004 * ads_spend
            + 1.8 * promo_discount
            + 0.05 * social_engagement
            + 15 * email_campaign
            + 30 * sentiment_score
        )

        price_effect = -0.004 * (price - 28000)  # harga naik -> demand turun

        noise = np.random.normal(0, 12)

        sales = max(
            0,
            base_sales + weekly_effect + seasonal_effect + marketing_effect + price_effect + noise
        )

        revenue = sales * price
        profit = sales * (price - raw_material_cost) - ads_spend

        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "month": month,
            "ads_spend": round(ads_spend, 0),
            "promo_discount_pct": promo_discount,
            "social_engagement": round(social_engagement, 0),
            "email_campaign": email_campaign,
            "price": round(price, 0),
            "raw_material_cost": round(raw_material_cost, 0),
            "sentiment_score": round(sentiment_score, 3),
            "units_sold": round(sales, 0),
            "revenue": round(revenue, 0),
            "profit": round(profit, 0),
        })

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "/home/claude/coffee_dss/data/coffee_sales_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Dataset generated: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df.head())
