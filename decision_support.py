"""
decision_support.py

Decision Support Layer: menerjemahkan output model ML menjadi rekomendasi
marketing yang actionable, termasuk simulasi "what-if".
"""

import joblib
import numpy as np
import pandas as pd

from preprocessing import FEATURE_COLUMNS


class MarketingDSS:
    def __init__(self, model_dir: str):
        self.model = joblib.load(f"{model_dir}/best_sales_model.pkl")
        self.feature_columns = joblib.load(f"{model_dir}/feature_columns.pkl")

    def predict(self, feature_row: dict) -> float:
        """feature_row: dict berisi semua FEATURE_COLUMNS untuk 1 hari."""
        x = pd.DataFrame([feature_row])[self.feature_columns]
        return float(self.model.predict(x)[0])

    def what_if(self, base_row: dict, scenarios: dict) -> pd.DataFrame:
        """
        scenarios: dict {nama_skenario: {kolom_yang_diubah: nilai_baru}}
        Mengembalikan tabel perbandingan prediksi penjualan antar skenario.
        """
        results = []
        baseline_pred = self.predict(base_row)
        results.append({"scenario": "baseline", "predicted_units": round(baseline_pred, 1),
                         "delta_vs_baseline": 0.0})

        for name, changes in scenarios.items():
            row = {**base_row, **changes}
            pred = self.predict(row)
            results.append({
                "scenario": name,
                "predicted_units": round(pred, 1),
                "delta_vs_baseline": round(pred - baseline_pred, 1),
            })
        return pd.DataFrame(results)

    def recommend_budget_allocation(self, base_row: dict, budget_options: list) -> pd.DataFrame:
        """
        Mensimulasikan beberapa level ads_spend untuk mencari titik efisiensi
        (marginal return terhadap penjualan).
        """
        rows = []
        for spend in budget_options:
            row = {**base_row, "ads_spend": spend}
            pred = self.predict(row)
            rows.append({"ads_spend": spend, "predicted_units": round(pred, 1)})

        df = pd.DataFrame(rows)
        df["marginal_units_per_100k"] = (
            df["predicted_units"].diff() / (df["ads_spend"].diff() / 100_000)
        )
        return df

    def generate_recommendation_text(self, comparison_df: pd.DataFrame) -> str:
        best = comparison_df.sort_values("predicted_units", ascending=False).iloc[0]
        if best["scenario"] == "baseline":
            return "Kondisi saat ini (baseline) sudah merupakan skenario optimal dari opsi yang diuji."
        return (
            f"Rekomendasi: terapkan skenario '{best['scenario']}'. "
            f"Prediksi kenaikan penjualan sebesar {best['delta_vs_baseline']:.1f} unit "
            f"dibanding kondisi saat ini."
        )


if __name__ == "__main__":
    dss = MarketingDSS(model_dir="/home/claude/coffee_dss/models")

    base_row = {
        "is_weekend": 0, "ads_spend": 500000, "promo_discount_pct": 0,
        "social_engagement": 300, "email_campaign": 0, "price": 28000,
        "raw_material_cost": 9000, "sentiment_score": 0.5,
        "units_sold_lag_1": 200, "units_sold_lag_2": 195, "units_sold_lag_3": 190,
        "units_sold_lag_7": 205, "units_sold_lag_14": 198,
        "units_sold_roll_mean_7": 200, "units_sold_roll_std_7": 15,
        "ads_spend_roll_mean_7": 500000, "sentiment_roll_mean_7": 0.5,
        "dow_sin": 0.0, "dow_cos": 1.0, "month_sin": 0.5, "month_cos": 0.87,
    }

    scenarios = {
        "naikkan_promo_15pct": {"promo_discount_pct": 15},
        "naikkan_ads_2x": {"ads_spend": 1_000_000},
        "kampanye_email_aktif": {"email_campaign": 1},
        "kombinasi_promo_email": {"promo_discount_pct": 10, "email_campaign": 1},
    }

    comparison = dss.what_if(base_row, scenarios)
    print(comparison)
    print()
    print(dss.generate_recommendation_text(comparison))

    print("\n--- Simulasi Budget Iklan ---")
    budget_df = dss.recommend_budget_allocation(
        base_row, budget_options=[200_000, 400_000, 600_000, 800_000, 1_000_000, 1_500_000]
    )
    print(budget_df)
