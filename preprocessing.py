"""
preprocessing.py
Feature engineering: lag features, rolling averages, encoding.
"""

import pandas as pd
import numpy as np


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Lag features (penjualan hari-hari sebelumnya)
    for lag in [1, 2, 3, 7, 14]:
        df[f"units_sold_lag_{lag}"] = df["units_sold"].shift(lag)

    # Rolling stats
    df["units_sold_roll_mean_7"] = df["units_sold"].shift(1).rolling(7).mean()
    df["units_sold_roll_std_7"] = df["units_sold"].shift(1).rolling(7).std()
    df["ads_spend_roll_mean_7"] = df["ads_spend"].shift(1).rolling(7).mean()
    df["sentiment_roll_mean_7"] = df["sentiment_score"].shift(1).rolling(7).mean()

    # Cyclical encoding untuk hari & bulan
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLUMNS = [
    "is_weekend", "ads_spend", "promo_discount_pct", "social_engagement",
    "email_campaign", "price", "raw_material_cost", "sentiment_score",
    "units_sold_lag_1", "units_sold_lag_2", "units_sold_lag_3",
    "units_sold_lag_7", "units_sold_lag_14",
    "units_sold_roll_mean_7", "units_sold_roll_std_7",
    "ads_spend_roll_mean_7", "sentiment_roll_mean_7",
    "dow_sin", "dow_cos", "month_sin", "month_cos",
]

TARGET_COLUMN = "units_sold"
