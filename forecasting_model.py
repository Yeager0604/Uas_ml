"""
forecasting_model.py

Melatih dan membandingkan beberapa model ML untuk prediksi penjualan kopi:
- Random Forest Regressor
- XGBoost Regressor
- Linear Regression (baseline)

Model terbaik (berdasarkan RMSE pada test set) disimpan ke /models untuk dipakai
oleh dashboard & decision support module.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from preprocessing import build_features, FEATURE_COLUMNS, TARGET_COLUMN


def time_series_split(df: pd.DataFrame, test_ratio: float = 0.2):
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test


def evaluate(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100
    r2 = r2_score(y_true, y_pred)
    print(f"[{name}] MAE={mae:.2f} | RMSE={rmse:.2f} | MAPE={mape:.2f}% | R2={r2:.3f}")
    return {"model": name, "mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def train_all(csv_path: str, model_dir: str):
    raw = pd.read_csv(csv_path)
    df = build_features(raw)

    train, test = time_series_split(df)
    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET_COLUMN]
    X_test, y_test = test[FEATURE_COLUMNS], test[TARGET_COLUMN]

    results = []

    # 1. Baseline: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    pred_lr = lr.predict(X_test)
    results.append(evaluate(y_test.values, pred_lr, "LinearRegression"))

    # 2. Random Forest
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    results.append(evaluate(y_test.values, pred_rf, "RandomForest"))

    # 3. XGBoost
    xgb = XGBRegressor(
        n_estimators=400, max_depth=5, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, random_state=42
    )
    xgb.fit(X_train, y_train)
    pred_xgb = xgb.predict(X_test)
    results.append(evaluate(y_test.values, pred_xgb, "XGBoost"))

    # Pilih model terbaik berdasarkan RMSE terendah
    results_df = pd.DataFrame(results).sort_values("rmse")
    best_name = results_df.iloc[0]["model"]
    best_model = {"LinearRegression": lr, "RandomForest": rf, "XGBoost": xgb}[best_name]

    print(f"\n>> Model terbaik: {best_name}")

    joblib.dump(best_model, f"{model_dir}/best_sales_model.pkl")
    joblib.dump(FEATURE_COLUMNS, f"{model_dir}/feature_columns.pkl")
    results_df.to_csv(f"{model_dir}/model_comparison.csv", index=False)

    # Simpan prediksi test set untuk visualisasi dashboard
    test_out = test[["date", TARGET_COLUMN]].copy()
    test_out["predicted"] = best_model.predict(X_test)
    test_out.to_csv(f"{model_dir}/test_predictions.csv", index=False)

    # Feature importance (untuk model tree-based)
    if hasattr(best_model, "feature_importances_"):
        importance = pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance": best_model.feature_importances_
        }).sort_values("importance", ascending=False)
        importance.to_csv(f"{model_dir}/feature_importance.csv", index=False)

    return results_df, best_name


if __name__ == "__main__":
    train_all(
        csv_path="/home/claude/coffee_dss/data/coffee_sales_dataset.csv",
        model_dir="/home/claude/coffee_dss/models",
    )
