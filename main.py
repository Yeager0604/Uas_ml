"""
main.py — Orchestrator utama.

Menjalankan seluruh pipeline dari nol:
1. Generate/refresh dataset
2. Feature engineering
3. Training & evaluasi model ML
4. Test decision support module

Jalankan: python main.py
Setelah itu jalankan dashboard: streamlit run dashboard/app.py
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from generate_dataset import generate_dataset
from forecasting_model import train_all
from decision_support import MarketingDSS

BASE = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE, "data", "coffee_sales_dataset.csv")
MODEL_DIR = os.path.join(BASE, "models")


def run_pipeline():
    print("=" * 60)
    print("STEP 1: Generate dataset")
    print("=" * 60)
    df = generate_dataset()
    df.to_csv(DATA_PATH, index=False)
    print(f"Dataset tersimpan: {DATA_PATH} ({df.shape[0]} baris)\n")

    print("=" * 60)
    print("STEP 2 & 3: Training & evaluasi model ML")
    print("=" * 60)
    results_df, best_name = train_all(DATA_PATH, MODEL_DIR)
    print()

    print("=" * 60)
    print("STEP 4: Test Decision Support Module")
    print("=" * 60)
    dss = MarketingDSS(model_dir=MODEL_DIR)
    print("Modul DSS berhasil dimuat dan siap digunakan.\n")

    print("=" * 60)
    print("PIPELINE SELESAI")
    print("=" * 60)
    print(f"Model terbaik : {best_name}")
    print(f"Model tersimpan di: {MODEL_DIR}/best_sales_model.pkl")
    print("\nJalankan dashboard dengan perintah berikut:")
    print("    streamlit run dashboard/app.py")


if __name__ == "__main__":
    run_pipeline()
