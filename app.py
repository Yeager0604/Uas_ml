"""
app.py — Business Intelligence Dashboard (v2)
Intelligent Digital Marketing DSS for Coffee Sales Prediction

Jalankan dengan:
    streamlit run app.py
"""

import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(CURRENT_DIR, "..", "src"))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from preprocessing import build_features, FEATURE_COLUMNS
from decision_support import MarketingDSS
from sentiment_module import predict_sentiment

DATA_PATH = os.path.join(CURRENT_DIR, "..", "data", "coffee_sales_dataset.csv")
MODEL_DIR = os.path.join(CURRENT_DIR, "..", "models")

st.set_page_config(
    page_title="Coffee Marketing DSS",
    layout="wide",
    page_icon="☕",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM THEME (coffee palette)
# ============================================================
st.markdown("""
<style>
    :root {
        --coffee-dark: #3b2418;
        --coffee-mid: #6f4e37;
        --coffee-accent: #b8860b;
        --cream: #f5ede1;
    }
    .main .block-container { padding-top: 1.5rem; max-width: 1300px; }

    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #fdf8f2 0%, #f0e4d3 100%);
        border: 1px solid #e6d5bc;
        border-radius: 14px;
        padding: 14px 18px 10px 18px;
        box-shadow: 0 1px 3px rgba(59,36,24,0.08);
    }
    div[data-testid="stMetricLabel"] { color: #6f4e37; font-weight: 600; }
    div[data-testid="stMetricValue"] { color: #3b2418; }

    .app-header {
        background: linear-gradient(120deg, #3b2418 0%, #6f4e37 100%);
        padding: 26px 32px;
        border-radius: 16px;
        color: #f5ede1;
        margin-bottom: 22px;
    }
    .app-header h1 { margin: 0; font-size: 1.7rem; }
    .app-header p { margin: 4px 0 0 0; opacity: 0.85; font-size: 0.95rem; }

    .section-card {
        background: #fffdfa;
        border: 1px solid #eee0cb;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #f5ede1;
        border-radius: 10px 10px 0 0;
        padding: 8px 18px;
        font-weight: 600;
        color: #6f4e37;
    }
    .stTabs [aria-selected="true"] {
        background-color: #6f4e37 !important;
        color: white !important;
    }

    .recommend-box {
        background: #eef7ee;
        border-left: 5px solid #2e7d32;
        padding: 14px 18px;
        border-radius: 8px;
        color: #1b4d1e;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPERS
# ============================================================
def format_rupiah(value: float) -> str:
    return f"Rp {value:,.0f}".replace(",", ".")


@st.cache_data
def load_data():
    raw = pd.read_csv(DATA_PATH)
    feat = build_features(raw)
    return raw, feat


@st.cache_resource
def load_dss():
    return MarketingDSS(model_dir=MODEL_DIR)


# ============================================================
# LOAD DATA & MODEL (dengan penanganan error yang jelas)
# ============================================================
missing_files = []
if not os.path.exists(DATA_PATH):
    missing_files.append(DATA_PATH)
if not os.path.exists(os.path.join(MODEL_DIR, "best_sales_model.pkl")):
    missing_files.append(os.path.join(MODEL_DIR, "best_sales_model.pkl"))

if missing_files:
    st.error(
        "⚠️ File yang dibutuhkan belum ditemukan. Jalankan `python main.py` "
        "terlebih dahulu dari folder utama project sebelum membuka dashboard ini.\n\n"
        "File yang hilang:\n" + "\n".join(f"- `{f}`" for f in missing_files)
    )
    st.stop()

try:
    raw_df, feat_df = load_data()
    dss = load_dss()
    comparison = pd.read_csv(os.path.join(MODEL_DIR, "model_comparison.csv"))
    test_pred = pd.read_csv(os.path.join(MODEL_DIR, "test_predictions.csv"))
except Exception as e:
    st.error(f"Terjadi error saat memuat data/model: {e}")
    st.stop()

raw_df["date"] = pd.to_datetime(raw_df["date"])

# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="app-header">
    <h1>☕ Intelligent Digital Marketing Decision Support System</h1>
    <p>Machine Learning & Business Intelligence untuk Prediksi Penjualan Kopi</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR — filter & info
# ============================================================
with st.sidebar:
    st.header("⚙️ Filter Data")
    min_date, max_date = raw_df["date"].min(), raw_df["date"].max()
    date_range = st.date_input(
        "Rentang tanggal",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    st.divider()
    st.subheader("ℹ️ Tentang Model")
    best_model_name = comparison.sort_values("rmse").iloc[0]["model"]
    st.write(f"**Model aktif:** {best_model_name}")
    st.write(f"**Total data:** {len(raw_df)} hari")
    st.caption("Model dilatih ulang otomatis setiap `python main.py` dijalankan.")

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
else:
    start_d, end_d = min_date, max_date

mask = (raw_df["date"] >= pd.to_datetime(start_d)) & (raw_df["date"] <= pd.to_datetime(end_d))
filtered_df = raw_df.loc[mask]

if filtered_df.empty:
    st.warning("Tidak ada data pada rentang tanggal yang dipilih. Silakan ubah filter di sidebar.")
    st.stop()

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊  Overview & BI", "🔮  Prediksi Penjualan", "🧪  Simulasi What-If", "💬  Analisis Sentimen"]
)

# ======================= TAB 1: OVERVIEW =======================
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Penjualan", f"{filtered_df['units_sold'].sum():,.0f} unit")
    col2.metric("Total Revenue", format_rupiah(filtered_df["revenue"].sum()))
    col3.metric("Total Profit", format_rupiah(filtered_df["profit"].sum()))
    col4.metric("Rata-rata Sentimen", f"{filtered_df['sentiment_score'].mean():.2f}")

    st.markdown("<br>", unsafe_allow_html=True)

    monthly = filtered_df.resample("ME", on="date").agg(
        units_sold=("units_sold", "sum"),
        revenue=("revenue", "sum"),
        ads_spend=("ads_spend", "sum"),
    ).reset_index()

    coffee_colors = ["#6f4e37", "#b8860b", "#3b2418"]

    fig1 = px.line(monthly, x="date", y="units_sold", markers=True,
                    title="Tren Penjualan Bulanan (unit)",
                    color_discrete_sequence=[coffee_colors[0]])
    fig1.update_layout(plot_bgcolor="white", hovermode="x unified")
    st.plotly_chart(fig1, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig2 = px.line(monthly, x="date", y="revenue", markers=True,
                        title="Revenue Bulanan (Rp)", color_discrete_sequence=[coffee_colors[1]])
        fig2.update_layout(plot_bgcolor="white")
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        fig3 = px.bar(monthly, x="date", y="ads_spend",
                       title="Belanja Iklan Bulanan (Rp)", color_discrete_sequence=[coffee_colors[2]])
        fig3.update_layout(plot_bgcolor="white")
        st.plotly_chart(fig3, use_container_width=True)

    st.subheader("📈 Perbandingan Performa Model ML")
    st.dataframe(
        comparison.style.format({"mae": "{:.2f}", "rmse": "{:.2f}", "mape": "{:.2f}%", "r2": "{:.3f}"})
        .highlight_min(subset=["rmse"], color="#d9f2d9"),
        use_container_width=True,
    )

    fi_path = os.path.join(MODEL_DIR, "feature_importance.csv")
    if os.path.exists(fi_path):
        fi = pd.read_csv(fi_path)
        fig_fi = px.bar(fi.head(10), x="importance", y="feature", orientation="h",
                         title="Top 10 Fitur Paling Berpengaruh",
                         color_discrete_sequence=[coffee_colors[0]])
        fig_fi.update_layout(yaxis={"categoryorder": "total ascending"}, plot_bgcolor="white")
        st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.info("ℹ️ Feature importance hanya tersedia untuk model berbasis tree "
                 "(Random Forest / XGBoost). Model terbaik saat ini adalah model linear.")

# ======================= TAB 2: PREDIKSI =======================
with tab2:
    st.subheader("Aktual vs Prediksi (Test Set)")

    mae = np.mean(np.abs(test_pred["units_sold"] - test_pred["predicted"]))
    mape = np.mean(np.abs((test_pred["units_sold"] - test_pred["predicted"]) /
                           test_pred["units_sold"].replace(0, np.nan))) * 100

    m1, m2 = st.columns(2)
    m1.metric("MAE pada periode test", f"{mae:.2f} unit/hari")
    m2.metric("MAPE pada periode test", f"{mape:.2f}%")

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=test_pred["date"], y=test_pred["units_sold"],
                               mode="lines", name="Aktual", line=dict(color="#3b2418", width=2)))
    fig4.add_trace(go.Scatter(x=test_pred["date"], y=test_pred["predicted"],
                               mode="lines", name="Prediksi",
                               line=dict(color="#b8860b", width=2, dash="dash")))
    fig4.update_layout(title="Aktual vs Prediksi Penjualan Harian",
                        plot_bgcolor="white", hovermode="x unified",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig4, use_container_width=True)

    with st.expander("📋 Lihat data prediksi mentah"):
        st.dataframe(test_pred, use_container_width=True)
        st.download_button(
            "⬇️ Download CSV",
            test_pred.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi.csv",
            mime="text/csv",
        )

# ======================= TAB 3: WHAT-IF =======================
with tab3:
    st.subheader("🧪 Simulasi Keputusan Marketing (What-If Analysis)")
    st.caption("Atur parameter marketing di bawah untuk melihat prediksi dampaknya terhadap penjualan harian.")

    last_row = feat_df.iloc[-1]

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    colA, colB, colC = st.columns(3)
    ads_spend = colA.slider("💰 Ads Spend (Rp/hari)", 0, 2_000_000,
                             int(last_row["ads_spend"]), step=50_000,
                             help="Anggaran iklan digital per hari")
    promo = colB.slider("🏷️ Diskon Promo (%)", 0, 30,
                         int(last_row["promo_discount_pct"]), step=5)
    email_campaign = colC.selectbox("📧 Kampanye Email Aktif?", ["Tidak", "Ya"])
    st.markdown('</div>', unsafe_allow_html=True)

    base_row = {col: last_row[col] for col in FEATURE_COLUMNS}
    base_row.update({
        "ads_spend": ads_spend,
        "promo_discount_pct": promo,
        "email_campaign": 1 if email_campaign == "Ya" else 0,
    })

    try:
        pred = dss.predict(base_row)
        st.metric("📦 Prediksi Penjualan Harian", f"{pred:.1f} unit")
    except Exception as e:
        st.error(f"Gagal menghitung prediksi: {e}")
        st.stop()

    st.subheader("💹 Simulasi Efisiensi Anggaran Iklan")
    budget_options = list(range(200_000, 2_000_001, 200_000))
    budget_df = dss.recommend_budget_allocation(base_row, budget_options)
    fig5 = px.line(budget_df, x="ads_spend", y="predicted_units", markers=True,
                    title="Kurva Respons Penjualan terhadap Belanja Iklan",
                    color_discrete_sequence=["#6f4e37"])
    fig5.update_layout(plot_bgcolor="white")
    st.plotly_chart(fig5, use_container_width=True)
    with st.expander("📋 Lihat tabel simulasi anggaran"):
        st.dataframe(budget_df, use_container_width=True)

    st.subheader("🎯 Rekomendasi Skenario Marketing")
    scenarios = {
        "Naikkan promo jadi 15%": {"promo_discount_pct": 15},
        "Naikkan ads spend 2x": {"ads_spend": int(base_row["ads_spend"]) * 2},
        "Aktifkan kampanye email": {"email_campaign": 1},
        "Kombinasi promo 10% + email": {"promo_discount_pct": 10, "email_campaign": 1},
    }
    comp_df = dss.what_if(base_row, scenarios)
    st.dataframe(comp_df, use_container_width=True)
    st.markdown(
        f'<div class="recommend-box">✅ {dss.generate_recommendation_text(comp_df)}</div>',
        unsafe_allow_html=True,
    )

# ======================= TAB 4: SENTIMEN =======================
with tab4:
    st.subheader("💬 Analisis Sentimen Konsumen")
    st.caption("Modul lexicon-based Bahasa Indonesia (fallback offline). Untuk riset akhir, "
               "disarankan fine-tune IndoBERT — lihat README untuk caranya.")

    user_text = st.text_area(
        "Masukkan ulasan/komentar konsumen:",
        "Kopinya enak banget, harga juga terjangkau!",
        height=100,
    )
    if st.button("🔍 Analisis Sentimen", type="primary"):
        result = predict_sentiment(user_text)
        color = {"positive": "#2e7d32", "negative": "#c62828", "neutral": "#6f4e37"}[result["label"]]
        st.markdown(
            f"""<div style="padding:14px 18px;border-radius:10px;background:{color}15;
                border-left:5px solid {color};">
                <b>Label:</b> {result['label'].upper()} &nbsp;|&nbsp;
                <b>Skor:</b> {result['score']}
            </div>""",
            unsafe_allow_html=True,
        )

    st.divider()
    st.write("**Distribusi sentimen dari data historis (sesuai filter tanggal):**")
    fig6 = px.histogram(filtered_df, x="sentiment_score", nbins=30,
                         title="Distribusi Skor Sentimen",
                         color_discrete_sequence=["#b8860b"])
    fig6.update_layout(plot_bgcolor="white")
    st.plotly_chart(fig6, use_container_width=True)
