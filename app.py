import streamlit as st
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_data, get_summary_stats
from src.inventory_optimizer import compute_inventory_metrics
from src.forecasting import train_and_evaluate, forecast_future
from src.clustering import segment_products
from src.anomaly_detection import detect_anomalies

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Warehouse Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"] { background: #0f1117; }
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
.metric-card {
    background: linear-gradient(135deg, #1a1f2e, #252b3b);
    border: 1px solid #2d3548;
    border-radius: 12px;
    padding: 18px 22px;
    text-align: center;
}
.metric-card h3 { font-size: 2rem; margin: 0; color: #4f9dff; }
.metric-card p  { font-size: 0.85rem; margin: 0; color: #8892a4; letter-spacing: .5px; }
.section-header {
    font-size: 1.3rem; font-weight: 700;
    color: #4f9dff; margin: 16px 0 8px;
    border-bottom: 2px solid #2d3548; padding-bottom: 4px;
}
.alert-card {
    border-left: 4px solid #ff4b4b;
    background: #1e1212; border-radius: 6px;
    padding: 12px 16px; margin: 6px 0;
}
.stTabs [data-baseweb="tab"] { font-size: .95rem; }
</style>
""", unsafe_allow_html=True)


# ── Load & cache all data ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training models…")
def get_all_models(df):
    return train_and_evaluate(df)


df = load_data()
stats = get_summary_stats(df)
inv_metrics = compute_inventory_metrics(df)
anomaly_df = detect_anomalies(df)
segments = segment_products(df)
forecast_results, trained_models, best_model_name, feature_cols = get_all_models(df)
future_df = forecast_future(trained_models, best_model_name, df, feature_cols, days_ahead=30)

# Store in session for pages
st.session_state["df"] = df
st.session_state["stats"] = stats
st.session_state["inv_metrics"] = inv_metrics
st.session_state["anomaly_df"] = anomaly_df
st.session_state["segments"] = segments
st.session_state["forecast_results"] = forecast_results
st.session_state["trained_models"] = trained_models
st.session_state["best_model_name"] = best_model_name
st.session_state["feature_cols"] = feature_cols
st.session_state["future_df"] = future_df

# ── Sidebar navigation ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏭 Warehouse Intel")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 Dashboard",
         "📦 Inventory Optimization",
         "📈 Demand Forecasting",
         "🔵 Product Segmentation",
         "🚨 Anomaly Detection",
         "⚙️ What-If Simulator",
         "🤖 AI Assistant",
         "📋 Executive Report"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Dataset: 4,380 records · 4 Products · 3 Stores · Full Year 2024")
    st.caption("Simulated: Current Stock, Lead Time")


# ── Route pages ────────────────────────────────────────────────────────────────
if page == "📊 Dashboard":
    from pages import dashboard
    dashboard.render(df, stats, anomaly_df)

elif page == "📦 Inventory Optimization":
    from pages import inventory
    inventory.render(df, inv_metrics)

elif page == "📈 Demand Forecasting":
    from pages import forecasting
    forecasting.render(df, forecast_results, best_model_name, future_df)

elif page == "🔵 Product Segmentation":
    from pages import segmentation
    segmentation.render(df, segments)

elif page == "🚨 Anomaly Detection":
    from pages import anomalies
    anomalies.render(anomaly_df)

elif page == "⚙️ What-If Simulator":
    from pages import simulator
    simulator.render(df, inv_metrics)

elif page == "🤖 AI Assistant":
    from pages import assistant
    assistant.render(df, inv_metrics, forecast_results, anomaly_df, segments)

elif page == "📋 Executive Report":
    from pages import report
    report.render(df, stats, inv_metrics, forecast_results, anomaly_df, segments)
