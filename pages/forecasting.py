import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def render(df, forecast_results, best_model_name, future_df):
    st.markdown("# 📈 Demand Forecasting")
    st.markdown("ML models trained on full-year 2024 data. Best model auto-selected by RMSE.")
    st.markdown("---")

    # ── Model comparison ───────────────────────────────────────────────────────
    st.markdown("### 🏆 Model Performance Comparison")
    results_df = pd.DataFrame(forecast_results).T.reset_index().rename(columns={"index": "Model"})
    results_df["Best"] = results_df["Model"].apply(lambda m: "⭐ Best" if m == best_model_name else "")

    c1, c2, c3 = st.columns([1.5, 1, 1])
    c1.markdown(f"**Best Model:** `{best_model_name}`")
    c2.metric("RMSE", forecast_results[best_model_name]["RMSE"])
    c3.metric("R² Score", forecast_results[best_model_name]["R²"])

    st.dataframe(
        results_df[["Model", "RMSE", "MAE", "R²", "Best"]],
        use_container_width=True, hide_index=True,
    )

    # ── Metric bar charts ──────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    fig_rmse = px.bar(results_df, x="Model", y="RMSE", color="Model",
                      title="RMSE by Model (lower = better)",
                      color_discrete_sequence=["#4f9dff","#ff6b6b","#51cf66"],
                      template="plotly_dark")
    fig_rmse.update_layout(showlegend=False, paper_bgcolor="#1a1f2e", plot_bgcolor="#1a1f2e")
    col_a.plotly_chart(fig_rmse, use_container_width=True)

    fig_r2 = px.bar(results_df, x="Model", y="R²", color="Model",
                    title="R² Score by Model (higher = better)",
                    color_discrete_sequence=["#4f9dff","#ff6b6b","#51cf66"],
                    template="plotly_dark")
    fig_r2.update_layout(showlegend=False, paper_bgcolor="#1a1f2e", plot_bgcolor="#1a1f2e")
    col_b.plotly_chart(fig_r2, use_container_width=True)

    # ── 30-Day Forecast ────────────────────────────────────────────────────────
    st.markdown("### 🔮 30-Day Demand Forecast")
    product_filter = st.selectbox("Filter by Product", ["All"] + sorted(future_df["product_id"].unique().tolist()))

    if product_filter != "All":
        plot_future = future_df[future_df["product_id"] == product_filter]
    else:
        plot_future = future_df.groupby("date")["predicted_demand"].sum().reset_index()

    # Historical
    if product_filter != "All":
        hist = df[df["product_id"] == product_filter].groupby("date")["demand"].sum().reset_index()
    else:
        hist = df.groupby("date")["demand"].sum().reset_index()

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=hist["date"], y=hist["demand"],
        name="Historical Demand", line=dict(color="#4f9dff", width=1.5),
    ))
    fig_fc.add_trace(go.Scatter(
        x=plot_future["date"] if "date" in plot_future.columns else plot_future.index,
        y=plot_future["predicted_demand"] if "predicted_demand" in plot_future.columns else plot_future.values,
        name=f"Forecast ({best_model_name})",
        line=dict(color="#ff6b6b", width=2, dash="dash"),
    ))
    fig_fc.update_layout(
        title=f"Demand Forecast — {product_filter}",
        template="plotly_dark",
        paper_bgcolor="#1a1f2e", plot_bgcolor="#1a1f2e",
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    # ── Forecast table ─────────────────────────────────────────────────────────
    with st.expander("📄 View Forecast Data"):
        st.dataframe(future_df[["date","store_id","product_id","predicted_demand"]].round(1), use_container_width=True)
