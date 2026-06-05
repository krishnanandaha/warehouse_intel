import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


TYPE_COLORS = {
    "Demand Spike": "#ff6b6b",
    "Demand Drop": "#ffd43b",
    "Abnormal Pattern": "#cc5de8",
    "Normal": "#4f9dff",
}


def render(anomaly_df):
    st.markdown("# 🚨 Anomaly Detection")
    st.markdown("Isolation Forest detects statistical outliers in demand, price, and promotion behavior.")
    st.markdown("---")

    total = len(anomaly_df)
    n_anom = anomaly_df["is_anomaly"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", total)
    c2.metric("Anomalies", n_anom)
    c3.metric("Anomaly Rate", f"{n_anom/total*100:.1f}%")
    c4.metric("Normal Records", total - n_anom)

    st.markdown("---")

    # ── Type breakdown ─────────────────────────────────────────────────────────
    anom_only = anomaly_df[anomaly_df["is_anomaly"]]
    type_counts = anom_only["anomaly_type"].value_counts().reset_index()
    type_counts.columns = ["Type", "Count"]

    col_a, col_b = st.columns([1, 2])

    fig_pie = px.pie(type_counts, names="Type", values="Count",
                     title="Anomaly Type Distribution",
                     color="Type",
                     color_discrete_map={k: v for k, v in TYPE_COLORS.items() if k != "Normal"},
                     template="plotly_dark")
    fig_pie.update_layout(paper_bgcolor="#1a1f2e")
    col_a.plotly_chart(fig_pie, use_container_width=True)

    # ── Demand timeline with anomalies ─────────────────────────────────────────
    normal = anomaly_df[~anomaly_df["is_anomaly"]]
    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=normal["date"], y=normal["demand"],
        mode="markers", name="Normal",
        marker=dict(color="#4f9dff", size=3, opacity=0.4),
    ))
    for atype, color in TYPE_COLORS.items():
        if atype == "Normal":
            continue
        subset = anom_only[anom_only["anomaly_type"] == atype]
        if not subset.empty:
            fig_line.add_trace(go.Scatter(
                x=subset["date"], y=subset["demand"],
                mode="markers", name=atype,
                marker=dict(color=color, size=8, symbol="x"),
            ))
    fig_line.update_layout(
        title="Demand Timeline with Anomalies Highlighted",
        template="plotly_dark",
        paper_bgcolor="#1a1f2e", plot_bgcolor="#1a1f2e",
        legend=dict(orientation="h", y=1.1),
    )
    col_b.plotly_chart(fig_line, use_container_width=True)

    # ── By product ─────────────────────────────────────────────────────────────
    st.markdown("### Anomalies by Product")
    by_prod = anom_only.groupby(["product_id","anomaly_type"]).size().reset_index(name="count")
    fig_prod = px.bar(by_prod, x="product_id", y="count", color="anomaly_type",
                      title="Anomaly Count by Product and Type",
                      color_discrete_map={k: v for k, v in TYPE_COLORS.items() if k != "Normal"},
                      template="plotly_dark")
    fig_prod.update_layout(paper_bgcolor="#1a1f2e", plot_bgcolor="#1a1f2e")
    st.plotly_chart(fig_prod, use_container_width=True)

    # ── Alert cards ────────────────────────────────────────────────────────────
    st.markdown("### 🔔 Recent Anomaly Alerts")
    recent = anom_only.sort_values("date", ascending=False).head(8)
    for _, row in recent.iterrows():
        color = TYPE_COLORS.get(row.anomaly_type, "#888")
        st.markdown(f"""
<div style="border-left:4px solid {color}; background:#1a1a2e; border-radius:6px; padding:10px 14px; margin:4px 0">
<b>{row.anomaly_type}</b> · {row.product_id} @ {row.store_id} · {str(row.date)[:10]} · Demand: <b>{row.demand}</b> · Price: {row.price:.2f} · Promo: {'Yes' if row.promotion else 'No'}
</div>""", unsafe_allow_html=True)

    with st.expander("📄 Full Anomaly Dataset"):
        st.dataframe(anom_only[["date","store_id","product_id","demand","price","promotion","anomaly_type"]].sort_values("date", ascending=False),
                     use_container_width=True)
