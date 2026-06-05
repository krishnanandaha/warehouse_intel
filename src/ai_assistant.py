"""
AI Inventory Assistant — LLM-ready modular implementation.
Currently uses rule-based answers. Plug in any LLM API key to upgrade.
"""
import pandas as pd


SYSTEM_PROMPT = """You are an expert warehouse inventory analyst.
You have access to demand, stock, forecasting, and anomaly data.
Answer in clear, business-friendly language. Be concise and actionable."""


def build_context(df, inv_metrics, forecast_results, anomaly_df, segments):
    risky = inv_metrics[inv_metrics["status"].str.contains("Reorder")]["product_id"].tolist()
    anomaly_count = int(anomaly_df["is_anomaly"].sum())
    top_product = df.groupby("product_id")["demand"].sum().idxmax()
    best_model = min(forecast_results, key=lambda k: forecast_results[k]["RMSE"])

    seg_map = segments.set_index("product_id")["segment"].to_dict()

    context = f"""
Inventory Context:
- Products needing reorder: {risky if risky else 'None'}
- Total anomalies detected: {anomaly_count}
- Top selling product: {top_product}
- Best forecasting model: {best_model} (RMSE={forecast_results[best_model]['RMSE']})
- Product segments: {seg_map}
- Inventory metrics:
{inv_metrics[['product_id','avg_daily_demand','current_stock','reorder_point','status']].to_string(index=False)}
"""
    return context


def rule_based_answer(question: str, context_str: str, inv_metrics, anomaly_df, df, segments) -> str:
    q = question.lower()
    risky = inv_metrics[inv_metrics["status"].str.contains("Reorder")]["product_id"].tolist()

    if any(w in q for w in ["reorder", "restock", "order"]):
        if risky:
            rows = inv_metrics[inv_metrics["product_id"].isin(risky)]
            lines = []
            for _, r in rows.iterrows():
                lines.append(f"• **{r.product_id}**: Stock={r.current_stock}, ROP={r.reorder_point}, Gap={r.stock_gap:.0f} units")
            return "**Products that need immediate reordering:**\n\n" + "\n".join(lines)
        return "✅ All products are currently above their reorder points. No action needed."

    if any(w in q for w in ["risk", "risky", "danger", "critical"]):
        if risky:
            return f"**High-risk products (below reorder point):** {', '.join(risky)}\n\nThese products may cause stockouts if not replenished soon."
        return "No products are currently at risk. All stock levels are healthy."

    if any(w in q for w in ["demand increase", "spike", "surge", "anomal"]):
        spikes = anomaly_df[anomaly_df["anomaly_type"] == "Demand Spike"]
        if not spikes.empty:
            top = spikes.groupby("product_id")["demand"].max().sort_values(ascending=False)
            return f"**Demand spikes detected:**\n\n" + "\n".join([f"• {p}: peak demand = {v}" for p, v in top.items()])
        return "No significant demand spikes detected in the current dataset."

    if any(w in q for w in ["top", "best", "highest sell"]):
        top = df.groupby("product_id")["demand"].sum().sort_values(ascending=False)
        return "**Products by total demand (highest to lowest):**\n\n" + "\n".join([f"• {p}: {v:,} units" for p, v in top.items()])

    if any(w in q for w in ["slow", "fast", "segment", "moving"]):
        seg_grp = segments.groupby("segment")["product_id"].apply(list)
        return "**Product Segmentation:**\n\n" + "\n".join([f"• **{seg}**: {', '.join(prods)}" for seg, prods in seg_grp.items()])

    if any(w in q for w in ["promot", "discount", "sale"]):
        promo = df.groupby("promotion")["demand"].mean().round(1)
        uplift = round((promo.get(1, 0) - promo.get(0, 0)) / max(promo.get(0, 1), 1) * 100, 1)
        return f"**Promotion Impact Analysis:**\n\n• Avg demand without promotion: {promo.get(0, 'N/A')} units\n• Avg demand with promotion: {promo.get(1, 'N/A')} units\n• Demand uplift: **{uplift}%**"

    # Fallback
    return (
        "I can answer questions about:\n\n"
        "• Which products need reordering?\n"
        "• Which products are risky?\n"
        "• What caused demand increases / spikes?\n"
        "• Which are the top selling products?\n"
        "• How does promotion affect demand?\n"
        "• What is the product segmentation?\n\n"
        "Try asking one of the above!"
    )


def ask_llm_api(question: str, context_str: str, api_key: str, provider: str = "claude") -> str:
    """Placeholder for LLM API integration. Swap in real calls here."""
    if provider == "claude":
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            message = client.messages.create(
                model="claude-opus-4-6",
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": f"{context_str}\n\nQuestion: {question}"}],
            )
            return message.content[0].text
        except Exception as e:
            return f"Claude API error: {e}"

    elif provider == "openai":
        try:
            import openai
            openai.api_key = api_key
            resp = openai.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"{context_str}\n\nQuestion: {question}"},
                ],
                max_tokens=512,
            )
            return resp.choices[0].message.content
        except Exception as e:
            return f"OpenAI API error: {e}"

    return "Provider not supported."
