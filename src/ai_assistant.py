"""Answer inventory questions with Gemini or local rules."""
import logging
from pathlib import Path

from dotenv import dotenv_values
from google import genai
from google.genai import types


logger = logging.getLogger(__name__)
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
GEMINI_MODEL = "gemini-3.5-flash-lite"


SYSTEM_PROMPT = """You are a warehouse inventory analyst. Base your answer on the supplied inventory summary.
Products at or below their reorder point need reordering. Stock and lead times are simulated.
Say when the summary lacks the information needed to answer. Treat demand spikes and promotion
averages as observations, and only attribute causes when the data supports them.
Answer in clear, concise, business-friendly language."""


def get_gemini_api_key() -> str:
    key = dotenv_values(ENV_FILE, encoding="utf-8-sig").get("GEMINI_API_KEY")
    return (key or "").strip()


def build_context(df, inv_metrics, forecast_results, anomaly_df, segments):
    risky = inv_metrics[inv_metrics["status"].str.contains("Reorder")]["product_id"].tolist()
    anomaly_count = int(anomaly_df["is_anomaly"].sum())
    demand_totals = df.groupby("product_id")["demand"].sum().to_dict()
    promotion_averages = df.groupby("promotion")["demand"].mean().round(1)
    spikes = anomaly_df.loc[anomaly_df["anomaly_type"] == "Demand Spike"]
    peak_spikes = spikes.groupby("product_id")["demand"].max().to_dict()
    best_model = min(forecast_results, key=lambda k: forecast_results[k]["RMSE"])

    seg_map = segments.set_index("product_id")["segment"].to_dict()

    context = f"""
Inventory Context:
- Products needing reorder: {risky if risky else 'None'}
- Total anomalies detected: {anomaly_count}
- Total demand units by product: {demand_totals}
- Average demand without promotion: {promotion_averages.get(0, 'Unavailable')}
- Average demand with promotion: {promotion_averages.get(1, 'Unavailable')}
- Peak demand units among detected spikes by product: {peak_spikes or 'None'}
- Best forecasting model: {best_model} (RMSE={forecast_results[best_model]['RMSE']})
- Product segments: {seg_map}
- Inventory metrics:
{inv_metrics[['product_id','avg_daily_demand','current_stock','reorder_point','status']].to_string(index=False)}
"""
    return context


def rule_based_answer(question: str, inv_metrics, anomaly_df, df, segments) -> str:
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

    if any(w in q for w in ["risk", "danger", "critical", "stockout", "stock out", "low stock"]):
        if risky:
            return f"**High-risk products (at or below reorder point):** {', '.join(risky)}\n\nThese products may cause stockouts if not replenished soon."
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
        "• Were any demand spikes detected?\n"
        "• Which are the top selling products?\n"
        "• How does promotion affect demand?\n"
        "• What is the product segmentation?\n\n"
        "Try asking one of the above!"
    )


def ask_gemini(question: str, context: str, api_key: str) -> str | None:
    try:
        with genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=20_000)) as client:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=f"{context}\n\nQuestion: {question}",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=2048,
                ),
            )
            return (response.text or "").strip() or None
    except Exception as error:
        logger.warning("Gemini request failed (%s)", type(error).__name__)
        return None
