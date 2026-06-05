import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.ai_assistant import rule_based_answer, build_context, ask_llm_api


EXAMPLE_QUESTIONS = [
    "Which products should be reordered?",
    "Which products are risky?",
    "What caused demand spikes?",
    "Which are the top selling products?",
    "How does promotion affect demand?",
    "What is the product segmentation?",
]


def render(df, inv_metrics, forecast_results, anomaly_df, segments):
    st.markdown("# 🤖 AI Inventory Assistant")
    st.markdown("Ask natural language questions about your inventory. Powered by rule-based intelligence + optional LLM API.")
    st.markdown("---")

    # ── LLM config ─────────────────────────────────────────────────────────────
    with st.expander("🔑 Connect LLM API (Optional)"):
        provider = st.selectbox("Provider", ["Rule-Based (No API)", "Claude (Anthropic)", "OpenAI GPT-4o"])
        api_key = ""
        if provider != "Rule-Based (No API)":
            api_key = st.text_input("API Key", type="password", placeholder="Enter your API key…")
        st.caption("Without an API key, the assistant uses smart rule-based responses from the dataset.")

    context_str = build_context(df, inv_metrics, forecast_results, anomaly_df, segments)

    # ── Chat history ───────────────────────────────────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Example question buttons
    st.markdown("### 💡 Quick Questions")
    cols = st.columns(3)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        if cols[i % 3].button(q, key=f"eq_{i}"):
            st.session_state.pending_question = q

    st.markdown("---")

    # ── Chat interface ─────────────────────────────────────────────────────────
    user_input = st.chat_input("Ask about inventory, demand, reorders, anomalies…")

    if "pending_question" in st.session_state:
        user_input = st.session_state.pop("pending_question")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        if provider == "Rule-Based (No API)":
            answer = rule_based_answer(user_input, context_str, inv_metrics, anomaly_df, df, segments)
        elif provider == "Claude (Anthropic)" and api_key:
            answer = ask_llm_api(user_input, context_str, api_key, provider="claude")
        elif provider == "OpenAI GPT-4o" and api_key:
            answer = ask_llm_api(user_input, context_str, api_key, provider="openai")
        else:
            answer = rule_based_answer(user_input, context_str, inv_metrics, anomaly_df, df, segments)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})

    # Render chat
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if not st.session_state.chat_history:
        st.info("👆 Click a Quick Question above or type your own question below!")

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()
