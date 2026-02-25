"""
Monday.com NLP BI Chatbot — Streamlit Application.

Always-answer architecture with 3 fallback layers:
  Layer 1: Structured analysis (pipeline/work order metrics + LLM narrative)
  Layer 2: Full overview of both boards (when intent is vague)
  Layer 3: Direct LLM Q&A on raw data (catches everything else)

Data sourcing:
  - Primary: Live Monday.com API (if credentials provided)
  - Fallback: Local CSV files (always available)
"""

import os

# Load .env file manually (no external dependency needed).
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())

import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from data_loader import load_deal_funnel, load_work_orders, DataLoadError
from analytics import analyze_deal_pipeline, analyze_work_orders
from llm import (
    parse_intent, generate_narrative, answer_from_data,
    build_data_context, LLMError,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Monday.com BI Chatbot",
    page_icon=None,
    layout="wide",
)

st.title("Monday.com Pipeline Intelligence")
st.caption("Ask any question about your deals pipeline or work orders. Answers guaranteed.")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Configuration")

    monday_key = st.text_input(
        "Monday.com API Key",
        type="password",
        value=os.environ.get("MONDAY_API_KEY", ""),
        help="Optional. Without it, CSV data is used.",
    )

    groq_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Required for AI-powered analysis.",
    )

    st.divider()
    st.subheader("Board IDs (Optional)")
    st.caption("Leave blank to use CSV data.")

    deal_board_id = st.text_input(
        "Deal Funnel Board ID",
        value=os.environ.get("DEAL_BOARD_ID", ""),
    )

    wo_board_id = st.text_input(
        "Work Order Board ID",
        value=os.environ.get("WO_BOARD_ID", ""),
    )

    st.divider()
    st.markdown("**Data source:** API if credentials provided, CSV fallback otherwise.")

# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------

user_query = st.text_input(
    "Ask a question",
    placeholder='e.g. "How\'s our pipeline for mining?" or "Who owns the most deals?"',
)

run_button = st.button("Analyze")


# ===========================================================================
# Rendering Functions (defined before orchestration)
# ===========================================================================

def render_quality(quality: dict, board_type: str):
    """Render data quality notes section."""
    st.subheader("Data Quality Notes")
    total = quality.get("total_rows", 0)
    score = quality.get("quality_score", None)
    notes = []

    if board_type == "deal_funnel":
        if quality.get("missing_deal_value", 0) > 0:
            notes.append(f"- {quality['missing_deal_value']}/{total} deals missing value data.")
        if quality.get("missing_close_date", 0) > 0:
            notes.append(f"- {quality['missing_close_date']}/{total} deals missing close date.")
        if quality.get("missing_sector", 0) > 0:
            notes.append(f"- {quality['missing_sector']}/{total} deals missing sector.")
        if quality.get("missing_stage", 0) > 0:
            notes.append(f"- {quality['missing_stage']}/{total} deals missing stage.")
    else:
        if quality.get("missing_amount", 0) > 0:
            notes.append(f"- {quality['missing_amount']}/{total} orders missing amount data.")
        if quality.get("missing_execution_status", 0) > 0:
            notes.append(f"- {quality['missing_execution_status']}/{total} orders missing execution status.")
        if quality.get("missing_sector", 0) > 0:
            notes.append(f"- {quality['missing_sector']}/{total} orders missing sector.")

    if quality.get("duplicate_rows", 0) > 0:
        notes.append(f"- {quality['duplicate_rows']} potential duplicate rows detected.")

    if score is not None:
        if notes:
            st.warning(f"Data quality score: {score}%")
            st.markdown("\n".join(notes))
        else:
            st.success(f"Data quality score: {score}% — No issues detected.")
    elif notes:
        st.warning("Data quality issues:")
        st.markdown("\n".join(notes))
    else:
        st.success("All critical fields populated.")


def render_deal_results(result: dict, narrative: str):
    """Render Deal Funnel pipeline results."""
    metrics = result["metrics"]

    st.subheader("Executive Summary")
    st.write(narrative)
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Deals", f"{metrics['total_deals']:,}")
    col2.metric("Total Pipeline Value", f"Rs. {metrics['total_value']:,.0f}")
    col3.metric("Avg Deal Size", f"Rs. {metrics['avg_deal_size']:,.0f}")
    st.divider()

    stage_df = result["stage_breakdown"]
    st.subheader("Stage Breakdown")
    if not stage_df.empty:
        st.dataframe(stage_df, width="stretch", hide_index=True)
    st.divider()

    st.subheader("Deals by Stage")
    if not stage_df.empty:
        fig, ax = plt.subplots(figsize=(10, max(4, len(stage_df) * 0.4)))
        ax.barh(stage_df["Stage"].astype(str), stage_df["Deal Count"], color="#4A90D9")
        ax.set_xlabel("Number of Deals")
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Deal Status Distribution")
        status_df = result.get("status_breakdown")
        if status_df is not None and not status_df.empty:
            st.dataframe(status_df, width="stretch", hide_index=True)
    with col_b:
        st.subheader("Sector Breakdown")
        sector_df = result.get("sector_breakdown")
        if sector_df is not None and not sector_df.empty:
            st.dataframe(sector_df, width="stretch", hide_index=True)
    st.divider()

    render_quality(result["quality"], "deal_funnel")

    with st.expander("Filters Applied"):
        st.json(result["filters_applied"])


def render_wo_results(result: dict, narrative: str):
    """Render Work Order Tracker results."""
    metrics = result["metrics"]

    st.subheader("Executive Summary")
    st.write(narrative)
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Orders", f"{metrics['total_orders']:,}")
    col2.metric("Total Value (Excl GST)", f"Rs. {metrics['total_amount']:,.0f}")
    col3.metric("Billed Value", f"Rs. {metrics['total_billed']:,.0f}")

    col4, col5, col6 = st.columns(3)
    col4.metric("Collected", f"Rs. {metrics['total_collected']:,.0f}")
    col5.metric("Billing %", f"{metrics['billing_percentage']}%")
    col6.metric("Collection %", f"{metrics['collection_percentage']}%")
    st.divider()

    status_df = result["status_breakdown"]
    st.subheader("Execution Status Breakdown")
    if not status_df.empty:
        st.dataframe(status_df, width="stretch", hide_index=True)
    st.divider()

    st.subheader("Orders by Execution Status")
    if not status_df.empty:
        fig, ax = plt.subplots(figsize=(10, max(4, len(status_df) * 0.5)))
        ax.barh(status_df["Execution Status"].astype(str), status_df["Order Count"], color="#2ECC71")
        ax.set_xlabel("Number of Orders")
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Nature of Work")
        nature_df = result.get("nature_breakdown")
        if nature_df is not None and not nature_df.empty:
            st.dataframe(nature_df, width="stretch", hide_index=True)
    with col_b:
        st.subheader("Sector Breakdown")
        sector_df = result.get("sector_breakdown")
        if sector_df is not None and not sector_df.empty:
            st.dataframe(sector_df, width="stretch", hide_index=True)
    st.divider()

    render_quality(result["quality"], "work_order")

    with st.expander("Filters Applied"):
        st.json(result["filters_applied"])


# ===========================================================================
# Handler Functions (defined before orchestration)
# ===========================================================================

def handle_pipeline(intent: dict, deal_data: dict, api_key: str):
    """Structured pipeline analysis on deal funnel data."""
    result = analyze_deal_pipeline(
        deal_data["df"], deal_data["quality"],
        sector=intent.get("sector"),
        period=intent.get("period"),
        deal_status=intent.get("deal_status"),
    )

    if result["metrics"]["total_deals"] == 0:
        st.warning("No deals matched your specific filters. Showing overall pipeline instead.")
        result = analyze_deal_pipeline(deal_data["df"], deal_data["quality"])

    with st.spinner("Generating summary..."):
        try:
            narrative = generate_narrative(api_key, result)
        except LLMError:
            m = result["metrics"]
            narrative = f"Pipeline has {m['total_deals']} deals worth Rs. {m['total_value']:,.0f} total."

    render_deal_results(result, narrative)


def handle_work_orders(intent: dict, wo_data: dict, api_key: str):
    """Structured work order analysis."""
    result = analyze_work_orders(
        wo_data["df"], wo_data["quality"],
        sector=intent.get("sector"),
        execution_status=intent.get("execution_status"),
    )

    if result["metrics"]["total_orders"] == 0:
        st.warning("No orders matched your filters. Showing all work orders instead.")
        result = analyze_work_orders(wo_data["df"], wo_data["quality"])

    with st.spinner("Generating summary..."):
        try:
            narrative = generate_narrative(api_key, result)
        except LLMError:
            m = result["metrics"]
            narrative = f"Work orders total {m['total_orders']} orders worth Rs. {m['total_amount']:,.0f}."

    render_wo_results(result, narrative)


def handle_overview(deal_data, wo_data, api_key: str):
    """Show overview of both boards."""
    if deal_data:
        st.subheader("Deal Funnel Overview")
        result = analyze_deal_pipeline(deal_data["df"], deal_data["quality"])
        try:
            narrative = generate_narrative(api_key, result)
        except LLMError:
            narrative = f"{result['metrics']['total_deals']} deals, Rs. {result['metrics']['total_value']:,.0f} total."
        render_deal_results(result, narrative)

    if wo_data:
        st.subheader("Work Order Overview")
        result = analyze_work_orders(wo_data["df"], wo_data["quality"])
        try:
            narrative = generate_narrative(api_key, result)
        except LLMError:
            narrative = f"{result['metrics']['total_orders']} orders, Rs. {result['metrics']['total_amount']:,.0f} total."
        render_wo_results(result, narrative)


def handle_general_qa(query: str, deal_data, wo_data, api_key: str):
    """Answer any question by passing board data directly to the LLM."""
    deal_df = deal_data["df"] if deal_data else None
    wo_df = wo_data["df"] if wo_data else None
    context = build_data_context(deal_df, wo_df)

    with st.spinner("Analyzing your data to answer..."):
        try:
            answer = answer_from_data(api_key, query, context)
        except LLMError as exc:
            st.error(f"Could not generate answer: {exc}")
            st.stop()

    st.subheader("Answer")
    st.write(answer)
    st.divider()

    if deal_data:
        df = deal_data["df"]
        col1, col2 = st.columns(2)
        col1.metric("Total Deals", len(df))
        val = f"Rs. {df['deal_value'].sum():,.0f}" if "deal_value" in df.columns else "N/A"
        col2.metric("Total Pipeline Value", val)

    if wo_data:
        df = wo_data["df"]
        col1, col2 = st.columns(2)
        col1.metric("Total Work Orders", len(df))
        val = f"Rs. {df['amount_excl_gst'].sum():,.0f}" if "amount_excl_gst" in df.columns else "N/A"
        col2.metric("Total WO Value", val)

    if deal_data:
        with st.expander("Deal Funnel Data"):
            st.dataframe(deal_data["df"], width="stretch", hide_index=True)
    if wo_data:
        with st.expander("Work Order Data"):
            st.dataframe(wo_data["df"], width="stretch", hide_index=True)


# ===========================================================================
# Orchestration — Always Answer (runs when button is clicked)
# ===========================================================================

if run_button:
    if not groq_key:
        st.error("Groq API key is required for AI-powered analysis.")
        st.stop()
    if not user_query.strip():
        st.error("Please enter a question.")
        st.stop()

    # Step 1: Parse intent
    with st.spinner("Understanding your question..."):
        try:
            intent = parse_intent(groq_key, user_query)
        except LLMError as exc:
            st.error(f"Intent parsing failed: {exc}")
            st.stop()

    intent_type = intent["intent"]
    board_type = intent.get("board_type") or "both"

    # Step 2: Load data (API or CSV — always succeeds if CSVs exist)
    deal_data = None
    wo_data = None

    if board_type in ("deal_funnel", "both"):
        with st.spinner("Loading deal funnel data..."):
            try:
                df, quality, source = load_deal_funnel(monday_key, deal_board_id)
                deal_data = {"df": df, "quality": quality, "source": source}
            except DataLoadError as exc:
                if board_type == "deal_funnel":
                    st.warning(f"Deal data unavailable: {exc}")

    if board_type in ("work_order", "both"):
        with st.spinner("Loading work order data..."):
            try:
                df, quality, source = load_work_orders(monday_key, wo_board_id)
                wo_data = {"df": df, "quality": quality, "source": source}
            except DataLoadError as exc:
                if board_type == "work_order":
                    st.warning(f"Work order data unavailable: {exc}")

    if not deal_data and not wo_data:
        st.error("No data available. Provide API credentials or ensure CSV files are in the project directory.")
        st.stop()

    # Data source indicator
    sources = []
    if deal_data:
        sources.append(f"Deal Funnel ({deal_data['source'].upper()})")
    if wo_data:
        sources.append(f"Work Orders ({wo_data['source'].upper()})")
    st.info(f"Data source: {', '.join(sources)}")

    # Step 3: Route to handler
    if intent_type == "pipeline" and deal_data:
        handle_pipeline(intent, deal_data, groq_key)
    elif intent_type == "work_orders" and wo_data:
        handle_work_orders(intent, wo_data, groq_key)
    elif intent_type in ("leadership_update", "overview"):
        handle_overview(deal_data, wo_data, groq_key)
    elif intent_type == "general_question":
        handle_general_qa(user_query, deal_data, wo_data, groq_key)
    else:
        # Ultimate fallback
        if deal_data:
            handle_pipeline(intent, deal_data, groq_key)
        elif wo_data:
            handle_work_orders(intent, wo_data, groq_key)
        else:
            handle_general_qa(user_query, deal_data, wo_data, groq_key)
