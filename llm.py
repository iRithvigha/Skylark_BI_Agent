"""
Groq LLM integration for intent parsing, narrative generation, and direct Q&A.

Three responsibilities:
  1. parse_intent     — extract structured query parameters from natural language.
  2. generate_narrative — produce executive summary from computed metrics.
  3. answer_from_data  — direct Q&A fallback: answer any question using raw board data.

The LLM never computes numbers in the structured pipeline. For direct Q&A (fallback),
it receives a data sample and can reason freely, but structured analysis is always preferred.
"""

import json
import pandas as pd
from groq import Groq

MODEL = "llama-3.3-70b-versatile"


class LLMError(Exception):
    """Raised when the LLM call fails or returns unparseable output."""


# ---------------------------------------------------------------------------
# 1. Intent Parsing (smarter defaults — avoids "clarification" when possible)
# ---------------------------------------------------------------------------

_INTENT_SYSTEM_PROMPT = """You are a BI intent parser for a company that uses Monday.com to track two types of boards:

1. **Deal Funnel** — Sales pipeline with deal stages (A. Lead Generated through O. Not Relevant at all), deal values, sectors (Mining, Renewables, Railways, Powerline, Construction, DSP, Others, Tender, Security and Surveillance, Manufacturing, Aviation), deal statuses (Open, Won, Dead, On Hold), and closure probability (High, Medium, Low).

2. **Work Order Tracker** — Execution tracking with nature of work (One time Project, Monthly Contract, Annual Rate Contract, Proof of Concept), execution status (Completed, Ongoing, Not Started, Pause / struck, Executed until current month, Partial Completed), billing amounts, and sectors.

Extract structured parameters from the user's natural language query.
Return ONLY valid JSON matching this schema — no commentary, no markdown fences:

{
  "intent": "pipeline" | "work_orders" | "leadership_update" | "overview" | "general_question",
  "board_type": "deal_funnel" | "work_order" | "both" | null,
  "sector": string | null,
  "period": "current_quarter" | "overall" | null,
  "deal_status": "open" | "won" | "dead" | null,
  "execution_status": string | null
}

Rules:
- If about deals, pipeline, sales, funnel, stages, won deals, conversion → intent = "pipeline", board_type = "deal_funnel"
- If about work orders, execution, billing, projects, deliveries, PO → intent = "work_orders", board_type = "work_order"
- If about leadership update or executive summary → intent = "leadership_update", board_type = "both"
- If the question is general or could apply to both boards → intent = "overview", board_type = "both"
- If the question is about specific data (who, which, list, compare) → intent = "general_question", board_type = best guess or "both"
- AVOID returning "clarification". Always try to map to one of the intents above.
- Only return clarification if the input is completely unintelligible or has zero relation to business data.
- Extract sector if mentioned. Use exact casing from the sector list above.
- If user says "this quarter" or "Q1/Q2/Q3/Q4" → period = "current_quarter"
- Extract deal_status if mentioned (for deal funnel queries)
- Extract execution_status if mentioned (for work order queries)
- Do NOT compute any metrics. Only parse intent."""


def parse_intent(api_key: str, user_query: str) -> dict:
    """
    Parse a natural language query into a structured intent dict.
    Strongly biased toward returning an actionable intent rather than "clarification".
    """
    client = Groq(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": _INTENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_query},
            ],
            temperature=0.1,
            max_tokens=250,
        )
    except Exception as exc:
        raise LLMError(f"Groq API error during intent parsing: {exc}")

    raw = response.choices[0].message.content.strip()
    parsed = _safe_parse_json(raw, fallback_intent="overview")

    # Safety net: if we still got "clarification", upgrade to "overview".
    if parsed["intent"] == "clarification":
        parsed["intent"] = "overview"
        parsed["board_type"] = "both"

    return parsed


# ---------------------------------------------------------------------------
# 2. Narrative Generation
# ---------------------------------------------------------------------------

_NARRATIVE_DEAL_PROMPT = """You are a concise BI analyst for a company's deal pipeline. Given structured pipeline metrics, generate a short executive summary (3-5 sentences).

Rules:
- State total deals, total value, and top stage clearly.
- Mention the sector filter if applied.
- If data quality issues exist (missing values), mention the risk briefly.
- Do NOT invent numbers. Use only what is provided.
- Do NOT use markdown. Plain text only.
- Keep it under 120 words."""

_NARRATIVE_WO_PROMPT = """You are a concise BI analyst for a company's work order tracker. Given structured work order metrics, generate a short executive summary (3-5 sentences).

Rules:
- State total orders, total amount, billing percentage, and collection percentage.
- Mention top execution status and sector if relevant.
- If data quality issues exist, mention the risk briefly.
- Do NOT invent numbers. Use only what is provided.
- Do NOT use markdown. Plain text only.
- Keep it under 120 words."""


def generate_narrative(api_key: str, result: dict) -> str:
    """Generate a concise executive summary from pre-computed metrics."""
    board_type = result.get("board_type", "deal_funnel")
    system_prompt = _NARRATIVE_WO_PROMPT if board_type == "work_order" else _NARRATIVE_DEAL_PROMPT

    user_content = json.dumps({
        "metrics": result["metrics"],
        "data_quality": result["quality"],
        "filters_applied": result["filters_applied"],
    }, indent=2)

    client = Groq(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            max_tokens=300,
        )
    except Exception as exc:
        raise LLMError(f"Groq API error during narrative generation: {exc}")

    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# 3. Direct Q&A Fallback — answer ANY question from raw board data
# ---------------------------------------------------------------------------

_QA_SYSTEM_PROMPT = """You are a data analyst assistant. You have access to board data from Monday.com.
Answer the user's question based ONLY on the data provided. Be concise and factual.

Rules:
- Use the data provided to answer the question directly.
- If you need to count, sum, or aggregate — do so from the data sample.
- If the data sample is too small to fully answer, mention that and answer with what you have.
- Format numbers clearly (use commas for large numbers, Rs. for Indian Rupees).
- Keep your answer under 200 words.
- If the data genuinely cannot answer the question, say so clearly and suggest what they could ask instead.
- Do NOT use markdown formatting. Plain text only."""


def answer_from_data(api_key: str, user_query: str, data_context: dict) -> str:
    """
    Direct Q&A: pass raw board data to the LLM and let it answer freely.

    Args:
        api_key: Groq API key.
        user_query: The user's original question.
        data_context: Dict with keys like "deal_funnel_sample", "work_order_sample",
                      "deal_funnel_stats", "work_order_stats".

    Returns:
        Plain text answer.
    """
    client = Groq(api_key=api_key)

    user_content = f"Question: {user_query}\n\nAvailable Data:\n{json.dumps(data_context, indent=2, default=str)}"

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": _QA_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.3,
            max_tokens=500,
        )
    except Exception as exc:
        raise LLMError(f"Groq API error during Q&A: {exc}")

    return response.choices[0].message.content.strip()


def build_data_context(
    deal_df: pd.DataFrame | None = None,
    wo_df: pd.DataFrame | None = None,
) -> dict:
    """
    Build a compact data context dict for the direct Q&A LLM call.
    Includes summary stats and a data sample (first 20 rows) for each board.
    """
    context = {}

    if deal_df is not None and not deal_df.empty:
        context["deal_funnel_stats"] = {
            "total_deals": len(deal_df),
            "statuses": deal_df["deal_status"].value_counts().to_dict() if "deal_status" in deal_df.columns else {},
            "stages": deal_df["stage"].value_counts().head(10).to_dict() if "stage" in deal_df.columns else {},
            "sectors": deal_df["sector"].value_counts().to_dict() if "sector" in deal_df.columns else {},
            "total_value": float(deal_df["deal_value"].sum()) if "deal_value" in deal_df.columns else 0,
            "owners": deal_df["owner"].value_counts().to_dict() if "owner" in deal_df.columns else {},
        }
        # Sample rows (limited to avoid token overflow).
        sample_cols = ["name", "deal_status", "stage", "sector", "deal_value", "owner", "probability"]
        avail_cols = [c for c in sample_cols if c in deal_df.columns]
        context["deal_funnel_sample"] = deal_df[avail_cols].head(20).to_dict(orient="records")

    if wo_df is not None and not wo_df.empty:
        context["work_order_stats"] = {
            "total_orders": len(wo_df),
            "execution_statuses": wo_df["execution_status"].value_counts().to_dict() if "execution_status" in wo_df.columns else {},
            "nature_of_work": wo_df["nature_of_work"].value_counts().to_dict() if "nature_of_work" in wo_df.columns else {},
            "sectors": wo_df["sector"].value_counts().to_dict() if "sector" in wo_df.columns else {},
            "total_amount": float(wo_df["amount_excl_gst"].sum()) if "amount_excl_gst" in wo_df.columns else 0,
            "total_billed": float(wo_df["billed_value"].sum()) if "billed_value" in wo_df.columns else 0,
        }
        sample_cols = ["name", "serial", "nature_of_work", "execution_status", "sector", "amount_excl_gst"]
        avail_cols = [c for c in sample_cols if c in wo_df.columns]
        context["work_order_sample"] = wo_df[avail_cols].head(20).to_dict(orient="records")

    return context


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_parse_json(raw: str, fallback_intent: str) -> dict:
    """Attempt to parse JSON from LLM output, with a safe fallback."""
    cleaned = raw
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return {
            "intent": fallback_intent,
            "board_type": "both",
            "sector": None,
            "period": None,
            "deal_status": None,
            "execution_status": None,
        }

    return {
        "intent": parsed.get("intent", fallback_intent),
        "board_type": parsed.get("board_type"),
        "sector": parsed.get("sector"),
        "period": parsed.get("period"),
        "deal_status": parsed.get("deal_status"),
        "execution_status": parsed.get("execution_status"),
    }
