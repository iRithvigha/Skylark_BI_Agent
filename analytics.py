"""
Analytics module for both Deal Funnel and Work Order boards.

All metric computation is deterministic Python. The LLM never does math.

Supported analysis:
  - Deal Funnel pipeline: stage breakdown, deal value, sector filtering,
    probability distribution, status distribution (Open/Won/Dead)
  - Work Order Tracker: execution status breakdown, billing analysis,
    nature-of-work distribution, sector breakdown
"""

import pandas as pd
from datetime import datetime


# ---------------------------------------------------------------------------
# Deal Funnel Pipeline Analytics
# ---------------------------------------------------------------------------

def analyze_deal_pipeline(
    df: pd.DataFrame,
    quality: dict,
    sector: str | None = None,
    period: str | None = None,
    deal_status: str | None = None,
) -> dict:
    """
    Compute pipeline metrics from a cleaned Deal Funnel DataFrame.

    Args:
        df: Cleaned DataFrame from monday_client.fetch_board_df.
        quality: Data quality dict.
        sector: Optional sector filter (case-insensitive).
        period: "current_quarter" to filter by tentative_close_date, or None.
        deal_status: Optional filter: "open", "won", "dead".

    Returns:
        Dict with metrics, stage_breakdown, status_breakdown, quality, filters.
    """
    original_count = len(df)

    # --- Apply filters ---
    if sector:
        sector_clean = sector.strip().lower()
        # Partial match to handle "Mining" vs "mining" etc.
        df = df[df["sector"].astype(str).str.lower().str.contains(sector_clean, na=False)]

    if deal_status:
        status_clean = deal_status.strip().capitalize()
        df = df[df["deal_status"] == status_clean]

    if period == "current_quarter":
        q_start, q_end = _current_quarter_bounds()
        date_col = df["tentative_close_date"].fillna(df["close_date"])
        mask = (date_col >= q_start) & (date_col <= q_end)
        df = df[mask]

    # --- Compute metrics ---
    total_deals = len(df)
    total_value = float(df["deal_value"].sum()) if total_deals > 0 else 0.0
    avg_deal_size = total_value / total_deals if total_deals > 0 else 0.0

    # Stage breakdown
    if total_deals > 0:
        stage_breakdown = (
            df.groupby("stage", dropna=False)
            .agg(count=("name", "size"), value=("deal_value", "sum"))
            .reset_index()
            .sort_values("count", ascending=False)
        )
        stage_breakdown.columns = ["Stage", "Deal Count", "Total Value"]
    else:
        stage_breakdown = pd.DataFrame(columns=["Stage", "Deal Count", "Total Value"])

    # Status distribution
    if total_deals > 0:
        status_breakdown = df["deal_status"].value_counts().reset_index()
        status_breakdown.columns = ["Status", "Count"]
    else:
        status_breakdown = pd.DataFrame(columns=["Status", "Count"])

    # Probability distribution
    if total_deals > 0:
        prob_breakdown = df["probability"].value_counts().reset_index()
        prob_breakdown.columns = ["Probability", "Count"]
    else:
        prob_breakdown = pd.DataFrame(columns=["Probability", "Count"])

    # Top sectors by value
    if total_deals > 0:
        sector_values = (
            df.groupby("sector", dropna=False)
            .agg(count=("name", "size"), value=("deal_value", "sum"))
            .reset_index()
            .sort_values("value", ascending=False)
        )
        sector_values.columns = ["Sector", "Deal Count", "Total Value"]
    else:
        sector_values = pd.DataFrame(columns=["Sector", "Deal Count", "Total Value"])

    return {
        "board_type": "deal_funnel",
        "metrics": {
            "total_deals": total_deals,
            "total_value": round(total_value, 2),
            "avg_deal_size": round(avg_deal_size, 2),
        },
        "stage_breakdown": stage_breakdown,
        "status_breakdown": status_breakdown,
        "probability_breakdown": prob_breakdown,
        "sector_breakdown": sector_values,
        "filters_applied": {
            "sector": sector or "all",
            "period": period or "overall",
            "deal_status": deal_status or "all",
        },
        "quality": quality,
        "filtered_count": total_deals,
        "original_count": original_count,
    }


# ---------------------------------------------------------------------------
# Work Order Analytics
# ---------------------------------------------------------------------------

def analyze_work_orders(
    df: pd.DataFrame,
    quality: dict,
    sector: str | None = None,
    execution_status: str | None = None,
) -> dict:
    """
    Compute work order metrics from a cleaned Work Order DataFrame.

    Args:
        df: Cleaned DataFrame from monday_client.fetch_board_df.
        quality: Data quality dict.
        sector: Optional sector filter.
        execution_status: Optional filter (e.g. "Completed", "Ongoing").

    Returns:
        Dict with metrics, status_breakdown, nature_breakdown, quality, filters.
    """
    original_count = len(df)

    if sector:
        sector_clean = sector.strip().lower()
        df = df[df["sector"].astype(str).str.lower().str.contains(sector_clean, na=False)]

    if execution_status:
        status_clean = execution_status.strip().lower()
        df = df[df["execution_status"].astype(str).str.lower().str.contains(status_clean, na=False)]

    total_orders = len(df)
    total_amount = float(df["amount_excl_gst"].sum()) if total_orders > 0 else 0.0
    total_billed = float(df["billed_value"].sum()) if total_orders > 0 else 0.0
    total_collected = float(df["collected_amount"].sum()) if total_orders > 0 else 0.0
    billing_ratio = (total_billed / total_amount * 100) if total_amount > 0 else 0.0
    collection_ratio = (total_collected / total_billed * 100) if total_billed > 0 else 0.0

    # Execution status breakdown
    if total_orders > 0:
        status_breakdown = (
            df.groupby("execution_status", dropna=False)
            .agg(count=("name", "size"), value=("amount_excl_gst", "sum"))
            .reset_index()
            .sort_values("count", ascending=False)
        )
        status_breakdown.columns = ["Execution Status", "Order Count", "Total Value"]
    else:
        status_breakdown = pd.DataFrame(columns=["Execution Status", "Order Count", "Total Value"])

    # Nature of work breakdown
    if total_orders > 0:
        nature_breakdown = df["nature_of_work"].value_counts().reset_index()
        nature_breakdown.columns = ["Nature of Work", "Count"]
    else:
        nature_breakdown = pd.DataFrame(columns=["Nature of Work", "Count"])

    # Sector breakdown
    if total_orders > 0:
        sector_values = (
            df.groupby("sector", dropna=False)
            .agg(count=("name", "size"), value=("amount_excl_gst", "sum"))
            .reset_index()
            .sort_values("value", ascending=False)
        )
        sector_values.columns = ["Sector", "Order Count", "Total Value"]
    else:
        sector_values = pd.DataFrame(columns=["Sector", "Order Count", "Total Value"])

    return {
        "board_type": "work_order",
        "metrics": {
            "total_orders": total_orders,
            "total_amount": round(total_amount, 2),
            "total_billed": round(total_billed, 2),
            "total_collected": round(total_collected, 2),
            "billing_percentage": round(billing_ratio, 1),
            "collection_percentage": round(collection_ratio, 1),
        },
        "status_breakdown": status_breakdown,
        "nature_breakdown": nature_breakdown,
        "sector_breakdown": sector_values,
        "filters_applied": {
            "sector": sector or "all",
            "execution_status": execution_status or "all",
        },
        "quality": quality,
        "filtered_count": total_orders,
        "original_count": original_count,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _current_quarter_bounds() -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (start, end) Timestamps for the current calendar quarter."""
    now = datetime.now()
    quarter = (now.month - 1) // 3
    q_start_month = quarter * 3 + 1
    q_start = pd.Timestamp(year=now.year, month=q_start_month, day=1)

    if q_start_month + 3 > 12:
        q_end = pd.Timestamp(year=now.year + 1, month=1, day=1) - pd.Timedelta(days=1)
    else:
        q_end = pd.Timestamp(year=now.year, month=q_start_month + 3, day=1) - pd.Timedelta(days=1)

    return q_start, q_end
