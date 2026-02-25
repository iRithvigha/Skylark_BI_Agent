"""
Monday.com GraphQL client.

Fetches board items via the public GraphQL API and converts them
to cleaned pandas DataFrames. Column IDs are the REAL IDs from the
Monday.com API, discovered via column query.

Supports two board types:
  - Deal Funnel (board 5026845374)
  - Work Order Tracker (board 5026845383)
"""

import requests
import pandas as pd
import numpy as np

MONDAY_API_URL = "https://api.monday.com/v2"
REQUEST_TIMEOUT = 30

# ---------------------------------------------------------------------------
# Column ID → clean name mappings
# These are the REAL column IDs from the Monday.com API.
# ---------------------------------------------------------------------------

DEAL_FUNNEL_COLUMNS = {
    "color_mm0xk66a":    "owner",             # Owner code (status type)
    "dropdown_mm0xsb2v": "client",            # Client Code (dropdown)
    "color_mm0x41f8":    "deal_status",        # Deal Status (status: Open/Won/Dead)
    "date_mm0xspxb":     "close_date",         # Close Date (A)
    "numeric_mm0xcxvj":  "probability",        # Closure Probability (numeric 0.0)
    "numeric_mm0x7qgn":  "deal_value",         # Masked Deal value (numeric)
    "date_mm0x40qz":     "tentative_close_date", # Tentative Close Date
    "color_mm0x90tn":    "stage",              # Deal Stage (status: B. Sales Qualified...)
    "color_mm0xa69t":    "product",            # Product deal (status)
    "color_mm0xnyk1":    "sector",             # Sector/service (status: Mining, etc.)
    "date_mm0xcgrr":     "created_date",       # Created Date
}

WORK_ORDER_COLUMNS = {
    "dropdown_mm0xp2qg": "customer",           # Customer Name Code (Unnamed: 1)
    "dropdown_mm0xnb2p": "serial",             # Serial # (Unnamed: 2)
    "color_mm0xp80k":    "nature_of_work",     # Nature of Work (Unnamed: 3)
    "color_mm0xp79a":    "last_executed_month", # Last executed month (Unnamed: 4)
    "color_mm0xkg5g":    "execution_status",   # Execution Status (Unnamed: 5)
    "date_mm0xh2hd":     "delivery_date",      # Data Delivery Date (Unnamed: 6)
    "date_mm0xq0tt":     "po_date",            # Date of PO/LOI (Unnamed: 7)
    "color_mm0x72eq":    "document_type",       # Document Type (Unnamed: 8)
    "date_mm0xp402":     "start_date",          # Probable Start Date (Unnamed: 9)
    "date_mm0xgfm7":     "end_date",            # Probable End Date (Unnamed: 10)
    "color_mm0x7xk7":    "owner",              # BD/KAM Personnel code (Unnamed: 11)
    "color_mm0xyg9k":    "sector",             # Sector (Unnamed: 12)
    "color_mm0xjhvj":    "type_of_work",       # Type of Work (Unnamed: 13)
    "date_mm0x5aq5":     "last_invoice_date",   # Last invoice date (Unnamed: 15)
    "numeric_mm0xwnkm":  "amount_excl_gst",    # Amount in Rupees excl GST (Unnamed: 17)
    "numeric_mm0xjb0j":  "amount_incl_gst",    # Amount in Rupees incl GST (Unnamed: 18)
    "numeric_mm0x1cm2":  "billed_value",        # Billed Value excl GST (Unnamed: 19)
    "numeric_mm0xadyv":  "billed_incl_gst",     # Billed Value incl GST (Unnamed: 20)
    "numeric_mm0x75g8":  "collected_amount",    # Collected Amount incl GST (Unnamed: 21)
    "numeric_mm0x2ytt":  "to_bill_excl",        # Amount to be billed excl (Unnamed: 22)
    "numeric_mm0xqwb4":  "to_bill_incl",        # Amount to be billed incl (Unnamed: 23)
    "numeric_mm0xy74a":  "amount_receivable",   # Amount Receivable (Unnamed: 24)
    "numeric_mm0xfmhr":  "quantity_billed",     # Quantity billed (Unnamed: 29)
    "color_mm0xt6s":     "wo_status",           # WO Status (billed) (Unnamed: 34)
    "color_mm0xqkyt":    "collection_status",   # Collection status (Unnamed: 35)
    "color_mm0xg6bx":    "billing_status",      # Billing Status (Unnamed: 37)
}

# Known garbage row names to skip (CSV header imported as data).
_GARBAGE_ITEM_NAMES = {
    "Deal name masked",
    "Deal Name",
    "Unnamed: 0",
    "",
}

# Values that appear as column data when a header row leaks through.
_GARBAGE_STATUS_VALUES = {"Deal Status", "Execution Status", "Nature of Work"}


class MondayAPIError(Exception):
    """Raised for any Monday.com API-level error."""


def fetch_board_df(api_key: str, board_id: str, board_type: str = "deal_funnel") -> tuple[pd.DataFrame, dict]:
    """
    Fetch items from a Monday.com board and return a cleaned DataFrame.

    Args:
        api_key: Monday.com API token.
        board_id: Numeric board ID.
        board_type: "deal_funnel" or "work_order".

    Returns:
        (df, quality) where quality tracks missing value counts.
    """
    raw = _fetch_raw(api_key, board_id)

    if board_type == "work_order":
        col_map = WORK_ORDER_COLUMNS
    else:
        col_map = DEAL_FUNNEL_COLUMNS

    df = _to_dataframe(raw, col_map)

    # Remove garbage header rows.
    df = df[~df["name"].isin(_GARBAGE_ITEM_NAMES)].reset_index(drop=True)

    if board_type == "work_order":
        df = _clean_work_order(df)
        quality = _quality_work_order(df)
    else:
        df = _clean_deal_funnel(df)
        quality = _quality_deal_funnel(df)

    return df, quality


def _fetch_raw(api_key: str, board_id: str) -> dict:
    """Execute the GraphQL query and return parsed JSON."""
    board_id = board_id.strip()
    if not board_id.isdigit():
        raise MondayAPIError(f"Invalid Board ID '{board_id}'. Must be numeric.")

    # Use cursor-based pagination to get ALL items.
    query = f"""
    query {{
        boards(ids: {board_id}) {{
            name
            items_page(limit: 500) {{
                cursor
                items {{
                    id
                    name
                    column_values {{
                        id
                        text
                        type
                    }}
                }}
            }}
        }}
    }}
    """

    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(
            MONDAY_API_URL,
            json={"query": query},
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.Timeout:
        raise MondayAPIError("Request to Monday.com timed out. Try again.")
    except requests.exceptions.ConnectionError:
        raise MondayAPIError("Could not connect to Monday.com. Check your network.")

    if resp.status_code == 401:
        raise MondayAPIError("Authentication failed. Check your Monday.com API key.")
    if resp.status_code != 200:
        raise MondayAPIError(f"Monday.com returned HTTP {resp.status_code}: {resp.text[:200]}")

    data = resp.json()
    if "errors" in data:
        msgs = "; ".join(e.get("message", str(e)) for e in data["errors"])
        raise MondayAPIError(f"GraphQL errors: {msgs}")

    boards = data.get("data", {}).get("boards", [])
    if not boards:
        raise MondayAPIError("No board found with that ID.")

    items = boards[0].get("items_page", {}).get("items", [])
    if not items:
        raise MondayAPIError(f"Board '{boards[0].get('name', '')}' has no items.")

    return {"board_name": boards[0]["name"], "items": items}


def _to_dataframe(raw: dict, column_map: dict) -> pd.DataFrame:
    """Convert raw Monday.com items into a flat DataFrame."""
    rows = []
    for item in raw["items"]:
        row = {"name": item["name"]}
        for col in item.get("column_values", []):
            col_id = col["id"]
            if col_id in column_map:
                mapped_name = column_map[col_id]
                if mapped_name not in row:
                    val = col.get("text", "")
                    row[mapped_name] = val if val else None
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# NA sentinel values
# ---------------------------------------------------------------------------
_NA_VALS = {"none", "nan", "", "None", "NaN", "null", "N/A", "n/a", "-"}


def _str_clean(series: pd.Series) -> pd.Series:
    """Strip whitespace and replace sentinel values with NA."""
    return (
        series.astype(str).str.strip()
        .replace({s: pd.NA for s in _NA_VALS})
    )


# ---------------------------------------------------------------------------
# Deal Funnel cleaning
# ---------------------------------------------------------------------------

_DEAL_COLS = ["name", "deal_status", "close_date", "probability",
              "deal_value", "tentative_close_date", "stage",
              "product", "sector", "created_date", "owner", "client"]


def _clean_deal_funnel(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the Deal Funnel DataFrame."""
    for col in _DEAL_COLS:
        if col not in df.columns:
            df[col] = None

    df["sector"] = _str_clean(df["sector"])
    df["stage"] = _str_clean(df["stage"])
    df["deal_status"] = _str_clean(df["deal_status"])
    df["owner"] = _str_clean(df["owner"])
    df["product"] = _str_clean(df["product"])

    df["deal_value"] = pd.to_numeric(df["deal_value"], errors="coerce")
    df["probability"] = pd.to_numeric(df["probability"], errors="coerce")
    df["close_date"] = pd.to_datetime(df["close_date"], errors="coerce")
    df["tentative_close_date"] = pd.to_datetime(df["tentative_close_date"], errors="coerce")
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    return df


def _quality_deal_funnel(df: pd.DataFrame) -> dict:
    total = len(df)
    return {
        "total_rows": total,
        "missing_deal_value": int(df["deal_value"].isna().sum()),
        "missing_close_date": int(df["close_date"].isna().sum()),
        "missing_sector": int(df["sector"].isna().sum()),
        "missing_stage": int(df["stage"].isna().sum()),
        "quality_score": round((1 - (df["deal_value"].isna().sum() + df["sector"].isna().sum() + df["stage"].isna().sum()) / (total * 3)) * 100, 1) if total > 0 else 0,
    }


# ---------------------------------------------------------------------------
# Work Order cleaning
# ---------------------------------------------------------------------------

_WO_COLS = ["name", "customer", "serial", "nature_of_work",
            "execution_status", "delivery_date", "po_date",
            "sector", "type_of_work", "amount_excl_gst",
            "billed_value", "collected_amount", "owner",
            "wo_status", "billing_status"]


def _clean_work_order(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the Work Order Tracker DataFrame."""
    for col in _WO_COLS:
        if col not in df.columns:
            df[col] = None

    df["sector"] = _str_clean(df["sector"])
    df["execution_status"] = _str_clean(df["execution_status"])
    df["nature_of_work"] = _str_clean(df["nature_of_work"])
    df["type_of_work"] = _str_clean(df["type_of_work"])
    df["owner"] = _str_clean(df["owner"])
    df["wo_status"] = _str_clean(df["wo_status"])
    df["billing_status"] = _str_clean(df["billing_status"])

    df["amount_excl_gst"] = pd.to_numeric(df["amount_excl_gst"], errors="coerce")
    df["billed_value"] = pd.to_numeric(df["billed_value"], errors="coerce")
    df["collected_amount"] = pd.to_numeric(df["collected_amount"], errors="coerce")
    df["delivery_date"] = pd.to_datetime(df["delivery_date"], errors="coerce")
    df["po_date"] = pd.to_datetime(df["po_date"], errors="coerce")
    return df


def _quality_work_order(df: pd.DataFrame) -> dict:
    total = len(df)
    return {
        "total_rows": total,
        "missing_amount": int(df["amount_excl_gst"].isna().sum()),
        "missing_execution_status": int(df["execution_status"].isna().sum()),
        "missing_sector": int(df["sector"].isna().sum()),
        "missing_delivery_date": int(df["delivery_date"].isna().sum()),
        "quality_score": round((1 - (df["amount_excl_gst"].isna().sum() + df["execution_status"].isna().sum() + df["sector"].isna().sum()) / (total * 3)) * 100, 1) if total > 0 else 0,
    }
