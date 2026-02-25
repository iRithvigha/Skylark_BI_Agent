"""
Data loader — API-first with CSV fallback.

Priority:
  1. Live Monday.com API (always tried first)
  2. Local CSV files (if API fails or no credentials)
"""

import os
import pandas as pd
from monday_client import fetch_board_df, MondayAPIError

# CSV paths relative to this file's directory.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEAL_CSV = os.path.join(_BASE_DIR, "Deal_funnel_Data.csv")
WO_CSV = os.path.join(_BASE_DIR, "Work_Order_Tracker_Data.csv")


class DataLoadError(Exception):
    """Raised when neither API nor CSV can provide data."""


def load_deal_funnel(api_key: str = "", board_id: str = "") -> tuple[pd.DataFrame, dict, str]:
    """Load Deal Funnel data from API first, CSV fallback."""
    if api_key and board_id and board_id.strip().isdigit():
        try:
            df, quality = fetch_board_df(api_key, board_id, "deal_funnel")
            if len(df) > 0:
                return df, quality, "api"
        except MondayAPIError:
            pass

    if os.path.exists(DEAL_CSV):
        df = pd.read_csv(DEAL_CSV, encoding="utf-8", on_bad_lines="skip")
        rename = {
            "Deal Name": "name", "Owner code": "owner", "Client Code": "client",
            "Deal Status": "deal_status", "Close Date (A)": "close_date",
            "Closure Probability": "probability", "Masked Deal value": "deal_value",
            "Tentative Close Date": "tentative_close_date", "Deal Stage": "stage",
            "Product deal": "product", "Sector/service": "sector", "Created Date": "created_date",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        df["deal_value"] = pd.to_numeric(df["deal_value"], errors="coerce")
        quality = {"total_rows": len(df), "missing_deal_value": int(df["deal_value"].isna().sum()),
                    "missing_sector": 0, "missing_stage": 0, "missing_close_date": 0, "quality_score": 50.0}
        return df, quality, "csv"

    raise DataLoadError("No Deal Funnel data available.")


def load_work_orders(api_key: str = "", board_id: str = "") -> tuple[pd.DataFrame, dict, str]:
    """Load Work Order data from API first, CSV fallback."""
    if api_key and board_id and board_id.strip().isdigit():
        try:
            df, quality = fetch_board_df(api_key, board_id, "work_order")
            if len(df) > 0:
                return df, quality, "api"
        except MondayAPIError:
            pass

    if os.path.exists(WO_CSV):
        df = pd.read_csv(WO_CSV, encoding="utf-8", on_bad_lines="skip", skiprows=1)
        rename = {
            "Deal name masked": "name", "Customer Name Code": "customer",
            "Serial #": "serial", "Nature of Work": "nature_of_work",
            "Execution Status": "execution_status", "Data Delivery Date": "delivery_date",
            "Date of PO/LOI": "po_date", "Sector": "sector", "Type of Work": "type_of_work",
            "Amount in Rupees (Excl of GST) (Masked)": "amount_excl_gst",
            "Billed Value in Rupees (Excl of GST.) (Masked)": "billed_value",
            "Collected Amount in Rupees (Incl of GST.) (Masked)": "collected_amount",
            "WO Status (billed)": "wo_status", "Billing Status": "billing_status",
            "BD/KAM Personnel code": "owner",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        df["amount_excl_gst"] = pd.to_numeric(df.get("amount_excl_gst", pd.Series()), errors="coerce")
        df["billed_value"] = pd.to_numeric(df.get("billed_value", pd.Series()), errors="coerce")
        df["collected_amount"] = pd.to_numeric(df.get("collected_amount", pd.Series()), errors="coerce")
        quality = {"total_rows": len(df), "missing_amount": int(df["amount_excl_gst"].isna().sum()),
                    "missing_execution_status": 0, "missing_sector": 0, "missing_delivery_date": 0, "quality_score": 50.0}
        return df, quality, "csv"

    raise DataLoadError("No Work Order data available.")
