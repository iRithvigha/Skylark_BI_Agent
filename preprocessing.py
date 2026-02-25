"""
Data preprocessing and cleaning module.

Centralizes all data transformation logic for both board types:
  - Deal Funnel: stage normalization, value parsing, date coercion, sector cleanup
  - Work Order Tracker: status normalization, financial column parsing, date coercion

Also handles:
  - Duplicate row detection
  - Header-row contamination removal (rows where data columns repeat header values)
  - Data quality scoring and reporting

This module operates on pandas DataFrames only — no API or LLM logic.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Expected column schemas
# ---------------------------------------------------------------------------

DEAL_EXPECTED_COLS = [
    "name", "deal_status", "close_date", "probability",
    "deal_value", "tentative_close_date", "stage",
    "product", "sector", "created_date", "owner", "client",
]

WO_EXPECTED_COLS = [
    "name", "customer", "serial", "nature_of_work",
    "execution_status", "delivery_date", "po_date",
    "sector", "type_of_work", "amount_excl_gst",
    "billed_value", "collected_amount", "owner",
    "wo_status", "billing_status",
]

# Known sentinel values that should be treated as missing.
_NA_STRINGS = {"none", "nan", "", "None", "NaN", "null", "N/A", "n/a", "-"}


# ---------------------------------------------------------------------------
# Deal Funnel Preprocessing
# ---------------------------------------------------------------------------

def preprocess_deal_funnel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline for Deal Funnel data.

    Steps:
      1. Ensure all expected columns exist
      2. Remove header-row contamination
      3. Clean string columns (strip, normalize NA)
      4. Parse numeric and date columns
      5. Normalize stage labels
      6. Drop fully empty rows

    Returns:
        Cleaned DataFrame.
    """
    df = _ensure_columns(df, DEAL_EXPECTED_COLS)
    df = _remove_header_rows(df, marker_col="deal_status", marker_value="Deal Status")
    df = _clean_string_col(df, "sector")
    df = _clean_string_col(df, "stage")
    df = _clean_string_col(df, "deal_status")
    df = _clean_string_col(df, "probability")
    df = _clean_string_col(df, "product")
    df = _clean_string_col(df, "owner")
    df = _clean_string_col(df, "client")

    df["deal_value"] = pd.to_numeric(df["deal_value"], errors="coerce")
    df["close_date"] = pd.to_datetime(df["close_date"], errors="coerce")
    df["tentative_close_date"] = pd.to_datetime(df["tentative_close_date"], errors="coerce")
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")

    df["stage"] = df["stage"].apply(_normalize_stage)
    df = _drop_empty_rows(df, key_cols=["name", "stage"])

    return df


def deal_funnel_quality(df: pd.DataFrame) -> dict:
    """Compute data quality metrics for a preprocessed Deal Funnel DataFrame."""
    total = len(df)
    if total == 0:
        return {"total_rows": 0, "missing_deal_value": 0, "missing_close_date": 0,
                "missing_sector": 0, "missing_stage": 0, "duplicate_rows": 0,
                "quality_score": 0.0}

    missing_value = int(df["deal_value"].isna().sum())
    missing_close = int(df["close_date"].isna().sum())
    missing_sector = int(df["sector"].isna().sum())
    missing_stage = int(df["stage"].isna().sum())
    duplicates = int(df.duplicated(subset=["name", "client", "deal_value", "stage"], keep="first").sum())

    total_fields = total * 4  # 4 critical fields
    total_missing = missing_value + missing_close + missing_sector + missing_stage
    score = round((1 - total_missing / total_fields) * 100, 1) if total_fields > 0 else 0.0

    return {
        "total_rows": total,
        "missing_deal_value": missing_value,
        "missing_close_date": missing_close,
        "missing_sector": missing_sector,
        "missing_stage": missing_stage,
        "duplicate_rows": duplicates,
        "quality_score": score,
    }


# ---------------------------------------------------------------------------
# Work Order Preprocessing
# ---------------------------------------------------------------------------

def preprocess_work_order(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline for Work Order Tracker data.

    Steps:
      1. Ensure all expected columns exist
      2. Remove header-row contamination
      3. Clean string columns
      4. Parse financial columns (handle commas, #VALUE! errors)
      5. Parse date columns
      6. Normalize execution status labels
      7. Drop fully empty rows

    Returns:
        Cleaned DataFrame.
    """
    df = _ensure_columns(df, WO_EXPECTED_COLS)
    df = _remove_header_rows(df, marker_col="nature_of_work", marker_value="Nature of Work")
    df = _clean_string_col(df, "sector")
    df = _clean_string_col(df, "execution_status")
    df = _clean_string_col(df, "nature_of_work")
    df = _clean_string_col(df, "type_of_work")
    df = _clean_string_col(df, "customer")
    df = _clean_string_col(df, "serial")
    df = _clean_string_col(df, "owner")
    df = _clean_string_col(df, "wo_status")
    df = _clean_string_col(df, "billing_status")

    # Financial columns — strip commas and error markers before numeric conversion.
    for col in ["amount_excl_gst", "billed_value", "collected_amount"]:
        df[col] = _parse_financial(df[col])

    df["delivery_date"] = pd.to_datetime(df["delivery_date"], errors="coerce")
    df["po_date"] = pd.to_datetime(df["po_date"], errors="coerce")

    df["execution_status"] = df["execution_status"].apply(_normalize_execution_status)
    df = _drop_empty_rows(df, key_cols=["name", "serial"])

    return df


def work_order_quality(df: pd.DataFrame) -> dict:
    """Compute data quality metrics for a preprocessed Work Order DataFrame."""
    total = len(df)
    if total == 0:
        return {"total_rows": 0, "missing_amount": 0, "missing_execution_status": 0,
                "missing_sector": 0, "missing_delivery_date": 0, "duplicate_rows": 0,
                "quality_score": 0.0}

    missing_amount = int(df["amount_excl_gst"].isna().sum())
    missing_status = int(df["execution_status"].isna().sum())
    missing_sector = int(df["sector"].isna().sum())
    missing_delivery = int(df["delivery_date"].isna().sum())
    duplicates = int(df.duplicated(subset=["name", "serial", "amount_excl_gst"], keep="first").sum())

    total_fields = total * 4
    total_missing = missing_amount + missing_status + missing_sector + missing_delivery
    score = round((1 - total_missing / total_fields) * 100, 1) if total_fields > 0 else 0.0

    return {
        "total_rows": total,
        "missing_amount": missing_amount,
        "missing_execution_status": missing_status,
        "missing_sector": missing_sector,
        "missing_delivery_date": missing_delivery,
        "duplicate_rows": duplicates,
        "quality_score": score,
    }


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def _ensure_columns(df: pd.DataFrame, expected: list[str]) -> pd.DataFrame:
    """Add any missing expected columns as None."""
    for col in expected:
        if col not in df.columns:
            df[col] = None
    return df


def _clean_string_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Strip whitespace and replace sentinel values with pd.NA."""
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .replace({s: pd.NA for s in _NA_STRINGS})
    )
    return df


def _remove_header_rows(df: pd.DataFrame, marker_col: str, marker_value: str) -> pd.DataFrame:
    """
    Remove rows where a data column contains its own header name.
    This handles the Monday.com CSV export quirk where group headers
    are exported as data rows.
    """
    if marker_col in df.columns:
        mask = df[marker_col].astype(str).str.strip() != marker_value
        df = df[mask].reset_index(drop=True)
    return df


def _drop_empty_rows(df: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
    """Drop rows where all key columns are null or empty string."""
    mask = pd.Series([False] * len(df), index=df.index)
    for col in key_cols:
        if col in df.columns:
            mask = mask | df[col].notna() & (df[col].astype(str).str.strip() != "")
    return df[mask].reset_index(drop=True)


def _parse_financial(series: pd.Series) -> pd.Series:
    """
    Parse financial values: strip commas, handle #VALUE! and other error markers,
    then convert to numeric.
    """
    cleaned = (
        series
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    # Replace known error markers with NaN.
    cleaned = cleaned.replace({
        s: np.nan for s in ["#VALUE!", "#REF!", "#N/A", "#DIV/0!", "none", "nan", "", "-"]
    })
    return pd.to_numeric(cleaned, errors="coerce")


def _normalize_stage(value) -> str | None:
    """
    Normalize deal stage labels.
    E.g. 'B. Sales Qualified Leads' stays as-is, but clean up whitespace.
    """
    if pd.isna(value):
        return None
    val = str(value).strip()
    if not val or val.lower() in _NA_STRINGS:
        return None
    return val


def _normalize_execution_status(value) -> str | None:
    """
    Normalize execution status labels.
    Consolidates minor variations into consistent labels.
    """
    if pd.isna(value):
        return None
    val = str(value).strip()
    if not val or val.lower() in _NA_STRINGS:
        return None

    # Consolidate known variations.
    val_lower = val.lower()
    if "completed" in val_lower and "partial" in val_lower:
        return "Partial Completed"
    if "completed" in val_lower:
        return "Completed"
    if "ongoing" in val_lower:
        return "Ongoing"
    if "not started" in val_lower:
        return "Not Started"
    if "pause" in val_lower or "struck" in val_lower:
        return "Paused"
    if "executed until" in val_lower:
        return "Executed Until Current Month"
    if "details pending" in val_lower:
        return "Details Pending"
    return val
