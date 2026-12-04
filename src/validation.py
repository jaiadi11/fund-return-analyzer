"""Validation and data cleaning module for monthly mutual fund returns."""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


@dataclass
class ValidationResult:
    """Encapsulates the complete result of validating and normalizing monthly return data."""
    is_valid: bool
    cleaned_df: Optional[pd.DataFrame] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    invalid_dates: List[Dict[str, Any]] = field(default_factory=list)
    duplicate_months: List[str] = field(default_factory=list)
    missing_cells: List[Dict[str, Any]] = field(default_factory=list)
    non_numeric_cells: List[Dict[str, Any]] = field(default_factory=list)
    outliers: List[Dict[str, Any]] = field(default_factory=list)
    observation_count: int = 0
    date_range: Tuple[str, str] = ("", "")
    scale_confirmed: str = "decimal"  # "decimal" or "percent"
    funds: List[str] = field(default_factory=list)


def suggest_return_scale(df: pd.DataFrame, fund_columns: List[str]) -> str:
    """
    Heuristically guess whether returns are in percent (2.5 = 2.5%) or decimal (0.025 = 2.5%).
    Never decides silently - used only as a suggestion for user confirmation.
    """
    sample_values = []
    for col in fund_columns:
        if col not in df.columns:
            continue
        for val in df[col].dropna():
            try:
                # Clean string representations like "2.5%" or "$2.5"
                str_val = str(val).strip().rstrip("%").replace(",", "")
                float_val = float(str_val)
                if not np.isnan(float_val):
                    sample_values.append(abs(float_val))
            except (ValueError, TypeError):
                continue

    if not sample_values:
        return "decimal"

    sample_arr = np.array(sample_values)
    # If more than 15% of numbers are > 1.0, or median > 0.5, returns are almost certainly percentage points
    pct_over_one = np.mean(sample_arr > 1.0)
    median_val = np.median(sample_arr)
    
    if pct_over_one > 0.10 or median_val > 0.5:
        return "percent"
    return "decimal"


def parse_month_string(val: Any) -> Optional[str]:
    """
    Parse a variety of date formats into a standard YYYY-MM string.
    Returns None if date cannot be parsed.
    """
    if pd.isna(val):
        return None

    str_val = str(val).strip()
    if not str_val:
        return None

    # Ignore summary labels that might be in a date column
    summary_words = ["total", "average", "mean", "summary", "std", "stdev", "cagr", "annualized"]
    if str_val.lower() in summary_words:
        return None

    try:
        # Check standard ISO YYYY-MM
        if re.match(r"^\d{4}-\d{2}$", str_val):
            return str_val

        # Check YYYY-MM-DD
        if re.match(r"^\d{4}-\d{2}-\d{2}", str_val):
            return str_val[:7]

        # Use pandas to_datetime
        dt = pd.to_datetime(str_val, errors="coerce")
        if pd.isna(dt):
            return None
        return dt.strftime("%Y-%m")
    except Exception:
        return None


def validate_returns(
    df: pd.DataFrame,
    date_column: str,
    fund_columns: List[str],
    is_percent: bool,
    min_observations: int = 12,
    outlier_std_multiplier: float = 3.5,
    outlier_abs_threshold: float = 0.35,  # 35% monthly move
) -> ValidationResult:
    """
    Validate, clean and normalize monthly returns dataframe.
    
    - Normalizes monthly returns to decimals.
    - Flags invalid dates and duplicates.
    - Captures missing and non-numeric cells without converting blanks to zero.
    - Identifies statistical outliers without auto-deleting.
    - Checks observation count against min_observations.
    """
    errors: List[str] = []
    warnings: List[str] = []
    invalid_dates: List[Dict[str, Any]] = []
    duplicate_months: List[str] = []
    missing_cells: List[Dict[str, Any]] = []
    non_numeric_cells: List[Dict[str, Any]] = []
    outliers: List[Dict[str, Any]] = []

    if date_column not in df.columns:
        return ValidationResult(
            is_valid=False,
            errors=[f"Selected date column '{date_column}' not found in file columns: {list(df.columns)}"]
        )

    valid_fund_cols = [c for c in fund_columns if c in df.columns]
    if not valid_fund_cols:
        return ValidationResult(
            is_valid=False,
            errors=["No valid fund columns selected."]
        )

    # 1. Parse and validate dates
    parsed_months: List[Optional[str]] = []
    valid_row_indices: List[int] = []

    for idx, row in df.iterrows():
        raw_date = row[date_column]
        parsed = parse_month_string(raw_date)
        if parsed is None:
            # Check if this row is an obvious summary row
            raw_str = str(raw_date).strip().lower()
            if any(w in raw_str for w in ["total", "average", "mean", "summary", "std"]):
                warnings.append(f"Ignored non-date summary row at index {idx} with label '{raw_date}'.")
            else:
                invalid_dates.append({"row_index": idx, "raw_value": str(raw_date)})
            parsed_months.append(None)
        else:
            parsed_months.append(parsed)
            valid_row_indices.append(idx)

    if invalid_dates:
        errors.append(
            f"Found {len(invalid_dates)} invalid date value(s) in column '{date_column}'. "
            f"Examples: {[d['raw_value'] for d in invalid_dates[:3]]}"
        )

    # 2. Check for duplicate months
    valid_months = [m for m in parsed_months if m is not None]
    month_counts = pd.Series(valid_months).value_counts()
    dupes = month_counts[month_counts > 1].index.tolist()
    if dupes:
        duplicate_months = dupes
        errors.append(
            f"Found {len(dupes)} duplicate month(s): {dupes[:5]}. Duplicate months are not allowed."
        )

    if errors:
        return ValidationResult(
            is_valid=False,
            errors=errors,
            warnings=warnings,
            invalid_dates=invalid_dates,
            duplicate_months=duplicate_months,
            funds=valid_fund_cols,
        )

    # 3. Build cleaned dataframe and inspect cells
    cleaned_rows = []
    scale_factor = 0.01 if is_percent else 1.0

    for idx in valid_row_indices:
        month = parsed_months[idx]
        row_dict = {"Month": month}

        for col in valid_fund_cols:
            val = df.at[idx, col]
            if pd.isna(val) or str(val).strip() == "":
                missing_cells.append({"row": idx, "month": month, "fund": col})
                row_dict[col] = np.nan
            else:
                # Attempt conversion
                str_val = str(val).strip().rstrip("%").replace(",", "")
                try:
                    num = float(str_val)
                    if not np.isfinite(num):
                        missing_cells.append({"row": idx, "month": month, "fund": col})
                        row_dict[col] = np.nan
                    else:
                        row_dict[col] = num * scale_factor
                except (ValueError, TypeError):
                    non_numeric_cells.append({
                        "row": idx,
                        "month": month,
                        "fund": col,
                        "raw_value": str(val)
                    })
                    row_dict[col] = np.nan

        cleaned_rows.append(row_dict)

    if not cleaned_rows:
        return ValidationResult(
            is_valid=False,
            errors=["No valid monthly return rows found after filtering."],
            warnings=warnings,
            funds=valid_fund_cols,
        )

    cleaned_df = pd.DataFrame(cleaned_rows)
    # Sort chronologically by Month
    cleaned_df = cleaned_df.sort_values("Month").reset_index(drop=True)
    obs_count = len(cleaned_df)
    date_range = (cleaned_df["Month"].iloc[0], cleaned_df["Month"].iloc[-1])

    # 4. Warnings on missing/non-numeric cells
    if missing_cells:
        warnings.append(
            f"Dataset contains {len(missing_cells)} blank/missing return cell(s). "
            f"Blanks are preserved as missing (not converted to zero)."
        )
    if non_numeric_cells:
        warnings.append(
            f"Dataset contains {len(non_numeric_cells)} non-numeric cell(s). "
            f"Treated as missing."
        )

    # 5. History length warning
    if obs_count < min_observations:
        warnings.append(
            f"Short history warning: {obs_count} monthly observations found, which is below "
            f"the recommended minimum of {min_observations} months."
        )

    for col in valid_fund_cols:
        col_obs = cleaned_df[col].dropna().count()
        if col_obs < min_observations:
            warnings.append(
                f"Fund '{col}' has only {col_obs} valid observations (< {min_observations})."
            )

    # 6. Outlier detection (review only, do not delete)
    for col in valid_fund_cols:
        series = cleaned_df[col].dropna()
        if len(series) < 3:
            continue
        mean_val = series.mean()
        std_val = series.std(ddof=1)

        for i, val in enumerate(cleaned_df[col]):
            if np.isnan(val):
                continue
            month = cleaned_df.at[i, "Month"]
            # Flag if abs return > threshold or |z-score| > multiplier
            z_score = abs(val - mean_val) / std_val if std_val > 0 else 0
            if abs(val) > outlier_abs_threshold or z_score > outlier_std_multiplier:
                outliers.append({
                    "fund": col,
                    "month": month,
                    "return_decimal": float(val),
                    "return_pct_display": f"{val * 100:.2f}%",
                    "z_score": float(z_score),
                })

    if outliers:
        warnings.append(
            f"Identified {len(outliers)} statistical outlier(s) for user review (market moves preserved)."
        )

    return ValidationResult(
        is_valid=True,
        cleaned_df=cleaned_df,
        errors=[],
        warnings=warnings,
        invalid_dates=invalid_dates,
        duplicate_months=duplicate_months,
        missing_cells=missing_cells,
        non_numeric_cells=non_numeric_cells,
        outliers=outliers,
        observation_count=obs_count,
        date_range=date_range,
        scale_confirmed="percent" if is_percent else "decimal",
        funds=valid_fund_cols,
    )
