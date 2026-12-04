"""Core financial return and risk metrics module."""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd


def annual_to_monthly_rf(annual_rf: float) -> float:
    """
    Convert an effective annual risk-free rate to its effective monthly equivalent.
    Formula: rf_m = (1 + rf_a)^(1/12) - 1
    """
    if annual_rf <= -1.0:
        raise ValueError("Annual risk-free rate must be greater than -100%.")
    return (1.0 + annual_rf) ** (1.0 / 12.0) - 1.0


def geometric_annualized_return(returns: Sequence[float]) -> Optional[float]:
    """
    Calculate annualised geometric compounded return (CAGR).
    Formula: R_ann = (Π(1 + r_t))^(12/n) - 1
    Returns None if series is empty or if any total loss (1 + r <= 0) occurs.
    """
    clean_series = [r for r in returns if r is not None and not np.isnan(r)]
    n = len(clean_series)
    if n == 0:
        return None

    # Check for total wipeout or invalid compound values
    compound_prod = 1.0
    for r in clean_series:
        factor = 1.0 + r
        if factor <= 0.0:
            return -1.0  # Total loss
        compound_prod *= factor

    if compound_prod <= 0.0:
        return -1.0

    r_ann = (compound_prod ** (12.0 / n)) - 1.0
    return float(r_ann)


def annualized_volatility(returns: Sequence[float], ddof: int = 1) -> Optional[float]:
    """
    Calculate annualised volatility (Risk) from monthly returns.
    Formula: sample_std(r, ddof=1) * sqrt(12)
    Requires at least 2 observations.
    """
    clean_series = [r for r in returns if r is not None and not np.isnan(r)]
    n = len(clean_series)
    if n < 2:
        return None

    arr = np.array(clean_series, dtype=float)
    monthly_std = float(np.std(arr, ddof=ddof))
    if monthly_std < 1e-12 or np.isclose(monthly_std, 0.0, atol=1e-12):
        return 0.0
    return float(monthly_std * math.sqrt(12.0))


def sharpe_ratio(
    returns: Sequence[float],
    annual_rf: float = 0.0,
    ddof: int = 1
) -> Tuple[Optional[float], str]:
    """
    Calculate annualized Sharpe ratio.
    Formula: [12 * mean(r_t - rf_m)] / [sqrt(12) * sample_std(r_t)]
           = [sqrt(12) * mean(r_t - rf_m)] / sample_std(r_t)
    
    Returns (sharpe_value, status_or_reason).
    If volatility is zero, returns (None, "N/A: zero volatility").
    """
    clean_series = [r for r in returns if r is not None and not np.isnan(r)]
    n = len(clean_series)
    if n < 2:
        return None, "N/A: insufficient observations (< 2)"

    arr = np.array(clean_series, dtype=float)
    monthly_std = float(np.std(arr, ddof=ddof))

    if monthly_std <= 1e-12 or np.isclose(monthly_std, 0.0):
        return None, "N/A: zero volatility"

    rf_m = annual_to_monthly_rf(annual_rf)
    mean_excess_monthly = float(np.mean(arr - rf_m))
    
    # [12 * mean(r_t - rf_m)] / [sqrt(12) * sample_std] = (sqrt(12) * mean) / std
    sharpe = (math.sqrt(12.0) * mean_excess_monthly) / monthly_std
    return float(sharpe), "OK"


def calculate_fund_summary_table(
    cleaned_df: pd.DataFrame,
    fund_columns: List[str],
    annual_rf: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate the fund summary table for all selected funds.
    
    Returns:
        (raw_numeric_df, formatted_display_df)
        raw_numeric_df: clean floats for analytical downstream use and database persistence.
        formatted_display_df: human-readable strings formatted to 2 dp, with explicit N/A reasons.
    """
    summary_records = []
    display_records = []

    for fund in fund_columns:
        if fund not in cleaned_df.columns:
            continue

        # Non-missing rows for this specific fund
        valid_rows = cleaned_df.dropna(subset=[fund])
        series = valid_rows[fund].values
        obs = len(series)

        if obs > 0:
            start_month = str(valid_rows["Month"].iloc[0])
            end_month = str(valid_rows["Month"].iloc[-1])
            period_str = f"{start_month} to {end_month}"
        else:
            start_month = ""
            end_month = ""
            period_str = "No data"

        # Compute metrics
        ann_return = geometric_annualized_return(series) if obs > 0 else None
        ann_risk = annualized_volatility(series) if obs >= 2 else None
        s_val, s_status = sharpe_ratio(series, annual_rf) if obs >= 2 else (None, "N/A: insufficient data")

        # Numeric record
        summary_records.append({
            "Fund": fund,
            "Annualised Return": ann_return,
            "Risk": ann_risk,
            "Sharpe Ratio": s_val,
            "Sharpe Status": s_status,
            "Observations": obs,
            "Period": period_str,
            "Start Date": start_month,
            "End Date": end_month,
        })

        # Formatted display record
        ann_ret_display = f"{ann_return * 100:.2f}%" if ann_return is not None else "N/A"
        risk_display = f"{ann_risk * 100:.2f}%" if ann_risk is not None else "N/A: insufficient data"
        if s_val is not None:
            sharpe_display = f"{s_val:.2f}"
        else:
            sharpe_display = s_status

        display_records.append({
            "Fund": fund,
            "Annualised Return": ann_ret_display,
            "Risk": risk_display,
            "Sharpe Ratio": sharpe_display,
            "Observations": obs,
            "Period": period_str,
        })

    raw_df = pd.DataFrame(summary_records).set_index("Fund")
    disp_df = pd.DataFrame(display_records).set_index("Fund")
    return raw_df, disp_df
