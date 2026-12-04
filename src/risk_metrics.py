"""Advanced downside risk metrics module: Sortino ratio, downside deviation, and maximum drawdown."""

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd

from src.metrics import (
    annual_to_monthly_rf,
    annualized_volatility,
    geometric_annualized_return,
    sharpe_ratio,
)


def annual_to_monthly_mar(annual_mar: float) -> float:
    """
    Convert an effective annual Minimum Acceptable Return (MAR) to effective monthly MAR.
    Formula: MAR_m = (1 + MAR_a)^(1/12) - 1.
    """
    if annual_mar <= -1.0:
        raise ValueError("Annual MAR must be strictly greater than -100%.")
    return (1.0 + annual_mar) ** (1.0 / 12.0) - 1.0


def monthly_downside_deviation(
    returns: Sequence[float],
    monthly_mar: float = 0.0
) -> Optional[float]:
    """
    Calculate monthly downside deviation over all n observations.
    Formula: sqrt( (1/n) * sum( min(r_t - MAR_m, 0)^2 ) ).
    """
    clean_series = [r for r in returns if r is not None and not np.isnan(r)]
    n = len(clean_series)
    if n == 0:
        return None

    arr = np.array(clean_series, dtype=float)
    shortfalls = np.minimum(arr - monthly_mar, 0.0)
    mean_sq_shortfall = float(np.mean(shortfalls ** 2))
    std_down = math.sqrt(mean_sq_shortfall)
    
    if std_down < 1e-12 or np.isclose(std_down, 0.0, atol=1e-12):
        return 0.0
    return float(std_down)


def annualized_downside_deviation(
    returns: Sequence[float],
    annual_mar: float = 0.0
) -> Optional[float]:
    """
    Calculate annualized downside deviation.
    Formula: monthly_downside_deviation * sqrt(12).
    """
    monthly_mar = annual_to_monthly_mar(annual_mar)
    m_dd = monthly_downside_deviation(returns, monthly_mar=monthly_mar)
    if m_dd is None:
        return None
    return float(m_dd * math.sqrt(12.0))


def sortino_ratio(
    returns: Sequence[float],
    annual_mar: float = 0.0
) -> Tuple[Optional[float], str]:
    """
    Calculate annualized Sortino ratio.
    Formula: [12 * mean(r_t - MAR_m)] / [sqrt(12) * downside_deviation_monthly]
           = [sqrt(12) * mean(r_t - MAR_m)] / downside_deviation_monthly.
           
    Returns:
        (sortino_value, status_or_reason)
        If downside deviation is zero, returns (None, "N/A: no downside deviation").
    """
    clean_series = [r for r in returns if r is not None and not np.isnan(r)]
    n = len(clean_series)
    if n < 2:
        return None, "N/A: insufficient observations (< 2)"

    arr = np.array(clean_series, dtype=float)
    monthly_mar = annual_to_monthly_mar(annual_mar)
    m_dd = monthly_downside_deviation(arr, monthly_mar=monthly_mar)

    if m_dd is None or m_dd < 1e-12 or np.isclose(m_dd, 0.0, atol=1e-12):
        return None, "N/A: no downside deviation"

    mean_excess_mar = float(np.mean(arr - monthly_mar))
    sortino = (math.sqrt(12.0) * mean_excess_mar) / m_dd
    return float(sortino), "OK"


def maximum_drawdown(
    returns: Sequence[float],
    months: Optional[Sequence[str]] = None
) -> Tuple[Optional[float], Optional[str], Optional[str]]:
    """
    Calculate Maximum Drawdown on cumulative wealth index W_t = Product(1 + r_s).
    MDD = min(W_t / max(W_s, s <= t) - 1).
    
    Returns:
        (mdd_value, peak_date, trough_date)
    """
    clean_r = []
    clean_m = []
    for i, r in enumerate(returns):
        if r is not None and not np.isnan(r):
            clean_r.append(float(r))
            if months is not None and i < len(months):
                clean_m.append(str(months[i]))
            else:
                clean_m.append(str(i))

    n = len(clean_r)
    if n == 0:
        return None, None, None

    arr = np.array(clean_r, dtype=float)
    wealth = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(wealth)
    drawdowns = (wealth / peak) - 1.0

    mdd = float(np.min(drawdowns))
    if mdd >= 0.0 or np.isclose(mdd, 0.0, atol=1e-12):
        return 0.0, clean_m[0], clean_m[0]

    trough_idx = int(np.argmin(drawdowns))
    trough_date = clean_m[trough_idx]

    peak_idx = int(np.argmax(wealth[:trough_idx + 1]))
    peak_date = clean_m[peak_idx]

    return mdd, peak_date, trough_date


def calculate_comprehensive_summary_table(
    cleaned_df: pd.DataFrame,
    fund_columns: List[str],
    annual_rf: float = 0.0,
    annual_mar: float = 0.0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the full summary table including Feature 10 metrics:
    - Annualised Return
    - Volatility (Risk)
    - Sharpe Ratio
    - Sortino Ratio
    - Downside Deviation
    - Max Drawdown (with peak & trough dates)
    - Observations & Period
    
    Returns:
        (raw_numeric_df, formatted_display_df)
    """
    raw_records = []
    disp_records = []

    for fund in fund_columns:
        if fund not in cleaned_df.columns:
            continue

        valid_rows = cleaned_df.dropna(subset=[fund])
        series = valid_rows[fund].values.astype(float)
        months = valid_rows["Month"].values if "Month" in valid_rows.columns else None
        obs = len(series)

        if obs > 0 and months is not None:
            start_m = str(months[0])
            end_m = str(months[-1])
            period_str = f"{start_m} to {end_m}"
        else:
            start_m = ""
            end_m = ""
            period_str = "No data"

        # Core metrics
        ann_ret = geometric_annualized_return(series) if obs > 0 else None
        ann_risk = annualized_volatility(series) if obs >= 2 else None
        s_val, s_status = sharpe_ratio(series, annual_rf) if obs >= 2 else (None, "N/A: insufficient data")

        # Advanced risk metrics
        sortino_val, sortino_stat = sortino_ratio(series, annual_mar) if obs >= 2 else (None, "N/A: insufficient data")
        downside_dev = annualized_downside_deviation(series, annual_mar) if obs > 0 else None
        mdd, peak_d, trough_d = maximum_drawdown(series, months) if obs > 0 else (None, None, None)

        raw_records.append({
            "Fund": fund,
            "Annualised Return": ann_ret,
            "Risk": ann_risk,
            "Sharpe Ratio": s_val,
            "Sharpe Status": s_status,
            "Sortino Ratio": sortino_val,
            "Sortino Status": sortino_stat,
            "Downside Deviation": downside_dev,
            "Max Drawdown": mdd,
            "MDD Peak Date": peak_d,
            "MDD Trough Date": trough_d,
            "Observations": obs,
            "Period": period_str,
            "Start Date": start_m,
            "End Date": end_m,
        })

        # Formatted strings
        ann_ret_str = f"{ann_ret * 100:.2f}%" if ann_ret is not None else "N/A"
        risk_str = f"{ann_risk * 100:.2f}%" if ann_risk is not None else "N/A: insufficient data"
        sharpe_str = f"{s_val:.2f}" if s_val is not None else s_status
        sortino_str = f"{sortino_val:.2f}" if sortino_val is not None else sortino_stat
        downside_str = f"{downside_dev * 100:.2f}%" if downside_dev is not None else "N/A"
        mdd_str = f"{mdd * 100:.2f}%" if mdd is not None else "N/A"

        disp_records.append({
            "Fund": fund,
            "Annualised Return": ann_ret_str,
            "Risk": risk_str,
            "Sharpe Ratio": sharpe_str,
            "Sortino Ratio": sortino_str,
            "Downside Deviation": downside_str,
            "Max Drawdown": mdd_str,
            "Observations": obs,
            "Period": period_str,
        })

    raw_df = pd.DataFrame(raw_records).set_index("Fund") if raw_records else pd.DataFrame()
    disp_df = pd.DataFrame(disp_records).set_index("Fund") if disp_records else pd.DataFrame()
    return raw_df, disp_df
