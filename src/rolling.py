"""Rolling returns calculation engine for multi-window geometric returns."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.metrics import geometric_annualized_return


@dataclass
class RollingReturnResult:
    """Encapsulates rolling return series and statistical distribution for a single fund."""
    fund_name: str
    window_months: int
    series: pd.Series
    latest: Optional[float]
    min_return: Optional[float]
    max_return: Optional[float]
    avg_return: Optional[float]
    error_message: Optional[str] = None


def calculate_rolling_geometric_return(
    returns_series: pd.Series,
    window: int,
    months_series: Optional[pd.Series] = None
) -> Tuple[Optional[pd.Series], Optional[Dict[str, float]], Optional[str]]:
    """
    Calculate trailing rolling annualized geometric return over a window of w months.
    Formula for each window: (Π(1 + r))^(12 / w) - 1.
    
    Returns:
        (rolling_series, distribution_stats, error_message)
    """
    if window < 1:
        return None, None, "Window size must be at least 1 month."

    clean_mask = returns_series.notna()
    r = returns_series[clean_mask].values.astype(float)
    m = months_series[clean_mask].values if months_series is not None else clean_mask.index[clean_mask].values

    n = len(r)
    if window > n:
        return None, None, f"Selected window of {window} months exceeds available fund history of {n} observations."

    rolling_vals = []
    rolling_months = []

    for i in range(window - 1, n):
        slice_r = r[i - window + 1 : i + 1]
        prod = float(np.prod(1.0 + slice_r))
        if prod <= 0.0:
            ann_ret = -1.0
        else:
            ann_ret = (prod ** (12.0 / window)) - 1.0

        rolling_vals.append(float(ann_ret))
        rolling_months.append(str(m[i]))

    roll_series = pd.Series(rolling_vals, index=rolling_months)

    stats = {
        "latest": float(rolling_vals[-1]),
        "min": float(np.min(rolling_vals)),
        "max": float(np.max(rolling_vals)),
        "avg": float(np.mean(rolling_vals)),
    }

    return roll_series, stats, None


def calculate_multi_fund_rolling(
    cleaned_df: pd.DataFrame,
    fund_columns: List[str],
    window: int
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[str]]:
    """
    Compute rolling return series and statistical distribution table for multiple funds.
    
    Returns:
        (rolling_df, stats_df, message)
        rolling_df: DataFrame with 'Month' column and columns for each fund's rolling annualized return (decimal).
        stats_df: Summary DataFrame with [Fund, Latest, Min, Max, Average] formatted to 2 dp.
    """
    if "Month" not in cleaned_df.columns:
        raise ValueError("DataFrame must contain a 'Month' column.")

    months = cleaned_df["Month"]
    series_dict: Dict[str, pd.Series] = {}
    stats_rows = []

    for fund in fund_columns:
        if fund not in cleaned_df.columns:
            continue
        r_series, stats, err = calculate_rolling_geometric_return(
            cleaned_df[fund],
            window=window,
            months_series=months
        )
        if r_series is not None and stats is not None:
            series_dict[fund] = r_series
            stats_rows.append({
                "Fund": fund,
                "Latest Rolling Return": f"{stats['latest'] * 100:.2f}%",
                "Minimum Rolling Return": f"{stats['min'] * 100:.2f}%",
                "Maximum Rolling Return": f"{stats['max'] * 100:.2f}%",
                "Average Rolling Return": f"{stats['avg'] * 100:.2f}%",
                "_latest_num": stats["latest"],
                "_min_num": stats["min"],
                "_max_num": stats["max"],
                "_avg_num": stats["avg"],
            })
        else:
            stats_rows.append({
                "Fund": fund,
                "Latest Rolling Return": "N/A",
                "Minimum Rolling Return": "N/A",
                "Maximum Rolling Return": "N/A",
                "Average Rolling Return": "N/A",
                "_latest_num": np.nan,
                "_min_num": np.nan,
                "_max_num": np.nan,
                "_avg_num": np.nan,
            })

    if not series_dict:
        return (
            pd.DataFrame(columns=["Month"] + fund_columns),
            pd.DataFrame(stats_rows).set_index("Fund"),
            f"No funds have at least {window} months of observation history."
        )

    # Combine all series by Month index
    combined_roll = pd.DataFrame(series_dict)
    combined_roll.index.name = "Month"
    rolling_df = combined_roll.reset_index()

    stats_df = pd.DataFrame(stats_rows).set_index("Fund")
    return rolling_df, stats_df, None
