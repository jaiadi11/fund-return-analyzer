"""Two-fund head-to-head comparison engine."""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.correlation import calculate_pairwise_correlation
from src.metrics import (
    annualized_volatility,
    geometric_annualized_return,
    sharpe_ratio,
)


@dataclass
class FundMetricsBundle:
    """Individual fund metrics for head-to-head comparison."""
    fund_name: str
    annualized_return: Optional[float]
    risk: Optional[float]
    sharpe: Optional[float]
    sharpe_status: str
    observations: int
    period: str
    best_month: Optional[str]
    best_month_return: Optional[float]
    worst_month: Optional[str]
    worst_month_return: Optional[float]
    positive_month_pct: Optional[float]
    max_drawdown: Optional[float]
    peak_date: Optional[str]
    trough_date: Optional[str]


@dataclass
class TwoFundComparisonResult:
    """Complete results for head-to-head two fund evaluation."""
    fund_a: FundMetricsBundle
    fund_b: FundMetricsBundle
    differences: Dict[str, Optional[float]]
    correlation: Optional[float]
    overlap_count: int
    summary_narrative: str
    comparison_table: pd.DataFrame


def compute_drawdown_details(
    returns_series: pd.Series,
    months_series: pd.Series
) -> Tuple[Optional[float], Optional[str], Optional[str]]:
    """
    Compute Maximum Drawdown (MDD) along with exact historical peak and trough dates.
    W_t = Product(1 + r_s)
    Drawdown_t = W_t / max(W_s, s <= t) - 1
    """
    valid_mask = returns_series.notna()
    r = returns_series[valid_mask].values.astype(float)
    m = months_series[valid_mask].values

    if len(r) == 0:
        return None, None, None

    # Wealth index starting at 1.0
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(wealth)
    drawdowns = (wealth / peak) - 1.0

    mdd = float(np.min(drawdowns))
    if mdd >= 0.0 or np.isclose(mdd, 0.0):
        return 0.0, str(m[0]), str(m[0])

    trough_idx = int(np.argmin(drawdowns))
    trough_date = str(m[trough_idx])

    # Find the peak date that preceded this trough
    # Peak is the maximum wealth index up to trough_idx
    peak_idx = int(np.argmax(wealth[:trough_idx + 1]))
    peak_date = str(m[peak_idx])

    return mdd, peak_date, trough_date


def compute_fund_bundle(
    df: pd.DataFrame,
    fund_name: str,
    annual_rf: float = 0.0
) -> FundMetricsBundle:
    """Compute all required metrics for an individual fund."""
    valid_df = df.dropna(subset=[fund_name]).copy()
    obs = len(valid_df)

    if obs == 0:
        return FundMetricsBundle(
            fund_name=fund_name,
            annualized_return=None,
            risk=None,
            sharpe=None,
            sharpe_status="N/A: no observations",
            observations=0,
            period="No data",
            best_month=None,
            best_month_return=None,
            worst_month=None,
            worst_month_return=None,
            positive_month_pct=None,
            max_drawdown=None,
            peak_date=None,
            trough_date=None,
        )

    series = valid_df[fund_name].values.astype(float)
    months = valid_df["Month"]

    ann_ret = geometric_annualized_return(series)
    ann_risk = annualized_volatility(series) if obs >= 2 else None
    s_val, s_status = sharpe_ratio(series, annual_rf) if obs >= 2 else (None, "N/A: insufficient data")

    period_str = f"{months.iloc[0]} to {months.iloc[-1]}"

    # Best and worst months
    best_idx = int(np.argmax(series))
    best_month = str(months.iloc[best_idx])
    best_ret = float(series[best_idx])

    worst_idx = int(np.argmin(series))
    worst_month = str(months.iloc[worst_idx])
    worst_ret = float(series[worst_idx])

    # Positive month percentage
    pos_count = int(np.sum(series > 0.0))
    pos_pct = float(pos_count / obs)

    # Drawdown
    mdd, peak_date, trough_date = compute_drawdown_details(valid_df[fund_name], valid_df["Month"])

    return FundMetricsBundle(
        fund_name=fund_name,
        annualized_return=ann_ret,
        risk=ann_risk,
        sharpe=s_val,
        sharpe_status=s_status,
        observations=obs,
        period=period_str,
        best_month=best_month,
        best_month_return=best_ret,
        worst_month=worst_month,
        worst_month_return=worst_ret,
        positive_month_pct=pos_pct,
        max_drawdown=mdd,
        peak_date=peak_date,
        trough_date=trough_date,
    )


def generate_comparison_narrative(
    bundle_a: FundMetricsBundle,
    bundle_b: FundMetricsBundle,
    corr: Optional[float],
    overlap: int,
    diffs: Dict[str, Optional[float]]
) -> str:
    """Generate objective, non-advisory plain-language comparison narrative."""
    lines = []
    lines.append(f"### Objective Comparative Analysis: {bundle_a.fund_name} vs. {bundle_b.fund_name}")
    lines.append(
        f"This comparative evaluation examines historical performance over an overlapping sample of {overlap} months. "
        "Strictly non-advisory quantitative facts are reported below."
    )

    # 1. Return comparison
    ret_diff = diffs.get("annualized_return")
    if ret_diff is not None:
        direction = "higher" if ret_diff > 0 else "lower"
        lines.append(
            f"- **Annualised Return**: {bundle_a.fund_name} recorded {bundle_a.annualized_return * 100:.2f}%, "
            f"which is {abs(ret_diff) * 100:.2f} percentage points {direction} than {bundle_b.fund_name} "
            f"({bundle_b.annualized_return * 100:.2f}%)."
        )

    # 2. Volatility comparison
    risk_diff = diffs.get("risk")
    if risk_diff is not None:
        direction = "higher" if risk_diff > 0 else "lower"
        lines.append(
            f"- **Annualised Volatility (Risk)**: {bundle_a.fund_name} exhibited {bundle_a.risk * 100:.2f}% annualized volatility, "
            f"compared to {bundle_b.risk * 100:.2f}% for {bundle_b.fund_name} (a spread of {abs(risk_diff) * 100:.2f}%)."
        )

    # 3. Sharpe comparison
    s_a = bundle_a.sharpe
    s_b = bundle_b.sharpe
    if s_a is not None and s_b is not None:
        s_diff = s_a - s_b
        direction = "higher" if s_diff > 0 else "lower"
        lines.append(
            f"- **Risk-Adjusted Efficiency (Sharpe)**: {bundle_a.fund_name} registered a Sharpe of {s_a:.2f} versus "
            f"{s_b:.2f} for {bundle_b.fund_name} (difference of {abs(s_diff):.2f})."
        )
    else:
        lines.append(
            f"- **Sharpe Ratio**: {bundle_a.fund_name} ({bundle_a.sharpe_status}) vs. {bundle_b.fund_name} ({bundle_b.sharpe_status})."
        )

    # 4. Maximum Drawdown
    mdd_a = bundle_a.max_drawdown
    mdd_b = bundle_b.max_drawdown
    if mdd_a is not None and mdd_b is not None:
        lines.append(
            f"- **Maximum Drawdown**: {bundle_a.fund_name} experienced a peak-to-trough decline of {mdd_a * 100:.2f}% "
            f"(Peak: {bundle_a.peak_date}, Trough: {bundle_a.trough_date}), while {bundle_b.fund_name} had a max drawdown "
            f"of {mdd_b * 100:.2f}% (Peak: {bundle_b.peak_date}, Trough: {bundle_b.trough_date})."
        )

    # 5. Correlation & Co-movement
    if corr is not None:
        if corr > 0.7:
            corr_desc = "strong positive co-movement"
        elif corr > 0.3:
            corr_desc = "moderate positive correlation"
        elif corr > -0.3:
            corr_desc = "low correlation, indicating potential diversification benefit"
        else:
            corr_desc = "negative correlation / inverse co-movement"
        lines.append(
            f"- **Correlation & Overlap**: Pairwise Pearson correlation is {corr:.2f} across {overlap} shared months, "
            f"reflecting {corr_desc}."
        )

    lines.append(
        "\n> **Regulatory Notice**: Historical analysis only. Past performance does not guarantee future results. "
        "This evaluation is strictly quantitative and does not recommend or endorse purchasing either fund."
    )

    return "\n".join(lines)


def compare_two_funds(
    cleaned_df: pd.DataFrame,
    fund_a: str,
    fund_b: str,
    annual_rf: float = 0.0
) -> TwoFundComparisonResult:
    """Perform side-by-side comparison between two funds."""
    bundle_a = compute_fund_bundle(cleaned_df, fund_a, annual_rf)
    bundle_b = compute_fund_bundle(cleaned_df, fund_b, annual_rf)

    # Differences: A - B
    diffs = {
        "annualized_return": (
            bundle_a.annualized_return - bundle_b.annualized_return
            if bundle_a.annualized_return is not None and bundle_b.annualized_return is not None
            else None
        ),
        "risk": (
            bundle_a.risk - bundle_b.risk
            if bundle_a.risk is not None and bundle_b.risk is not None
            else None
        ),
        "sharpe": (
            bundle_a.sharpe - bundle_b.sharpe
            if bundle_a.sharpe is not None and bundle_b.sharpe is not None
            else None
        ),
        "positive_month_pct": (
            bundle_a.positive_month_pct - bundle_b.positive_month_pct
            if bundle_a.positive_month_pct is not None and bundle_b.positive_month_pct is not None
            else None
        ),
        "max_drawdown": (
            bundle_a.max_drawdown - bundle_b.max_drawdown
            if bundle_a.max_drawdown is not None and bundle_b.max_drawdown is not None
            else None
        ),
    }

    # Pairwise correlation
    corr, overlap = calculate_pairwise_correlation(cleaned_df[fund_a], cleaned_df[fund_b])

    # Comparison summary table (Formatted)
    def fmt_pct(v):
        return f"{v * 100:.2f}%" if v is not None else "N/A"

    def fmt_num(v):
        return f"{v:.2f}" if v is not None else "N/A"

    table_data = [
        ("Annualised Return", fmt_pct(bundle_a.annualized_return), fmt_pct(bundle_b.annualized_return), fmt_pct(diffs["annualized_return"])),
        ("Risk (Annualised Volatility)", fmt_pct(bundle_a.risk), fmt_pct(bundle_b.risk), fmt_pct(diffs["risk"])),
        ("Sharpe Ratio", fmt_num(bundle_a.sharpe) if bundle_a.sharpe is not None else bundle_a.sharpe_status, fmt_num(bundle_b.sharpe) if bundle_b.sharpe is not None else bundle_b.sharpe_status, fmt_num(diffs["sharpe"])),
        ("Observations", str(bundle_a.observations), str(bundle_b.observations), str(bundle_a.observations - bundle_b.observations)),
        ("Period", bundle_a.period, bundle_b.period, "Shared: " + str(overlap) + " mos"),
        ("Best Month", f"{bundle_a.best_month} ({fmt_pct(bundle_a.best_month_return)})" if bundle_a.best_month else "N/A", f"{bundle_b.best_month} ({fmt_pct(bundle_b.best_month_return)})" if bundle_b.best_month else "N/A", "-"),
        ("Worst Month", f"{bundle_a.worst_month} ({fmt_pct(bundle_a.worst_month_return)})" if bundle_a.worst_month else "N/A", f"{bundle_b.worst_month} ({fmt_pct(bundle_b.worst_month_return)})" if bundle_b.worst_month else "N/A", "-"),
        ("Positive Month %", fmt_pct(bundle_a.positive_month_pct), fmt_pct(bundle_b.positive_month_pct), fmt_pct(diffs["positive_month_pct"])),
        ("Maximum Drawdown", fmt_pct(bundle_a.max_drawdown), fmt_pct(bundle_b.max_drawdown), fmt_pct(diffs["max_drawdown"])),
        ("MDD Peak / Trough", f"{bundle_a.peak_date} → {bundle_a.trough_date}" if bundle_a.peak_date else "N/A", f"{bundle_b.peak_date} → {bundle_b.trough_date}" if bundle_b.peak_date else "N/A", "-"),
        ("Pairwise Correlation", fmt_num(corr), fmt_num(corr), f"Overlap: {overlap} mos"),
    ]

    comp_df = pd.DataFrame(
        table_data,
        columns=["Metric", fund_a, fund_b, f"Difference ({fund_a} − {fund_b})"]
    ).set_index("Metric")

    narrative = generate_comparison_narrative(bundle_a, bundle_b, corr, overlap, diffs)

    return TwoFundComparisonResult(
        fund_a=bundle_a,
        fund_b=bundle_b,
        differences=diffs,
        correlation=corr,
        overlap_count=overlap,
        summary_narrative=narrative,
        comparison_table=comp_df,
    )
