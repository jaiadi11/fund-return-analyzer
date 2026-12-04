"""Multi-asset portfolio construction, rebalancing analytics, and risk attribution module."""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.metrics import (
    annual_to_monthly_rf,
    annualized_volatility,
    geometric_annualized_return,
    sharpe_ratio,
)
from src.risk_metrics import (
    annualized_downside_deviation,
    maximum_drawdown,
    sortino_ratio,
)
from src.ui_theme import ACCENT_TEAL, TEXT_COLOR, TEXT_MUTED


@dataclass
class PortfolioAnalyticsResult:
    """Comprehensive portfolio analytics and risk attribution results."""
    name: str
    annualized_return: Optional[float]
    annualized_volatility: Optional[float]
    sharpe_ratio: Optional[float]
    sharpe_status: str
    sortino_ratio: Optional[float]
    sortino_status: str
    downside_deviation: Optional[float]
    max_drawdown: Optional[float]
    mdd_peak_date: Optional[str]
    mdd_trough_date: Optional[str]
    observations: int
    date_range: Tuple[str, str]
    weights: Dict[str, float]
    risk_contributions: Dict[str, float]
    weighted_constituent_volatility: float
    diversification_benefit: float
    volatility_cross_check_diff: float
    portfolio_returns_series: pd.Series
    rebalancing_policy: str = "Monthly Constant Weights"


def validate_portfolio_weights(
    weights: Dict[str, float],
    tolerance: float = 1e-3
) -> Tuple[bool, Optional[str]]:
    """
    Validate portfolio weights:
    - Must be non-negative (no short positions).
    - Must sum to 1.0 (100%) within tolerance.
    """
    if not weights:
        return False, "No portfolio constituents selected."

    for fund, w in weights.items():
        if w < -1e-6:
            return False, f"Negative weight ({w * 100:.2f}%) for '{fund}' is not allowed."

    total_weight = sum(weights.values())
    if abs(total_weight - 1.0) > tolerance:
        return False, f"Weights must sum to 100.0% (current sum: {total_weight * 100:.2f}%)."

    return True, None


def align_portfolio_returns(
    cleaned_df: pd.DataFrame,
    funds: List[str]
) -> Tuple[pd.DataFrame, int]:
    """
    Perform listwise complete alignment: only months where every selected fund has valid return data are kept.
    Returns (aligned_df, valid_month_count).
    """
    if not funds:
        return pd.DataFrame(), 0

    aligned = cleaned_df.dropna(subset=funds).copy()
    aligned = aligned.sort_values("Month").reset_index(drop=True)
    return aligned, len(aligned)


def calculate_portfolio_analytics(
    cleaned_df: pd.DataFrame,
    weights: Dict[str, float],
    portfolio_name: str = "Combined Portfolio",
    annual_rf: float = 0.0,
    annual_mar: float = 0.0,
    ddof: int = 1
) -> PortfolioAnalyticsResult:
    """
    Calculate comprehensive portfolio metrics under monthly rebalancing.
    
    Cross-checks portfolio standard deviation against matrix formula: sqrt(w' Σ w) * sqrt(12).
    Computes percentage risk contribution for each constituent: w_i * (Σw)_i / (w'Σw).
    """
    funds = list(weights.keys())
    is_valid, err_msg = validate_portfolio_weights(weights)
    if not is_valid:
        raise ValueError(err_msg)

    aligned_df, n_obs = align_portfolio_returns(cleaned_df, funds)
    if n_obs < 2:
        raise ValueError(f"Insufficient aligned overlapping history ({n_obs} months) across all selected funds.")

    date_range = (str(aligned_df["Month"].iloc[0]), str(aligned_df["Month"].iloc[-1]))

    # Returns matrix: (n_obs x k)
    returns_matrix = aligned_df[funds].values.astype(float)
    w_vec = np.array([weights[f] for f in funds], dtype=float)

    # 1. Synthesize portfolio monthly returns: r_p,t = sum(w_i * r_i,t)
    port_returns_arr = np.dot(returns_matrix, w_vec)
    port_series = pd.Series(port_returns_arr, index=aligned_df["Month"])

    # 2. Portfolio return metrics
    ann_ret = geometric_annualized_return(port_returns_arr)
    ann_vol_empirical = annualized_volatility(port_returns_arr, ddof=ddof)
    s_val, s_stat = sharpe_ratio(port_returns_arr, annual_rf=annual_rf, ddof=ddof)
    sortino_val, sortino_stat = sortino_ratio(port_returns_arr, annual_mar=annual_mar)
    downside_dev = annualized_downside_deviation(port_returns_arr, annual_mar=annual_mar)
    mdd, peak_d, trough_d = maximum_drawdown(port_returns_arr, aligned_df["Month"].values)

    # 3. Matrix Cross-Check: sqrt(w' Σ w) * sqrt(12)
    # Covariance matrix Σ with ddof=1
    cov_matrix = np.cov(returns_matrix, rowvar=False, ddof=ddof)
    if len(funds) == 1:
        cov_matrix = np.array([[cov_matrix]])

    # w' Σ w
    sigma_w = np.dot(cov_matrix, w_vec)
    port_monthly_var = float(np.dot(w_vec, sigma_w))
    port_monthly_vol = math.sqrt(max(0.0, port_monthly_var))
    ann_vol_matrix = float(port_monthly_vol * math.sqrt(12.0))

    vol_diff = abs(ann_vol_empirical - ann_vol_matrix) if ann_vol_empirical is not None else 0.0

    # 4. Risk Contributions: RC_i = w_i * (Σ w)_i / (w' Σ w)
    risk_contributions: Dict[str, float] = {}
    if port_monthly_var > 1e-12:
        for idx, fund in enumerate(funds):
            rc = float(w_vec[idx] * sigma_w[idx] / port_monthly_var)
            risk_contributions[fund] = rc
    else:
        # Equal risk contribution if variance is zero
        for fund in funds:
            risk_contributions[fund] = 1.0 / len(funds)

    # 5. Diversification Metrics
    # Weighted average constituent volatility: sum(w_i * sigma_i)
    indiv_ann_vols = [
        annualized_volatility(aligned_df[f].values.astype(float), ddof=ddof) or 0.0
        for f in funds
    ]
    weighted_vol = float(sum(w * vol for w, vol in zip(w_vec, indiv_ann_vols)))
    diversification_benefit = max(0.0, weighted_vol - (ann_vol_matrix if ann_vol_matrix else 0.0))

    return PortfolioAnalyticsResult(
        name=portfolio_name,
        annualized_return=ann_ret,
        annualized_volatility=ann_vol_matrix,
        sharpe_ratio=s_val,
        sharpe_status=s_stat,
        sortino_ratio=sortino_val,
        sortino_status=sortino_stat,
        downside_deviation=downside_dev,
        max_drawdown=mdd,
        mdd_peak_date=peak_d,
        mdd_trough_date=trough_d,
        observations=n_obs,
        date_range=date_range,
        weights=weights,
        risk_contributions=risk_contributions,
        weighted_constituent_volatility=weighted_vol,
        diversification_benefit=diversification_benefit,
        volatility_cross_check_diff=vol_diff,
        portfolio_returns_series=port_series,
    )


def plot_portfolio_growth_chart(
    aligned_df: pd.DataFrame,
    portfolio_res: PortfolioAnalyticsResult,
    initial_amount: float = 10000.0,
    currency_symbol: str = "₹"
) -> go.Figure:
    """
    Plotly growth chart comparing the synthesized portfolio against constituent funds.
    """
    fig = go.Figure()
    months = list(aligned_df["Month"])
    first_month = months[0]
    timeline = [f"Base ({first_month})"] + months

    # 1. Plot individual constituent funds
    for fund in portfolio_res.weights.keys():
        series = aligned_df[fund].values.astype(float)
        wealth = [initial_amount]
        curr = initial_amount
        for r in series:
            curr *= (1.0 + r)
            wealth.append(curr)

        fig.add_trace(
            go.Scatter(
                x=timeline,
                y=wealth,
                mode="lines",
                name=f"{fund} ({portfolio_res.weights[fund]*100:.1f}%)",
                line=dict(width=1.5, dash="dash"),
                opacity=0.7,
                hovertemplate=f"<b>{fund}</b>: {currency_symbol}" + "%{y:,.2f}<extra></extra>",
            )
        )

    # 2. Plot combined portfolio with bold teal line
    port_wealth = [initial_amount]
    curr_p = initial_amount
    for r in portfolio_res.portfolio_returns_series.values:
        curr_p *= (1.0 + r)
        port_wealth.append(curr_p)

    fig.add_trace(
        go.Scatter(
            x=timeline,
            y=port_wealth,
            mode="lines",
            name=f"★ {portfolio_res.name}",
            line=dict(color=ACCENT_TEAL, width=3.5),
            hovertemplate=f"<b>{portfolio_res.name}</b>: {currency_symbol}" + "%{y:,.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Portfolio vs. Constituents: Indexed Growth ({currency_symbol}{initial_amount:,.0f} Base)",
            font=dict(size=16)
        ),
        xaxis=dict(title="Timeline (Monthly Rebalanced)"),
        yaxis=dict(title=f"Value ({currency_symbol})", tickprefix=currency_symbol),
        hovermode="x unified",
        annotations=[
            dict(
                text=f"Constant monthly rebalancing of {len(portfolio_res.weights)} constituents across {portfolio_res.observations} months. Excludes taxes, transaction friction, and fees. Historical analytics only; not investment advice.",
                xref="paper", yref="paper",
                x=0.0, y=-0.18,
                showarrow=False,
                font=dict(size=10, color=TEXT_MUTED),
                align="left"
            )
        ]
    )

    return fig
