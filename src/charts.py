"""Institutional Plotly charts module for finance-grade visualizations."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.ui_theme import (
    ACCENT_AMBER,
    ACCENT_EMERALD,
    ACCENT_ROSE,
    ACCENT_TEAL,
    CARD_BG,
    GRID_COLOR,
    TEXT_COLOR,
    TEXT_MUTED,
)


def plot_sharpe_vs_risk(
    summary_df: pd.DataFrame,
    selected_funds: List[str],
    annual_rf: float = 0.0,
    date_range_str: str = ""
) -> go.Figure:
    """
    Interactive Sharpe vs. Risk (Annualised Volatility) scatter plot.
    Includes median-line quadrant guide, labelled points, risk-free rate indicator, and assumption footnote.
    """
    valid_funds = [f for f in selected_funds if f in summary_df.index]
    subset = summary_df.loc[valid_funds].copy()

    # Filter funds with valid numeric Risk and Sharpe
    plot_data = subset.dropna(subset=["Risk", "Sharpe Ratio"]).copy()

    fig = go.Figure()

    if len(plot_data) == 0:
        fig.add_annotation(
            text="No funds with valid Sharpe and Risk available for plotting.",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color=TEXT_MUTED)
        )
        fig.update_layout(title="Sharpe Ratio vs. Risk")
        return fig

    # Convert risk to percentage for x-axis
    x_vals = plot_data["Risk"].values * 100.0
    y_vals = plot_data["Sharpe Ratio"].values.astype(float)
    fund_labels = list(plot_data.index)

    # Medians for quadrant guides
    med_x = float(np.median(x_vals))
    med_y = float(np.median(y_vals))

    # Add quadrant vertical/horizontal median lines
    fig.add_vline(
        x=med_x,
        line_dash="dot",
        line_color="#475569",
        line_width=1.5,
        annotation_text=f"Median Risk: {med_x:.2f}%",
        annotation_position="top left",
        annotation_font=dict(color=TEXT_MUTED, size=10),
    )
    fig.add_hline(
        y=med_y,
        line_dash="dot",
        line_color="#475569",
        line_width=1.5,
        annotation_text=f"Median Sharpe: {med_y:.2f}",
        annotation_position="bottom right",
        annotation_font=dict(color=TEXT_MUTED, size=10),
    )

    # Add Scatter markers
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="markers+text",
            text=fund_labels,
            textposition="top center",
            textfont=dict(color=TEXT_COLOR, size=11, family="Inter"),
            marker=dict(
                size=12,
                color=ACCENT_TEAL,
                line=dict(width=1.5, color="#f1f5f9"),
            ),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Risk (Annualised Volatility): %{x:.2f}%<br>"
                "Sharpe Ratio: %{y:.2f}<br>"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    rf_display = f"{annual_rf * 100:.2f}%"
    period_info = f" | Period: {date_range_str}" if date_range_str else ""

    fig.update_layout(
        title=dict(
            text=f"Sharpe Ratio vs. Risk (Annualised Volatility){period_info}",
            font=dict(size=16, color=TEXT_COLOR)
        ),
        xaxis=dict(
            title="Risk: Annualised Volatility (%)",
            ticksuffix="%",
        ),
        yaxis=dict(
            title=f"Sharpe Ratio (Rf = {rf_display})",
        ),
        annotations=[
            dict(
                text=f"Dotted crosshairs indicate median risk ({med_x:.2f}%) and median Sharpe ({med_y:.2f}). Effective Rf = {rf_display} p.a.",
                xref="paper", yref="paper",
                x=0.0, y=-0.18,
                showarrow=False,
                font=dict(size=10, color=TEXT_MUTED),
                align="left"
            )
        ]
    )

    return fig


def plot_sharpe_ranking_bar(
    summary_df: pd.DataFrame,
    selected_funds: List[str],
    annual_rf: float = 0.0
) -> go.Figure:
    """Companion bar chart ranking selected funds by Sharpe Ratio."""
    valid_funds = [f for f in selected_funds if f in summary_df.index]
    subset = summary_df.loc[valid_funds].dropna(subset=["Sharpe Ratio"]).copy()
    subset = subset.sort_values("Sharpe Ratio", ascending=True)

    fig = go.Figure()

    if len(subset) == 0:
        fig.add_annotation(
            text="No Sharpe ratios available for ranking.",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color=TEXT_MUTED)
        )
        return fig

    colors = [ACCENT_EMERALD if val >= 0 else ACCENT_ROSE for val in subset["Sharpe Ratio"]]

    fig.add_trace(
        go.Bar(
            y=list(subset.index),
            x=subset["Sharpe Ratio"].values,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#1e293b", width=1)),
            text=[f"{v:.2f}" for v in subset["Sharpe Ratio"].values],
            textposition="outside",
            textfont=dict(color=TEXT_COLOR, size=11),
            hovertemplate="<b>%{y}</b><br>Sharpe Ratio: %{x:.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=f"Fund Ranking by Sharpe Ratio (Rf = {annual_rf * 100:.2f}%)", font=dict(size=15)),
        xaxis=dict(title="Annualised Sharpe Ratio"),
        yaxis=dict(title=""),
        margin=dict(l=140, r=40, t=50, b=40),
        showlegend=False,
    )

    return fig


def plot_indexed_growth(
    cleaned_df: pd.DataFrame,
    selected_funds: List[str],
    initial_amount: float = 10000.0,
    currency_symbol: str = "₹"
) -> go.Figure:
    """
    Indexed hypothetical compounding growth chart for selected funds.
    V_t = initial_amount * Product(1 + r_s).
    """
    fig = go.Figure()
    valid_funds = [f for f in selected_funds if f in cleaned_df.columns]

    if not valid_funds or len(cleaned_df) == 0:
        fig.add_annotation(
            text="No valid data available for indexed growth chart.",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color=TEXT_MUTED)
        )
        return fig

    # Start date before first month
    months = list(cleaned_df["Month"])
    first_month = months[0]
    # We construct a timeline starting with initial amount at Month 0
    timeline = [f"Base ({first_month})"] + months

    for fund in valid_funds:
        series = cleaned_df[fund].values.astype(float)
        # Build compound wealth
        wealth = [initial_amount]
        current = initial_amount
        for r in series:
            if np.isnan(r):
                # Keep wealth unchanged if missing
                wealth.append(current)
            else:
                current *= (1.0 + r)
                wealth.append(current)

        fig.add_trace(
            go.Scatter(
                x=timeline,
                y=wealth,
                mode="lines",
                name=fund,
                line=dict(width=2.2),
                hovertemplate=f"<b>{fund}</b>: {currency_symbol}" + "%{y:,.2f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Indexed Hypothetical Growth of {currency_symbol}{initial_amount:,.0f}",
            font=dict(size=16)
        ),
        xaxis=dict(
            title="Time Period (Monthly)",
            nticks=12,
        ),
        yaxis=dict(
            title=f"Portfolio Value ({currency_symbol})",
            tickprefix=currency_symbol,
        ),
        hovermode="x unified",
        annotations=[
            dict(
                text=f"Illustration of hypothetical compounded growth of {currency_symbol}{initial_amount:,.2f}. Excludes taxes, management fees, loads, and cash flows. Historical analytics only; not investment advice.",
                xref="paper", yref="paper",
                x=0.0, y=-0.18,
                showarrow=False,
                font=dict(size=10, color=TEXT_MUTED),
                align="left"
            )
        ]
    )

    return fig


def plot_correlation_heatmap(
    corr_df: pd.DataFrame,
    overlap_df: pd.DataFrame
) -> go.Figure:
    """
    Diverging correlation heatmap (−1 to +1, centred at 0).
    Annotated with correlation values and overlap counts.
    """
    fig = go.Figure()

    funds = list(corr_df.columns)
    z_values = corr_df.values

    # Custom text annotations
    text_annotations = []
    for i in range(len(funds)):
        row_text = []
        for j in range(len(funds)):
            val = z_values[i, j]
            ov = overlap_df.iloc[i, j]
            if pd.isna(val):
                row_text.append(f"N/A<br><span style='font-size:9px'>({ov}m)</span>")
            else:
                row_text.append(f"{val:.2f}<br><span style='font-size:9px'>({ov}m)</span>")
        text_annotations.append(row_text)

    # Diverging colorscale centered at 0: Rose (-1) -> Dark (#152238) -> Teal/Emerald (+1)
    colorscale = [
        [0.0, "#ef4444"],    # Negative: red/rose
        [0.5, "#152238"],    # Zero: dark canvas card
        [1.0, "#10b981"],    # Positive: emerald green
    ]

    fig.add_trace(
        go.Heatmap(
            z=z_values,
            x=funds,
            y=funds,
            zmin=-1.0,
            zmax=1.0,
            colorscale=colorscale,
            text=text_annotations,
            texttemplate="%{text}",
            textfont=dict(color=TEXT_COLOR, size=11),
            colorbar=dict(
                title=dict(text="Pearson Correlation (ρ)", side="right"),
                tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0],
                ticktext=["-1.00", "-0.50", "0.00", "+0.50", "+1.00"],
            ),
            hoverongaps=False,
            hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text="Pairwise Correlation Heatmap & Monthly Overlap", font=dict(size=16)),
        xaxis=dict(title="", tickangle=-30),
        yaxis=dict(title="", autorange="reversed"),
        margin=dict(l=100, r=40, t=50, b=80),
    )

    return fig


def plot_rolling_returns_chart(
    rolling_df: pd.DataFrame,
    selected_funds: List[str],
    window_months: int
) -> go.Figure:
    """Plotly line chart for rolling annualized geometric returns."""
    fig = go.Figure()

    if "Month" not in rolling_df.columns or len(rolling_df) == 0:
        fig.add_annotation(
            text=f"Insufficient history for {window_months}-month rolling returns.",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color=TEXT_MUTED)
        )
        return fig

    months = list(rolling_df["Month"])
    for fund in selected_funds:
        if fund in rolling_df.columns:
            y_pct = rolling_df[fund].values * 100.0
            fig.add_trace(
                go.Scatter(
                    x=months,
                    y=y_pct,
                    mode="lines",
                    name=fund,
                    line=dict(width=2),
                    hovertemplate=f"<b>{fund}</b>: " + "%{y:.2f}%<extra></extra>",
                )
            )

    fig.add_hline(y=0.0, line_dash="solid", line_color="#475569", line_width=1)

    fig.update_layout(
        title=dict(text=f"Trailing {window_months}-Month Rolling Annualised Geometric Return", font=dict(size=16)),
        xaxis=dict(title="Observation Period"),
        yaxis=dict(title="Annualised Return (%)", ticksuffix="%"),
        hovermode="x unified",
        annotations=[
            dict(
                text=f"Trailing {window_months}-month annualized geometric returns (CAGR). Historical analytics only; not investment advice.",
                xref="paper", yref="paper",
                x=0.0, y=-0.18,
                showarrow=False,
                font=dict(size=10, color=TEXT_MUTED),
                align="left"
            )
        ]
    )

    return fig


def plot_drawdown_chart(
    cleaned_df: pd.DataFrame,
    selected_funds: List[str]
) -> go.Figure:
    """Interactive underwater drawdown chart (percentage decline from peak over time)."""
    fig = go.Figure()
    months = list(cleaned_df["Month"])

    for fund in selected_funds:
        if fund not in cleaned_df.columns:
            continue
        series = cleaned_df[fund].values.astype(float)
        wealth = np.cumprod(1.0 + np.nan_to_num(series, nan=0.0))
        peak = np.maximum.accumulate(wealth)
        dd = ((wealth / peak) - 1.0) * 100.0  # in percent (<= 0)

        fig.add_trace(
            go.Scatter(
                x=months,
                y=dd,
                mode="lines",
                name=fund,
                fill="tozeroy",
                line=dict(width=1.8),
                hovertemplate=f"<b>{fund}</b> Drawdown: " + "%{y:.2f}%<extra></extra>",
            )
        )

    fig.add_hline(y=0.0, line_dash="solid", line_color="#475569", line_width=1)

    fig.update_layout(
        title=dict(text="Historical Drawdown Profile (Underwater Chart)", font=dict(size=16)),
        xaxis=dict(title="Month"),
        yaxis=dict(title="Drawdown from Peak (%)", ticksuffix="%", range=[None, 1]),
        hovermode="x unified",
        annotations=[
            dict(
                text="Underwater drawdown reflects peak-to-trough decline of wealth index. Historical analytics only; not investment advice.",
                xref="paper", yref="paper",
                x=0.0, y=-0.18,
                showarrow=False,
                font=dict(size=10, color=TEXT_MUTED),
                align="left"
            )
        ]
    )

    return fig
