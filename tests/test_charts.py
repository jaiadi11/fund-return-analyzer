"""Tests for Plotly financial chart generation."""

import numpy as np
import pandas as pd
import pytest
from src.charts import (
    plot_correlation_heatmap,
    plot_drawdown_chart,
    plot_indexed_growth,
    plot_rolling_returns_chart,
    plot_sharpe_ranking_bar,
    plot_sharpe_vs_risk,
)


@pytest.fixture
def sample_chart_data():
    dates = [f"2024-{i:02d}" for i in range(1, 13)]
    # Fund 1: +1% each month -> 12% nominal
    # Fund 2: alternating +2% and -1%
    df = pd.DataFrame({
        "Month": dates,
        "Equity Fund": [0.01] * 12,
        "Balanced Fund": [0.02, -0.01] * 6,
    })
    summary_df = pd.DataFrame({
        "Annualised Return": [0.1268, 0.0585],
        "Risk": [0.0, 0.0519],
        "Sharpe Ratio": [np.nan, 1.12],
    }, index=["Equity Fund", "Balanced Fund"])
    return df, summary_df


def test_sharpe_vs_risk_chart(sample_chart_data):
    df, summary_df = sample_chart_data
    fig = plot_sharpe_vs_risk(summary_df, ["Equity Fund", "Balanced Fund"], annual_rf=0.04)
    assert fig is not None
    # Has layout and annotations
    assert "Risk" in fig.layout.xaxis.title.text
    assert "Sharpe" in fig.layout.yaxis.title.text
    assert len(fig.data) >= 1


def test_sharpe_ranking_bar(sample_chart_data):
    df, summary_df = sample_chart_data
    fig = plot_sharpe_ranking_bar(summary_df, ["Equity Fund", "Balanced Fund"])
    assert fig is not None
    assert len(fig.data) == 1
    # Only funds with valid Sharpe plotted
    assert len(fig.data[0].x) == 1


def test_indexed_growth_chart(sample_chart_data):
    df, _ = sample_chart_data
    fig = plot_indexed_growth(df, ["Equity Fund", "Balanced Fund"], initial_amount=10000.0, currency_symbol="₹")
    assert fig is not None
    assert len(fig.data) == 2
    # Verify starting capital at base
    assert fig.data[0].y[0] == 10000.0
    # Final value for Equity Fund with 12 months at +1%: 10000 * (1.01)^12
    expected_end = 10000.0 * (1.01 ** 12)
    assert pytest.approx(fig.data[0].y[-1], 1e-4) == expected_end
    assert "₹" in fig.layout.yaxis.title.text


def test_correlation_heatmap_chart():
    corr = pd.DataFrame({"A": [1.0, 0.5], "B": [0.5, 1.0]}, index=["A", "B"])
    overlap = pd.DataFrame({"A": [12, 12], "B": [12, 12]}, index=["A", "B"])
    fig = plot_correlation_heatmap(corr, overlap)
    assert fig is not None
    assert len(fig.data) == 1
    assert fig.data[0].type == "heatmap"


def test_drawdown_chart(sample_chart_data):
    df, _ = sample_chart_data
    fig = plot_drawdown_chart(df, ["Equity Fund", "Balanced Fund"])
    assert fig is not None
    assert len(fig.data) == 2
    # Equity fund with all positive returns has 0 drawdown throughout
    assert all(val == 0.0 for val in fig.data[0].y)
