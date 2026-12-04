"""Tests for advanced downside risk metrics: Sortino, downside deviation, and drawdown."""

import math
import numpy as np
import pandas as pd
import pytest

from src.risk_metrics import (
    annual_to_monthly_mar,
    annualized_downside_deviation,
    calculate_comprehensive_summary_table,
    maximum_drawdown,
    monthly_downside_deviation,
    sortino_ratio,
)


def test_annual_to_monthly_mar():
    assert annual_to_monthly_mar(0.0) == 0.0
    # 6% annual MAR -> monthly equivalent
    mar_m = annual_to_monthly_mar(0.06)
    assert pytest.approx((1.0 + mar_m) ** 12, 1e-9) == 1.06

    with pytest.raises(ValueError):
        annual_to_monthly_mar(-1.0)


def test_hand_computed_downside_deviation_and_sortino():
    # 4 observations: [0.02, -0.01, 0.03, -0.02]
    # MAR = 0.0
    returns = [0.02, -0.01, 0.03, -0.02]
    
    # Shortfalls: [0, -0.01, 0, -0.02] -> squared: [0, 0.0001, 0, 0.0004], sum = 0.0005
    # mean sq shortfall = 0.0005 / 4 = 0.000125
    expected_m_dd = math.sqrt(0.000125)
    expected_ann_dd = expected_m_dd * math.sqrt(12.0)

    m_dd = monthly_downside_deviation(returns, monthly_mar=0.0)
    ann_dd = annualized_downside_deviation(returns, annual_mar=0.0)
    assert pytest.approx(m_dd, 1e-6) == expected_m_dd
    assert pytest.approx(ann_dd, 1e-6) == expected_ann_dd

    # Sortino: mean = 0.02/4 = 0.005
    # Sortino = (sqrt(12) * 0.005) / expected_m_dd = sqrt(12)*0.005 / sqrt(0.000125)
    expected_sortino = (math.sqrt(12.0) * 0.005) / expected_m_dd
    sortino_val, status = sortino_ratio(returns, annual_mar=0.0)
    assert status == "OK"
    assert pytest.approx(sortino_val, 1e-6) == expected_sortino


def test_series_with_no_losses_sortino_na():
    # All returns >= MAR (0.0): no downside deviations exist
    returns = [0.01, 0.02, 0.015, 0.03]
    m_dd = monthly_downside_deviation(returns, monthly_mar=0.0)
    ann_dd = annualized_downside_deviation(returns, annual_mar=0.0)
    assert m_dd == 0.0
    assert ann_dd == 0.0

    sortino_val, status = sortino_ratio(returns, annual_mar=0.0)
    assert sortino_val is None
    assert status == "N/A: no downside deviation"


def test_maximum_drawdown_known_peak_and_trough():
    # Wealth index:
    # 2024-01: +10% -> 1.10 (Peak)
    # 2024-02: -15% -> 0.935
    # 2024-03: -10% -> 0.8415 (Trough: DD = 0.8415 / 1.10 - 1 = -0.235)
    # 2024-04: +20% -> 1.0098
    months = ["2024-01", "2024-02", "2024-03", "2024-04"]
    returns = [0.10, -0.15, -0.10, 0.20]

    mdd, peak_d, trough_d = maximum_drawdown(returns, months)
    assert pytest.approx(mdd, 1e-6) == -0.235
    assert peak_d == "2024-01"
    assert trough_d == "2024-03"


def test_comprehensive_summary_table_columns():
    dates = [f"2024-{i:02d}" for i in range(1, 13)]
    df = pd.DataFrame({
        "Month": dates,
        "Growth": [0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.01, 0.02, 0.01, -0.01, 0.02, 0.01],
        "Stable": [0.01] * 12,
    })

    raw_df, disp_df = calculate_comprehensive_summary_table(
        df,
        fund_columns=["Growth", "Stable"],
        annual_rf=0.04,
        annual_mar=0.04,
    )

    # Check columns exist
    for col in ["Annualised Return", "Risk", "Sharpe Ratio", "Sortino Ratio", "Downside Deviation", "Max Drawdown", "Observations", "Period"]:
        assert col in raw_df.columns
        assert col in disp_df.columns

    # Stable fund has zero downside deviation (no returns below MAR of 0.32% monthly)
    assert raw_df.loc["Stable", "Downside Deviation"] == 0.0
    assert raw_df.loc["Stable", "Sortino Status"] == "N/A: no downside deviation"
    assert disp_df.loc["Stable", "Sortino Ratio"] == "N/A: no downside deviation"

    # Growth fund has valid metrics
    assert raw_df.loc["Growth", "Sortino Status"] == "OK"
    assert raw_df.loc["Growth", "Max Drawdown"] < 0.0
