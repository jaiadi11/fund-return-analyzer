"""Tests for head-to-head two fund comparison engine."""

import numpy as np
import pandas as pd
import pytest
from src.comparison import (
    compare_two_funds,
    compute_drawdown_details,
)


def test_compute_drawdown_details_hand_case():
    # Wealth trajectory with known peak and trough:
    # Month 1: +10% -> W1 = 1.10 (Peak)
    # Month 2: -20% -> W2 = 1.10 * 0.8 = 0.88 (Drawdown = 0.88/1.10 - 1 = -0.20 = -20%)
    # Month 3: +10% -> W3 = 0.88 * 1.1 = 0.968
    # Month 4: -30% -> W4 = 0.968 * 0.7 = 0.6776 (Drawdown = 0.6776/1.10 - 1 = -0.384 = -38.4%)
    # Month 5: +40% -> W5 = 0.6776 * 1.4 = 0.94864
    months = pd.Series(["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"])
    returns = pd.Series([0.10, -0.20, 0.10, -0.30, 0.40])

    mdd, peak_date, trough_date = compute_drawdown_details(returns, months)
    expected_mdd = (0.6776 / 1.10) - 1.0  # -0.384
    assert pytest.approx(mdd, 1e-6) == expected_mdd
    assert peak_date == "2024-01"
    assert trough_date == "2024-04"


def test_compare_two_funds_metrics_and_differences():
    dates = [f"2024-{i:02d}" for i in range(1, 13)]
    # Fund A: stable positive returns
    ret_a = [0.01] * 12
    # Fund B: mixed returns
    ret_b = [0.02, -0.01, 0.03, -0.02, 0.01, 0.02, -0.01, 0.02, 0.01, -0.02, 0.01, 0.02]

    df = pd.DataFrame({
        "Month": dates,
        "Fund A": ret_a,
        "Fund B": ret_b,
    })

    result = compare_two_funds(df, "Fund A", "Fund B", annual_rf=0.0)

    # Fund A metrics
    assert result.fund_a.observations == 12
    assert result.fund_a.positive_month_pct == 1.0
    assert result.fund_a.risk == 0.0
    assert result.fund_a.sharpe_status == "N/A: zero volatility"
    assert result.fund_a.max_drawdown == 0.0

    # Fund B metrics
    assert result.fund_b.observations == 12
    # Count positive months in Fund B
    pos_b = sum(1 for r in ret_b if r > 0)
    assert pytest.approx(result.fund_b.positive_month_pct, 1e-6) == pos_b / 12.0
    assert result.fund_b.best_month_return == 0.03
    assert result.fund_b.worst_month_return == -0.02

    # Differences
    diff_ret = result.differences["annualized_return"]
    expected_diff_ret = result.fund_a.annualized_return - result.fund_b.annualized_return
    assert pytest.approx(diff_ret, 1e-6) == expected_diff_ret

    diff_pos = result.differences["positive_month_pct"]
    assert pytest.approx(diff_pos, 1e-6) == 1.0 - (pos_b / 12.0)

    # Overlap count
    assert result.overlap_count == 12

    # Narrative checks
    assert "Regulatory Notice" in result.summary_narrative
    assert "does not recommend" in result.summary_narrative.lower()

    # Table structure
    table = result.comparison_table
    assert "Fund A" in table.columns
    assert "Fund B" in table.columns
    assert "Annualised Return" in table.index
    assert "Maximum Drawdown" in table.index
