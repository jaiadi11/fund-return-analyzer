"""Tests for rolling annualized geometric returns engine."""

import numpy as np
import pandas as pd
import pytest

from src.metrics import geometric_annualized_return
from src.rolling import (
    calculate_multi_fund_rolling,
    calculate_rolling_geometric_return,
)


def test_rolling_geometric_return_known_calculation():
    # 6 monthly returns: [0.01, 0.02, 0.03, -0.01, 0.02, 0.01]
    # Window = 3 months
    # First rolling value at index 2 (months 0, 1, 2):
    # product = (1.01) * (1.02) * (1.03) = 1.061106
    # annualized = (1.061106)^(12/3) - 1 = (1.061106)^4 - 1 = 0.267784...
    months = pd.Series([f"2024-{i:02d}" for i in range(1, 7)])
    returns = pd.Series([0.01, 0.02, 0.03, -0.01, 0.02, 0.01])

    roll_series, stats, err = calculate_rolling_geometric_return(returns, window=3, months_series=months)
    assert err is None
    assert roll_series is not None
    assert len(roll_series) == 4  # 6 - 3 + 1

    expected_first = ((1.01 * 1.02 * 1.03) ** 4.0) - 1.0
    assert pytest.approx(roll_series.iloc[0], 1e-6) == expected_first

    # Check distribution statistics
    assert stats["latest"] == roll_series.iloc[-1]
    assert stats["min"] == float(np.min(roll_series.values))
    assert stats["max"] == float(np.max(roll_series.values))
    assert pytest.approx(stats["avg"], 1e-6) == float(np.mean(roll_series.values))


def test_window_longer_than_history():
    months = pd.Series(["2024-01", "2024-02", "2024-03"])
    returns = pd.Series([0.01, 0.02, 0.01])

    roll_series, stats, err = calculate_rolling_geometric_return(returns, window=12, months_series=months)
    assert roll_series is None
    assert stats is None
    assert err is not None
    assert "exceeds available" in err.lower()


def test_window_equal_to_full_history_matches_annualized_return():
    # When window = len(returns), the rolling return must exactly match geometric_annualized_return
    months = pd.Series([f"2024-{i:02d}" for i in range(1, 13)])
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.01, 0.02, 0.01, -0.01, 0.02, 0.01])

    cagr_full = geometric_annualized_return(returns.values)
    roll_series, stats, err = calculate_rolling_geometric_return(returns, window=12, months_series=months)

    assert err is None
    assert len(roll_series) == 1
    assert pytest.approx(roll_series.iloc[0], 1e-9) == cagr_full
    assert pytest.approx(stats["latest"], 1e-9) == cagr_full


def test_calculate_multi_fund_rolling_table():
    dates = [f"2024-{i:02d}" for i in range(1, 13)]
    df = pd.DataFrame({
        "Month": dates,
        "Fund A": [0.01] * 12,
        "Fund B": [0.02] * 12,
        "Short Fund": [0.01, 0.02] + [np.nan] * 10,
    })

    roll_df, stats_df, msg = calculate_multi_fund_rolling(df, ["Fund A", "Fund B", "Short Fund"], window=3)

    assert "Month" in roll_df.columns
    assert "Fund A" in roll_df.columns
    assert "Fund B" in roll_df.columns
    # 12 - 3 + 1 = 10 rolling periods
    assert len(roll_df) == 10

    # Stats table columns
    assert "Latest Rolling Return" in stats_df.columns
    assert "Minimum Rolling Return" in stats_df.columns
    assert "Maximum Rolling Return" in stats_df.columns
    assert "Average Rolling Return" in stats_df.columns

    # Fund A constant 1% monthly -> ((1.01)^3)^4 - 1 = (1.01)^12 - 1 = 0.126825... (12.68% p.a.)
    expected_ann = (1.01 ** 12.0) - 1.0
    assert pytest.approx(stats_df.loc["Fund A", "_latest_num"], 1e-6) == expected_ann

    # Short Fund has only 2 observations, window is 3 -> N/A
    assert stats_df.loc["Short Fund", "Latest Rolling Return"] == "N/A"
