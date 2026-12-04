"""Unit and integration tests for core financial metrics module."""

import math
import numpy as np
import pandas as pd
import pytest
from src.metrics import (
    annual_to_monthly_rf,
    annualized_volatility,
    calculate_fund_summary_table,
    geometric_annualized_return,
    sharpe_ratio,
)


def test_annual_to_monthly_rf():
    # 0% annual -> 0% monthly
    assert annual_to_monthly_rf(0.0) == 0.0

    # 12% nominal with compound formula: (1 + 0.12)^(1/12) - 1
    rf_m = annual_to_monthly_rf(0.12)
    assert pytest.approx((1.0 + rf_m) ** 12, 1e-9) == 1.12
    assert pytest.approx(rf_m, 1e-6) == 0.00948879

    with pytest.raises(ValueError):
        annual_to_monthly_rf(-1.0)


def test_geometric_annualized_return_known_series():
    # 12 months with constant 1.0% return
    const_series = [0.01] * 12
    # CAGR = (1.01)^12 - 1 = 0.126825...
    expected = (1.01 ** 12) - 1.0
    assert pytest.approx(geometric_annualized_return(const_series), 1e-6) == expected

    # 24 months with constant 2.0% return
    series_24 = [0.02] * 24
    # CAGR = (1.02)^12 - 1 = 0.268241...
    expected_24 = (1.02 ** 12) - 1.0
    assert pytest.approx(geometric_annualized_return(series_24), 1e-6) == expected_24

    # 12 months with zero return
    zero_series = [0.0] * 12
    assert geometric_annualized_return(zero_series) == 0.0

    # 12 months negative return: -2% per month
    neg_series = [-0.02] * 12
    expected_neg = (0.98 ** 12) - 1.0
    assert pytest.approx(geometric_annualized_return(neg_series), 1e-6) == expected_neg

    # Alternating +10% and -10% over 12 months
    alt_series = [0.10, -0.10] * 6
    expected_alt = ((1.10 * 0.90) ** 6) - 1.0
    assert pytest.approx(geometric_annualized_return(alt_series), 1e-6) == expected_alt

    # Empty series
    assert geometric_annualized_return([]) is None


def test_annualized_volatility_known_series():
    # Constant series has 0 volatility
    const_series = [0.01] * 12
    assert annualized_volatility(const_series) == 0.0

    # Hand-computed 4-point sample: [0.01, 0.03, -0.02, 0.04]
    sample = [0.01, 0.03, -0.02, 0.04]
    # mean = 0.015, sum of squared dev = 0.0021, variance = 0.0021 / 3 = 0.0007
    expected_std_m = math.sqrt(0.0007)
    expected_ann = expected_std_m * math.sqrt(12.0)
    assert pytest.approx(annualized_volatility(sample), 1e-6) == expected_ann

    # Insufficient observations (< 2)
    assert annualized_volatility([0.05]) is None
    assert annualized_volatility([]) is None


def test_sharpe_ratio_known_and_edge_cases():
    # 1. Zero volatility series: Sharpe is undefined
    const_series = [0.01] * 12
    s_val, s_status = sharpe_ratio(const_series, annual_rf=0.0)
    assert s_val is None
    assert s_status == "N/A: zero volatility"

    # 2. Known sample with annual_rf = 0.0
    sample = [0.01, 0.03, -0.02, 0.04]
    monthly_mean = np.mean(sample)
    monthly_std = np.std(sample, ddof=1)
    expected_sharpe = (math.sqrt(12.0) * monthly_mean) / monthly_std
    s_val, s_status = sharpe_ratio(sample, annual_rf=0.0)
    assert s_status == "OK"
    assert pytest.approx(s_val, 1e-6) == expected_sharpe

    # 3. Known sample with annual_rf = 6%
    rf_m = (1.06) ** (1.0 / 12.0) - 1.0
    expected_sharpe_rf = (math.sqrt(12.0) * (monthly_mean - rf_m)) / monthly_std
    s_val_rf, s_status_rf = sharpe_ratio(sample, annual_rf=0.06)
    assert s_status_rf == "OK"
    assert pytest.approx(s_val_rf, 1e-6) == expected_sharpe_rf

    # 4. Insufficient points (< 2)
    val, status = sharpe_ratio([0.02], annual_rf=0.0)
    assert val is None
    assert "insufficient" in status.lower()


def test_fund_summary_table_generation():
    df = pd.DataFrame({
        "Month": [f"2024-{i:02d}" for i in range(1, 13)],
        "Alpha Fund": [0.01, 0.02, -0.01, 0.03, 0.00, 0.01, 0.02, -0.02, 0.01, 0.02, 0.01, 0.00],
        "Constant Fund": [0.01] * 12,
        "Short Fund": [0.02] + [np.nan] * 11,
    })

    raw_df, disp_df = calculate_fund_summary_table(
        df,
        fund_columns=["Alpha Fund", "Constant Fund", "Short Fund"],
        annual_rf=0.04
    )

    # Check row labels
    assert list(raw_df.index) == ["Alpha Fund", "Constant Fund", "Short Fund"]
    assert list(disp_df.index) == ["Alpha Fund", "Constant Fund", "Short Fund"]

    # Check columns
    assert "Annualised Return" in raw_df.columns
    assert "Risk" in raw_df.columns
    assert "Sharpe Ratio" in raw_df.columns
    assert "Observations" in raw_df.columns
    assert "Period" in raw_df.columns

    # Verify Alpha Fund values
    assert raw_df.loc["Alpha Fund", "Observations"] == 12
    assert raw_df.loc["Alpha Fund", "Period"] == "2024-01 to 2024-12"
    assert raw_df.loc["Alpha Fund", "Annualised Return"] > 0
    assert raw_df.loc["Alpha Fund", "Risk"] > 0
    assert raw_df.loc["Alpha Fund", "Sharpe Status"] == "OK"

    # Verify Constant Fund (zero volatility)
    assert raw_df.loc["Constant Fund", "Risk"] == 0.0
    assert pd.isna(raw_df.loc["Constant Fund", "Sharpe Ratio"])
    assert raw_df.loc["Constant Fund", "Sharpe Status"] == "N/A: zero volatility"
    assert disp_df.loc["Constant Fund", "Sharpe Ratio"] == "N/A: zero volatility"

    # Verify Short Fund (1 obs)
    assert raw_df.loc["Short Fund", "Observations"] == 1
    assert pd.isna(raw_df.loc["Short Fund", "Risk"])
    assert "insufficient" in disp_df.loc["Short Fund", "Risk"].lower()
    assert "insufficient" in disp_df.loc["Short Fund", "Sharpe Ratio"].lower()

    # Formatted display check (percent to 2 dp, Sharpe to 2 dp)
    alpha_disp_ret = disp_df.loc["Alpha Fund", "Annualised Return"]
    assert alpha_disp_ret.endswith("%")
    alpha_disp_risk = disp_df.loc["Alpha Fund", "Risk"]
    assert alpha_disp_risk.endswith("%")
    # Alpha Sharpe should be float formatted string
    float(disp_df.loc["Alpha Fund", "Sharpe Ratio"])
