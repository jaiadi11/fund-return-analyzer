"""Tests for multi-asset portfolio analytics, cross-checks, and risk attribution."""

import numpy as np
import pandas as pd
import pytest

from src.metrics import annualized_volatility, geometric_annualized_return
from src.portfolio import (
    align_portfolio_returns,
    calculate_portfolio_analytics,
    plot_portfolio_growth_chart,
    validate_portfolio_weights,
)


def test_portfolio_weights_validation():
    # Valid 100% weights
    valid, err = validate_portfolio_weights({"Fund A": 0.5, "Fund B": 0.5})
    assert valid is True
    assert err is None

    # Invalid: sums to 90%
    valid_90, err_90 = validate_portfolio_weights({"Fund A": 0.5, "Fund B": 0.4})
    assert valid_90 is False
    assert "must sum to 100.0%" in err_90

    # Invalid: negative weight
    valid_neg, err_neg = validate_portfolio_weights({"Fund A": 1.2, "Fund B": -0.2})
    assert valid_neg is False
    assert "negative weight" in err_neg.lower()


def test_single_fund_at_100_percent():
    # When weight is 1.0 on a single fund, portfolio metrics must match that fund exactly
    dates = [f"2024-{i:02d}" for i in range(1, 13)]
    fund_returns = [0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.01, 0.02, 0.01, -0.01, 0.02, 0.01]

    df = pd.DataFrame({
        "Month": dates,
        "Alpha": fund_returns,
    })

    fund_cagr = geometric_annualized_return(fund_returns)
    fund_vol = annualized_volatility(fund_returns)

    port_res = calculate_portfolio_analytics(df, {"Alpha": 1.0}, portfolio_name="Solo Alpha", annual_rf=0.04)

    assert pytest.approx(port_res.annualized_return, 1e-9) == fund_cagr
    assert pytest.approx(port_res.annualized_volatility, 1e-9) == fund_vol
    assert port_res.observations == 12
    assert pytest.approx(port_res.risk_contributions["Alpha"], 1e-9) == 1.0
    assert pytest.approx(port_res.diversification_benefit, 1e-9) == 0.0


def test_two_fund_portfolio_and_matrix_cross_check():
    np.random.seed(42)
    n = 24
    dates = pd.date_range("2024-01-01", periods=n, freq="MS").strftime("%Y-%m")
    
    r_a = np.random.normal(0.012, 0.04, n)
    r_b = np.random.normal(0.008, 0.02, n)

    df = pd.DataFrame({
        "Month": dates,
        "Equity": r_a,
        "Bonds": r_b,
    })

    weights = {"Equity": 0.60, "Bonds": 0.40}
    res = calculate_portfolio_analytics(df, weights, portfolio_name="60/40 Portfolio", annual_rf=0.04)

    # 1. Verify matrix formula cross-check diff is near zero (< 1e-12)
    assert res.volatility_cross_check_diff < 1e-10

    # 2. Risk contributions must sum to 1.0 (100%)
    rc_sum = sum(res.risk_contributions.values())
    assert pytest.approx(rc_sum, 1e-6) == 1.0

    # 3. Diversification benefit >= 0 (portfolio vol <= weighted average fund vol)
    assert res.diversification_benefit >= 0.0
    assert res.weighted_constituent_volatility >= res.annualized_volatility


def test_missing_month_listwise_alignment():
    # Fund A has 12 months, Fund B has months 3-12 (first 2 months missing)
    dates = [f"2024-{i:02d}" for i in range(1, 13)]
    df = pd.DataFrame({
        "Month": dates,
        "Fund A": [0.01] * 12,
        "Fund B": [np.nan, np.nan] + [0.02] * 10,
    })

    aligned, obs = align_portfolio_returns(df, ["Fund A", "Fund B"])
    # Only 10 months where BOTH funds have valid data
    assert obs == 10
    assert len(aligned) == 10
    assert aligned["Month"].iloc[0] == "2024-03"

    res = calculate_portfolio_analytics(df, {"Fund A": 0.5, "Fund B": 0.5})
    assert res.observations == 10
    assert res.date_range == ("2024-03", "2024-12")


def test_portfolio_growth_chart():
    dates = [f"2024-{i:02d}" for i in range(1, 13)]
    df = pd.DataFrame({
        "Month": dates,
        "Fund 1": [0.01] * 12,
        "Fund 2": [0.02] * 12,
    })
    res = calculate_portfolio_analytics(df, {"Fund 1": 0.5, "Fund 2": 0.5})
    fig = plot_portfolio_growth_chart(df, res, initial_amount=10000.0, currency_symbol="₹")
    assert fig is not None
    # 2 constituents + 1 portfolio trace = 3 traces
    assert len(fig.data) == 3
    assert "★ Combined Portfolio" in [t.name for t in fig.data]
