"""Tests for validation, data integrity, and normalization module."""

import numpy as np
import pandas as pd
import pytest
from src.validation import (
    parse_month_string,
    suggest_return_scale,
    validate_returns,
)


def test_parse_month_string():
    assert parse_month_string("2024-01") == "2024-01"
    assert parse_month_string("2024-01-15") == "2024-01"
    assert parse_month_string("Jan 2024") == "2024-01"
    assert parse_month_string("01/2024") == "2024-01"
    assert parse_month_string("Total") is None
    assert parse_month_string("Average") is None
    assert parse_month_string("invalid_date_str") is None
    assert parse_month_string(np.nan) is None


def test_suggest_return_scale():
    df_pct = pd.DataFrame({
        "Month": ["2024-01", "2024-02"],
        "Fund A": [2.5, -1.2],
        "Fund B": ["3.4%", "0.8%"]
    })
    assert suggest_return_scale(df_pct, ["Fund A", "Fund B"]) == "percent"

    df_dec = pd.DataFrame({
        "Month": ["2024-01", "2024-02"],
        "Fund A": [0.025, -0.012],
        "Fund B": [0.034, 0.008]
    })
    assert suggest_return_scale(df_dec, ["Fund A", "Fund B"]) == "decimal"


def test_validate_valid_percent_data():
    raw_df = pd.DataFrame({
        "Date": [f"2024-{i:02d}" for i in range(1, 13)],
        "Fund 1": [1.5, -0.5, 2.0, 1.0, -1.0, 0.5, 1.2, 0.8, -0.2, 1.1, 0.9, 1.0],
        "Fund 2": [0.8, 0.2, 1.0, 0.5, -0.2, 0.4, 0.6, 0.5, 0.1, 0.7, 0.5, 0.6],
    })
    res = validate_returns(
        raw_df,
        date_column="Date",
        fund_columns=["Fund 1", "Fund 2"],
        is_percent=True,
        min_observations=12,
    )
    assert res.is_valid is True
    assert len(res.errors) == 0
    assert res.observation_count == 12
    assert res.date_range == ("2024-01", "2024-12")
    # Verify percent divided by 100
    assert pytest.approx(res.cleaned_df["Fund 1"].iloc[0], 1e-6) == 0.015
    assert pytest.approx(res.cleaned_df["Fund 2"].iloc[0], 1e-6) == 0.008


def test_validate_invalid_date():
    raw_df = pd.DataFrame({
        "Date": ["2024-01", "not-a-date", "2024-03"],
        "Fund 1": [1.0, 2.0, 1.5]
    })
    res = validate_returns(
        raw_df,
        date_column="Date",
        fund_columns=["Fund 1"],
        is_percent=True,
    )
    assert res.is_valid is False
    assert any("invalid date" in err.lower() for err in res.errors)
    assert len(res.invalid_dates) == 1
    assert res.invalid_dates[0]["raw_value"] == "not-a-date"


def test_validate_duplicate_months():
    raw_df = pd.DataFrame({
        "Date": ["2024-01", "2024-02", "2024-02", "2024-03"],
        "Fund 1": [1.0, 2.0, 2.5, 1.5]
    })
    res = validate_returns(
        raw_df,
        date_column="Date",
        fund_columns=["Fund 1"],
        is_percent=True,
    )
    assert res.is_valid is False
    assert any("duplicate month" in err.lower() for err in res.errors)
    assert "2024-02" in res.duplicate_months


def test_validate_missing_and_non_numeric_cells():
    raw_df = pd.DataFrame({
        "Date": [f"2024-{i:02d}" for i in range(1, 13)],
        "Fund 1": [1.0, "", np.nan, 2.0, "N/A", 1.5, 1.0, 0.5, 0.2, 1.1, 0.8, 1.2],
    })
    res = validate_returns(
        raw_df,
        date_column="Date",
        fund_columns=["Fund 1"],
        is_percent=True,
        min_observations=12,
    )
    assert res.is_valid is True
    assert len(res.missing_cells) == 2  # empty string and np.nan
    assert len(res.non_numeric_cells) == 1  # "N/A"
    # Never converted to 0.0! Must remain NaN
    assert np.isnan(res.cleaned_df["Fund 1"].iloc[1])
    assert np.isnan(res.cleaned_df["Fund 1"].iloc[2])
    assert np.isnan(res.cleaned_df["Fund 1"].iloc[4])
    assert any("blank/missing" in w.lower() for w in res.warnings)


def test_validate_short_history_warning():
    raw_df = pd.DataFrame({
        "Date": ["2024-01", "2024-02", "2024-03"],
        "Fund 1": [1.0, 1.5, -0.5]
    })
    res = validate_returns(
        raw_df,
        date_column="Date",
        fund_columns=["Fund 1"],
        is_percent=True,
        min_observations=12,
    )
    assert res.is_valid is True
    assert any("short history" in w.lower() for w in res.warnings)


def test_validate_outlier_flagging():
    raw_df = pd.DataFrame({
        "Date": [f"2024-{i:02d}" for i in range(1, 13)],
        "Fund 1": [1.0, 1.2, 0.8, 1.1, 0.9, 1.0, 45.0, 1.0, 0.9, 1.1, 1.0, 0.8]  # 45% return in month 7
    })
    res = validate_returns(
        raw_df,
        date_column="Date",
        fund_columns=["Fund 1"],
        is_percent=True,
        min_observations=12,
    )
    assert res.is_valid is True
    assert len(res.outliers) >= 1
    outlier = res.outliers[0]
    assert outlier["month"] == "2024-07"
    assert pytest.approx(outlier["return_decimal"], 1e-4) == 0.45
    # The return was NOT deleted from cleaned_df
    assert pytest.approx(res.cleaned_df["Fund 1"].iloc[6], 1e-4) == 0.45
