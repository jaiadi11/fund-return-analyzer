"""Tests for pairwise correlation engine and matrix calculations."""

import numpy as np
import pandas as pd
import pytest
from src.correlation import (
    calculate_correlation_matrix,
    calculate_pairwise_correlation,
    calculate_subset_correlation,
    format_correlation_matrix_for_display,
)


def test_perfect_positive_and_negative_correlation():
    # 12 observations
    x = pd.Series([0.01, 0.02, -0.01, 0.03, -0.02, 0.04, 0.01, -0.03, 0.02, 0.00, 0.01, -0.01])
    y_pos = 2.0 * x + 0.005  # Perfect positive linear relation
    y_neg = -1.5 * x - 0.01  # Perfect negative linear relation

    r_pos, count_pos = calculate_pairwise_correlation(x, y_pos)
    assert count_pos == 12
    assert pytest.approx(r_pos, 1e-6) == 1.0

    r_neg, count_neg = calculate_pairwise_correlation(x, y_neg)
    assert count_neg == 12
    assert pytest.approx(r_neg, 1e-6) == -1.0


def test_constant_series_undefined_correlation():
    x = pd.Series([0.01, 0.02, -0.01, 0.03, -0.02, 0.04, 0.01, -0.03, 0.02, 0.00, 0.01, -0.01])
    const = pd.Series([0.02] * 12)  # Zero variance

    r, count = calculate_pairwise_correlation(x, const)
    assert count == 12
    assert r is None  # Undefined correlation due to zero volatility


def test_date_mismatch_and_pairwise_overlap():
    # Series with partial date alignment
    idx = [f"2024-{i:02d}" for i in range(1, 13)]
    a = pd.Series([0.01] * 6 + [np.nan] * 6, index=idx)  # Jan-Jun
    b = pd.Series([np.nan] * 3 + [0.02] * 6 + [np.nan] * 3, index=idx)  # Apr-Sep
    
    # Overlap is months 4, 5, 6 (Apr, May, Jun) -> count 3
    # Both are constant in that range -> undefined correlation
    r, count = calculate_pairwise_correlation(a, b)
    assert count == 3
    assert r is None

    # Now with non-constant data in overlap
    c = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05, 0.06] + [np.nan] * 6, index=idx)
    d = pd.Series([np.nan] * 3 + [0.08, 0.10, 0.12] + [np.nan] * 6, index=idx)
    r2, count2 = calculate_pairwise_correlation(c, d)
    assert count2 == 3
    # In overlap: c = [0.04, 0.05, 0.06], d = [0.08, 0.10, 0.12] (collinear)
    assert pytest.approx(r2, 1e-6) == 1.0


def test_full_correlation_matrix_properties():
    np.random.seed(42)
    n = 24
    dates = pd.date_range("2024-01-01", periods=n, freq="MS").strftime("%Y-%m")
    
    df = pd.DataFrame({
        "Month": dates,
        "Fund A": np.random.normal(0.01, 0.03, n),
        "Fund B": np.random.normal(0.01, 0.02, n),
        "Fund C": np.random.normal(0.005, 0.01, n),
        "Fund Constant": [0.01] * n,
    })

    corr_df, overlap_df = calculate_correlation_matrix(
        df,
        fund_columns=["Fund A", "Fund B", "Fund C", "Fund Constant"]
    )

    # 1. Symmetry
    for f1 in corr_df.columns:
        for f2 in corr_df.columns:
            if pd.isna(corr_df.loc[f1, f2]):
                assert pd.isna(corr_df.loc[f2, f1])
            else:
                assert pytest.approx(corr_df.loc[f1, f2], 1e-9) == corr_df.loc[f2, f1]
            assert overlap_df.loc[f1, f2] == overlap_df.loc[f2, f1]

    # 2. Diagonal is 1.0 for non-constant funds
    assert pytest.approx(corr_df.loc["Fund A", "Fund A"], 1e-9) == 1.0
    assert pytest.approx(corr_df.loc["Fund B", "Fund B"], 1e-9) == 1.0
    assert pytest.approx(corr_df.loc["Fund C", "Fund C"], 1e-9) == 1.0
    # Diagonal is NaN for constant fund
    assert pd.isna(corr_df.loc["Fund Constant", "Fund Constant"])

    # Overlaps are 24
    assert overlap_df.loc["Fund A", "Fund B"] == 24


def test_subset_correlation_matrices():
    np.random.seed(101)
    n = 12
    dates = [f"2024-{i:02d}" for i in range(1, 13)]
    df = pd.DataFrame({
        "Month": dates,
        "Fund 1": np.random.normal(0.01, 0.02, n),
        "Fund 2": np.random.normal(0.01, 0.02, n),
        "Fund 3": np.random.normal(0.01, 0.02, n),
        "Fund 4": np.random.normal(0.01, 0.02, n),
    })

    # Subset size 2
    sub2_corr, sub2_over = calculate_subset_correlation(df, ["Fund 1", "Fund 2"])
    assert sub2_corr.shape == (2, 2)
    assert list(sub2_corr.columns) == ["Fund 1", "Fund 2"]
    assert pytest.approx(sub2_corr.loc["Fund 1", "Fund 1"], 1e-9) == 1.0

    # Subset size 3
    sub3_corr, sub3_over = calculate_subset_correlation(df, ["Fund 1", "Fund 3", "Fund 4"])
    assert sub3_corr.shape == (3, 3)

    # Less than 2 raises ValueError
    with pytest.raises(ValueError):
        calculate_subset_correlation(df, ["Fund 1"])


def test_format_display_matrix():
    corr = pd.DataFrame({
        "Fund A": [1.0, 0.456, np.nan],
        "Fund B": [0.456, 1.0, -0.891],
        "Fund C": [np.nan, -0.891, np.nan],
    }, index=["Fund A", "Fund B", "Fund C"])

    disp = format_correlation_matrix_for_display(corr)
    assert disp.loc["Fund A", "Fund A"] == "1.00"
    assert disp.loc["Fund A", "Fund B"] == "0.46"
    assert disp.loc["Fund B", "Fund C"] == "-0.89"
    assert disp.loc["Fund A", "Fund C"] == "N/A"
