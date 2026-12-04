"""Pairwise Pearson correlation engine with pairwise-complete alignment and overlap tracking."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


def calculate_pairwise_correlation(
    series_a: pd.Series,
    series_b: pd.Series
) -> Tuple[Optional[float], int]:
    """
    Calculate Pearson correlation between two return series on month-aligned observations.
    
    Returns:
        (correlation_coefficient, overlap_count)
        - If overlap < 2, correlation is None.
        - If either series is constant (std == 0), correlation is undefined (None / N/A).
        - Clamped strictly to [-1.0, 1.0].
    """
    # Pairwise complete alignment
    combined = pd.concat([series_a, series_b], axis=1).dropna()
    overlap_count = len(combined)

    if overlap_count < 2:
        return None, overlap_count

    val_a = combined.iloc[:, 0].values.astype(float)
    val_b = combined.iloc[:, 1].values.astype(float)

    std_a = np.std(val_a, ddof=1)
    std_b = np.std(val_b, ddof=1)

    # Constant series check
    if std_a < 1e-12 or std_b < 1e-12 or np.isclose(std_a, 0.0) or np.isclose(std_b, 0.0):
        return None, overlap_count

    corr_mat = np.corrcoef(val_a, val_b)
    r = float(corr_mat[0, 1])
    
    # Numerical clamping to [-1.0, 1.0]
    r = max(-1.0, min(1.0, r))
    return r, overlap_count


def calculate_correlation_matrix(
    cleaned_df: pd.DataFrame,
    fund_columns: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute symmetric N×N Pearson correlation matrix and pairwise overlap count matrix.
    
    Parameters:
        cleaned_df: Cleaned returns dataframe with 'Month' column or index.
        fund_columns: List of fund names to include.
        
    Returns:
        (corr_df, overlap_df)
        corr_df: Float DataFrame (values in [-1.0, 1.0] or np.nan for undefined/constant).
        overlap_df: Integer DataFrame with pairwise valid month counts.
    """
    n = len(fund_columns)
    corr_matrix = np.full((n, n), np.nan, dtype=float)
    overlap_matrix = np.zeros((n, n), dtype=int)

    for i in range(n):
        fund_i = fund_columns[i]
        series_i = cleaned_df[fund_i] if fund_i in cleaned_df.columns else pd.Series(dtype=float)

        for j in range(i, n):
            fund_j = fund_columns[j]
            series_j = cleaned_df[fund_j] if fund_j in cleaned_df.columns else pd.Series(dtype=float)

            if i == j:
                # Diagonal element
                valid_count = int(series_i.dropna().count())
                overlap_matrix[i, j] = valid_count
                std_i = np.std(series_i.dropna().values, ddof=1) if valid_count >= 2 else 0.0
                if valid_count >= 2 and std_i > 1e-12:
                    corr_matrix[i, j] = 1.0
                else:
                    corr_matrix[i, j] = np.nan
            else:
                r, count = calculate_pairwise_correlation(series_i, series_j)
                corr_matrix[i, j] = r if r is not None else np.nan
                corr_matrix[j, i] = r if r is not None else np.nan
                overlap_matrix[i, j] = count
                overlap_matrix[j, i] = count

    corr_df = pd.DataFrame(corr_matrix, index=fund_columns, columns=fund_columns)
    overlap_df = pd.DataFrame(overlap_matrix, index=fund_columns, columns=fund_columns)
    return corr_df, overlap_df


def calculate_subset_correlation(
    cleaned_df: pd.DataFrame,
    selected_funds: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute correlation matrix for user-selected subset of funds (minimum 2).
    Returns (subset_corr_matrix, subset_overlap_matrix).
    """
    if len(selected_funds) < 2:
        raise ValueError("Subset correlation requires at least 2 selected funds.")
    return calculate_correlation_matrix(cleaned_df, selected_funds)


def format_correlation_matrix_for_display(corr_df: pd.DataFrame) -> pd.DataFrame:
    """Format correlation matrix for display: 2 decimal places, or 'N/A' for undefined/constant."""
    return corr_df.map(lambda v: f"{v:.2f}" if pd.notna(v) else "N/A")
