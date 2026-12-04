"""High-level analysis pipeline orchestrating ingestion, calculation, and persistence."""

from dataclasses import dataclass, field
import io
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import pandas as pd
from sqlalchemy.orm import Session

from src.comparison import TwoFundComparisonResult, compare_two_funds
from src.correlation import calculate_correlation_matrix, calculate_subset_correlation
from src.data_loader import compute_file_hash, inspect_file, load_raw_data
from src.metrics import calculate_fund_summary_table
from src.repository import save_analysis_run, save_or_get_dataset
from src.risk_metrics import calculate_comprehensive_summary_table
from src.rolling import calculate_multi_fund_rolling, calculate_rolling_geometric_return
from src.validation import ValidationResult, validate_returns


@dataclass
class AnalysisPipelineResult:
    """Encapsulates the end-to-end output of an analytical evaluation."""
    is_valid: bool
    validation: ValidationResult
    summary_raw_df: Optional[pd.DataFrame] = None
    summary_disp_df: Optional[pd.DataFrame] = None
    corr_df: Optional[pd.DataFrame] = None
    overlap_df: Optional[pd.DataFrame] = None
    rolling_results: List[Dict[str, Any]] = field(default_factory=list)
    dataset_id: Optional[int] = None
    run_id: Optional[int] = None
    error_message: Optional[str] = None
    annual_rf: float = 0.0
    annual_mar: float = 0.0
    min_obs: int = 12


def compute_standard_rolling_results(
    cleaned_df: pd.DataFrame,
    fund_columns: List[str],
    windows: Sequence[int] = (3, 6, 12, 36)
) -> List[Dict[str, Any]]:
    """Compute rolling return records across standard windows for persistence."""
    records = []
    months = cleaned_df["Month"]
    for w in windows:
        for fund in fund_columns:
            if fund not in cleaned_df.columns:
                continue
            r_series, stats, err = calculate_rolling_geometric_return(
                cleaned_df[fund],
                window=w,
                months_series=months
            )
            if r_series is not None and stats is not None:
                series_list = [{"month": str(idx), "return": float(val)} for idx, val in r_series.items()]
                records.append({
                    "fund_name": fund,
                    "window_months": w,
                    "latest_return": stats["latest"],
                    "min_return": stats["min"],
                    "max_return": stats["max"],
                    "avg_return": stats["avg"],
                    "series": series_list,
                })
    return records


def run_core_analysis_pipeline(
    cleaned_df: pd.DataFrame,
    fund_columns: List[str],
    annual_rf: float = 0.0,
    annual_mar: float = 0.0,
    min_obs: int = 12,
    session: Optional[Session] = None,
    dataset_id: Optional[int] = None,
    calculation_version: str = "1.0.0",
    portfolios: Optional[List[Dict[str, Any]]] = None,
    comparisons: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[int]]:
    """
    Execute complete analytics: comprehensive summary metrics (Sharpe, Sortino, Downside Deviation, Drawdown),
    full correlation and overlap matrices, and standard rolling results.
    Persists to database when session and dataset_id are provided.
    """
    summary_raw, summary_disp = calculate_comprehensive_summary_table(
        cleaned_df,
        fund_columns,
        annual_rf=annual_rf,
        annual_mar=annual_mar,
    )

    corr_df, overlap_df = calculate_correlation_matrix(
        cleaned_df,
        fund_columns
    )

    rolling_records = compute_standard_rolling_results(cleaned_df, fund_columns)

    run_id = None
    if session is not None and dataset_id is not None:
        run = save_analysis_run(
            session=session,
            dataset_id=dataset_id,
            risk_free_rate=annual_rf,
            mar=annual_mar,
            min_observations=min_obs,
            summary_raw_df=summary_raw,
            corr_df=corr_df,
            overlap_df=overlap_df,
            comparisons=comparisons,
            rolling_results=rolling_records,
            portfolios=portfolios,
            calculation_version=calculation_version,
        )
        run_id = run.id

    return summary_raw, summary_disp, corr_df, overlap_df, run_id


def export_dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export a dataframe to UTF-8 encoded CSV bytes."""
    return df.to_csv().encode("utf-8")


def export_dataframes_to_xlsx_bytes(sheets_dict: Dict[str, pd.DataFrame]) -> bytes:
    """Export multiple dataframes as named sheets in an Excel workbook byte stream."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, df in sheets_dict.items():
            if df is not None and not df.empty:
                clean_name = str(sheet_name)[:31]
                df.to_excel(writer, sheet_name=clean_name)
    buffer.seek(0)
    return buffer.getvalue()
