"""Integration tests for the unified analysis pipeline and export engine."""

import io
from pathlib import Path
import openpyxl
import pandas as pd
import pytest

from src.analysis import (
    export_dataframe_to_csv_bytes,
    export_dataframes_to_xlsx_bytes,
    run_core_analysis_pipeline,
)
from src.database import create_db_engine, get_session, get_session_factory, init_db
from src.repository import load_run_details, save_or_get_dataset


@pytest.fixture
def memory_db():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    factory = get_session_factory(engine)
    yield factory
    engine.dispose()


def test_core_analysis_pipeline_and_sql(memory_db):
    dates = [f"2024-{i:02d}" for i in range(1, 13)]
    df = pd.DataFrame({
        "Month": dates,
        "Fund Alpha": [0.01, 0.02, 0.01, 0.03, -0.01, 0.02, 0.01, -0.02, 0.01, 0.02, 0.01, 0.01],
        "Fund Beta": [0.005, 0.01, 0.005, 0.015, -0.005, 0.01, 0.005, -0.01, 0.005, 0.01, 0.005, 0.005],
    })

    with get_session(memory_db) as session:
        ds, _ = save_or_get_dataset(
            session=session,
            file_hash="testhash12345678901234567890123456789012345678901234567890123456",
            filename="test_pipeline.csv",
            file_format="CSV",
            sheet_name=None,
            cleaned_df=df,
            fund_columns=["Fund Alpha", "Fund Beta"],
        )

        raw_sum, disp_sum, corr_df, over_df, run_id = run_core_analysis_pipeline(
            cleaned_df=df,
            fund_columns=["Fund Alpha", "Fund Beta"],
            annual_rf=0.04,
            annual_mar=0.04,
            min_obs=12,
            session=session,
            dataset_id=ds.id,
        )

        assert run_id is not None
        assert "Fund Alpha" in raw_sum.index
        assert "Fund Beta" in raw_sum.index
        assert corr_df.shape == (2, 2)
        assert over_df.loc["Fund Alpha", "Fund Beta"] == 12

        # Reopen run details without recalculation
        details = load_run_details(session, run_id)
        assert details["run"].id == run_id
        assert details["dataset"].filename == "test_pipeline.csv"
        assert len(details["summary_raw_df"]) == 2


def test_export_csv_and_xlsx():
    df1 = pd.DataFrame({"Metric": ["A", "B"], "Val": [10, 20]}).set_index("Metric")
    df2 = pd.DataFrame({"X": [1.0, 2.0], "Y": [3.0, 4.0]})

    # CSV Export
    csv_bytes = export_dataframe_to_csv_bytes(df1)
    assert isinstance(csv_bytes, bytes)
    assert len(csv_bytes) > 0
    df_read_csv = pd.read_csv(io.BytesIO(csv_bytes))
    assert "Metric" in df_read_csv.columns

    # Multi-sheet XLSX Export
    xlsx_bytes = export_dataframes_to_xlsx_bytes({
        "Summary Table": df1,
        "Correlation": df2,
    })
    assert isinstance(xlsx_bytes, bytes)
    assert len(xlsx_bytes) > 0

    # Verify openpyxl can read both sheets
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert "Summary Table" in wb.sheetnames
    assert "Correlation" in wb.sheetnames
    wb.close()
