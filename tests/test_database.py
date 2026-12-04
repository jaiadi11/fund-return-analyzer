"""Database integration tests: schema creation, persistence, deduplication, and reconstruction."""

import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from src.database import create_db_engine, get_session, get_session_factory, init_db
from src.repository import (
    list_all_runs,
    list_saved_datasets,
    load_run_details,
    save_analysis_run,
    save_or_get_dataset,
)
from src.schema import AnalysisRun, Dataset


@pytest.fixture
def temp_db():
    """Create a temporary SQLite database file for testing persistence across engine closures."""
    temp_dir = tempfile.TemporaryDirectory()
    db_path = Path(temp_dir.name) / "test_analyzer.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = get_session_factory(engine)
    
    yield {
        "engine": engine,
        "db_url": db_url,
        "session_factory": session_factory,
        "db_path": db_path,
    }

    engine.dispose()
    temp_dir.cleanup()


def test_schema_creation(temp_db):
    """Verify tables are created in the SQLite database."""
    engine = temp_db["engine"]
    with engine.connect() as conn:
        res = conn.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        tables = [r[0] for r in res]
        assert "datasets" in tables
        assert "funds" in tables
        assert "monthly_returns" in tables
        assert "analysis_runs" in tables
        assert "fund_metrics" in tables
        assert "correlations" in tables
        assert "comparisons" in tables
        assert "rolling_results" in tables
        assert "portfolios" in tables
        assert "portfolio_weights" in tables


def test_dataset_deduplication_same_hash(temp_db):
    """Uploading the same file hash links to the existing dataset and avoids duplicate records."""
    session_factory = temp_db["session_factory"]

    dummy_df = pd.DataFrame({
        "Month": ["2024-01", "2024-02", "2024-03"],
        "Fund 1": [0.01, 0.02, -0.01],
        "Fund 2": [0.005, 0.01, 0.015],
    })
    dummy_hash = "abcdef1234567890abcdef1234567890abcdef1234567890abcdef1234567890"

    with get_session(session_factory) as session:
        ds1, is_new1 = save_or_get_dataset(
            session,
            file_hash=dummy_hash,
            filename="funds_q1.xlsx",
            file_format="XLSX",
            sheet_name="SCF.2",
            cleaned_df=dummy_df,
            fund_columns=["Fund 1", "Fund 2"]
        )
        assert is_new1 is True
        ds1_id = ds1.id

    with get_session(session_factory) as session:
        ds2, is_new2 = save_or_get_dataset(
            session,
            file_hash=dummy_hash,
            filename="funds_q1_copy.xlsx",
            file_format="XLSX",
            sheet_name="SCF.2",
            cleaned_df=dummy_df,
            fund_columns=["Fund 1", "Fund 2"]
        )
        assert is_new2 is False
        assert ds2.id == ds1_id

    # Check total datasets in DB is exactly 1
    with get_session(session_factory) as session:
        datasets = list_saved_datasets(session)
        assert len(datasets) == 1
        assert datasets[0].id == ds1_id


def test_same_file_two_runs_linked(temp_db):
    """Same dataset uploaded or analyzed twice results in 1 dataset and 2 separate runs."""
    session_factory = temp_db["session_factory"]

    dummy_df = pd.DataFrame({
        "Month": ["2024-01", "2024-02", "2024-03"],
        "Alpha": [0.01, 0.02, 0.03],
    })
    file_hash = "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"

    # Save dataset
    with get_session(session_factory) as session:
        ds, _ = save_or_get_dataset(
            session,
            file_hash=file_hash,
            filename="returns.csv",
            file_format="CSV",
            sheet_name=None,
            cleaned_df=dummy_df,
            fund_columns=["Alpha"]
        )
        ds_id = ds.id

    summary_df = pd.DataFrame({
        "Annualised Return": [0.12],
        "Risk": [0.10],
        "Sharpe Ratio": [1.2],
        "Sharpe Status": ["OK"],
        "Observations": [3],
        "Start Date": ["2024-01"],
        "End Date": ["2024-03"],
    }, index=["Alpha"])
    corr_df = pd.DataFrame({"Alpha": [1.0]}, index=["Alpha"])
    over_df = pd.DataFrame({"Alpha": [3]}, index=["Alpha"])

    # Run 1: with 0% risk free rate
    with get_session(session_factory) as session:
        run1 = save_analysis_run(
            session,
            dataset_id=ds_id,
            risk_free_rate=0.0,
            mar=0.0,
            min_observations=12,
            summary_raw_df=summary_df,
            corr_df=corr_df,
            overlap_df=over_df
        )
        run1_id = run1.id

    # Run 2: with 4% risk free rate
    with get_session(session_factory) as session:
        run2 = save_analysis_run(
            session,
            dataset_id=ds_id,
            risk_free_rate=0.04,
            mar=0.04,
            min_observations=12,
            summary_raw_df=summary_df,
            corr_df=corr_df,
            overlap_df=over_df
        )
        run2_id = run2.id

    assert run1_id != run2_id

    with get_session(session_factory) as session:
        all_runs = list_all_runs(session)
        assert len(all_runs) == 2
        run_ids = {r[0].id for r in all_runs}
        assert run1_id in run_ids
        assert run2_id in run_ids
        assert all_runs[0][1].id == ds_id
        assert all_runs[1][1].id == ds_id


def test_reopen_run_without_recalculating_after_engine_restart(temp_db):
    """Verify stored run details can be loaded after closing and reopening engine."""
    session_factory = temp_db["session_factory"]
    db_url = temp_db["db_url"]

    dummy_df = pd.DataFrame({
        "Month": [f"2024-{i:02d}" for i in range(1, 13)],
        "Growth": [0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.01, 0.02, 0.01, -0.01, 0.02, 0.01],
        "Debt": [0.005] * 12,
    })
    file_hash = "abcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcd"

    with get_session(session_factory) as session:
        ds, _ = save_or_get_dataset(
            session,
            file_hash=file_hash,
            filename="data.xlsx",
            file_format="XLSX",
            sheet_name="SCF.2",
            cleaned_df=dummy_df,
            fund_columns=["Growth", "Debt"]
        )
        ds_id = ds.id

    summary_df = pd.DataFrame({
        "Annualised Return": [0.10, 0.06],
        "Risk": [0.12, 0.0],
        "Sharpe Ratio": [0.83, np.nan],
        "Sharpe Status": ["OK", "N/A: zero volatility"],
        "Observations": [12, 12],
        "Start Date": ["2024-01", "2024-01"],
        "End Date": ["2024-12", "2024-12"],
        "Sortino Ratio": [1.10, np.nan],
        "Sortino Status": ["OK", "N/A: no downside deviation"],
        "Downside Deviation": [0.05, 0.0],
        "Max Drawdown": [-0.04, 0.0],
        "MDD Peak Date": ["2024-04", "2024-01"],
        "MDD Trough Date": ["2024-06", "2024-01"],
    }, index=["Growth", "Debt"])

    corr_df = pd.DataFrame({
        "Growth": [1.0, np.nan],
        "Debt": [np.nan, np.nan]
    }, index=["Growth", "Debt"])
    over_df = pd.DataFrame({
        "Growth": [12, 12],
        "Debt": [12, 12]
    }, index=["Growth", "Debt"])

    comps = [{
        "fund_a": "Growth",
        "fund_b": "Debt",
        "metrics_payload": {"diff_return": 0.04},
        "summary_narrative": "Growth generated higher return than Debt.",
    }]

    rolling = [{
        "fund_name": "Growth",
        "window_months": 3,
        "latest_return": 0.09,
        "min_return": 0.04,
        "max_return": 0.14,
        "avg_return": 0.08,
        "series": [{"month": "2024-03", "return": 0.08}],
    }]

    portfolios = [{
        "name": "60-40 Portfolio",
        "annualized_return": 0.084,
        "annualized_volatility": 0.072,
        "sharpe_ratio": 1.16,
        "sortino_ratio": 1.45,
        "max_drawdown": -0.024,
        "weighted_constituent_volatility": 0.072,
        "diversification_benefit": 0.0,
        "observations": 12,
        "weights": [
            {"fund_name": "Growth", "weight": 0.6, "risk_contribution": 1.0},
            {"fund_name": "Debt", "weight": 0.4, "risk_contribution": 0.0},
        ]
    }]

    with get_session(session_factory) as session:
        saved_run = save_analysis_run(
            session,
            dataset_id=ds_id,
            risk_free_rate=0.0,
            mar=0.0,
            min_observations=12,
            summary_raw_df=summary_df,
            corr_df=corr_df,
            overlap_df=over_df,
            comparisons=comps,
            rolling_results=rolling,
            portfolios=portfolios
        )
        saved_run_id = saved_run.id

    # Simulate restarting the application / closing engine:
    temp_db["engine"].dispose()

    # Reopen fresh engine and session factory pointing to the same SQLite database
    new_engine = create_db_engine(db_url)
    new_factory = get_session_factory(new_engine)

    with get_session(new_factory) as session:
        details = load_run_details(session, saved_run_id)

        assert details["run"].id == saved_run_id
        assert details["dataset"].id == ds_id
        assert details["dataset"].filename == "data.xlsx"

        # Verify summary dataframe reconstructed exactly
        assert "Growth" in details["summary_raw_df"].index
        assert "Debt" in details["summary_raw_df"].index
        assert pytest.approx(details["summary_raw_df"].loc["Growth", "Annualised Return"], 1e-6) == 0.10
        assert details["summary_raw_df"].loc["Debt", "Sharpe Status"] == "N/A: zero volatility"

        # Verify correlation reconstructed
        assert pytest.approx(details["corr_df"].loc["Growth", "Growth"], 1e-6) == 1.0
        assert pd.isna(details["corr_df"].loc["Growth", "Debt"])

        # Verify comparison
        assert len(details["comparisons"]) == 1
        assert details["comparisons"][0]["fund_a"] == "Growth"
        assert details["comparisons"][0]["summary_narrative"] == "Growth generated higher return than Debt."

        # Verify rolling results
        assert len(details["rolling_results"]) == 1
        assert details["rolling_results"][0]["fund_name"] == "Growth"
        assert details["rolling_results"][0]["window_months"] == 3

        # Verify portfolio
        assert len(details["portfolios"]) == 1
        p = details["portfolios"][0]
        assert p["name"] == "60-40 Portfolio"
        assert len(p["weights"]) == 2
        assert p["weights"][0]["fund_name"] == "Growth"
        assert p["weights"][0]["weight"] == 0.6

    new_engine.dispose()
