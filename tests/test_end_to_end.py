"""End-to-end integration and reproducibility test covering the entire lifecycle."""

import io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.analysis import export_dataframe_to_csv_bytes, export_dataframes_to_xlsx_bytes
from src.charts import (
    plot_correlation_heatmap,
    plot_drawdown_chart,
    plot_indexed_growth,
    plot_rolling_returns_chart,
    plot_sharpe_ranking_bar,
    plot_sharpe_vs_risk,
)
from src.comparison import compare_two_funds
from src.correlation import calculate_correlation_matrix, calculate_subset_correlation
from src.data_loader import compute_file_hash, inspect_file, load_raw_data
from src.database import create_db_engine, get_session, get_session_factory, init_db
from src.portfolio import calculate_portfolio_analytics, plot_portfolio_growth_chart
from src.repository import load_run_details, save_analysis_run, save_or_get_dataset
from src.risk_metrics import calculate_comprehensive_summary_table
from src.rolling import calculate_multi_fund_rolling
from src.validation import suggest_return_scale, validate_returns


def test_complete_end_to_end_lifecycle(tmp_path):
    """
    End-to-end verification:
    upload/load -> validate -> summary -> full matrix -> subset -> compare two funds ->
    Sharpe-vs-risk chart -> growth -> rolling -> drawdown -> portfolio ->
    save to DB -> restart engine -> retrieve without recalculation -> verify reproducibility.
    """
    # 1. Input: Load synthetic XLSX dataset
    sample_file = Path(__file__).resolve().parent.parent / "sample_data" / "synthetic_funds.xlsx"
    assert sample_file.exists()

    info = inspect_file(sample_file, sample_file.name)
    assert info["format"] == "XLSX"
    assert "SCF.2" in info["sheets"]

    raw_df = load_raw_data(sample_file, "XLSX", sheet_name="SCF.2")
    cols = list(raw_df.columns)
    assert "Month" in cols
    fund_cols = [c for c in cols if c != "Month"]
    assert len(fund_cols) >= 3

    # 2. Validation
    scale_guess = suggest_return_scale(raw_df, fund_cols)
    assert scale_guess == "percent"
    val_res = validate_returns(
        raw_df,
        date_column="Month",
        fund_columns=fund_cols,
        is_percent=True,
        min_observations=12,
    )
    assert val_res.is_valid is True
    assert val_res.observation_count == 24
    cleaned_df = val_res.cleaned_df

    # 3. Summary Table (with Sortino, Downside Dev, MDD)
    raw_sum, disp_sum = calculate_comprehensive_summary_table(
        cleaned_df,
        fund_cols,
        annual_rf=0.04,
        annual_mar=0.04,
    )
    assert len(raw_sum) == len(fund_cols)
    for col in ["Annualised Return", "Risk", "Sharpe Ratio", "Sortino Ratio", "Downside Deviation", "Max Drawdown"]:
        assert col in raw_sum.columns

    # 4. Correlation Matrices (Full & Subset)
    corr_df, overlap_df = calculate_correlation_matrix(cleaned_df, fund_cols)
    assert corr_df.shape == (len(fund_cols), len(fund_cols))
    assert overlap_df.iloc[0, 1] == 24

    sub_funds = fund_cols[:2]
    sub_corr, sub_over = calculate_subset_correlation(cleaned_df, sub_funds)
    assert sub_corr.shape == (2, 2)

    # 5. Head-to-Head Comparison
    comp_res = compare_two_funds(cleaned_df, fund_cols[0], fund_cols[1], annual_rf=0.04)
    assert comp_res.fund_a.observations == 24
    assert comp_res.fund_b.observations == 24
    assert comp_res.overlap_count == 24
    assert "Difference" in comp_res.comparison_table.columns[-1]

    # 6. Financial Charts
    fig_scatter = plot_sharpe_vs_risk(raw_sum, fund_cols, annual_rf=0.04)
    assert fig_scatter is not None

    fig_bar = plot_sharpe_ranking_bar(raw_sum, fund_cols, annual_rf=0.04)
    assert fig_bar is not None

    fig_growth = plot_indexed_growth(cleaned_df, fund_cols, initial_amount=10000.0, currency_symbol="₹")
    assert fig_growth is not None
    assert fig_growth.data[0].y[0] == 10000.0

    # 7. Rolling Returns
    roll_df, roll_stats, roll_err = calculate_multi_fund_rolling(cleaned_df, fund_cols, window=12)
    assert roll_err is None
    assert len(roll_df) == 24 - 12 + 1  # 13 periods
    fig_rolling = plot_rolling_returns_chart(roll_df, fund_cols, window_months=12)
    assert fig_rolling is not None

    # 8. Drawdown Underwater Chart
    fig_dd = plot_drawdown_chart(cleaned_df, fund_cols)
    assert fig_dd is not None

    # 9. Portfolio Modeling & Risk Contributions
    w = {fund_cols[0]: 0.5, fund_cols[1]: 0.5}
    port_res = calculate_portfolio_analytics(cleaned_df, w, portfolio_name="50/50 Balanced", annual_rf=0.04)
    assert port_res.observations == 24
    assert port_res.volatility_cross_check_diff < 1e-10
    rc_sum = sum(port_res.risk_contributions.values())
    assert pytest.approx(rc_sum, 1e-6) == 1.0

    fig_port = plot_portfolio_growth_chart(cleaned_df, port_res)
    assert fig_port is not None

    # 10. Database Persistence & Restart Reopen
    db_file = tmp_path / "e2e_analyzer.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    factory = get_session_factory(engine)

    with get_session(factory) as session:
        ds, _ = save_or_get_dataset(
            session=session,
            file_hash=info["file_hash"],
            filename=info["filename"],
            file_format="XLSX",
            sheet_name="SCF.2",
            cleaned_df=cleaned_df,
            fund_columns=fund_cols,
        )

        port_dict = {
            "name": port_res.name,
            "annualized_return": port_res.annualized_return,
            "annualized_volatility": port_res.annualized_volatility,
            "sharpe_ratio": port_res.sharpe_ratio,
            "sortino_ratio": port_res.sortino_ratio,
            "max_drawdown": port_res.max_drawdown,
            "weighted_constituent_volatility": port_res.weighted_constituent_volatility,
            "diversification_benefit": port_res.diversification_benefit,
            "observations": port_res.observations,
            "weights": [
                {"fund_name": f, "weight": w[f], "risk_contribution": port_res.risk_contributions[f]}
                for f in w
            ],
        }

        run = save_analysis_run(
            session=session,
            dataset_id=ds.id,
            risk_free_rate=0.04,
            mar=0.04,
            min_observations=12,
            summary_raw_df=raw_sum,
            corr_df=corr_df,
            overlap_df=overlap_df,
            portfolios=[port_dict],
        )
        saved_run_id = run.id

    # Dispose engine to simulate application shutdown
    engine.dispose()

    # Re-open fresh engine
    reopen_engine = create_db_engine(db_url)
    reopen_factory = get_session_factory(reopen_engine)

    with get_session(reopen_factory) as session:
        reopened = load_run_details(session, saved_run_id)
        assert reopened["run"].id == saved_run_id
        assert reopened["dataset"].filename == info["filename"]
        assert len(reopened["summary_raw_df"]) == len(fund_cols)
        assert len(reopened["portfolios"]) == 1

        # Check exact numerical reproducibility
        for f in fund_cols:
            orig_ret = raw_sum.loc[f, "Annualised Return"]
            reloaded_ret = reopened["summary_raw_df"].loc[f, "Annualised Return"]
            assert pytest.approx(orig_ret, 1e-9) == reloaded_ret

    reopen_engine.dispose()


def test_reproducibility_identical_inputs():
    """Verify that identical inputs produce bitwise reproducible results within tolerance."""
    returns = [0.015, -0.008, 0.022, 0.011, -0.015, 0.035, -0.004, 0.018, 0.012, -0.010, 0.025, 0.005]
    months = [f"2024-{i:02d}" for i in range(1, 13)]
    df = pd.DataFrame({"Month": months, "Fund A": returns, "Fund B": [r * 0.8 for r in returns]})

    raw1, _ = calculate_comprehensive_summary_table(df, ["Fund A", "Fund B"], annual_rf=0.05, annual_mar=0.05)
    raw2, _ = calculate_comprehensive_summary_table(df, ["Fund A", "Fund B"], annual_rf=0.05, annual_mar=0.05)

    pd.testing.assert_frame_equal(raw1, raw2)

