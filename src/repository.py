"""Data access repository for persisting and retrieving datasets, runs, and analytics."""

import json
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from src.schema import (
    AnalysisRun,
    ComparisonRecord,
    CorrelationRecord,
    Dataset,
    Fund,
    FundMetric,
    MonthlyReturn,
    PortfolioRecord,
    PortfolioWeightRecord,
    RollingResultRecord,
)


def save_or_get_dataset(
    session: Session,
    file_hash: str,
    filename: str,
    file_format: str,
    sheet_name: Optional[str],
    cleaned_df: pd.DataFrame,
    fund_columns: List[str]
) -> Tuple[Dataset, bool]:
    """
    Save or retrieve an existing dataset identified by (file_hash, sheet_name).
    Returns (Dataset, is_new: bool).
    Never silently overwrites existing dataset records.
    """
    stmt = select(Dataset).where(
        Dataset.file_hash == file_hash,
        Dataset.sheet_name == sheet_name
    )
    existing = session.execute(stmt).scalar_one_or_none()
    if existing is not None:
        return existing, False

    # Create new dataset
    obs_count = len(cleaned_df)
    start_date = str(cleaned_df["Month"].iloc[0]) if obs_count > 0 else ""
    end_date = str(cleaned_df["Month"].iloc[-1]) if obs_count > 0 else ""

    dataset = Dataset(
        file_hash=file_hash,
        filename=filename,
        sheet_name=sheet_name,
        file_format=file_format,
        start_date=start_date,
        end_date=end_date,
        observation_count=obs_count,
        fund_count=len(fund_columns)
    )
    session.add(dataset)
    session.flush()  # Generates dataset.id

    # Create fund records and monthly returns
    fund_map: Dict[str, Fund] = {}
    for fund_name in fund_columns:
        fund = Fund(dataset_id=dataset.id, fund_name=fund_name)
        session.add(fund)
        session.flush()
        fund_map[fund_name] = fund

    # Add monthly returns
    for _, row in cleaned_df.iterrows():
        month = str(row["Month"])
        for fund_name in fund_columns:
            val = row[fund_name]
            if pd.notna(val) and np.isfinite(val):
                ret_rec = MonthlyReturn(
                    dataset_id=dataset.id,
                    fund_id=fund_map[fund_name].id,
                    month=month,
                    return_decimal=float(val)
                )
                session.add(ret_rec)

    session.flush()
    return dataset, True


def save_analysis_run(
    session: Session,
    dataset_id: int,
    risk_free_rate: float,
    mar: float,
    min_observations: int,
    summary_raw_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    overlap_df: pd.DataFrame,
    comparisons: Optional[List[Dict[str, Any]]] = None,
    rolling_results: Optional[List[Dict[str, Any]]] = None,
    portfolios: Optional[List[Dict[str, Any]]] = None,
    calculation_version: str = "1.0.0",
    missing_data_policy: str = "Pairwise-Complete",
    ddof: int = 1,
) -> AnalysisRun:
    """
    Persist a full analytical run linking to a dataset.
    Stores summary metrics, full correlation matrix, comparisons, rolling results, and portfolios.
    """
    run = AnalysisRun(
        dataset_id=dataset_id,
        risk_free_rate=risk_free_rate,
        mar=mar,
        min_observations=min_observations,
        ddof=ddof,
        missing_data_policy=missing_data_policy,
        calculation_version=calculation_version,
    )
    session.add(run)
    session.flush()

    # Get fund records for linking
    funds = session.execute(
        select(Fund).where(Fund.dataset_id == dataset_id)
    ).scalars().all()
    fund_map = {f.fund_name: f.id for f in funds}

    # 1. Fund metrics
    for fund_name, row in summary_raw_df.iterrows():
        f_id = fund_map.get(str(fund_name))
        metric = FundMetric(
            run_id=run.id,
            fund_id=f_id,
            fund_name=str(fund_name),
            annualized_return=float(row["Annualised Return"]) if pd.notna(row.get("Annualised Return")) else None,
            annualized_volatility=float(row["Risk"]) if pd.notna(row.get("Risk")) else None,
            sharpe_ratio=float(row["Sharpe Ratio"]) if pd.notna(row.get("Sharpe Ratio")) else None,
            sharpe_status=str(row.get("Sharpe Status", "OK")),
            observations=int(row.get("Observations", 0)),
            start_date=str(row.get("Start Date", "")),
            end_date=str(row.get("End Date", "")),
            sortino_ratio=float(row["Sortino Ratio"]) if pd.notna(row.get("Sortino Ratio")) else None,
            sortino_status=str(row.get("Sortino Status", "")) if pd.notna(row.get("Sortino Status")) else None,
            downside_deviation=float(row["Downside Deviation"]) if pd.notna(row.get("Downside Deviation")) else None,
            max_drawdown=float(row["Max Drawdown"]) if pd.notna(row.get("Max Drawdown")) else None,
            mdd_peak_date=str(row.get("MDD Peak Date", "")) if pd.notna(row.get("MDD Peak Date")) else None,
            mdd_trough_date=str(row.get("MDD Trough Date", "")) if pd.notna(row.get("MDD Trough Date")) else None,
        )
        session.add(metric)

    # 2. Correlations: store each unordered pair once (i <= j)
    cols = list(corr_df.columns)
    for i in range(len(cols)):
        for j in range(i, len(cols)):
            fa, fb = cols[i], cols[j]
            val = corr_df.loc[fa, fb]
            ov = overlap_df.loc[fa, fb]
            corr_rec = CorrelationRecord(
                run_id=run.id,
                fund_a=fa,
                fund_b=fb,
                correlation=float(val) if pd.notna(val) else None,
                overlap_count=int(ov) if pd.notna(ov) else 0,
            )
            session.add(corr_rec)

    # 3. Comparisons
    if comparisons:
        for comp in comparisons:
            comp_rec = ComparisonRecord(
                run_id=run.id,
                fund_a=comp["fund_a"],
                fund_b=comp["fund_b"],
                metrics_payload=json.dumps(comp["metrics_payload"]),
                summary_narrative=comp["summary_narrative"],
            )
            session.add(comp_rec)

    # 4. Rolling results
    if rolling_results:
        for rr in rolling_results:
            rr_rec = RollingResultRecord(
                run_id=run.id,
                fund_name=rr["fund_name"],
                window_months=rr["window_months"],
                latest_return=rr.get("latest_return"),
                min_return=rr.get("min_return"),
                max_return=rr.get("max_return"),
                avg_return=rr.get("avg_return"),
                series_payload=json.dumps(rr.get("series", [])),
            )
            session.add(rr_rec)

    # 5. Portfolios
    if portfolios:
        for p in portfolios:
            p_rec = PortfolioRecord(
                run_id=run.id,
                portfolio_name=p["name"],
                annualized_return=p.get("annualized_return"),
                annualized_volatility=p.get("annualized_volatility"),
                sharpe_ratio=p.get("sharpe_ratio"),
                sortino_ratio=p.get("sortino_ratio"),
                max_drawdown=p.get("max_drawdown"),
                weighted_constituent_volatility=p.get("weighted_constituent_volatility"),
                diversification_benefit=p.get("diversification_benefit"),
                observations=p.get("observations", 0),
            )
            session.add(p_rec)
            session.flush()

            for w in p.get("weights", []):
                pw_rec = PortfolioWeightRecord(
                    portfolio_id=p_rec.id,
                    fund_name=w["fund_name"],
                    weight=w["weight"],
                    risk_contribution=w.get("risk_contribution"),
                )
                session.add(pw_rec)

    session.flush()
    return run


def list_saved_datasets(session: Session) -> List[Dataset]:
    """Retrieve all saved datasets ordered by most recent first."""
    stmt = select(Dataset).order_by(desc(Dataset.created_at))
    return list(session.execute(stmt).scalars().all())


def list_runs_for_dataset(session: Session, dataset_id: int) -> List[AnalysisRun]:
    """Retrieve all analysis runs for a given dataset."""
    stmt = select(AnalysisRun).where(AnalysisRun.dataset_id == dataset_id).order_by(desc(AnalysisRun.created_at))
    return list(session.execute(stmt).scalars().all())


def list_all_runs(session: Session) -> List[Tuple[AnalysisRun, Dataset]]:
    """Retrieve all runs along with their associated dataset."""
    stmt = (
        select(AnalysisRun, Dataset)
        .join(Dataset, AnalysisRun.dataset_id == Dataset.id)
        .order_by(desc(AnalysisRun.created_at))
    )
    return list(session.execute(stmt).all())


def load_dataset_returns_dataframe(session: Session, dataset_id: int) -> pd.DataFrame:
    """Reconstruct cleaned monthly returns dataframe for a dataset."""
    funds = session.execute(
        select(Fund).where(Fund.dataset_id == dataset_id)
    ).scalars().all()
    fund_names = [f.fund_name for f in funds]
    fund_id_to_name = {f.id: f.fund_name for f in funds}

    returns = session.execute(
        select(MonthlyReturn).where(MonthlyReturn.dataset_id == dataset_id).order_by(MonthlyReturn.month)
    ).scalars().all()

    data_by_month: Dict[str, Dict[str, float]] = {}
    for r in returns:
        month = r.month
        fname = fund_id_to_name[r.fund_id]
        if month not in data_by_month:
            data_by_month[month] = {"Month": month}
        data_by_month[month][fname] = r.return_decimal

    months_sorted = sorted(data_by_month.keys())
    rows = [data_by_month[m] for m in months_sorted]
    df = pd.DataFrame(rows)
    for fn in fund_names:
        if fn not in df.columns:
            df[fn] = np.nan
    return df


def load_run_details(
    session: Session,
    run_id: int
) -> Dict[str, Any]:
    """
    Reconstruct all stored tables and metrics for an analysis run WITHOUT recalculating.
    """
    run = session.execute(
        select(AnalysisRun).where(AnalysisRun.id == run_id)
    ).scalar_one_or_none()
    if run is None:
        raise ValueError(f"Analysis run {run_id} not found.")

    dataset = session.execute(
        select(Dataset).where(Dataset.id == run.dataset_id)
    ).scalar_one()

    # 1. Summary metrics
    metrics = session.execute(
        select(FundMetric).where(FundMetric.run_id == run_id)
    ).scalars().all()

    summary_records = []
    display_records = []
    for m in metrics:
        ann_ret = m.annualized_return
        risk = m.annualized_volatility
        s_val = m.sharpe_ratio
        s_status = m.sharpe_status or "OK"
        sortino = m.sortino_ratio
        sortino_status = m.sortino_status or "OK"
        downside = m.downside_deviation
        mdd = m.max_drawdown

        summary_records.append({
            "Fund": m.fund_name,
            "Annualised Return": ann_ret,
            "Risk": risk,
            "Sharpe Ratio": s_val,
            "Sharpe Status": s_status,
            "Observations": m.observations,
            "Period": f"{m.start_date} to {m.end_date}",
            "Start Date": m.start_date,
            "End Date": m.end_date,
            "Sortino Ratio": sortino,
            "Sortino Status": sortino_status,
            "Downside Deviation": downside,
            "Max Drawdown": mdd,
            "MDD Peak Date": m.mdd_peak_date,
            "MDD Trough Date": m.mdd_trough_date,
        })

        ann_ret_disp = f"{ann_ret * 100:.2f}%" if ann_ret is not None else "N/A"
        risk_disp = f"{risk * 100:.2f}%" if risk is not None else "N/A"
        sharpe_disp = f"{s_val:.2f}" if s_val is not None else s_status
        sortino_disp = f"{sortino:.2f}" if sortino is not None else (sortino_status if sortino_status else "N/A")
        downside_disp = f"{downside * 100:.2f}%" if downside is not None else "N/A"
        mdd_disp = f"{mdd * 100:.2f}%" if mdd is not None else "N/A"

        display_records.append({
            "Fund": m.fund_name,
            "Annualised Return": ann_ret_disp,
            "Risk": risk_disp,
            "Sharpe Ratio": sharpe_disp,
            "Sortino Ratio": sortino_disp,
            "Downside Deviation": downside_disp,
            "Max Drawdown": mdd_disp,
            "Observations": m.observations,
            "Period": f"{m.start_date} to {m.end_date}",
        })

    summary_raw_df = pd.DataFrame(summary_records).set_index("Fund") if summary_records else pd.DataFrame()
    summary_disp_df = pd.DataFrame(display_records).set_index("Fund") if display_records else pd.DataFrame()

    # 2. Reconstruct correlation matrix
    corr_records = session.execute(
        select(CorrelationRecord).where(CorrelationRecord.run_id == run_id)
    ).scalars().all()

    fund_names = [m.fund_name for m in metrics]
    n = len(fund_names)
    corr_mat = np.full((n, n), np.nan)
    overlap_mat = np.zeros((n, n), dtype=int)
    name_to_idx = {name: i for i, name in enumerate(fund_names)}

    for cr in corr_records:
        if cr.fund_a in name_to_idx and cr.fund_b in name_to_idx:
            i = name_to_idx[cr.fund_a]
            j = name_to_idx[cr.fund_b]
            val = cr.correlation if cr.correlation is not None else np.nan
            corr_mat[i, j] = val
            corr_mat[j, i] = val
            overlap_mat[i, j] = cr.overlap_count
            overlap_mat[j, i] = cr.overlap_count

    corr_df = pd.DataFrame(corr_mat, index=fund_names, columns=fund_names)
    overlap_df = pd.DataFrame(overlap_mat, index=fund_names, columns=fund_names)

    # 3. Comparisons
    comps = session.execute(
        select(ComparisonRecord).where(ComparisonRecord.run_id == run_id)
    ).scalars().all()
    comparisons_data = [
        {
            "fund_a": c.fund_a,
            "fund_b": c.fund_b,
            "metrics_payload": json.loads(c.metrics_payload),
            "summary_narrative": c.summary_narrative,
        }
        for c in comps
    ]

    # 4. Rolling results
    r_results = session.execute(
        select(RollingResultRecord).where(RollingResultRecord.run_id == run_id)
    ).scalars().all()
    rolling_data = [
        {
            "fund_name": rr.fund_name,
            "window_months": rr.window_months,
            "latest_return": rr.latest_return,
            "min_return": rr.min_return,
            "max_return": rr.max_return,
            "avg_return": rr.avg_return,
            "series": json.loads(rr.series_payload),
        }
        for rr in r_results
    ]

    # 5. Portfolios
    ports = session.execute(
        select(PortfolioRecord).where(PortfolioRecord.run_id == run_id)
    ).scalars().all()
    portfolio_data = []
    for p in ports:
        weights = session.execute(
            select(PortfolioWeightRecord).where(PortfolioWeightRecord.portfolio_id == p.id)
        ).scalars().all()
        portfolio_data.append({
            "name": p.portfolio_name,
            "annualized_return": p.annualized_return,
            "annualized_volatility": p.annualized_volatility,
            "sharpe_ratio": p.sharpe_ratio,
            "sortino_ratio": p.sortino_ratio,
            "max_drawdown": p.max_drawdown,
            "weighted_constituent_volatility": p.weighted_constituent_volatility,
            "diversification_benefit": p.diversification_benefit,
            "observations": p.observations,
            "weights": [
                {
                    "fund_name": w.fund_name,
                    "weight": w.weight,
                    "risk_contribution": w.risk_contribution,
                }
                for w in weights
            ]
        })

    # Also load cleaned monthly returns dataframe
    cleaned_df = load_dataset_returns_dataframe(session, dataset.id)

    return {
        "run": run,
        "dataset": dataset,
        "cleaned_df": cleaned_df,
        "summary_raw_df": summary_raw_df,
        "summary_disp_df": summary_disp_df,
        "corr_df": corr_df,
        "overlap_df": overlap_df,
        "comparisons": comparisons_data,
        "rolling_results": rolling_data,
        "portfolios": portfolio_data,
    }
