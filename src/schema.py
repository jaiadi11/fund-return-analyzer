"""SQLAlchemy relational ORM schema for Mutual Fund Return Analyzer."""

from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Dataset(Base):
    """Source file dataset record. Deduplicated by file_hash and sheet_name."""
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    file_hash = Column(String(64), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    sheet_name = Column(String(100), nullable=True)
    file_format = Column(String(10), nullable=False)  # CSV, XLSX, ODS
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    start_date = Column(String(10), nullable=False)
    end_date = Column(String(10), nullable=False)
    observation_count = Column(Integer, nullable=False)
    fund_count = Column(Integer, nullable=False)

    # Relationships
    funds = relationship("Fund", back_populates="dataset", cascade="all, delete-orphan")
    returns = relationship("MonthlyReturn", back_populates="dataset", cascade="all, delete-orphan")
    runs = relationship("AnalysisRun", back_populates="dataset", cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("file_hash", "sheet_name", name="uq_dataset_hash_sheet"),
    )


class Fund(Base):
    """Unique fund series belonging to a dataset."""
    __tablename__ = "funds"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    fund_name = Column(String(255), nullable=False)

    dataset = relationship("Dataset", back_populates="funds")
    returns = relationship("MonthlyReturn", back_populates="fund", cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("dataset_id", "fund_name", name="uq_fund_dataset_name"),
    )


class MonthlyReturn(Base):
    """Cleaned decimal return observation per fund per month."""
    __tablename__ = "monthly_returns"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    fund_id = Column(Integer, ForeignKey("funds.id", ondelete="CASCADE"), nullable=False, index=True)
    month = Column(String(7), nullable=False, index=True)  # YYYY-MM
    return_decimal = Column(Float, nullable=False)

    dataset = relationship("Dataset", back_populates="returns")
    fund = relationship("Fund", back_populates="returns")

    __table_args__ = (
        UniqueConstraint("dataset_id", "fund_id", "month", name="uq_return_dataset_fund_month"),
    )


class AnalysisRun(Base):
    """Individual analytical run associated with a dataset and specific configuration settings."""
    __tablename__ = "analysis_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    risk_free_rate = Column(Float, nullable=False)
    mar = Column(Float, nullable=False)
    min_observations = Column(Integer, nullable=False)
    ddof = Column(Integer, default=1, nullable=False)
    missing_data_policy = Column(String(100), default="Pairwise-Complete", nullable=False)
    calculation_version = Column(String(20), default="1.0.0", nullable=False)

    dataset = relationship("Dataset", back_populates="runs")
    metrics = relationship("FundMetric", back_populates="run", cascade="all, delete-orphan")
    correlations = relationship("CorrelationRecord", back_populates="run", cascade="all, delete-orphan")
    comparisons = relationship("ComparisonRecord", back_populates="run", cascade="all, delete-orphan")
    rolling_results = relationship("RollingResultRecord", back_populates="run", cascade="all, delete-orphan")
    portfolios = relationship("PortfolioRecord", back_populates="run", cascade="all, delete-orphan")


class FundMetric(Base):
    """Calculated metrics for an individual fund in an analysis run."""
    __tablename__ = "fund_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    fund_id = Column(Integer, ForeignKey("funds.id", ondelete="SET NULL"), nullable=True)
    fund_name = Column(String(255), nullable=False)
    annualized_return = Column(Float, nullable=True)
    annualized_volatility = Column(Float, nullable=True)
    sharpe_ratio = Column(Float, nullable=True)
    sharpe_status = Column(String(50), nullable=True)
    observations = Column(Integer, nullable=False)
    start_date = Column(String(10), nullable=False)
    end_date = Column(String(10), nullable=False)
    sortino_ratio = Column(Float, nullable=True)
    sortino_status = Column(String(50), nullable=True)
    downside_deviation = Column(Float, nullable=True)
    max_drawdown = Column(Float, nullable=True)
    mdd_peak_date = Column(String(10), nullable=True)
    mdd_trough_date = Column(String(10), nullable=True)

    run = relationship("AnalysisRun", back_populates="metrics")


class CorrelationRecord(Base):
    """Pairwise Pearson correlation and overlap count for unordered pair (fund_a, fund_b)."""
    __tablename__ = "correlations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    fund_a = Column(String(255), nullable=False)
    fund_b = Column(String(255), nullable=False)
    correlation = Column(Float, nullable=True)
    overlap_count = Column(Integer, nullable=False)

    run = relationship("AnalysisRun", back_populates="correlations")

    __table_args__ = (
        UniqueConstraint("run_id", "fund_a", "fund_b", name="uq_corr_run_funds"),
    )


class ComparisonRecord(Base):
    """Stored two-fund head-to-head comparison results."""
    __tablename__ = "comparisons"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    fund_a = Column(String(255), nullable=False)
    fund_b = Column(String(255), nullable=False)
    metrics_payload = Column(Text, nullable=False)  # JSON serialized data
    summary_narrative = Column(Text, nullable=False)

    run = relationship("AnalysisRun", back_populates="comparisons")


class RollingResultRecord(Base):
    """Stored rolling returns series for a fund and window."""
    __tablename__ = "rolling_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    fund_name = Column(String(255), nullable=False)
    window_months = Column(Integer, nullable=False)
    latest_return = Column(Float, nullable=True)
    min_return = Column(Float, nullable=True)
    max_return = Column(Float, nullable=True)
    avg_return = Column(Float, nullable=True)
    series_payload = Column(Text, nullable=False)  # JSON serialized list of {month, value}

    run = relationship("AnalysisRun", back_populates="rolling_results")


class PortfolioRecord(Base):
    """Stored portfolio construction results."""
    __tablename__ = "portfolios"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    portfolio_name = Column(String(255), nullable=False)
    annualized_return = Column(Float, nullable=True)
    annualized_volatility = Column(Float, nullable=True)
    sharpe_ratio = Column(Float, nullable=True)
    sortino_ratio = Column(Float, nullable=True)
    max_drawdown = Column(Float, nullable=True)
    weighted_constituent_volatility = Column(Float, nullable=True)
    diversification_benefit = Column(Float, nullable=True)
    observations = Column(Integer, nullable=False)

    run = relationship("AnalysisRun", back_populates="portfolios")
    weights = relationship("PortfolioWeightRecord", back_populates="portfolio", cascade="all, delete-orphan")


class PortfolioWeightRecord(Base):
    """Constituent weights and percentage risk contributions for a portfolio."""
    __tablename__ = "portfolio_weights"

    id = Column(Integer, primary_key=True, autoincrement=True)
    portfolio_id = Column(Integer, ForeignKey("portfolios.id", ondelete="CASCADE"), nullable=False, index=True)
    fund_name = Column(String(255), nullable=False)
    weight = Column(Float, nullable=False)
    risk_contribution = Column(Float, nullable=True)

    portfolio = relationship("PortfolioRecord", back_populates="weights")
