# Database Design & Relational Schema

The Mutual Fund Return Analyzer uses SQLite managed through SQLAlchemy ORM with foreign key constraints, indexing, and transactional isolation.

---

## Entity Relationship Overview

```mermaid
erDiagram
    datasets ||--o{ funds : contains
    datasets ||--o{ monthly_returns : stores
    datasets ||--o{ analysis_runs : executes
    funds ||--o{ monthly_returns : has
    analysis_runs ||--o{ fund_metrics : calculates
    analysis_runs ||--o{ correlations : produces
    analysis_runs ||--o{ comparisons : conducts
    analysis_runs ||--o{ rolling_results : generates
    analysis_runs ||--o{ portfolios : creates
    portfolios ||--o{ portfolio_weights : specifies
    funds ||--o{ portfolio_weights : referenced_by
```

---

## Relational Tables

### 1. `datasets`
Represents an imported source file and sheet. Multiple runs can link to a single dataset if the file hash matches.
- `id` (INTEGER, PK, Autoincrement)
- `file_hash` (TEXT, Indexed, Not Null): SHA-256 hash of file content.
- `filename` (TEXT, Not Null): Original uploaded filename.
- `sheet_name` (TEXT, Nullable): Sheet name for workbooks (default `SCF.2`).
- `file_format` (TEXT, Not Null): `CSV`, `XLSX`, or `ODS`.
- `created_at` (TIMESTAMP, Default UTC now).
- `start_date` (TEXT, ISO format YYYY-MM).
- `end_date` (TEXT, ISO format YYYY-MM).
- `observation_count` (INTEGER, Not Null): Number of monthly rows.
- `fund_count` (INTEGER, Not Null): Number of fund series parsed.

### 2. `funds`
Unique funds associated with a dataset.
- `id` (INTEGER, PK, Autoincrement)
- `dataset_id` (INTEGER, FK -> datasets.id, Not Null)
- `fund_name` (TEXT, Not Null)
- Unique constraint: `(dataset_id, fund_name)`

### 3. `monthly_returns`
Cleaned normalized decimal monthly returns.
- `id` (INTEGER, PK, Autoincrement)
- `dataset_id` (INTEGER, FK -> datasets.id, Not Null)
- `fund_id` (INTEGER, FK -> funds.id, Not Null)
- `month` (TEXT, Not Null): YYYY-MM format.
- `return_decimal` (FLOAT, Not Null): Monthly return in decimal.
- Unique constraint: `(dataset_id, fund_id, month)`

### 4. `analysis_runs`
Captures settings and execution metadata for an analytical evaluation.
- `id` (INTEGER, PK, Autoincrement)
- `dataset_id` (INTEGER, FK -> datasets.id, Not Null)
- `created_at` (TIMESTAMP, Default UTC now)
- `risk_free_rate` (FLOAT, Not Null)
- `mar` (FLOAT, Not Null)
- `min_observations` (INTEGER, Not Null)
- `ddof` (INTEGER, Default 1)
- `missing_data_policy` (TEXT, Not Null)
- `rebalancing_policy` (TEXT, Default "Monthly")
- `calculation_version` (TEXT, Not Null)

### 5. `fund_metrics`
Summary and risk metrics computed per fund in a specific run.
- `id` (INTEGER, PK, Autoincrement)
- `run_id` (INTEGER, FK -> analysis_runs.id, Not Null)
- `fund_id` (INTEGER, FK -> funds.id, Not Null)
- `fund_name` (TEXT, Not Null)
- `annualized_return` (FLOAT, Nullable)
- `annualized_volatility` (FLOAT, Nullable)
- `sharpe_ratio` (FLOAT, Nullable)
- `sharpe_status` (TEXT, Nullable): "OK" or "N/A: zero volatility"
- `observations` (INTEGER, Not Null)
- `start_date` (TEXT, Not Null)
- `end_date` (TEXT, Not Null)
- `sortino_ratio` (FLOAT, Nullable)
- `sortino_status` (TEXT, Nullable): "OK" or "N/A: no downside deviation"
- `downside_deviation` (FLOAT, Nullable)
- `max_drawdown` (FLOAT, Nullable)
- `mdd_peak_date` (TEXT, Nullable)
- `mdd_trough_date` (TEXT, Nullable)

### 6. `correlations`
Pairwise correlation between funds for a run. Each unordered pair is stored once.
- `id` (INTEGER, PK, Autoincrement)
- `run_id` (INTEGER, FK -> analysis_runs.id, Not Null)
- `fund_a` (TEXT, Not Null)
- `fund_b` (TEXT, Not Null)
- `correlation` (FLOAT, Nullable)
- `overlap_count` (INTEGER, Not Null)

### 7. `comparisons`
Saved head-to-head two-fund evaluations.
- `id` (INTEGER, PK, Autoincrement)
- `run_id` (INTEGER, FK -> analysis_runs.id, Not Null)
- `fund_a` (TEXT, Not Null)
- `fund_b` (TEXT, Not Null)
- `metrics_payload` (JSON / TEXT, Not Null): Full serialized side-by-side metrics and differences.
- `summary_narrative` (TEXT, Not Null): Non-advisory objective comparison narrative.

### 8. `rolling_results`
Rolling return series stored per fund and window length.
- `id` (INTEGER, PK, Autoincrement)
- `run_id` (INTEGER, FK -> analysis_runs.id, Not Null)
- `fund_name` (TEXT, Not Null)
- `window_months` (INTEGER, Not Null)
- `latest_return` (FLOAT, Nullable)
- `min_return` (FLOAT, Nullable)
- `max_return` (FLOAT, Nullable)
- `avg_return` (FLOAT, Nullable)
- `series_payload` (JSON / TEXT, Not Null): Stored date-value series.

### 9. `portfolios`
Synthesized portfolios constructed in a run.
- `id` (INTEGER, PK, Autoincrement)
- `run_id` (INTEGER, FK -> analysis_runs.id, Not Null)
- `portfolio_name` (TEXT, Not Null)
- `annualized_return` (FLOAT, Nullable)
- `annualized_volatility` (FLOAT, Nullable)
- `sharpe_ratio` (FLOAT, Nullable)
- `sortino_ratio` (FLOAT, Nullable)
- `max_drawdown` (FLOAT, Nullable)
- `weighted_constituent_volatility` (FLOAT, Nullable)
- `diversification_benefit` (FLOAT, Nullable)
- `observations` (INTEGER, Not Null)

### 10. `portfolio_weights`
Constituent weights and risk contribution for each portfolio.
- `id` (INTEGER, PK, Autoincrement)
- `portfolio_id` (INTEGER, FK -> portfolios.id, Not Null)
- `fund_name` (TEXT, Not Null)
- `weight` (FLOAT, Not Null)
- `risk_contribution` (FLOAT, Nullable)
