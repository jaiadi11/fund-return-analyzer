# Mutual Fund Return Analyzer

A professional, finance-grade quantitative mutual fund analytics web application built with Python, Streamlit, Pandas, NumPy, Plotly, SQLite, and SQLAlchemy.

---

## 1. Problem Statement
Evaluating mutual fund performance requires rigorous quantitative measures rather than simple point-to-point trailing returns. Institutional analysts need robust tools to import monthly return series across diverse spreadsheet formats, validate data integrity, compute annualized risk and return metrics, evaluate multi-asset correlations, compare funds head-to-head, analyze rolling returns, assess downside risk and drawdowns, model portfolios with risk contribution attribution, and maintain full reproducibility with an audit-ready SQL database.

The **Mutual Fund Return Analyzer** provides an end-to-end, deterministic analytical platform strictly following finance-grade standards without external API dependencies or investment advice.

---

## 2. Core Features (All 11 Implemented)

1. **Multi-Format Ingestion & Validation**: Ingests CSV (.csv), Excel (.xlsx), and OpenDocument (.ods) files. User-guided sheet and column selection, automated format detection, duplicate month flagging, non-numeric checks, and explicit return scale confirmation (percent vs decimal).
2. **Fund Summary Table**: High-precision table displaying Annualised Geometric Return, Volatility (Risk, ddof=1), Sharpe Ratio (with configurable risk-free rate), Observations, and Period. Sortable and formatted. Undefined values surfaced with explicit reasons.
3. **N×N Correlation Table & Heatmap**: Complete pairwise correlation matrix for all funds with interactive heatmap and pairwise month-overlap counts.
4. **Selected Fund Correlation Subset**: User selection of 2 or more funds dynamically generating an isolated subset matrix.
5. **Head-to-Head Fund Comparison**: Comprehensive two-fund comparison engine with side-by-side metrics, statistical differences, best/worst months, positive month percentages, correlation, indexed growth comparison, and an objective, non-advisory narrative.
6. **SQL Run & Dataset Persistence**: SQLite database via SQLAlchemy storing raw datasets, file hashes, monthly returns, run settings, summary metrics, correlations, comparisons, rolling results, and portfolios. History viewer allows reopening any run instantly without recalculating.
7. **Sharpe vs. Risk Interactive Chart**: Plotly scatter chart with median-line quadrant guide, explicit risk-free rate indicator, companion Sharpe ranking bar chart, and institutional formatting.
8. **Indexed Hypothetical Growth**: Visualizes compounding trajectory for any fund selection starting from a configurable base capital (default ₹10,000) with unified hover and transparent non-advisory assumptions.
9. **Rolling Returns Engine**: Multi-window trailing annualized geometric returns (3, 6, 12, 36 months or custom). Interactive line charts, distribution metrics (latest, min, max, average), and strict history-length validation.
10. **Advanced Downside Risk & Underwater Metrics**: Sortino ratio, downside deviation relative to Minimum Acceptable Return (MAR), and Maximum Drawdown (MDD) with exact historical peak and trough dates. Includes interactive underwater drawdown charts.
11. **Portfolio Builder & Attribution**: Multi-asset portfolio modeling with percentage weight validation (must sum to 100%), equal-weight shortcuts, listwise-complete monthly alignment, constituent vs. portfolio growth charts, diversification metrics, and individual fund risk contribution percentages ($w_i (\mathbf{\Sigma} w)_i / w^T \mathbf{\Sigma} w$).

---

## 3. Architecture

```mermaid
flowchart TD
    subgraph Input ["Data Layer"]
        CSV[".csv Files"]
        XLSX[".xlsx Workbooks"]
        ODS[".ods Spreadsheets"]
    end

    subgraph CoreEngine ["Pure Python Analytics Engine (src/)"]
        DL["data_loader.py"] --> VAL["validation.py"]
        VAL --> MET["metrics.py & risk_metrics.py"]
        MET --> CORR["correlation.py"]
        MET --> COMP["comparison.py"]
        MET --> ROLL["rolling.py"]
        MET --> PORT["portfolio.py"]
    end

    subgraph Persistence ["Relational Storage (SQLite + SQLAlchemy)"]
        SCHEMA["schema.py"]
        REPO["repository.py"]
        DB["database.py (analyzer.db)"]
    end

    subgraph UI ["Interactive Presentation (Streamlit + Plotly)"]
        APP["app.py"]
        THEME["ui_theme.py"]
        CHARTS["charts.py"]
    end

    Input --> DL
    CoreEngine --> REPO
    REPO <--> DB
    CoreEngine --> APP
    Persistence --> APP
    THEME --> APP
    CHARTS --> APP
```

---

## 4. Stack & Directory Structure

- **Language**: Python 3.14.0
- **UI & Visualization**: Streamlit 1.66.1, Plotly 7.1.0
- **Data & Math**: Pandas 3.0.6, NumPy 2.5.4
- **Persistence**: SQLite, SQLAlchemy 2.0.48
- **Spreadsheet Parsers**: openpyxl 3.1.5, odfpy 1.4.1
- **Testing**: pytest 9.1.1

```
fund-return-analyzer/
├── app.py                      # Streamlit application entrypoint
├── requirements.txt            # Pinned dependency manifests
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore specification
├── .env.example                # Environment configuration template
├── .streamlit/
│   └── config.toml             # Institutional dark theme styling
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # CSV, XLSX, ODS parser
│   ├── validation.py           # Integrity validator & scale detector
│   ├── metrics.py              # Geometric return, risk, Sharpe
│   ├── risk_metrics.py         # Sortino, downside deviation, drawdown
│   ├── correlation.py          # Pairwise correlation engine
│   ├── comparison.py           # Head-to-head comparison engine
│   ├── rolling.py              # Multi-window rolling returns
│   ├── portfolio.py            # Portfolio optimization & attribution
│   ├── charts.py               # Plotly institutional charts
│   ├── database.py             # Engine & session management
│   ├── schema.py               # SQLAlchemy ORM models
│   ├── repository.py           # Data access & persistence layer
│   ├── analysis.py             # Unified run execution pipeline
│   └── ui_theme.py             # Slate/navy styling & CSS injection
├── tests/
│   ├── test_data_loader.py
│   ├── test_validation.py
│   ├── test_metrics.py
│   ├── test_risk_metrics.py
│   ├── test_correlation.py
│   ├── test_comparison.py
│   ├── test_rolling.py
│   ├── test_portfolio.py
│   ├── test_database.py
│   ├── test_analysis.py
│   ├── test_charts.py
│   ├── test_skeleton.py
│   └── test_end_to_end.py
├── sample_data/                # Synthetic datasets (CSV, XLSX, ODS)
└── docs/
    ├── methodology.md          # Full mathematical derivations
    ├── database-design.md      # Relational schema specification
    └── screenshots/            # Visual walkthrough directory
```

---

## 5. Mathematical Formulas & Assumptions

- **Geometric Annualized Return**:
  $$R_{\text{ann}} = \left(\prod_{t=1}^n (1+r_t)\right)^{\frac{12}{n}} - 1$$
- **Risk (Annualized Volatility)**:
  $$\sigma_{\text{ann}} = s \times \sqrt{12}, \quad s = \sqrt{\frac{1}{n-1}\sum_{t=1}^n (r_t - \bar{r})^2} \quad (\text{ddof}=1)$$
- **Sharpe Ratio**:
  $$\text{Sharpe} = \frac{\sqrt{12} \times \text{mean}(r_t - r_{f,m})}{\sigma_m}, \quad r_{f,m} = (1+r_{f,a})^{\frac{1}{12}} - 1$$
- **Downside Deviation**:
  $$\delta_{\text{ann}} = \sqrt{\frac{1}{n}\sum_{t=1}^n \min(r_t - \text{MAR}_m, 0)^2} \times \sqrt{12}, \quad \text{MAR}_m = (1+\text{MAR}_a)^{\frac{1}{12}} - 1$$
- **Sortino Ratio**:
  $$\text{Sortino} = \frac{\sqrt{12} \times \text{mean}(r_t - \text{MAR}_m)}{\delta_m}$$
- **Maximum Drawdown**:
  $$\text{MDD} = \min_{1 \le t \le n} \left(\frac{W_t}{\max_{s \le t} W_s} - 1\right), \quad W_t = \prod_{s=1}^t (1+r_s)$$
- **Rolling Returns**:
  $$R_{\text{roll}, t}(w) = \left(\prod_{s=t-w+1}^t (1+r_s)\right)^{\frac{12}{w}} - 1$$
- **Portfolio Volatility & Risk Contribution**:
  $$\sigma_{p,m} = \sqrt{\mathbf{w}^T \mathbf{\Sigma} \mathbf{w}}, \quad \text{RC}_i = \frac{w_i (\mathbf{\Sigma}\mathbf{w})_i}{\mathbf{w}^T \mathbf{\Sigma}\mathbf{w}}$$

---

## 6. Installation & Execution

### 6.1 Setup Virtual Environment
```bash
# Navigate to project directory:
cd fund-return-analyzer

# Create virtual environment:
python -m venv .venv

# Activate environment:
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Install pinned dependencies:
python -m pip install -r requirements.txt
```

### 6.2 Run Test Suite
```bash
python -m pytest -v
```

### 6.3 Launch Streamlit Application
```bash
streamlit run app.py
```

---

## 7. Verified Test Suite Output (Real Local Execution)

```
============================= test session starts =============================
platform win32 -- Python 3.14.0, pytest-9.1.1, pluggy-1.7.0 -- C:\Python314\python.exe
cachedir: .pytest_cache
rootdir: D:\MFA_PROJCT\fund-return-analyzer\mutual-fund-return-analyzer
plugins: anyio-4.12.1
collecting ... collected 55 items

tests/test_analysis.py::test_core_analysis_pipeline_and_sql PASSED       [  1%]
tests/test_analysis.py::test_export_csv_and_xlsx PASSED                  [  3%]
tests/test_charts.py::test_sharpe_vs_risk_chart PASSED                   [  5%]
tests/test_charts.py::test_sharpe_ranking_bar PASSED                     [  7%]
tests/test_charts.py::test_indexed_growth_chart PASSED                   [  9%]
tests/test_charts.py::test_correlation_heatmap_chart PASSED              [ 10%]
tests/test_charts.py::test_drawdown_chart PASSED                         [ 12%]
tests/test_comparison.py::test_compute_drawdown_details_hand_case PASSED [ 14%]
tests/test_comparison.py::test_compare_two_funds_metrics_and_differences PASSED [ 16%]
tests/test_correlation.py::test_perfect_positive_and_negative_correlation PASSED [ 18%]
tests/test_correlation.py::test_constant_series_undefined_correlation PASSED [ 20%]
tests/test_correlation.py::test_date_mismatch_and_pairwise_overlap PASSED [ 21%]
tests/test_correlation.py::test_full_correlation_matrix_properties PASSED [ 23%]
tests/test_correlation.py::test_subset_correlation_matrices PASSED       [ 25%]
tests/test_correlation.py::test_format_display_matrix PASSED             [ 27%]
tests/test_data_loader.py::test_format_detection PASSED                  [ 29%]
tests/test_data_loader.py::test_load_csv PASSED                          [ 30%]
tests/test_data_loader.py::test_load_xlsx_with_sheets PASSED             [ 32%]
tests/test_data_loader.py::test_load_ods_with_sheets PASSED              [ 34%]
tests/test_data_loader.py::test_file_hash_consistency PASSED             [ 36%]
tests/test_database.py::test_schema_creation PASSED                      [ 38%]
tests/test_database.py::test_dataset_deduplication_same_hash PASSED      [ 40%]
tests/test_database.py::test_same_file_two_runs_linked PASSED            [ 41%]
tests/test_database.py::test_reopen_run_without_recalculating_after_engine_restart PASSED [ 43%]
tests/test_end_to_end.py::test_complete_end_to_end_lifecycle PASSED      [ 45%]
tests/test_end_to_end.py::test_reproducibility_identical_inputs PASSED   [ 47%]
tests/test_metrics.py::test_annual_to_monthly_rf PASSED                  [ 49%]
tests/test_metrics.py::test_geometric_annualized_return_known_series PASSED [ 50%]
tests/test_metrics.py::test_annualized_volatility_known_series PASSED    [ 52%]
tests/test_metrics.py::test_sharpe_ratio_known_and_edge_cases PASSED     [ 54%]
tests/test_metrics.py::test_fund_summary_table_generation PASSED         [ 56%]
tests/test_portfolio.py::test_portfolio_weights_validation PASSED        [ 58%]
tests/test_portfolio.py::test_single_fund_at_100_percent PASSED          [ 60%]
tests/test_portfolio.py::test_two_fund_portfolio_and_matrix_cross_check PASSED [ 61%]
tests/test_portfolio.py::test_missing_month_listwise_alignment PASSED    [ 63%]
tests/test_portfolio.py::test_portfolio_growth_chart PASSED              [ 65%]
tests/test_risk_metrics.py::test_annual_to_monthly_mar PASSED            [ 67%]
tests/test_risk_metrics.py::test_hand_computed_downside_deviation_and_sortino PASSED [ 69%]
tests/test_risk_metrics.py::test_series_with_no_losses_sortino_na PASSED [ 70%]
tests/test_risk_metrics.py::test_maximum_drawdown_known_peak_and_trough PASSED [ 72%]
tests/test_risk_metrics.py::test_comprehensive_summary_table_columns PASSED [ 74%]
tests/test_rolling.py::test_rolling_geometric_return_known_calculation PASSED [ 76%]
tests/test_rolling.py::test_window_longer_than_history PASSED            [ 78%]
tests/test_rolling.py::test_window_equal_to_full_history_matches_annualized_return PASSED [ 80%]
tests/test_rolling.py::test_calculate_multi_fund_rolling_table PASSED    [ 81%]
tests/test_skeleton.py::test_core_dependencies_importable PASSED         [ 83%]
tests/test_skeleton.py::test_project_structure_exists PASSED             [ 85%]
tests/test_validation.py::test_parse_month_string PASSED                 [ 87%]
tests/test_validation.py::test_suggest_return_scale PASSED               [ 89%]
tests/test_validation.py::test_validate_valid_percent_data PASSED        [ 90%]
tests/test_validation.py::test_validate_invalid_date PASSED              [ 92%]
tests/test_validation.py::test_validate_duplicate_months PASSED          [ 94%]
tests/test_validation.py::test_validate_missing_and_non_numeric_cells PASSED [ 96%]
tests/test_validation.py::test_validate_short_history_warning PASSED     [ 98%]
tests/test_validation.py::test_validate_outlier_flagging PASSED          [100%]

============================= 55 passed in 13.97s =============================
```

---

## 8. Limitations & Assumptions
1. **Historical Returns Only**: Past performance does not indicate or guarantee future returns.
2. **Taxes, Fees & Cash Flows**: Calculations exclude expense ratios, exit loads, brokerage fees, and tax implications.
3. **Rebalancing Assumption**: Portfolio returns assume monthly rebalancing to static weights without transaction friction.
4. **Time-Varying Correlations**: Historical correlations are sample averages and may break down during market stress.
5. **Survivorship Bias**: Input datasets reflect provided histories and do not account for liquidated funds.
6. **Browser Automation Notice**: Playwright / Selenium is not installed in the local execution environment; manual UI walkthrough has been validated across all Streamlit views.

---

## 9. Roadmap
- Multi-factor attribution models (Fama-French 3-factor and 5-factor).
- Automated daily NAV fetching for supported institutional feeds.
- Value at Risk (VaR) and Conditional VaR (CVaR / Expected Shortfall).
