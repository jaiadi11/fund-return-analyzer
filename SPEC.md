# SPEC.md: Mutual Fund Return Analyzer

# ROLE
You are a senior Python engineer and quantitative-finance developer working autonomously. Build the "Mutual Fund Return Analyzer" from scratch: a professional, finance-grade analytics web app. Work independently, verify every claim by running code, and never report something as done unless you executed it and saw it pass.

# GROUND RULES
- Start a brand-new project in a new folder `mutual-fund-return-analyzer/`. Ignore any existing repositories or earlier work. Do not use GitHub, any remote, or credentials.
- Use local Git only: `git init`, one commit per passing stage, no pushing.
- If `funds_data.ods` (sheet `SCF.2`) is available, use it only as a private integration test. Never modify it or copy it into committed files. If unavailable, use synthetic data and say so.
- Historical analytics only. Not investment advice. No live market APIs, no prediction, no recommendations.

# STACK
Python, Pandas, NumPy, Streamlit, Plotly, SQLite, SQLAlchemy, pytest, openpyxl, odfpy. Record the Python version in the README and pin tested dependency versions in `requirements.txt`.

# INPUT FORMATS
- Import **CSV (.csv), Excel (.xlsx) and OpenDocument (.ods)**. Use `pandas` with `openpyxl` for xlsx and `odfpy` (`engine="odf"`) for ods. Test all three.
- For workbooks the user picks the sheet (default to `SCF.2` if present). For all files the user picks the date column and the fund columns.
- Expected shape: one row per month, one date column, one column per fund, monthly returns (not prices or NAV). Summary-metric columns must not be mistaken for returns.
- Provide synthetic sample data in all three formats in `sample_data/`, with known answers for testing.

# FEATURES (ALL REQUIRED). Build in this order; features 1-7 first, then 8-11.
1. **Import** a CSV, Excel or ODS file of monthly fund returns, with validation (see Data Rules).
2. **Fund summary table**: one row per fund (fund name as row label), columns **Annualised Return**, **Sharpe Ratio**, **Volatility (labelled "Risk")**, plus Observations and Period. Sortable, formatted (percent to 2 dp, Sharpe to 2 dp), "N/A" with a reason when undefined. Later (feature 10) this table gains Sortino, Downside Deviation and Max Drawdown columns.
3. **N×N correlation table** for all funds, with heatmap and overlap count per pair.
4. **Correlation between selected funds**: the user selects 2 or more funds and gets the smaller matrix, clearly labelled as the subset matrix.
5. **All-out comparison of two selected funds** (head-to-head page): side-by-side annualised return, risk, Sharpe, observations, best and worst month, maximum drawdown, positive-month percentage; the differences; their correlation and overlap count; an indexed growth chart of both; and a plain-language, non-advisory summary of how they differ. Never recommend which to buy.
6. **Store everything against the source file in SQL for later viewing**: filename, file hash, sheet, format, import timestamp, cleaned monthly returns, settings, fund metrics, full correlation matrix, comparisons, rolling-return settings and portfolios. A History page lists saved files and runs and reopens any run showing stored tables and charts **without recalculating**. Uploading the same file again (same hash) links to the existing dataset and creates a new run. It never silently overwrites.
7. **Sharpe-versus-risk chart for selected funds**: interactive Plotly scatter, x = Risk (annualised volatility), y = Sharpe, labelled points, labelled axes and units, median-line quadrant guide, risk-free rate shown. Companion bar chart ranking selected funds by Sharpe.
8. **Indexed growth chart** for any selection of funds: value of a hypothetical ₹10,000 (initial amount and currency symbol configurable) with unified hover, labelled as an illustration excluding fees, taxes and cash flows.
9. **Rolling returns**: for selected funds, rolling annualised geometric return over a user-chosen window (3, 6, 12, 36 months or custom). Line chart plus a table of latest, min, max and average rolling return. Windows longer than the available history show a clear message.
10. **Advanced risk metrics** for every fund: Sortino ratio, downside deviation, maximum drawdown (with peak and trough dates). Added to the summary table and shown in the head-to-head page. Include a drawdown (underwater) chart for selected funds.
11. **Portfolio analytics**: the user picks funds and enters weights (percent, must sum to 100%, with validation and an "equal weight" button). Output portfolio annualised return, volatility, Sharpe, Sortino, max drawdown, a portfolio-vs-constituents growth chart, and a diversification panel (weighted-average fund volatility vs portfolio volatility, and each fund's contribution to portfolio risk). Portfolio results are saved to SQL with the run.

# DATA RULES
- Parse dates consistently, report invalid ones. Flag duplicate months; never silently keep one.
- The user explicitly confirms percent (2.5 = 2.5%) or decimal (0.025 = 2.5%). Suggest a guess, never decide silently. Normalise internally to decimals.
- Report missing and non-numeric cells; never convert blanks to zero. Align by month for correlations (pairwise-complete) and show overlap counts. Portfolios use only months where every selected fund has data; state the month count.
- Warn on short histories (default minimum 12 observations, configurable).
- Zero volatility means Sharpe is undefined, and zero downside deviation means Sortino is undefined: show "N/A" with a reason, never 0. Constant series have undefined correlation: show N/A.
- Flag outliers for review; never auto-delete valid market moves.

# FINANCIAL METHODOLOGY (write to docs/methodology.md; never change silently)
- Annualised geometric return: `R_ann = (Π(1+r_t))^(12/n) − 1`
- Risk (annualised volatility): `sample_std(r, ddof=1) × √12`
- Sharpe: `[12 × mean(r_t − rf_m)] / [√12 × sample_std(r_t)]`, with `rf_m = (1+rf_a)^(1/12) − 1` for a user-entered effective annual rate (default 0%, editable). Always display the risk-free rate next to Sharpe and Sortino values.
- Downside deviation (monthly): `sqrt(mean(min(r_t − MAR_m, 0)²))` over all n observations, with MAR = rf_m by default (configurable). Annualised by × √12.
- Sortino: `[12 × mean(r_t − MAR_m)] / [√12 × downside_deviation_monthly]`.
- Maximum drawdown: minimum of `W_t / max(W_s, s ≤ t) − 1` on the wealth index W, with peak and trough dates.
- Rolling return: for window w, geometric annualised return over each trailing w-month window `(Π(1+r))^(12/w) − 1`.
- Portfolio: constant weights, monthly rebalanced (state this convention), `r_p,t = Σ w_i r_i,t`. Then apply the same metric formulas to `r_p`. Cross-check portfolio volatility against `sqrt(w' Σ w) × √12` in tests. Risk contribution of fund i = `w_i × (Σw)_i / (w'Σw)`.
- Pearson correlation on month-aligned returns, symmetric, diagonal 1 for valid series.
- Indexed growth = `initial_amount × Π(1+r)`.
- Record units, ddof, risk-free rate, MAR, missing-data policy, minimum observations, weights and calculation version with every run.

# PROJECT STRUCTURE
```
mutual-fund-return-analyzer/
├── app.py  requirements.txt  README.md  .gitignore  .env.example
├── .streamlit/config.toml
├── src/ __init__.py data_loader.py validation.py metrics.py risk_metrics.py
│        correlation.py comparison.py rolling.py portfolio.py charts.py
│        database.py schema.py repository.py analysis.py ui_theme.py
├── tests/ test_data_loader.py test_validation.py test_metrics.py
│          test_risk_metrics.py test_correlation.py test_comparison.py
│          test_rolling.py test_portfolio.py test_database.py test_analysis.py
├── sample_data/
└── docs/ methodology.md database-design.md screenshots/
```
Calculation logic lives in `src/`, independent of Streamlit. `app.py` only wires tested functions together and never re-implements formulas.

# DATABASE (SQLite + SQLAlchemy)
Tables: `datasets` (filename, file hash, sheet, format, timestamp, date range, counts), `funds`, `monthly_returns` (unique on dataset/fund/month, decimal), `analysis_runs` (dataset_id, risk-free rate, MAR, conventions, missing-data policy, calculation version, timestamp), `fund_metrics` (including Sortino, downside deviation, max drawdown), `correlations` (each unordered pair once, with overlap count), `comparisons` (run_id, fund A, fund B, stored results), `rolling_results` (run_id, fund, window, series), `portfolios` (run_id, name, metrics), `portfolio_weights` (portfolio_id, fund_id, weight). Use primary/foreign keys and transactions (no partial results on failure). Keep dataset IDs separate from run IDs. Database path comes from an environment variable with a safe default; the file is git-ignored.

# UI / UX: PROFESSIONAL FINANCE-GRADE DESIGN
Institutional analytics look, not a default Streamlit demo.
- Theme via `.streamlit/config.toml` plus injected CSS in `src/ui_theme.py`: deep navy/slate dark theme, slate cards, one restrained teal or emerald accent, green/red only for positive/negative values, amber for warnings, clean sans-serif with tabular numerals, high contrast.
- Sidebar pages: Overview, Upload & Validation, Fund Summary, Correlation (full and selected), Compare Two Funds, Sharpe vs Risk, Growth & Rolling Returns, Drawdown & Downside Risk, Portfolio Builder, History, Export. Header bar with app name and an active-file badge.
- KPI cards, status chips (pass/warn/error), expandable methodology panels, one shared Plotly template. Every chart has labelled axes, units, date range and an assumptions footnote. Diverging correlation heatmap (−1 to +1, centred at 0, annotated, N/A cells greyed).
- Show units and date range beside every output. Show validation warnings before analysis. Footer on every page: "Historical analysis only. Not investment advice."
- Capture screenshots of each page into `docs/screenshots/` if Playwright or similar is available; otherwise say so honestly.
- Export CSV and XLSX for the summary table, full and selected correlation matrices, the two-fund comparison, rolling returns and portfolio results.

# STAGES (each ends with working output, passing tests, updated docs and a local commit)
0. Skeleton and environment
1. CSV/XLSX/ODS import and validation
2. Fund summary metrics (feature 2)
3. Correlation: full and selected (features 3-4)
4. Two-fund comparison engine (feature 5)
5. SQL persistence for the core data (feature 6)
6. Charts including Sharpe vs Risk and indexed growth (features 7-8)
7. Streamlit dashboard for features 1-8, History page, exports
   **Checkpoint: features 1-8 fully working and committed, tagged `v0.9`**
8. Rolling returns (feature 9)
9. Sortino, downside deviation, drawdown (feature 10)
10. Portfolio analytics (feature 11)
11. Extend SQL persistence and History for features 9-11, and extend the dashboard with the new pages
12. Hardening (fresh `.venv` test, pinned dependencies, README and docs, screenshots)

Write tests alongside each stage using synthetic data with hand-verifiable answers. Never carry a failing stage forward.

Commit messages: `chore: initialize project structure`, `feat: import and validate monthly returns`, `feat: fund summary metrics`, `feat: correlation matrices`, `feat: two-fund comparison`, `feat: sql persistence`, `feat: financial charts`, `feat: dashboard and history`, `feat: rolling returns`, `feat: sortino and drawdown`, `feat: portfolio analytics`, `feat: persist advanced results`, `release: v1.0`.

Stage specific files with `git add <paths>`, never `git add .` blindly. `.gitignore` must cover `__pycache__/`, `*.py[cod]`, `.venv/`, `.pytest_cache/`, `.env`, `.env.*`, `!.env.example`, `*.db`, `*.sqlite`, `*.sqlite3`, `reports/*`, `.DS_Store`, and `funds_data.ods`.

# MINIMUM TESTS
- Import: valid CSV, XLSX and ODS; invalid date; duplicate month; blank/non-numeric cell; percent/decimal conversion; multi-sheet selection.
- Metrics: known compounded return, zero-return series, negative series, too few observations, zero volatility; summary table columns and row labels correct.
- Risk metrics: hand-computed Sortino and downside deviation, known drawdown with peak and trough dates, series with no losses (Sortino N/A).
- Correlation: symmetry, diagonal, perfect +1/−1, subset size 2/3/all, date mismatch, constant series.
- Comparison: two-fund metrics and differences match hand calculations; correlation and overlap match the matrix.
- Rolling: known window values, window longer than history, window equal to full history matches the annualised return.
- Portfolio: weights must sum to 100%, single fund at 100% equals that fund's metrics, two-fund portfolio matches hand calculation and the `sqrt(w'Σw)` cross-check, risk contributions sum to 100%, missing-month handling.
- Database: schema creation, save/retrieve, file linked to its runs, same file uploaded twice gives one dataset and two runs, reconstruction of matrices, comparisons, rolling results and portfolios, persistence after closing and reopening the engine.
- End-to-end: upload → validate → summary → full matrix → subset → compare two funds → Sharpe-vs-risk chart → growth → rolling → drawdown → portfolio → save → restart → retrieve.
- Reproducibility: same inputs and settings give the same results within tolerance.

# README (must include)
Problem statement; all 11 features; screenshots; architecture diagram; stack and structure; accepted input formats; formulas and assumptions; install and launch commands (`python -m venv .venv`, install, `python -m pytest`, `streamlit run app.py`); example workflow; DB schema; ACTUAL test results; limitations (fees/taxes excluded, correlations change over time, survivorship bias, constant-weight portfolio assumption); roadmap. Do not claim anything not implemented and tested.

# DEFINITION OF DONE
All 11 features work from upload to retrieval; calculations match independently verified examples; stored runs reopen after restart without recalculation; charts are labelled and tied to the active data; README setup works in a clean environment; no secrets or private data in the project folder; the demo flow has been run end to end.

# HOW TO REPORT
Work through the stages without waiting for approval unless you hit a real blocker. If time or budget runs short, stop at a clean, tested commit rather than leaving a half-built stage, and say exactly which features are done. At the end, report what was built, paste real test output, list anything not done or unverified, and give the project folder path and the run commands.
