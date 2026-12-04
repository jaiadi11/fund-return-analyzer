"""Mutual Fund Return Analyzer - Finance-Grade Analytics Web Application."""

import os
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis import (
    export_dataframe_to_csv_bytes,
    export_dataframes_to_xlsx_bytes,
    run_core_analysis_pipeline,
)
from src.charts import (
    plot_correlation_heatmap,
    plot_drawdown_chart,
    plot_indexed_growth,
    plot_rolling_returns_chart,
    plot_sharpe_ranking_bar,
    plot_sharpe_vs_risk,
)
from src.comparison import compare_two_funds
from src.correlation import calculate_subset_correlation, format_correlation_matrix_for_display
from src.data_loader import compute_file_hash, inspect_file, load_raw_data
from src.database import create_db_engine, get_session, get_session_factory, init_db
from src.portfolio import (
    calculate_portfolio_analytics,
    plot_portfolio_growth_chart,
    validate_portfolio_weights,
)
from src.repository import (
    list_all_runs,
    list_saved_datasets,
    load_run_details,
    save_analysis_run,
    save_or_get_dataset,
)
from src.risk_metrics import calculate_comprehensive_summary_table
from src.rolling import calculate_multi_fund_rolling
from src.ui_theme import get_custom_css
from src.validation import suggest_return_scale, validate_returns

# 1. Page Configuration
st.set_page_config(
    page_title="Mutual Fund Return Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply CSS injection
st.markdown(get_custom_css(), unsafe_allow_html=True)

# 2. Database Initialization
@st.cache_resource
def get_db():
    engine = create_db_engine()
    init_db(engine)
    factory = get_session_factory(engine)
    return engine, factory

engine, session_factory = get_db()

# 3. Session State Management
if "active_filename" not in st.session_state:
    st.session_state.active_filename = None
if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None
if "fund_columns" not in st.session_state:
    st.session_state.fund_columns = []
if "summary_raw_df" not in st.session_state:
    st.session_state.summary_raw_df = None
if "summary_disp_df" not in st.session_state:
    st.session_state.summary_disp_df = None
if "corr_df" not in st.session_state:
    st.session_state.corr_df = None
if "overlap_df" not in st.session_state:
    st.session_state.overlap_df = None
if "annual_rf" not in st.session_state:
    st.session_state.annual_rf = 0.0
if "annual_mar" not in st.session_state:
    st.session_state.annual_mar = 0.0
if "min_obs" not in st.session_state:
    st.session_state.min_obs = 12
if "dataset_id" not in st.session_state:
    st.session_state.dataset_id = None
if "run_id" not in st.session_state:
    st.session_state.run_id = None
if "validation_result" not in st.session_state:
    st.session_state.validation_result = None
if "is_reopened_run" not in st.session_state:
    st.session_state.is_reopened_run = False
if "rolling_results" not in st.session_state:
    st.session_state.rolling_results = []
if "portfolios" not in st.session_state:
    st.session_state.portfolios = []
if "latest_portfolio_res" not in st.session_state:
    st.session_state.latest_portfolio_res = None

# Top Header Bar
header_cols = st.columns([3, 1])
with header_cols[0]:
    badge_html = ""
    if st.session_state.active_filename:
        mode_label = f"Run #{st.session_state.run_id}" if st.session_state.run_id else "Active"
        badge_html = f"<span class='active-file-badge'>{st.session_state.active_filename} ({mode_label})</span>"
    st.markdown(
        f"<h2 style='margin-bottom:0px; display:inline;'>📈 Mutual Fund Return Analyzer</h2> {badge_html}",
        unsafe_allow_html=True
    )
    st.caption("Finance-grade quantitative return analytics and risk measurement platform")

with header_cols[1]:
    if st.session_state.cleaned_df is not None:
        obs_c = len(st.session_state.cleaned_df)
        f_c = len(st.session_state.fund_columns)
        date_rng = f"{st.session_state.cleaned_df['Month'].iloc[0]} to {st.session_state.cleaned_df['Month'].iloc[-1]}"
        st.markdown(
            f"<div style='text-align:right; font-size:0.8rem; color:#94a3b8;'>"
            f"<b>{f_c}</b> Funds | <b>{obs_c}</b> Months<br>{date_rng}</div>",
            unsafe_allow_html=True
        )

st.markdown("---")

# Sidebar Navigation
sidebar = st.sidebar
sidebar.title("Navigation")
page = sidebar.radio(
    "Select Module",
    [
        "Overview",
        "Upload & Validation",
        "Fund Summary",
        "Correlation (Full & Selected)",
        "Compare Two Funds",
        "Sharpe vs. Risk",
        "Growth & Rolling Returns",
        "Drawdown & Downside Risk",
        "Portfolio Builder",
        "History",
        "Export",
    ]
)

sidebar.markdown("---")
sidebar.subheader("Parameters")
st.session_state.annual_rf = sidebar.number_input(
    "Annual Risk-Free Rate (%)",
    min_value=-50.0,
    max_value=100.0,
    value=float(st.session_state.annual_rf * 100.0),
    step=0.25,
    help="Effective annual risk-free rate used for Sharpe calculation."
) / 100.0

st.session_state.annual_mar = sidebar.number_input(
    "Minimum Acceptable Return MAR (%)",
    min_value=-50.0,
    max_value=100.0,
    value=float(st.session_state.annual_mar * 100.0),
    step=0.25,
    help="Target benchmark hurdle used for Sortino and Downside Deviation."
) / 100.0

sidebar.markdown(
    "<div style='font-size:0.75rem; color:#64748b; padding-top:20px;'>"
    "Historical analysis only.<br>Not investment advice.</div>",
    unsafe_allow_html=True
)


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================
if page == "Overview":
    st.subheader("System Overview & Analytical Framework")
    st.write(
        """
        The **Mutual Fund Return Analyzer** is a quantitative finance platform engineered for rigorous,
        deterministic risk and return analysis. It strictly complies with institutional finance conventions:
        - **Geometric compounding** for multi-period returns ($CAGR$).
        - **Bessel's correction ($\text{ddof}=1$)** for sample risk and volatility.
        - **Effective monthly discounting** for annual risk-free hurdle rates.
        - **Pairwise-complete alignment** for correlation and cross-asset co-movement.
        - **Relational audit persistence** via SQLite without recalculation upon reload.
        """
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class='kpi-card'>
                <div class='kpi-title'>Data Layer</div>
                <div class='kpi-value'>CSV / XLSX / ODS</div>
                <div class='kpi-sub'>Workbooks with auto 'SCF.2' sheet targeting</div>
            </div>
            """, unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            """
            <div class='kpi-card'>
                <div class='kpi-title'>Risk Dimensions</div>
                <div class='kpi-value'>Total & Downside</div>
                <div class='kpi-sub'>Sharpe, Sortino, Downside Deviation, Drawdown</div>
            </div>
            """, unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            """
            <div class='kpi-card'>
                <div class='kpi-title'>Portfolio Attribution</div>
                <div class='kpi-value'>w' Σ w</div>
                <div class='kpi-sub'>Risk contribution attribution & diversification benefit</div>
            </div>
            """, unsafe_allow_html=True
        )

    with st.expander("📖 Financial Methodology & Mathematical Formulations"):
        st.markdown(
            """
            - **Annualised Geometric Return**: $R_{\\text{ann}} = (\\prod_{t=1}^n (1+r_t))^{\\frac{12}{n}} - 1$
            - **Risk (Annualised Volatility)**: $\\sigma_{\\text{ann}} = \\text{sample\\_std}(r, \\text{ddof}=1) \\times \\sqrt{12}$
            - **Annualised Sharpe Ratio**: $\\text{Sharpe} = \\frac{\\sqrt{12} \\times \\text{mean}(r_t - r_{f,m})}{\\sigma_m}$ where $r_{f,m} = (1+r_{f,a})^{1/12} - 1$
            - **Downside Deviation**: $\\delta_{\\text{ann}} = \\sqrt{\\frac{1}{n}\\sum \\min(r_t - \\text{MAR}_m, 0)^2} \\times \\sqrt{12}$
            - **Sortino Ratio**: $\\text{Sortino} = \\frac{\\sqrt{12} \\times \\text{mean}(r_t - \\text{MAR}_m)}{\\delta_m}$
            - **Maximum Drawdown**: $\\min_{t} (W_t / \\max_{s \\le t} W_s - 1)$ on cumulative wealth index $W$.
            - **Risk Contribution**: $\\text{RC}_i = \\frac{w_i (\\mathbf{\\Sigma} w)_i}{w^T \\mathbf{\\Sigma} w}$
            """
        )

    if st.session_state.cleaned_df is None:
        st.info("💡 To begin, go to **Upload & Validation** in the sidebar to upload a dataset or select a sample file.")


# ==========================================
# PAGE 2: UPLOAD & VALIDATION
# ==========================================
elif page == "Upload & Validation":
    st.subheader("Data Ingestion & Integrity Validation")
    st.write("Upload a monthly returns file in **CSV (.csv)**, **Excel (.xlsx)**, or **OpenDocument (.ods)** format.")

    upload_mode = st.radio("File Source", ["Upload New File", "Use Pre-loaded Sample Data"], horizontal=True)

    file_bytes = None
    upload_filename = ""

    if upload_mode == "Upload New File":
        uploaded_file = st.file_uploader("Select file", type=["csv", "xlsx", "ods"])
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            upload_filename = uploaded_file.name
    else:
        sample_dir = Path(__file__).resolve().parent / "sample_data"
        sample_files = list(sample_dir.glob("synthetic_funds.*"))
        if sample_files:
            choice = st.selectbox("Choose sample dataset", [f.name for f in sample_files])
            chosen_path = sample_dir / choice
            with open(chosen_path, "rb") as f:
                file_bytes = f.read()
            upload_filename = choice
        else:
            st.warning("No sample files found in sample_data/.")

    if file_bytes is not None:
        try:
            file_info = inspect_file(file_bytes, upload_filename)
            fmt = file_info["format"]
            sheets = file_info["sheets"]
            default_sheet = file_info["default_sheet"]

            st.success(f"File verified: **{upload_filename}** ({fmt}) | SHA-256: `{file_info['file_hash'][:16]}...`")

            selected_sheet = None
            if sheets:
                selected_sheet = st.selectbox(
                    "Select Workbook Sheet",
                    options=sheets,
                    index=sheets.index(default_sheet) if default_sheet in sheets else 0,
                    help="Default sheet 'SCF.2' selected automatically if present."
                )

            # Load raw dataframe
            raw_df = load_raw_data(file_bytes, fmt, sheet_name=selected_sheet)
            cols = list(raw_df.columns)

            st.markdown("#### Column Mapping")
            c1, c2 = st.columns([1, 2])
            with c1:
                date_candidates = [c for c in cols if any(k in c.lower() for k in ["date", "month", "period", "time"])]
                default_date_idx = cols.index(date_candidates[0]) if date_candidates else 0
                date_col = st.selectbox("Date / Month Column", cols, index=default_date_idx)

            with c2:
                candidate_funds = [c for c in cols if c != date_col]
                fund_cols = st.multiselect("Fund Columns to Analyze", candidate_funds, default=candidate_funds)

            if not fund_cols:
                st.warning("Please select at least one fund column.")
            else:
                scale_guess = suggest_return_scale(raw_df, fund_cols)
                st.markdown("#### Return Scale Confirmation")
                is_pct_choice = st.radio(
                    f"Confirm Return Scale (Suggested: **{scale_guess.capitalize()}**):",
                    options=["Percentage points (e.g. 2.5 means 2.5%)", "Decimal fractions (e.g. 0.025 means 2.5%)"],
                    index=0 if scale_guess == "percent" else 1,
                    help="Always verify scale. Converted internally to decimals."
                )
                is_percent = (is_pct_choice == "Percentage points (e.g. 2.5 means 2.5%)")

                min_obs_val = st.number_input("Minimum History Observation Threshold", min_value=3, max_value=120, value=12)

                if st.button("🚀 Validate & Execute Analysis Run", type="primary"):
                    with st.spinner("Validating and executing quantitative models..."):
                        val_res = validate_returns(
                            raw_df,
                            date_column=date_col,
                            fund_columns=fund_cols,
                            is_percent=is_percent,
                            min_observations=min_obs_val,
                        )

                        if not val_res.is_valid:
                            st.error("Validation Failed:")
                            for err in val_res.errors:
                                st.error(f"❌ {err}")
                        else:
                            with get_session(session_factory) as session:
                                ds, is_new_ds = save_or_get_dataset(
                                    session=session,
                                    file_hash=file_info["file_hash"],
                                    filename=upload_filename,
                                    file_format=fmt,
                                    sheet_name=selected_sheet,
                                    cleaned_df=val_res.cleaned_df,
                                    fund_columns=val_res.funds,
                                )

                                raw_sum, disp_sum, c_df, o_df, run_id = run_core_analysis_pipeline(
                                    cleaned_df=val_res.cleaned_df,
                                    fund_columns=val_res.funds,
                                    annual_rf=st.session_state.annual_rf,
                                    annual_mar=st.session_state.annual_mar,
                                    min_obs=min_obs_val,
                                    session=session,
                                    dataset_id=ds.id,
                                )

                                st.session_state.active_filename = upload_filename
                                st.session_state.dataset_id = ds.id
                                st.session_state.run_id = run_id
                                st.session_state.cleaned_df = val_res.cleaned_df
                                st.session_state.fund_columns = val_res.funds
                                st.session_state.summary_raw_df = raw_sum
                                st.session_state.summary_disp_df = disp_sum
                                st.session_state.corr_df = c_df
                                st.session_state.overlap_df = o_df
                                st.session_state.validation_result = val_res
                                st.session_state.is_reopened_run = False

                            st.success(f"Analysis complete and saved as Run #{run_id}! Navigate through modules in the sidebar.")

            if st.session_state.validation_result is not None:
                vr = st.session_state.validation_result
                st.markdown("---")
                st.markdown("### Validation Status")
                st.markdown(
                    f"<span class='chip chip-pass'>✓ Valid ({vr.observation_count} months)</span> "
                    f"<span class='chip chip-pass'>Date Range: {vr.date_range[0]} to {vr.date_range[1]}</span> "
                    f"<span class='chip chip-pass'>Scale: {vr.scale_confirmed}</span>",
                    unsafe_allow_html=True
                )

                if vr.warnings:
                    st.markdown("#### Warnings & Integrity Notes")
                    for w in vr.warnings:
                        st.warning(f"⚠️ {w}")

                if vr.outliers:
                    with st.expander(f"⚠️ Outliers Flagged for Review ({len(vr.outliers)})"):
                        st.dataframe(pd.DataFrame(vr.outliers), use_container_width=True)

        except Exception as e:
            st.error(f"Error parsing file: {e}")


# ==========================================
# PAGE 3: FUND SUMMARY
# ==========================================
elif page == "Fund Summary":
    st.subheader("Comprehensive Fund Performance & Risk Summary Table")
    if st.session_state.cleaned_df is None:
        st.info("No active dataset. Go to **Upload & Validation** to load one.")
    else:
        disp_df = st.session_state.summary_disp_df
        raw_df = st.session_state.summary_raw_df

        best_fund = raw_df["Annualised Return"].idxmax() if "Annualised Return" in raw_df.columns else "N/A"
        lowest_risk = raw_df["Risk"].idxmin() if "Risk" in raw_df.columns else "N/A"
        best_sharpe = raw_df["Sharpe Ratio"].dropna().idxmax() if "Sharpe Ratio" in raw_df.columns and len(raw_df["Sharpe Ratio"].dropna()) > 0 else "N/A"

        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown(
                f"""
                <div class='kpi-card'>
                    <div class='kpi-title'>Highest Annualised Return</div>
                    <div class='kpi-value'>{raw_df.loc[best_fund, 'Annualised Return']*100:.2f}%</div>
                    <div class='kpi-sub'>{best_fund}</div>
                </div>
                """, unsafe_allow_html=True
            )
        with k2:
            st.markdown(
                f"""
                <div class='kpi-card'>
                    <div class='kpi-title'>Lowest Volatility (Risk)</div>
                    <div class='kpi-value'>{raw_df.loc[lowest_risk, 'Risk']*100:.2f}%</div>
                    <div class='kpi-sub'>{lowest_risk}</div>
                </div>
                """, unsafe_allow_html=True
            )
        with k3:
            s_disp = f"{raw_df.loc[best_sharpe, 'Sharpe Ratio']:.2f}" if best_sharpe != "N/A" else "N/A"
            st.markdown(
                f"""
                <div class='kpi-card'>
                    <div class='kpi-title'>Highest Sharpe Ratio</div>
                    <div class='kpi-value'>{s_disp}</div>
                    <div class='kpi-sub'>{best_sharpe} (Rf = {st.session_state.annual_rf*100:.2f}%)</div>
                </div>
                """, unsafe_allow_html=True
            )

        st.caption(f"Units: Returns and Risk in % p.a. | Sharpe and Sortino (Rf = {st.session_state.annual_rf*100:.2f}%, MAR = {st.session_state.annual_mar*100:.2f}%)")
        st.dataframe(disp_df, use_container_width=True)

        csv_bytes = export_dataframe_to_csv_bytes(disp_df)
        st.download_button(
            "📥 Download Summary Table (CSV)",
            data=csv_bytes,
            file_name="comprehensive_fund_summary.csv",
            mime="text/csv",
        )


# ==========================================
# PAGE 4: CORRELATION
# ==========================================
elif page == "Correlation (Full & Selected)":
    st.subheader("Correlation Analysis & Inter-Fund Co-Movement")
    if st.session_state.cleaned_df is None:
        st.info("No active dataset. Go to **Upload & Validation** to load one.")
    else:
        tab1, tab2 = st.tabs(["Full N×N Correlation Matrix", "Selected Fund Subset Matrix"])

        with tab1:
            st.markdown("#### Full N×N Pearson Correlation Table & Overlap")
            st.plotly_chart(
                plot_correlation_heatmap(st.session_state.corr_df, st.session_state.overlap_df),
                use_container_width=True
            )
            st.markdown("##### Annotated Correlation Matrix")
            st.dataframe(format_correlation_matrix_for_display(st.session_state.corr_df), use_container_width=True)
            st.markdown("##### Pairwise Monthly Overlap Count")
            st.dataframe(st.session_state.overlap_df, use_container_width=True)

        with tab2:
            st.markdown("#### Selected Fund Subset Matrix")
            sub_funds = st.multiselect(
                "Select 2 or more funds for subset matrix",
                options=st.session_state.fund_columns,
                default=st.session_state.fund_columns[:min(3, len(st.session_state.fund_columns))]
            )
            if len(sub_funds) < 2:
                st.warning("Please select at least 2 funds.")
            else:
                sub_corr, sub_over = calculate_subset_correlation(st.session_state.cleaned_df, sub_funds)
                st.plotly_chart(plot_correlation_heatmap(sub_corr, sub_over), use_container_width=True)
                st.markdown("##### Subset Correlation Table (Formatted)")
                st.dataframe(format_correlation_matrix_for_display(sub_corr), use_container_width=True)


# ==========================================
# PAGE 5: COMPARE TWO FUNDS
# ==========================================
elif page == "Compare Two Funds":
    st.subheader("Head-to-Head Two-Fund Evaluation")
    if st.session_state.cleaned_df is None:
        st.info("No active dataset. Go to **Upload & Validation** to load one.")
    elif len(st.session_state.fund_columns) < 2:
        st.warning("At least 2 funds are required for head-to-head comparison.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            fund_a = st.selectbox("Fund A", st.session_state.fund_columns, index=0)
        with c2:
            default_b_idx = 1 if len(st.session_state.fund_columns) > 1 else 0
            fund_b = st.selectbox("Fund B", st.session_state.fund_columns, index=default_b_idx)

        if fund_a == fund_b:
            st.warning("Please choose two distinct funds to compare.")
        else:
            comp_res = compare_two_funds(
                st.session_state.cleaned_df,
                fund_a,
                fund_b,
                annual_rf=st.session_state.annual_rf
            )

            st.markdown("#### Side-by-Side Comparison Matrix")
            st.dataframe(comp_res.comparison_table, use_container_width=True)

            st.markdown("#### Indexed Growth Comparison")
            st.plotly_chart(
                plot_indexed_growth(st.session_state.cleaned_df, [fund_a, fund_b]),
                use_container_width=True
            )

            st.markdown("#### Objective Comparative Narrative")
            st.markdown(comp_res.summary_narrative)


# ==========================================
# PAGE 6: SHARPE VS. RISK
# ==========================================
elif page == "Sharpe vs. Risk":
    st.subheader("Risk-Efficiency Profile: Sharpe Ratio vs. Volatility")
    if st.session_state.cleaned_df is None:
        st.info("No active dataset. Go to **Upload & Validation** to load one.")
    else:
        selected_for_plot = st.multiselect(
            "Select Funds to Plot",
            options=st.session_state.fund_columns,
            default=st.session_state.fund_columns
        )
        if selected_for_plot:
            date_range_str = f"{st.session_state.cleaned_df['Month'].iloc[0]} to {st.session_state.cleaned_df['Month'].iloc[-1]}"
            st.plotly_chart(
                plot_sharpe_vs_risk(
                    st.session_state.summary_raw_df,
                    selected_for_plot,
                    annual_rf=st.session_state.annual_rf,
                    date_range_str=date_range_str
                ),
                use_container_width=True
            )

            st.markdown("#### Sharpe Ratio Ranking")
            st.plotly_chart(
                plot_sharpe_ranking_bar(
                    st.session_state.summary_raw_df,
                    selected_for_plot,
                    annual_rf=st.session_state.annual_rf
                ),
                use_container_width=True
            )


# ==========================================
# PAGE 7: GROWTH & ROLLING RETURNS
# ==========================================
elif page == "Growth & Rolling Returns":
    st.subheader("Compounded Wealth & Rolling Return Dynamics")
    if st.session_state.cleaned_df is None:
        st.info("No active dataset. Go to **Upload & Validation** to load one.")
    else:
        tab_growth, tab_rolling = st.tabs(["Indexed Growth Illustration", "Rolling Returns Engine"])

        with tab_growth:
            g_col1, g_col2 = st.columns(2)
            with g_col1:
                initial_cap = st.number_input("Hypothetical Initial Capital", value=10000.0, step=1000.0)
            with g_col2:
                curr_sym = st.selectbox("Currency Symbol", ["₹", "$", "€", "£"], index=0)

            growth_funds = st.multiselect(
                "Funds for Growth Chart",
                options=st.session_state.fund_columns,
                default=st.session_state.fund_columns
            )
            if growth_funds:
                st.plotly_chart(
                    plot_indexed_growth(
                        st.session_state.cleaned_df,
                        growth_funds,
                        initial_amount=initial_cap,
                        currency_symbol=curr_sym
                    ),
                    use_container_width=True
                )

        with tab_rolling:
            st.markdown("#### Multi-Window Rolling Annualised Geometric Returns")
            r_c1, r_c2 = st.columns([1, 2])
            with r_c1:
                window_choice = st.selectbox(
                    "Rolling Window (Months)",
                    options=[3, 6, 12, 36, "Custom"],
                    index=2
                )
                if window_choice == "Custom":
                    chosen_window = st.number_input("Custom Window Length (Months)", min_value=1, max_value=240, value=12)
                else:
                    chosen_window = int(window_choice)

            with r_c2:
                r_funds = st.multiselect(
                    "Funds for Rolling Analysis",
                    options=st.session_state.fund_columns,
                    default=st.session_state.fund_columns
                )

            if r_funds:
                roll_series_df, roll_stats_df, roll_err = calculate_multi_fund_rolling(
                    st.session_state.cleaned_df,
                    fund_columns=r_funds,
                    window=chosen_window
                )

                if roll_err:
                    st.warning(f"⚠️ {roll_err}")

                if not roll_series_df.empty:
                    st.plotly_chart(
                        plot_rolling_returns_chart(roll_series_df, r_funds, window_months=chosen_window),
                        use_container_width=True
                    )
                    st.markdown("##### Rolling Returns Distribution Metrics")
                    clean_display_stats = roll_stats_df[[
                        "Latest Rolling Return",
                        "Minimum Rolling Return",
                        "Maximum Rolling Return",
                        "Average Rolling Return",
                    ]]
                    st.dataframe(clean_display_stats, use_container_width=True)


# ==========================================
# PAGE 8: DRAWDOWN & DOWNSIDE RISK
# ==========================================
elif page == "Drawdown & Downside Risk":
    st.subheader("Drawdown Profiles & Capital Preservation")
    if st.session_state.cleaned_df is None:
        st.info("No active dataset. Go to **Upload & Validation** to load one.")
    else:
        tab_dd_chart, tab_downside_table = st.tabs(["Underwater Drawdown Chart", "Downside Risk & Drawdown Table"])

        with tab_dd_chart:
            dd_funds = st.multiselect(
                "Select Funds for Underwater Chart",
                options=st.session_state.fund_columns,
                default=st.session_state.fund_columns[:min(4, len(st.session_state.fund_columns))]
            )
            if dd_funds:
                st.plotly_chart(
                    plot_drawdown_chart(st.session_state.cleaned_df, dd_funds),
                    use_container_width=True
                )

        with tab_downside_table:
            st.markdown("#### Downside Risk & Historical Drawdown Metrics")
            raw_s = st.session_state.summary_raw_df
            dd_cols = ["Sortino Ratio", "Sortino Status", "Downside Deviation", "Max Drawdown", "MDD Peak Date", "MDD Trough Date"]
            existing_dd_cols = [c for c in dd_cols if c in raw_s.columns]
            
            # Format nicely
            table_records = []
            for fund in raw_s.index:
                row = raw_s.loc[fund]
                s_ratio = f"{row['Sortino Ratio']:.2f}" if pd.notna(row.get("Sortino Ratio")) else str(row.get("Sortino Status", "N/A"))
                downside = f"{row['Downside Deviation']*100:.2f}%" if pd.notna(row.get("Downside Deviation")) else "N/A"
                mdd = f"{row['Max Drawdown']*100:.2f}%" if pd.notna(row.get("Max Drawdown")) else "N/A"
                peak = str(row.get("MDD Peak Date", "N/A"))
                trough = str(row.get("MDD Trough Date", "N/A"))
                table_records.append({
                    "Fund": fund,
                    "Sortino Ratio": s_ratio,
                    "Downside Deviation": downside,
                    "Maximum Drawdown": mdd,
                    "Peak Month": peak,
                    "Trough Month": trough,
                })
            st.dataframe(pd.DataFrame(table_records).set_index("Fund"), use_container_width=True)


# ==========================================
# PAGE 9: PORTFOLIO BUILDER
# ==========================================
elif page == "Portfolio Builder":
    st.subheader("Multi-Asset Portfolio Construction & Risk Attribution")
    if st.session_state.cleaned_df is None:
        st.info("No active dataset. Go to **Upload & Validation** to load one.")
    elif len(st.session_state.fund_columns) < 2:
        st.warning("Portfolio modeling requires at least 2 funds.")
    else:
        st.write("Construct a customized multi-asset portfolio with constant monthly rebalancing.")

        port_name = st.text_input("Portfolio Name", value="My Optimized Portfolio")

        # Select constituent funds
        chosen_portfolio_funds = st.multiselect(
            "Select Portfolio Constituents",
            options=st.session_state.fund_columns,
            default=st.session_state.fund_columns[:min(4, len(st.session_state.fund_columns))]
        )

        if not chosen_portfolio_funds:
            st.warning("Please select at least one constituent fund.")
        else:
            k = len(chosen_portfolio_funds)
            st.markdown("#### Allocation Weights (Must sum to 100%)")

            # Equal Weight Trigger
            eq_btn = st.button("⚖️ Set Equal Weights", help="Distribute 100% allocation equally among selected funds.")
            
            weight_inputs: Dict[str, float] = {}
            w_cols = st.columns(min(k, 4))
            for idx, fund in enumerate(chosen_portfolio_funds):
                col = w_cols[idx % min(k, 4)]
                default_w = round(100.0 / k, 2) if eq_btn else round(100.0 / k, 2)
                weight_val = col.number_input(
                    f"Weight for {fund} (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(default_w),
                    step=1.0,
                    key=f"weight_{fund}"
                )
                weight_inputs[fund] = weight_val / 100.0

            total_weight_pct = sum(weight_inputs.values()) * 100.0
            is_valid_w, w_err = validate_portfolio_weights(weight_inputs)

            if not is_valid_w:
                st.error(f"❌ {w_err} Total weight entered: **{total_weight_pct:.2f}%**")
            else:
                st.success(f"✓ Valid Allocation: **100.0%** across {k} funds.")

                try:
                    port_res = calculate_portfolio_analytics(
                        st.session_state.cleaned_df,
                        weights=weight_inputs,
                        portfolio_name=port_name,
                        annual_rf=st.session_state.annual_rf,
                        annual_mar=st.session_state.annual_mar,
                    )
                    st.session_state.latest_portfolio_res = port_res

                    # Top KPI Cards
                    pk1, pk2, pk3, pk4, pk5 = st.columns(5)
                    with pk1:
                        st.markdown(
                            f"""
                            <div class='kpi-card'>
                                <div class='kpi-title'>Annualised Return</div>
                                <div class='kpi-value'>{port_res.annualized_return*100:.2f}%</div>
                                <div class='kpi-sub'>CAGR</div>
                            </div>
                            """, unsafe_allow_html=True
                        )
                    with pk2:
                        st.markdown(
                            f"""
                            <div class='kpi-card'>
                                <div class='kpi-title'>Volatility (Risk)</div>
                                <div class='kpi-value'>{port_res.annualized_volatility*100:.2f}%</div>
                                <div class='kpi-sub'>Ann. Std Dev</div>
                            </div>
                            """, unsafe_allow_html=True
                        )
                    with pk3:
                        s_str = f"{port_res.sharpe_ratio:.2f}" if port_res.sharpe_ratio is not None else port_res.sharpe_status
                        st.markdown(
                            f"""
                            <div class='kpi-card'>
                                <div class='kpi-title'>Sharpe Ratio</div>
                                <div class='kpi-value'>{s_str}</div>
                                <div class='kpi-sub'>Rf = {st.session_state.annual_rf*100:.2f}%</div>
                            </div>
                            """, unsafe_allow_html=True
                        )
                    with pk4:
                        sort_str = f"{port_res.sortino_ratio:.2f}" if port_res.sortino_ratio is not None else port_res.sortino_status
                        st.markdown(
                            f"""
                            <div class='kpi-card'>
                                <div class='kpi-title'>Sortino Ratio</div>
                                <div class='kpi-value'>{sort_str}</div>
                                <div class='kpi-sub'>MAR = {st.session_state.annual_mar*100:.2f}%</div>
                            </div>
                            """, unsafe_allow_html=True
                        )
                    with pk5:
                        mdd_str = f"{port_res.max_drawdown*100:.2f}%" if port_res.max_drawdown is not None else "N/A"
                        st.markdown(
                            f"""
                            <div class='kpi-card'>
                                <div class='kpi-title'>Max Drawdown</div>
                                <div class='kpi-value'>{mdd_str}</div>
                                <div class='kpi-sub'>{port_res.mdd_peak_date} → {port_res.mdd_trough_date}</div>
                            </div>
                            """, unsafe_allow_html=True
                        )

                    st.markdown("#### Portfolio vs Constituents Growth Trajectory")
                    st.plotly_chart(
                        plot_portfolio_growth_chart(st.session_state.cleaned_df, port_res),
                        use_container_width=True
                    )

                    st.markdown("#### Diversification & Risk Attribution Analysis")
                    div_c1, div_c2 = st.columns(2)
                    with div_c1:
                        st.markdown(
                            f"""
                            <div class='kpi-card'>
                                <div class='kpi-title'>Weighted Constituent Volatility</div>
                                <div class='kpi-value'>{port_res.weighted_constituent_volatility*100:.2f}%</div>
                                <div class='kpi-sub'>Weighted sum of individual vols</div>
                            </div>
                            """, unsafe_allow_html=True
                        )
                    with div_c2:
                        st.markdown(
                            f"""
                            <div class='kpi-card'>
                                <div class='kpi-title'>Diversification Benefit</div>
                                <div class='kpi-value'>{port_res.diversification_benefit*100:.2f}%</div>
                                <div class='kpi-sub'>Volatility reduction from non-perfect correlation</div>
                            </div>
                            """, unsafe_allow_html=True
                        )

                    # Risk Contribution Table
                    st.markdown("##### Individual Fund Risk Contributions ($w_i \\Sigma w_i / w^T \\Sigma w$)")
                    rc_rows = []
                    for fund in chosen_portfolio_funds:
                        rc_pct = port_res.risk_contributions.get(fund, 0.0) * 100.0
                        w_pct = weight_inputs[fund] * 100.0
                        rc_rows.append({
                            "Fund": fund,
                            "Weight (%)": f"{w_pct:.2f}%",
                            "Risk Contribution (%)": f"{rc_pct:.2f}%",
                            "_rc_num": rc_pct,
                        })
                    st.dataframe(pd.DataFrame(rc_rows).set_index("Fund")[["Weight (%)", "Risk Contribution (%)"]], use_container_width=True)

                    # Save Portfolio to Database Button
                    if st.session_state.run_id and st.button("💾 Save Portfolio to Current Run", type="primary"):
                        with get_session(session_factory) as session:
                            port_payload = {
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
                                    {
                                        "fund_name": f,
                                        "weight": weight_inputs[f],
                                        "risk_contribution": port_res.risk_contributions.get(f),
                                    }
                                    for f in chosen_portfolio_funds
                                ]
                            }
                            # Update run with portfolio
                            save_analysis_run(
                                session=session,
                                dataset_id=st.session_state.dataset_id,
                                risk_free_rate=st.session_state.annual_rf,
                                mar=st.session_state.annual_mar,
                                min_observations=st.session_state.min_obs,
                                summary_raw_df=st.session_state.summary_raw_df,
                                corr_df=st.session_state.corr_df,
                                overlap_df=st.session_state.overlap_df,
                                portfolios=[port_payload]
                            )
                        st.success(f"Portfolio '{port_name}' saved to SQL under active dataset!")

                except Exception as e:
                    st.error(f"Error computing portfolio analytics: {e}")


# ==========================================
# PAGE 10: HISTORY
# ==========================================
elif page == "History":
    st.subheader("Audit History: Saved Datasets & Analysis Runs")
    with get_session(session_factory) as session:
        all_runs = list_all_runs(session)
        if not all_runs:
            st.info("No saved runs in SQLite database yet.")
        else:
            st.write(f"Total saved analytical runs: **{len(all_runs)}**")

            history_rows = []
            for run_obj, ds_obj in all_runs:
                history_rows.append({
                    "Run ID": run_obj.id,
                    "Dataset ID": ds_obj.id,
                    "Filename": ds_obj.filename,
                    "Format": ds_obj.file_format,
                    "Sheet": ds_obj.sheet_name or "N/A",
                    "Observations": ds_obj.observation_count,
                    "Funds": ds_obj.fund_count,
                    "Period": f"{ds_obj.start_date} to {ds_obj.end_date}",
                    "Risk-Free Rate": f"{run_obj.risk_free_rate*100:.2f}%",
                    "Saved At (UTC)": str(run_obj.created_at)[:19],
                })

            hist_df = pd.DataFrame(history_rows)
            st.dataframe(hist_df, use_container_width=True)

            st.markdown("#### Reopen Saved Run (Without Recalculating)")
            selected_run_id = st.selectbox(
                "Choose Run ID to Reopen",
                options=[r["Run ID"] for r in history_rows]
            )

            if st.button("📂 Load Stored Run", type="primary"):
                details = load_run_details(session, selected_run_id)
                st.session_state.active_filename = details["dataset"].filename
                st.session_state.dataset_id = details["dataset"].id
                st.session_state.run_id = details["run"].id
                st.session_state.cleaned_df = details["cleaned_df"]
                st.session_state.fund_columns = list(details["summary_raw_df"].index)
                st.session_state.summary_raw_df = details["summary_raw_df"]
                st.session_state.summary_disp_df = details["summary_disp_df"]
                st.session_state.corr_df = details["corr_df"]
                st.session_state.overlap_df = details["overlap_df"]
                st.session_state.annual_rf = details["run"].risk_free_rate
                st.session_state.annual_mar = details["run"].mar
                st.session_state.is_reopened_run = True
                st.session_state.rolling_results = details["rolling_results"]
                st.session_state.portfolios = details["portfolios"]
                st.success(f"Run #{selected_run_id} loaded successfully from SQLite without recalculation! Access modules from sidebar.")


# ==========================================
# PAGE 11: EXPORT
# ==========================================
elif page == "Export":
    st.subheader("Data & Report Export")
    if st.session_state.cleaned_df is None:
        st.info("No active dataset to export.")
    else:
        st.write("Export verified tables in institutional CSV or multi-sheet Excel (.xlsx) formats.")

        sheets_export = {
            "Fund Summary": st.session_state.summary_disp_df,
            "Correlation Matrix": format_correlation_matrix_for_display(st.session_state.corr_df),
            "Pairwise Overlap": st.session_state.overlap_df,
            "Cleaned Monthly Returns": st.session_state.cleaned_df,
        }

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("##### Multi-Sheet Excel Workbook (.xlsx)")
            xlsx_bytes = export_dataframes_to_xlsx_bytes(sheets_export)
            st.download_button(
                "📥 Download Complete Workbook (XLSX)",
                data=xlsx_bytes,
                file_name=f"{st.session_state.active_filename or 'analytics'}_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        with col2:
            st.markdown("##### Fund Summary CSV")
            csv_sum = export_dataframe_to_csv_bytes(st.session_state.summary_disp_df)
            st.download_button(
                "📥 Download Fund Summary (CSV)",
                data=csv_sum,
                file_name=f"{st.session_state.active_filename or 'analytics'}_summary.csv",
                mime="text/csv",
            )

# Institutional Footer
st.markdown(
    """
    <div class='institutional-footer'>
        Historical analysis only. Not investment advice. Past performance does not guarantee future results.
    </div>
    """,
    unsafe_allow_html=True
)
