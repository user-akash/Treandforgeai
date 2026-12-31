"""TrendForge AI — Technical Data Analyst Workbench (Streamlit UI)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Ensure src/ is importable regardless of launch cwd
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

load_dotenv(ROOT_DIR / ".env")

from trendforge.analyst_charts import (
    plot_distribution_and_box,
    plot_pivot_heatmap,
    plot_sql_auto_chart,
)
from trendforge.analyst_studio import (
    build_pandas_templates,
    build_pivot_table,
    build_sql_templates,
    describe_schema_for_llm,
    generate_pandas_with_llm,
    generate_sql_with_llm,
    run_safe_pandas_code,
    run_sql_query,
    sanitize_table_name,
)
from trendforge.business_engine import run_business_analysis
from trendforge.charts import (
    plot_business_backtest,
    plot_business_forecast,
    plot_correlation_heatmap,
    plot_market_chart,
    plot_rsi_drawdown,
    plot_seasonal_decomposition,
    plot_strategy_backtest,
)
from trendforge.exporter import (
    export_business_excel,
    export_cleaned_excel,
    export_html_report,
    export_markdown_report,
    export_market_excel,
)
from trendforge.llm_agent import (
    DEFAULT_GEMINI_MODELS,
    check_ollama_online,
    generate_analyst_response,
    get_secret,
    list_ollama_models,
)
from trendforge.market_engine import run_market_analysis
from trendforge.profiler import list_excel_sheets, load_tabular, profile_and_clean

# ---------------------------------------------------------------------------
# Page Config & Technical Analyst CSS Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TrendForge AI // Analyst Workbench",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ANALYST_CSS = """
<style>
    .stApp {
        background-color: #0B0F17;
        color: #E5E7EB;
        font-family: 'JetBrains Mono', 'Cascadia Code', 'Consolas', monospace;
    }
    section[data-testid="stSidebar"] {
        background-color: #0E1420;
        border-right: 1px solid #1E293B;
    }
    .tf-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 14px 18px;
        background: linear-gradient(90deg, #0F172A 0%, #111827 65%, #0D1F1D 100%);
        border: 1px solid #1E293B;
        border-left: 4px solid #00D4AA;
        border-radius: 6px;
        margin-bottom: 16px;
    }
    .tf-title {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #F9FAFB;
        margin: 0;
    }
    .tf-subtitle {
        font-size: 0.78rem;
        color: #9CA3AF;
        margin: 2px 0 0 0;
    }
    .tf-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        margin-left: 8px;
        border: 1px solid;
    }
    .badge-biz { color: #38BDF8; border-color: #0284C7; background: rgba(56,189,248,0.12); }
    .badge-mkt { color: #00D4AA; border-color: #059669; background: rgba(0,212,170,0.12); }
    .badge-gem { color: #A78BFA; border-color: #7C3AED; background: rgba(167,139,250,0.12); }
    .badge-oll { color: #F59E0B; border-color: #D97706; background: rgba(245,158,11,0.12); }
    .tf-kpi-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-top: 2px solid #00D4AA;
        border-radius: 5px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .tf-kpi-card.warn { border-top-color: #F59E0B; }
    .tf-kpi-card.neg  { border-top-color: #F43F5E; }
    .tf-kpi-card.info { border-top-color: #38BDF8; }
    .tf-kpi-label {
        font-size: 0.68rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .tf-kpi-val {
        font-size: 1.32rem;
        font-weight: 700;
        color: #F9FAFB;
        margin: 4px 0 2px 0;
    }
    .tf-kpi-delta {
        font-size: 0.72rem;
        color: #00D4AA;
    }
    .tf-kpi-delta.neg { color: #F43F5E; }
    .tf-kpi-delta.muted { color: #9CA3AF; }
    div[data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #1E293B;
    }
    button[data-baseweb="tab"] {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-bottom: none;
        border-radius: 4px 4px 0 0;
        padding: 8px 14px;
        font-size: 0.78rem;
        letter-spacing: 0.04em;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #111827;
        border-top: 2px solid #00D4AA;
        color: #00D4AA;
    }
    .tf-panel {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 12px;
        font-size: 0.82rem;
    }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
    }
</style>
"""
st.markdown(ANALYST_CSS, unsafe_allow_html=True)


def render_kpi(label: str, value: str, delta: str = "", variant: str = "", delta_cls: str = "") -> None:
    st.markdown(
        f"""
        <div class="tf-kpi-card {variant}">
            <div class="tf-kpi-label">{label}</div>
            <div class="tf-kpi-val">{value}</div>
            <div class="tf-kpi-delta {delta_cls}">{delta or '&nbsp;'}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar — Data Source + Dual AI Brain Switch + Model Parameters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ◈ TRENDFORGE **AI**")
    st.caption("Dual-Domain Analytics & Forecasting Workbench")
    st.divider()

    st.markdown("#### `01` DATA INPUT")
    source_mode = st.radio(
        "Dataset Source",
        ["Upload Excel / CSV", "Sample: Business Sales", "Sample: Stock OHLCV"],
        label_visibility="collapsed",
    )

    uploaded_file = None
    sample_path: Path | None = None
    if source_mode == "Upload Excel / CSV":
        uploaded_file = st.file_uploader("Upload `.xlsx`, `.xls`, or `.csv`", type=["xlsx", "xls", "xlsm", "csv"])
    elif source_mode == "Sample: Business Sales":
        sample_path = ROOT_DIR / "data" / "samples" / "business_sales.xlsx"
    else:
        sample_path = ROOT_DIR / "data" / "samples" / "stock_ohlcv.xlsx"

    selected_sheet: str | None = None
    raw_bytes: bytes | None = None
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        sheets = list_excel_sheets(raw_bytes, filename=uploaded_file.name)
        if len(sheets) > 1:
            selected_sheet = st.selectbox("Excel Worksheet", sheets)
    elif sample_path is not None and sample_path.exists():
        sheets = list_excel_sheets(sample_path)
        if len(sheets) > 1:
            selected_sheet = st.selectbox("Excel Worksheet", sheets)

    fill_strategy = st.selectbox("Missing Value Strategy", ["interpolate", "median", "zero", "keep"], index=0)
    drop_dupes = st.checkbox("Remove duplicate rows", value=True)

    st.divider()
    st.markdown("#### `02` AI BRAIN SWITCH")
    provider_label = st.radio(
        "Inference Provider",
        ["Gemini API (Cloud)", "Local Ollama (Offline)"],
        horizontal=False,
    )
    provider = "gemini" if "Gemini" in provider_label else "ollama"

    server_gemini_key = get_secret("GEMINI_API_KEY", "")
    gemini_model = get_secret("GEMINI_MODEL", DEFAULT_GEMINI_MODELS[0]) or DEFAULT_GEMINI_MODELS[0]
    ollama_base_url = get_secret("OLLAMA_BASE_URL", "http://localhost:11434") or "http://localhost:11434"
    ollama_model = get_secret("OLLAMA_MODEL", "qwen3.5:2b") or "qwen3.5:2b"

    gemini_api_key = server_gemini_key
    if provider == "gemini":
        user_key = st.text_input(
            "Gemini API Key (Optional Override)" if server_gemini_key else "Gemini API Key",
            value="",
            type="password",
            placeholder="Using st.secrets['GEMINI_API_KEY']..." if server_gemini_key else "AIza...",
        ).strip()
        if user_key:
            gemini_api_key = user_key
        gemini_model = st.selectbox("Gemini Model", DEFAULT_GEMINI_MODELS, index=0)
        if gemini_api_key:
            label = "● Gemini Key Ready (st.secrets)" if (server_gemini_key and not user_key) else "● Gemini Key Ready"
            st.success(label, icon=":material/cloud_done:")
        else:
            st.warning("● No Key in st.secrets — Offline Fallback Active", icon=":material/warning:")
    else:
        ollama_base_url = st.text_input("Ollama Server URL", value=ollama_base_url)
        online = check_ollama_online(ollama_base_url)
        detected_models = list_ollama_models(ollama_base_url) if online else []
        if online and detected_models:
            default_idx = detected_models.index(ollama_model) if ollama_model in detected_models else 0
            ollama_model = st.selectbox("Local Model", detected_models, index=default_idx)
            st.success(f"● Ollama Online ({len(detected_models)} model)", icon=":material/memory:")
        else:
            ollama_model = st.text_input("Local Model Tag", value=ollama_model)
            st.warning("● Ollama Offline — Fallback Active", icon=":material/warning:")

    st.divider()
    st.markdown("#### `03` ANALYTICS OVERRIDE")
    domain_override = st.selectbox("Domain Router Mode", ["Auto-Detect", "business", "market"], index=0)

# ---------------------------------------------------------------------------
# Load & Profile Dataset
# ---------------------------------------------------------------------------
raw_df: pd.DataFrame | None = None
src_name = ""
sheet_used: str | None = None

try:
    if uploaded_file is not None and raw_bytes is not None:
        raw_df, src_name, sheet_used = load_tabular(raw_bytes, filename=uploaded_file.name, sheet_name=selected_sheet)
    elif sample_path is not None and sample_path.exists():
        raw_df, src_name, sheet_used = load_tabular(sample_path, sheet_name=selected_sheet)
except Exception as exc:
    st.error(f"Failed to load file: {exc}")
    st.stop()

if raw_df is None:
    st.markdown(
        """
        <div class="tf-header">
            <div>
                <p class="tf-title">◈ TRENDFORGE AI // ANALYST WORKBENCH</p>
                <p class="tf-subtitle">Dual-Domain Excel/CSV Forecasting &amp; Technical Analysis Agent • Gemini API ⇄ Local Ollama</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("Upload an Excel/CSV file from the sidebar or switch to a built-in **Sample Dataset** to launch the workbench.")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="tf-panel">
                <strong>▸ BUSINESS FORECASTING MODE</strong><br>
                Auto-detects Sales / Revenue / KPI sheets.<br>
                Runs Holt-Winters ETS, ARIMA, Linear Trend &amp; Seasonal Naive backtests, MAD Z-score anomaly detection, and seasonal decomposition.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="tf-panel">
                <strong>▸ MARKET TECHNICAL MODE</strong><br>
                Auto-detects OHLCV / Stock / Crypto sheets.<br>
                Computes SMA/EMA, RSI(14), MACD, Bollinger Bands, ATR, Sharpe, Max Drawdown, VaR(95%), and zero-lookahead rule backtests.
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.stop()

cleaned_df, profile = profile_and_clean(
    raw_df,
    source_name=src_name,
    sheet_name=sheet_used,
    drop_duplicates=drop_dupes,
    fill_missing=fill_strategy,
)

active_domain = profile.detected_domain if domain_override == "Auto-Detect" else domain_override

# Header bar with status badges
domain_badge = (
    '<span class="tf-badge badge-biz">MODE: BUSINESS FORECAST</span>'
    if active_domain == "business"
    else '<span class="tf-badge badge-mkt">MODE: MARKET TECHNICAL</span>'
)
brain_badge = (
    f'<span class="tf-badge badge-gem">BRAIN: GEMINI ({gemini_model})</span>'
    if provider == "gemini"
    else f'<span class="tf-badge badge-oll">BRAIN: OLLAMA ({ollama_model})</span>'
)
st.markdown(
    f"""
    <div class="tf-header">
        <div>
            <p class="tf-title">◈ TRENDFORGE AI // WORKBENCH</p>
            <p class="tf-subtitle">FILE: {profile.source_name}{f' [{profile.sheet_name}]' if profile.sheet_name else ''} &nbsp;|&nbsp; ROWS: {profile.rows:,} &nbsp;|&nbsp; QUALITY: {profile.quality_score}/100 &nbsp;|&nbsp; RANGE: {profile.date_min or 'N/A'} → {profile.date_max or 'N/A'}</p>
        </div>
        <div>{domain_badge}{brain_badge}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if profile.date_col is None:
    st.error("No valid date/timestamp column could be detected. Please ensure your Excel sheet has a Date column.")
    st.dataframe(cleaned_df.head(15), use_container_width=True)
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar Domain-Specific Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("#### `04` ENGINE PARAMETERS")
    date_col = st.selectbox(
        "Date Column",
        [profile.date_col] + [c for c in cleaned_df.columns if c != profile.date_col],
        index=0,
    )
    if active_domain == "business":
        default_idx = profile.numeric_cols.index(profile.default_target_col) if profile.default_target_col in profile.numeric_cols else 0
        target_col = st.selectbox("Target Metric Column", profile.numeric_cols, index=default_idx)
        resample_rule = st.selectbox("Aggregation Frequency", ["auto", "D", "W", "ME", "QE"], index=0)
        horizon = st.slider("Forecast Horizon (steps)", min_value=5, max_value=90, value=30, step=5)
        z_threshold = st.slider("Anomaly Z-Score Threshold", min_value=1.8, max_value=4.0, value=2.5, step=0.1)
    else:
        default_price = profile.ohlcv_map.get("close", profile.default_target_col)
        default_idx = profile.numeric_cols.index(default_price) if default_price in profile.numeric_cols else 0
        price_col = st.selectbox("Close / Price Column", profile.numeric_cols, index=default_idx)
        sma_fast = st.slider("Fast SMA Period", 5, 50, 20)
        sma_slow = st.slider("Slow SMA Period", 20, 200, 50)
        rsi_period = st.slider("RSI Period", 7, 28, 14)

# ---------------------------------------------------------------------------
# Execute Deterministic Python Engine
# ---------------------------------------------------------------------------
biz_result = None
mkt_result = None
try:
    if active_domain == "business":
        biz_result = run_business_analysis(
            cleaned_df,
            date_col=date_col,
            target_col=target_col,
            resample_rule=resample_rule,
            horizon=horizon,
            z_threshold=z_threshold,
        )
        agent_context = biz_result.to_agent_context()
    else:
        mkt_result = run_market_analysis(
            cleaned_df,
            date_col=date_col,
            ohlcv_map=profile.ohlcv_map,
            price_col_override=price_col,
            rsi_period=rsi_period,
            sma_fast=sma_fast,
            sma_slow=sma_slow,
        )
        agent_context = mkt_result.to_agent_context()
except Exception as exc:
    st.error(f"Analytics engine error: {exc}")
    st.stop()

# Reset AI chat when dataset/domain changes
context_key = f"{profile.source_name}:{profile.sheet_name}:{active_domain}:{agent_context.get('target_column') or agent_context.get('price_column')}"
if st.session_state.get("context_key") != context_key:
    st.session_state["context_key"] = context_key
    st.session_state["chat_messages"] = []
    st.session_state["exec_brief"] = ""
    st.session_state["exec_brief_meta"] = ""

# ---------------------------------------------------------------------------
# Top KPI Strip
# ---------------------------------------------------------------------------
if biz_result is not None:
    k = biz_result.kpis
    bm = biz_result.best_metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi("DATA QUALITY", f"{profile.quality_score}/100", f"{profile.rows:,} rows • {profile.missing_pct}% raw NA", "info", "muted")
    with c2:
        render_kpi(f"LATEST {biz_result.target_col.upper()[:12]}", f"{k['latest_value']:,.2f}", f"Overall {k['overall_growth_pct']:+.1f}%", "", "" if k["overall_growth_pct"] >= 0 else "neg")
    with c3:
        render_kpi("FORECAST BIAS", k["trend_label"].upper(), f"End {k['forecast_end_change_pct']:+.1f}% vs latest", "warn" if k["trend_label"] == "Stable" else ("neg" if k["trend_label"] == "Downward" else ""), "" if k["forecast_end_change_pct"] >= 0 else "neg")
    with c4:
        render_kpi("BACKTEST MAPE", f"{bm.mape:.2f}%", f"RMSE {bm.rmse:,.2f} • Dir {bm.directional_accuracy:.0f}%", "info", "muted")
    with c5:
        render_kpi("ANOMALIES", f"{len(biz_result.anomalies)}", f"Model: {biz_result.best_model}", "warn" if len(biz_result.anomalies) > 0 else "", "muted")
else:
    assert mkt_result is not None
    mk = mkt_result.kpis
    rm = mkt_result.risk_metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi("LATEST PRICE", f"{mk['latest_price']:,.2f}", f"Last bar {mk['last_bar_change_pct']:+.2f}%", "", "" if mk["last_bar_change_pct"] >= 0 else "neg")
    with c2:
        variant = "" if mkt_result.confluence_score >= 15 else ("neg" if mkt_result.confluence_score <= -15 else "warn")
        render_kpi("REGIME BIAS", mkt_result.regime.replace(" Bias", "").upper(), f"Confluence {mkt_result.confluence_score:+d} / 100", variant, "" if mkt_result.confluence_score >= 0 else "neg")
    with c3:
        render_kpi("RSI (14)", f"{mk['rsi_14']:.1f}", "Overbought" if mk["rsi_14"] >= 70 else ("Oversold" if mk["rsi_14"] <= 30 else "Neutral band"), "warn" if (mk["rsi_14"] >= 70 or mk["rsi_14"] <= 30) else "info", "muted")
    with c4:
        render_kpi("ANN. VOLATILITY", f"{rm['annualized_volatility_pct']:.1f}%", f"Sharpe {rm['sharpe_ratio']:.2f}", "info", "muted")
    with c5:
        render_kpi("MAX DRAWDOWN", f"{rm['max_drawdown_pct']:.2f}%", f"Daily VaR(95%) {rm['daily_var_95_pct']:.2f}%", "neg", "neg")

# ---------------------------------------------------------------------------
# Main Workbench Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "01 // PROFILER & EDA",
        "02 // ANALYTICS ENGINE",
        "03 // BACKTESTING LAB",
        "04 // SQL & PIVOT STUDIO",
        "05 // AI PYTHON LAB",
        "06 // AI ANALYST COPILOT",
        "07 // REPORT EXPORT",
    ]
)

with tab1:
    left, right = st.columns([1.2, 1.0])
    with left:
        st.markdown("##### AUTO-ROUTER DECISION")
        st.markdown(
            f"""
            <div class="tf-panel">
                <strong>Detected Domain:</strong> <code>{profile.detected_domain.upper()}</code> &nbsp;
                <strong>Confidence:</strong> <code>{int(profile.domain_confidence * 100)}%</code><br>
                <strong>Frequency:</strong> <code>{profile.inferred_freq}</code> &nbsp;|&nbsp;
                <strong>Duplicates Cleaned:</strong> <code>{profile.duplicate_rows}</code><br><br>
                <strong>Routing Signals:</strong><br>
                {'<br>'.join('• ' + r for r in profile.domain_reasons)}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("##### CLEANING PIPELINE LOG")
        for step in profile.cleaning_log:
            st.markdown(f"- `{step}`")
        if profile.quality_warnings:
            st.markdown("##### DATA QUALITY WARNINGS (MANUAL REVIEW)")
            for warn in profile.quality_warnings:
                st.warning(warn, icon=":material/warning:")

    with right:
        if len(profile.numeric_cols) >= 2:
            st.plotly_chart(plot_correlation_heatmap(cleaned_df, profile.numeric_cols[:10]), use_container_width=True)
        else:
            st.info("Upload a sheet with 2+ numeric columns to view Pearson correlation matrix.")

    st.markdown("##### COLUMN SCHEMA & SUMMARY STATISTICS")
    st.dataframe(profile.column_stats, use_container_width=True, hide_index=True)

    if profile.numeric_cols:
        st.markdown("##### DISTRIBUTION & OUTLIER EXPLORER (HISTOGRAM + BOXPLOT)")
        eda_col = st.selectbox("Inspect Numeric Column", profile.numeric_cols, key="eda_dist_col")
        st.plotly_chart(plot_distribution_and_box(cleaned_df, eda_col), use_container_width=True)

    with st.expander("Preview Cleaned Dataset (First 30 Rows)"):
        st.dataframe(cleaned_df.head(30), use_container_width=True)

    d_c1, d_c2, d_c3 = st.columns(3)
    with d_c1:
        st.download_button(
            "📥 Download Cleaned Data (.csv)",
            data=cleaned_df.to_csv(index=False).encode("utf-8"),
            file_name=f"cleaned_{Path(profile.source_name).stem}.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_cleaned_csv",
        )
    with d_c2:
        st.download_button(
            "📥 Download Cleaned + Audit Excel (.xlsx)",
            data=export_cleaned_excel(cleaned_df, profile.sheet_name or "Cleaned_Data", raw_df=raw_df, profile=profile),
            file_name=f"cleaned_{Path(profile.source_name).stem}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key="dl_cleaned_xlsx",
        )
    with d_c3:
        st.download_button(
            "📥 Download Profile Stats (.csv)",
            data=profile.column_stats.to_csv(index=False).encode("utf-8"),
            file_name=f"profile_stats_{Path(profile.source_name).stem}.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_profile_csv",
        )

with tab2:
    if biz_result is not None:
        fc_fig = plot_business_forecast(biz_result)
        st.plotly_chart(fc_fig, use_container_width=True)
        col_l, col_r = st.columns([1.15, 1.0])
        with col_l:
            st.markdown("##### FORECAST TABLE (NEXT PERIODS)")
            disp_fc = biz_result.forecast.copy()
            disp_fc["date"] = pd.to_datetime(disp_fc["date"]).dt.strftime("%Y-%m-%d")
            st.dataframe(disp_fc.round(2), use_container_width=True, hide_index=True, height=300)
        with col_r:
            st.markdown("##### DETECTED ANOMALIES (MAD Z-SCORE)")
            if biz_result.anomalies.empty:
                st.success("No statistically significant anomalies detected at current threshold.")
            else:
                disp_an = biz_result.anomalies.copy()
                disp_an["date"] = pd.to_datetime(disp_an["date"]).dt.strftime("%Y-%m-%d")
                st.dataframe(disp_an.round(2), use_container_width=True, hide_index=True, height=300)

        bd1, bd2, bd3 = st.columns(3)
        with bd1:
            st.download_button(
                "📥 Download Forecast (.csv)",
                data=disp_fc.round(2).to_csv(index=False).encode("utf-8"),
                file_name=f"forecast_{biz_result.target_col}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_fc_csv",
            )
        with bd2:
            if not biz_result.anomalies.empty:
                st.download_button(
                    "📥 Download Anomalies (.csv)",
                    data=biz_result.anomalies.round(2).to_csv(index=False).encode("utf-8"),
                    file_name=f"anomalies_{biz_result.target_col}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="dl_anom_csv",
                )
        with bd3:
            st.download_button(
                "📊 Download Interactive Chart (.html)",
                data=fc_fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8"),
                file_name=f"forecast_chart_{biz_result.target_col}.html",
                mime="text/html",
                use_container_width=True,
                key="dl_fc_html",
            )

        if biz_result.decomposition is not None:
            st.plotly_chart(plot_seasonal_decomposition(biz_result.decomposition), use_container_width=True)
    else:
        assert mkt_result is not None
        mkt_fig = plot_market_chart(mkt_result)
        st.plotly_chart(mkt_fig, use_container_width=True)
        st.plotly_chart(plot_rsi_drawdown(mkt_result), use_container_width=True)
        c_sig, c_lvl = st.columns([1.3, 1.0])
        with c_sig:
            st.markdown("##### TECHNICAL SIGNAL CONFLUENCE CHECKLIST")
            st.dataframe(mkt_result.signals_table, use_container_width=True, hide_index=True)
        with c_lvl:
            st.markdown("##### KEY PRICE LEVELS (60-BAR WINDOW)")
            lvl_df = pd.DataFrame(
                [{"Level": k.replace("_", " ").title(), "Price": round(v, 2)} for k, v in mkt_result.levels.items()]
            )
            st.dataframe(lvl_df, use_container_width=True, hide_index=True)
            st.caption("Educational technical analysis only — not financial or investment advice.")

        md1, md2, md3 = st.columns(3)
        with md1:
            st.download_button(
                "📥 Download Indicators Data (.csv)",
                data=mkt_result.data.round(4).to_csv(index=False).encode("utf-8"),
                file_name=f"indicators_{mkt_result.price_col}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_mkt_ind_csv",
            )
        with md2:
            st.download_button(
                "📥 Download Signals Checklist (.csv)",
                data=mkt_result.signals_table.to_csv(index=False).encode("utf-8"),
                file_name=f"signals_{mkt_result.price_col}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_mkt_sig_csv",
            )
        with md3:
            st.download_button(
                "📊 Download Interactive Chart (.html)",
                data=mkt_fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8"),
                file_name=f"technical_chart_{mkt_result.price_col}.html",
                mime="text/html",
                use_container_width=True,
                key="dl_mkt_html",
            )

with tab3:
    if biz_result is not None:
        st.markdown("##### WALK-FORWARD HOLDOUT MODEL BENCHMARK")
        st.plotly_chart(plot_business_backtest(biz_result), use_container_width=True)
        st.dataframe(biz_result.metrics_table, use_container_width=True, hide_index=True)
        st.info(
            f"**Selected Winner:** `{biz_result.best_model}` — lowest out-of-sample RMSE (`{biz_result.best_metrics.rmse:,.2f}`) "
            f"and MAPE (`{biz_result.best_metrics.mape:.2f}%`) over the last **{biz_result.best_metrics.test_size}** holdout periods."
        )
        bt1, bt2 = st.columns(2)
        with bt1:
            st.download_button(
                "📥 Download Backtest Data (.csv)",
                data=biz_result.backtest_df.round(2).to_csv(index=False).encode("utf-8"),
                file_name=f"backtest_{biz_result.target_col}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_biz_bt_csv",
            )
        with bt2:
            st.download_button(
                "📥 Download Model Metrics (.csv)",
                data=biz_result.metrics_table.to_csv(index=False).encode("utf-8"),
                file_name=f"model_metrics_{biz_result.target_col}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_biz_met_csv",
            )
    else:
        assert mkt_result is not None
        st.markdown("##### RULE-BASED STRATEGY BACKTEST (ZERO LOOKAHEAD BIAS)")
        st.plotly_chart(plot_strategy_backtest(mkt_result), use_container_width=True)
        bs = mkt_result.backtest_stats
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_kpi("STRATEGY RETURN", f"{bs['strategy_return_pct']:+.2f}%", f"Buy & Hold: {bs['buy_hold_return_pct']:+.2f}%", "", "" if bs["strategy_return_pct"] >= 0 else "neg")
        with b2:
            render_kpi("ALPHA VS B&H", f"{bs['alpha_vs_buy_hold_pct']:+.2f}%", "Excess return", "info", "" if bs["alpha_vs_buy_hold_pct"] >= 0 else "neg")
        with b3:
            render_kpi("ACTIVE WIN RATE", f"{bs['active_bar_win_rate_pct']:.1f}%", f"{bs['trade_entries']} entry signals", "info", "muted")
        with b4:
            render_kpi("STRAT. MAX DD", f"{bs['strategy_max_drawdown_pct']:.2f}%", f"Time in mkt: {bs['time_in_market_pct']:.1f}%", "warn", "muted")

        st.markdown("##### FULL RISK METRICS")
        rm_df = pd.DataFrame(
            [{"Metric": k.replace("_", " ").title(), "Value": v} for k, v in mkt_result.risk_metrics.items()]
        )
        st.dataframe(rm_df, use_container_width=True, hide_index=True)
        mb1, mb2 = st.columns(2)
        with mb1:
            st.download_button(
                "📥 Download Equity Curve (.csv)",
                data=mkt_result.backtest_equity.round(4).to_csv(index=False).encode("utf-8"),
                file_name=f"strategy_backtest_{mkt_result.price_col}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_mkt_bt_csv",
            )
        with mb2:
            st.download_button(
                "📥 Download Risk Metrics (.csv)",
                data=rm_df.to_csv(index=False).encode("utf-8"),
                file_name=f"risk_metrics_{mkt_result.price_col}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_mkt_rm_csv",
            )

with tab4:
    # Build multi-sheet SQLite table map (allows cross-sheet JOINs on multi-sheet Excel files!)
    primary_tbl = sanitize_table_name(sheet_used or Path(profile.source_name).stem)
    sql_tables: dict[str, pd.DataFrame] = {primary_tbl: cleaned_df}
    if uploaded_file is not None and raw_bytes is not None:
        all_sheets = list_excel_sheets(raw_bytes, filename=uploaded_file.name)
        for sh in all_sheets[:6]:
            s_key = sanitize_table_name(sh)
            if s_key not in sql_tables:
                try:
                    sh_df, _, _ = load_tabular(raw_bytes, filename=uploaded_file.name, sheet_name=sh)
                    sql_tables[s_key] = sh_df
                except Exception:
                    pass
    elif sample_path is not None and sample_path.exists():
        all_sheets = list_excel_sheets(sample_path)
        for sh in all_sheets[:6]:
            s_key = sanitize_table_name(sh)
            if s_key not in sql_tables:
                try:
                    sh_df, _, _ = load_tabular(sample_path, sheet_name=sh)
                    sql_tables[s_key] = sh_df
                except Exception:
                    pass

    studio_sql, studio_pivot = st.tabs(["SQL QUERY STUDIO (SQLite)", "EXCEL-STYLE PIVOT BUILDER"])

    with studio_sql:
        st.caption(
            "Loaded Tables: "
            + " • ".join(f"`{t}` ({len(d):,} rows)" for t, d in sql_tables.items())
            + " — Read-only `SELECT` / `WITH` CTE & window functions supported."
        )
        templates = build_sql_templates(primary_tbl, date_col, profile.numeric_cols, profile.categorical_cols)
        t_cols = st.columns([1.4, 2.2, 0.9])
        with t_cols[0]:
            chosen_tpl = st.selectbox("Starter SQL Template", list(templates.keys()), key="sql_tpl_pick")
            if st.button("Load Template", use_container_width=True, key="sql_load_tpl"):
                st.session_state["sql_editor_text"] = templates[chosen_tpl]
        with t_cols[1]:
            nl_sql_q = st.text_input(
                "Ask AI to Write SQL (Natural Language)",
                placeholder="e.g., Monthly revenue growth and top 3 months",
                key="nl_sql_input",
            )
        with t_cols[2]:
            st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
            gen_sql_btn = st.button("✨ Generate SQL", use_container_width=True, key="btn_gen_sql")

        if gen_sql_btn and nl_sql_q.strip():
            schema_txt = describe_schema_for_llm(sql_tables)
            with st.spinner(f"Translating to SQL with {provider.upper()}..."):
                gen_sql, sql_err = generate_sql_with_llm(
                    question=nl_sql_q,
                    schema_info=schema_txt,
                    provider=provider,
                    gemini_api_key=gemini_api_key,
                    gemini_model=gemini_model,
                    ollama_base_url=ollama_base_url,
                    ollama_model=ollama_model,
                )
            if sql_err:
                st.warning(sql_err)
            elif gen_sql:
                st.session_state["sql_editor_text"] = gen_sql

        if "sql_editor_text" not in st.session_state or primary_tbl not in st.session_state.get("sql_editor_tbl", ""):
            st.session_state["sql_editor_text"] = list(templates.values())[0]
            st.session_state["sql_editor_tbl"] = primary_tbl

        sql_input = st.text_area("SQL Editor", key="sql_editor_text", height=145)
        run_sql_btn = st.button("▶ Execute SQL Query", type="primary", key="btn_run_sql")

        if run_sql_btn:
            sql_res = run_sql_query(sql_tables, sql_input)
            st.session_state["last_sql_res"] = sql_res

        last_sql = st.session_state.get("last_sql_res")
        if last_sql is not None:
            if last_sql.error:
                st.error(f"SQL Error: {last_sql.error}")
            elif last_sql.df is not None:
                st.success(f"Returned **{last_sql.row_count:,}** row(s) × **{last_sql.df.shape[1]}** col(s).")
                st.dataframe(last_sql.df, use_container_width=True, hide_index=True)
                sql_fig = plot_sql_auto_chart(last_sql.df)
                if sql_fig is not None:
                    st.plotly_chart(sql_fig, use_container_width=True)
                st.download_button(
                    "📥 Download Query Result (.csv)",
                    data=last_sql.df.to_csv(index=False).encode("utf-8"),
                    file_name="trendforge_sql_result.csv",
                    mime="text/csv",
                )

    with studio_pivot:
        st.markdown("##### INTERACTIVE PIVOT TABLE & AGGREGATION BUILDER")
        all_cols = list(cleaned_df.columns)
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            pv_idx = st.selectbox("Rows (Group By)", all_cols, index=all_cols.index(date_col) if date_col in all_cols else 0, key="pv_idx")
        with p2:
            pv_col_opts = ["None"] + [c for c in all_cols if c != pv_idx]
            pv_cols = st.selectbox("Columns (Optional Split)", pv_col_opts, index=0, key="pv_cols")
        with p3:
            pv_val = st.selectbox("Values (Numeric)", profile.numeric_cols, index=0, key="pv_val")
        with p4:
            pv_agg = st.selectbox("Aggregation", ["sum", "mean", "median", "count", "min", "max", "nunique"], index=0, key="pv_agg")
        pv_totals = st.checkbox("Include Grand Totals", value=True, key="pv_totals")

        try:
            pivot_df = build_pivot_table(cleaned_df, pv_idx, pv_val, aggfunc=pv_agg, columns_col=pv_cols, add_totals=pv_totals)
            st.dataframe(pivot_df, use_container_width=True, hide_index=True)
            pv_fig = plot_pivot_heatmap(pivot_df, pv_idx)
            if pv_fig is not None:
                st.plotly_chart(pv_fig, use_container_width=True)
            st.download_button(
                "📥 Download Pivot Table (.csv)",
                data=pivot_df.to_csv(index=False).encode("utf-8"),
                file_name=f"pivot_{pv_idx}_{pv_val}.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Could not compute pivot table: {exc}")

with tab5:
    st.markdown("##### AI PYTHON / PANDAS LAB — SAFE SANDBOXED ANALYST WORKBENCH")
    st.caption("`df` (cleaned DataFrame), `pd`, and `np` are pre-loaded. Imports & file I/O are blocked by AST security validation. Assign output to `result`.")

    py_templates = build_pandas_templates(date_col, profile.numeric_cols)
    py_c1, py_c2, py_c3 = st.columns([1.4, 2.2, 0.9])
    with py_c1:
        py_tpl_choice = st.selectbox("Starter Pandas Snippet", list(py_templates.keys()), key="py_tpl_pick")
        if st.button("Load Snippet", use_container_width=True, key="py_load_tpl"):
            st.session_state["py_editor_text"] = py_templates[py_tpl_choice]
    with py_c2:
        nl_py_q = st.text_input(
            "Ask AI to Write Pandas Analysis",
            placeholder="e.g., Compute z-score outliers and return top 10 rows",
            key="nl_py_input",
        )
    with py_c3:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        gen_py_btn = st.button("✨ Generate Code", use_container_width=True, key="btn_gen_py")

    if gen_py_btn and nl_py_q.strip():
        schema_txt = describe_schema_for_llm({primary_tbl: cleaned_df})
        with st.spinner(f"Generating Pandas code with {provider.upper()}..."):
            gen_code, py_err = generate_pandas_with_llm(
                question=nl_py_q,
                schema_info=schema_txt,
                provider=provider,
                gemini_api_key=gemini_api_key,
                gemini_model=gemini_model,
                ollama_base_url=ollama_base_url,
                ollama_model=ollama_model,
            )
        if py_err:
            st.warning(py_err)
        elif gen_code:
            st.session_state["py_editor_text"] = gen_code

    if "py_editor_text" not in st.session_state:
        st.session_state["py_editor_text"] = list(py_templates.values())[0]

    py_code = st.text_area("Pandas Code Editor (assign output to `result`)", key="py_editor_text", height=160)
    run_py_btn = st.button("▶ Run Sandboxed Code", type="primary", key="btn_run_py")

    if run_py_btn:
        py_res = run_safe_pandas_code(cleaned_df, py_code)
        st.session_state["last_py_res"] = py_res

    last_py = st.session_state.get("last_py_res")
    if last_py is not None:
        if last_py.error:
            st.error(f"Sandbox / Execution Error: {last_py.error}")
        elif last_py.result_df is not None:
            st.success(f"Executed cleanly — Table shape: **{last_py.result_df.shape[0]:,} × {last_py.result_df.shape[1]}**")
            st.dataframe(last_py.result_df, use_container_width=True)
            st.download_button(
                "📥 Download Output Table (.csv)",
                data=last_py.result_df.to_csv(index=False).encode("utf-8"),
                file_name="trendforge_python_output.csv",
                mime="text/csv",
            )
        else:
            st.success("Executed cleanly — Scalar Result:")
            st.code(repr(last_py.result_value), language="python")

with tab6:
    st.markdown("##### AI ANALYST COPILOT — GROUNDED IN VERIFIED PYTHON METRICS")
    col_btn, col_meta = st.columns([1, 2])
    with col_btn:
        gen_brief = st.button("⚡ Generate Executive Brief", type="primary", use_container_width=True)
    with col_meta:
        st.caption(
            f"Active Engine: **{provider.upper()}** (`{gemini_model if provider == 'gemini' else ollama_model}`) • "
            "All numbers injected from deterministic Python calculations."
        )

    if gen_brief:
        brief_q = (
            "Write a concise, recruiter-ready Executive Briefing covering: "
            "1) Key Trend & Forecast / Regime, 2) Backtest Accuracy & Risk Assessment, "
            "3) Anomalies or Technical Signals to Watch, and 4) Top 3 Data-Backed Recommendations."
        )
        with st.spinner(f"Analyzing with {provider.upper()}..."):
            resp = generate_analyst_response(
                question=brief_q,
                context=agent_context,
                provider=provider,
                gemini_api_key=gemini_api_key,
                gemini_model=gemini_model,
                ollama_base_url=ollama_base_url,
                ollama_model=ollama_model,
            )
        st.session_state["exec_brief"] = resp.text
        st.session_state["exec_brief_meta"] = f"{resp.provider_used} ({resp.model_used})"
        if resp.error:
            st.warning(resp.error)

    if st.session_state.get("exec_brief"):
        with st.container(border=True):
            st.caption(f"SOURCE: {st.session_state.get('exec_brief_meta', '')}")
            st.markdown(st.session_state["exec_brief"])

    st.divider()
    st.markdown("##### INTERACTIVE Q&A (Ask in English, Hindi, or Hinglish)")
    for msg in st.session_state.get("chat_messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask e.g. 'Is trend ka sabse bada risk kya hai?' or 'Explain the backtest metrics'")
    if user_q:
        st.session_state["chat_messages"].append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)
        with st.chat_message("assistant"):
            with st.spinner("Synthesizing grounded answer..."):
                resp = generate_analyst_response(
                    question=user_q,
                    context=agent_context,
                    provider=provider,
                    gemini_api_key=gemini_api_key,
                    gemini_model=gemini_model,
                    ollama_base_url=ollama_base_url,
                    ollama_model=ollama_model,
                    chat_history=st.session_state["chat_messages"][:-1],
                )
            if resp.error:
                st.warning(resp.error)
            st.markdown(resp.text)
            st.caption(f"Engine: {resp.provider_used} • {resp.model_used}")
            st.session_state["chat_messages"].append({"role": "assistant", "content": resp.text})

    with st.expander("Inspect Grounded JSON Payload Sent to AI Agent"):
        st.json(agent_context)

    if st.session_state.get("exec_brief") or st.session_state.get("chat_messages"):
        transcript_parts = []
        if st.session_state.get("exec_brief"):
            transcript_parts.append(f"## Executive Briefing\n\n{st.session_state['exec_brief']}\n")
        if st.session_state.get("chat_messages"):
            transcript_parts.append("## Copilot Q&A Transcript\n")
            for m in st.session_state["chat_messages"]:
                transcript_parts.append(f"**{m['role'].upper()}:** {m['content']}\n")
        st.download_button(
            "📥 Download AI Brief & Q&A Transcript (.md)",
            data="\n".join(transcript_parts).encode("utf-8"),
            file_name=f"ai_analysis_{Path(profile.source_name).stem}.md",
            mime="text/markdown",
            key="dl_ai_chat_md",
        )

with tab7:
    st.markdown("##### EXPORT PORTFOLIO-READY DELIVERABLES")
    ai_summary_for_export = st.session_state.get("exec_brief", "")
    col_x, col_m, col_h = st.columns(3)

    if biz_result is not None:
        xlsx_bytes = export_business_excel(
            profile, biz_result, ai_summary_for_export, raw_df=raw_df, cleaned_df=cleaned_df
        )
        out_name = f"TrendForge_Business_{Path(profile.source_name).stem}.xlsx"
        html_bytes = export_html_report(
            profile,
            agent_context,
            ai_summary_for_export,
            figures=[plot_business_forecast(biz_result), plot_business_backtest(biz_result)],
            tables={"Model Backtest": biz_result.metrics_table, "Forecast": biz_result.forecast.round(2), "Anomalies": biz_result.anomalies.round(2)},
        )
    else:
        assert mkt_result is not None
        xlsx_bytes = export_market_excel(
            profile, mkt_result, ai_summary_for_export, raw_df=raw_df, cleaned_df=cleaned_df
        )
        out_name = f"TrendForge_Market_{Path(profile.source_name).stem}.xlsx"
        html_bytes = export_html_report(
            profile,
            agent_context,
            ai_summary_for_export,
            figures=[plot_market_chart(mkt_result), plot_strategy_backtest(mkt_result)],
            tables={"Signal Checklist": mkt_result.signals_table, "Recent Indicators": mkt_result.data.tail(30).round(2)},
        )

    with col_x:
        st.download_button(
            label="📥 Download Excel Report (.xlsx)",
            data=xlsx_bytes,
            file_name=out_name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        st.caption("Multi-sheet formatted workbook (Summary, Backtest, Forecast/Indicators, Anomalies/Signals, Profile, Cleaned_Data, Raw_Data, Cleaning_Log).")

    with col_m:
        md_text = export_markdown_report(profile, agent_context, ai_summary_for_export)
        md_name = f"TrendForge_Brief_{Path(profile.source_name).stem}.md"
        st.download_button(
            label="📄 Download Markdown Brief (.md)",
            data=md_text.encode("utf-8"),
            file_name=md_name,
            mime="text/markdown",
            use_container_width=True,
        )
        st.caption("GitHub / Notion-ready executive narrative with verified JSON metrics.")

    with col_h:
        html_name = f"TrendForge_Report_{Path(profile.source_name).stem}.html"
        st.download_button(
            label="🌐 Download Interactive Report (.html)",
            data=html_bytes,
            file_name=html_name,
            mime="text/html",
            use_container_width=True,
        )
        st.caption("Standalone dashboard with interactive Plotly charts + built-in Print / Save as PDF button.")

    # Quick download always accessible in the sidebar too
    with st.sidebar:
        st.divider()
        st.markdown("#### `05` QUICK DOWNLOAD")
        st.download_button(
            "📥 Full Excel Report (.xlsx)",
            data=xlsx_bytes,
            file_name=out_name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key="sb_dl_xlsx",
        )
        st.download_button(
            "🌐 Shareable HTML / PDF (.html)",
            data=html_bytes,
            file_name=html_name,
            mime="text/html",
            use_container_width=True,
            key="sb_dl_html",
        )
