"""Pytest suite for TrendForge AI deterministic engines, router, agent fallback, and exporters."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from trendforge.analyst_studio import (
    build_pivot_table,
    run_safe_pandas_code,
    run_sql_query,
)
from trendforge.business_engine import run_business_analysis
from trendforge.exporter import export_business_excel, export_market_excel
from trendforge.llm_agent import generate_analyst_response
from trendforge.market_engine import run_market_analysis
from trendforge.profiler import load_tabular, profile_and_clean

SAMPLES_DIR = ROOT_DIR / "data" / "samples"


def test_business_router_and_forecasting():
    from io import BytesIO
    import openpyxl

    raw_df, name, sheet = load_tabular(SAMPLES_DIR / "business_sales.xlsx")
    cleaned, profile = profile_and_clean(raw_df, source_name=name, sheet_name=sheet)

    assert profile.detected_domain == "business"
    assert profile.date_col == "Date"
    assert profile.default_target_col == "Revenue"
    assert profile.missing_cells > 0  # Raw file contains injected NaNs
    assert cleaned["Revenue"].isna().sum() == 0

    result = run_business_analysis(cleaned, date_col="Date", target_col="Revenue", horizon=21)
    assert len(result.forecast) == 21
    assert not result.metrics_table.empty
    assert result.best_metrics.mape >= 0
    assert len(result.anomalies) >= 2

    xlsx = export_business_excel(profile, result, ai_summary="Test summary", raw_df=raw_df, cleaned_df=cleaned)
    assert len(xlsx) > 4000
    wb = openpyxl.load_workbook(BytesIO(xlsx))
    for expected in ("Executive_Summary", "Cleaned_Data", "Raw_Data", "Cleaning_Log"):
        assert expected in wb.sheetnames
        assert wb[expected].auto_filter.ref is not None


def test_market_router_and_technicals():
    raw_df, name, sheet = load_tabular(SAMPLES_DIR / "stock_ohlcv.xlsx")
    cleaned, profile = profile_and_clean(raw_df, source_name=name, sheet_name=sheet)

    assert profile.detected_domain == "market"
    assert set(("open", "high", "low", "close", "volume")).issubset(profile.ohlcv_map.keys())

    result = run_market_analysis(cleaned, date_col="Date", ohlcv_map=profile.ohlcv_map)
    assert -100 <= result.confluence_score <= 100
    assert "rsi_14" in result.data.columns
    assert "macd" in result.data.columns
    assert "bb_upper" in result.data.columns
    assert result.backtest_stats["trade_entries"] >= 1

    xlsx = export_market_excel(profile, result, ai_summary="Market brief")
    assert len(xlsx) > 4000


def test_llm_agent_deterministic_fallback_without_key():
    raw_df, name, sheet = load_tabular(SAMPLES_DIR / "business_sales.xlsx")
    cleaned, profile = profile_and_clean(raw_df, source_name=name, sheet_name=sheet)
    result = run_business_analysis(cleaned, date_col="Date", target_col="Revenue", horizon=14)

    resp = generate_analyst_response(
        question="Summarize forecast accuracy and anomalies.",
        context=result.to_agent_context(),
        provider="gemini",
        gemini_api_key="",
    )
    assert resp.is_fallback is True
    assert result.best_model in resp.text
    assert "MAPE" in resp.text


def test_currency_string_coercion():
    df = pd.DataFrame(
        {
            "Order_Date": pd.date_range("2026-01-01", periods=15, freq="D"),
            "Sales_Amount": [f"${1000 + i * 50:,.2f}" for i in range(15)],
        }
    )
    cleaned, profile = profile_and_clean(df, source_name="currency_test.csv")
    assert "Sales_Amount" in profile.numeric_cols
    assert cleaned["Sales_Amount"].iloc[0] == 1000.0


def test_pro_cleaner_casing_pk_conflicts_and_suspicious_tokens():
    df = pd.DataFrame(
        {
            "order_id": ["ORD-1", "ORD-2", "ORD-3", "ORD-4", "ORD-5", "ORD-6", "ORD-7", "ORD-8", "ORD-9", "ORD-10", "ORD-10"],
            "order_date": pd.date_range("2026-01-01", periods=11, freq="D"),
            "city": ["Bengaluru", "BENGALURU", "Bengaluru ", "Delhi", "DELHI", "Mumbai", "Mumbai ", "Pune", "Jaipur", "Indore", "Indore"],
            "promo_code": ["VIP20", None, "DIWALI15", "INVALID50", None, "VIP20", "WELCOME10", "VIP20", "INVALID50", "VIP20", "VIP20"],
            "order_status": ["Completed", "Completed", "Completed", "Completed", "Completed", "Completed", "Completed", "Completed", "Completed", "Cancelled", "Completed"],
            "net_sales": [1000, 1200, 1300, 1100, 1500, 1600, 1400, 1250, 1350, 2000, 2000],
        }
    )
    cleaned, profile = profile_and_clean(df, source_name="pro_clean_test.csv")
    # 1. Whitespace & mixed casing collapsed (Bengaluru, Delhi, Mumbai = 1 unique each!)
    assert cleaned["city"].nunique() == 6
    assert "BENGALURU" not in cleaned["city"].values
    assert "Bengaluru " not in cleaned["city"].values
    # 2. Categorical missing promo_code filled with 'NONE'
    assert cleaned["promo_code"].isna().sum() == 0
    assert (cleaned["promo_code"] == "NONE").sum() == 2
    # 3. Primary-key conflict & INVALID50 flagged in quality_warnings
    assert any("order_id" in w for w in profile.quality_warnings)
    assert any("order_status" in w for w in profile.quality_warnings)
    assert any("INVALID50" in w for w in profile.quality_warnings)


def test_sql_studio_readonly_and_window_functions():
    raw_df, name, sheet = load_tabular(SAMPLES_DIR / "business_sales.xlsx")
    cleaned, _ = profile_and_clean(raw_df, source_name=name, sheet_name=sheet)

    ok_res = run_sql_query(
        {"sales": cleaned},
        "SELECT strftime('%Y-%m', Date) AS month, ROUND(SUM(Revenue), 2) AS total_rev FROM sales GROUP BY month ORDER BY month",
    )
    assert ok_res.error is None
    assert ok_res.df is not None and len(ok_res.df) == 12

    blocked_res = run_sql_query({"sales": cleaned}, "DROP TABLE sales")
    assert blocked_res.error is not None
    assert blocked_res.df is None

    stacked_res = run_sql_query({"sales": cleaned}, "SELECT 1; SELECT 2")
    assert stacked_res.error is not None


def test_safe_pandas_sandbox_and_pivot():
    raw_df, name, sheet = load_tabular(SAMPLES_DIR / "business_sales.xlsx")
    cleaned, _ = profile_and_clean(raw_df, source_name=name, sheet_name=sheet)

    ok = run_safe_pandas_code(cleaned, "result = df[['Date', 'Revenue']].nlargest(5, 'Revenue')")
    assert ok.error is None
    assert ok.result_df is not None and len(ok.result_df) == 5

    blocked_import = run_safe_pandas_code(cleaned, "import os\nresult = os.listdir('.')")
    assert blocked_import.error is not None

    blocked_dunder = run_safe_pandas_code(cleaned, "result = df.__class__.__mro__")
    assert blocked_dunder.error is not None

    pv = build_pivot_table(cleaned, index_col="Date", values_col="Revenue", aggfunc="sum", add_totals=True)
    assert "TOTAL" in pv["Date"].values
