"""Generate a realistic, messy, multi-sheet enterprise Excel stress-test workbook for TrendForge AI."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def build_ecommerce_dirty_sheet(rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=730, freq="D")
    n = len(dates)
    t = np.arange(n, dtype=float)

    regions = rng.choice(["North", "South", "West", "East"], size=n, p=[0.30, 0.28, 0.27, 0.15])
    categories = rng.choice(["Electronics", "Apparel", "Home_Decor", "Beauty", "Grocery"], size=n, p=[0.28, 0.22, 0.18, 0.17, 0.15])
    channels = rng.choice(["Web", "Mobile_App", "Marketplace", "Retail"], size=n, p=[0.25, 0.40, 0.25, 0.10])
    segments = rng.choice(["Consumer", "SMB", "Enterprise"], size=n, p=[0.62, 0.26, 0.12])

    cat_mult = {"Electronics": 1.65, "Apparel": 0.95, "Home_Decor": 1.15, "Beauty": 0.80, "Grocery": 0.72}
    reg_mult = {"North": 1.12, "South": 1.08, "West": 1.20, "East": 0.85}

    base_trend = 38000.0 + 48.0 * t
    weekly = np.where(dates.day_of_week >= 5, 9200.0, np.where(dates.day_of_week == 4, 4800.0, -1900.0))
    # Strong Q4 / festive wave + mid-year dip
    festive = 11500.0 * np.exp(-0.5 * ((np.asarray(dates.day_of_year, dtype=float) - 305.0) / 28.0) ** 2)
    festive2 = 6200.0 * np.exp(-0.5 * ((np.asarray(dates.day_of_year, dtype=float) - 120.0) / 22.0) ** 2)
    mult = np.array([cat_mult[c] * reg_mult[r] for c, r in zip(categories, regions)])
    noise = rng.normal(0, 3800, size=n)

    gross_rev = np.asarray(
        np.maximum(8000.0, (base_trend + weekly + festive + festive2) * (0.65 + 0.35 * mult) + noise),
        dtype=float,
    ).copy()

    # Inject 8 extreme real-world anomalies (flash sales, outages, fraud spikes, logistics delay)
    anomaly_events = {
        45: +46000.0,   # Valentine flash sale spike
        122: -32000.0,  # Payment gateway outage
        215: +52000.0,  # Mega clearance spike
        304: +78000.0,  # Diwali peak day
        388: -38000.0,  # Supply chain freeze
        495: +59000.0,  # Viral influencer campaign
        610: -35000.0,  # Warehouse fire / dispatch halt
        671: +84000.0,  # Year-end mega fest
    }
    for idx, delta in anomaly_events.items():
        gross_rev[idx] = max(2500.0, gross_rev[idx] + delta)

    discount_pct = np.clip(rng.normal(12.0, 5.5, size=n) + np.where(dates.day_of_year.isin(range(290, 325)), 6.0, 0.0), 0.0, 42.0)
    net_rev = gross_rev * (1.0 - discount_pct / 100.0)
    units = np.maximum(5, np.round(net_rev / rng.uniform(480, 920, size=n))).astype(int)
    ad_spend = np.maximum(500.0, np.round(2800 + 0.095 * net_rev + rng.normal(0, 750, size=n), 2))
    cogs = net_rev * rng.uniform(0.50, 0.66, size=n)
    profit = np.round(net_rev - cogs - ad_spend, 2)
    returns = np.clip(np.round(units * rng.uniform(0.01, 0.09, size=n)), 0, units).astype(int)

    # Mix dirty real-world formatting: currency strings + percentage strings + spaces
    df = pd.DataFrame(
        {
            "Order_Date": dates,
            "Region": regions,
            "Category": categories,
            "Channel": channels,
            "Customer_Segment": segments,
            "Gross_Revenue": [f"₹{v:,.2f}" for v in gross_rev],
            "Net_Revenue": np.round(net_rev, 2),
            "Discount_Pct": [f"{d:.1f}%" for d in discount_pct],
            "Units_Sold": units,
            "Returns_Count": returns,
            "Ad_Spend": ad_spend,
            "Profit": profit,
            "Empty_Notes_Col": np.nan,
        }
    )

    # Inject realistic missing values across key numeric columns
    na_rev = rng.choice(n, size=22, replace=False)
    na_ad = rng.choice(n, size=18, replace=False)
    na_prof = rng.choice(n, size=14, replace=False)
    df.loc[na_rev, "Net_Revenue"] = np.nan
    df.loc[na_ad, "Ad_Spend"] = np.nan
    df.loc[na_prof, "Profit"] = np.nan

    # Inject 18 exact duplicate rows (dirty export simulation)
    dupe_rows = df.sample(18, random_state=99)
    df_dirty = pd.concat([df, dupe_rows], ignore_index=True)

    # Shuffle a small slice of rows so unsorted date detection is tested
    df_dirty = df_dirty.sample(frac=1.0, random_state=12).reset_index(drop=True)
    return df_dirty


def build_market_stress_sheet(rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=450)
    n = len(dates)

    # Hard multi-regime market path: Bull -> Choppy -> Crash -> Recovery -> Breakout -> Pullback
    drift = np.concatenate(
        [
            np.full(90, 0.0022),    # Strong rally
            np.full(70, 0.0001),    # Sideways chop
            np.full(65, -0.0044),   # Sharp crash (~-25%)
            np.full(55, 0.0018),    # Volatile bounce
            np.full(100, 0.0026),   # Breakout uptrend
            np.full(70, -0.0012),   # Recent distribution/pullback
        ]
    )
    vol = np.concatenate(
        [
            np.full(90, 0.012),
            np.full(70, 0.016),
            np.full(65, 0.029),     # Panic volatility cluster
            np.full(55, 0.023),
            np.full(100, 0.014),
            np.full(70, 0.018),
        ]
    )

    shocks = rng.normal(drift, vol, size=n)
    # Add 2 gap-down earnings shocks + 1 short-squeeze spike
    shocks[185] = -0.072
    shocks[205] = -0.058
    shocks[290] = +0.068

    close = 2150.0 * np.exp(np.cumsum(shocks))
    open_ = np.concatenate([[close[0] * 0.997], close[:-1] * (1 + rng.normal(0, 0.004, size=n - 1))])
    wick = np.abs(rng.normal(0.012, 0.007, size=n))
    high = np.maximum(open_, close) * (1 + wick)
    low = np.minimum(open_, close) * (1 - wick * 0.92)
    volume = np.round(rng.lognormal(mean=14.0, sigma=0.45, size=n) * (1 + 2.2 * (vol > 0.022))).astype(int)
    sector_idx = np.round(18000.0 * np.exp(np.cumsum(shocks * 0.65 + rng.normal(0, 0.006, size=n))), 2)

    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": np.round(open_, 2),
            "High": np.round(high, 2),
            "Low": np.round(low, 2),
            "Close": np.round(close, 2),
            "Volume": volume,
            "Sector_Index": sector_idx,
        }
    )

    # Inject a couple of missing Close / Volume cells + 5 duplicate rows
    df.loc[[50, 210, 340], "Close"] = np.nan
    df.loc[[120, 275], "Volume"] = np.nan
    df = pd.concat([df, df.sample(5, random_state=3)], ignore_index=True)
    return df


def build_region_targets_sheet() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Region": ["North", "South", "West", "East"],
            "Regional_Manager": ["Rohan Verma", "Ananya Iyer", "Kabir Mehta", "Priya Das"],
            "Warehouse_Hub": ["Delhi NCR", "Bengaluru", "Mumbai", "Kolkata"],
            "Annual_Revenue_Target": [8500000, 8200000, 9600000, 5200000],
            "Target_Margin_Pct": [24.0, 25.5, 23.0, 21.5],
        }
    )


def build_test_checklist_sheet() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Test_Area": [
                "01 Profiler & Cleaning",
                "01 Auto Domain Router",
                "02 Business Forecast",
                "02 Market Technicals",
                "04 SQL Cross-Sheet JOIN",
                "04 Pivot Table Builder",
                "05 AI Python Lab",
                "06 AI Analyst Copilot",
            ],
            "Which_Sheet": [
                "Ecommerce_Sales_Dirty",
                "Market_NIFTY_Tech_Stress",
                "Ecommerce_Sales_Dirty",
                "Market_NIFTY_Tech_Stress",
                "Ecommerce_Sales_Dirty + Region_Targets",
                "Ecommerce_Sales_Dirty",
                "Ecommerce_Sales_Dirty",
                "Either sheet",
            ],
            "What_To_Check_Or_Try": [
                "Currency ₹ strings coerced, % converted, Empty_Notes_Col dropped, 18 dupes removed, NaNs imputed, dates sorted!",
                "Auto-detects MARKET mode with high confidence despite NaNs & duplicate bars.",
                "Select Net_Revenue or Gross_Revenue -> compare ETS/ARIMA/Linear/Seasonal Naive & inspect 8 anomalies.",
                "Check crash drawdown, panic volatility spike, RSI swings, MACD crosses & zero-lookahead backtest.",
                "SELECT e.Region, r.Regional_Manager, ROUND(SUM(e.Net_Revenue),0) AS actual, r.Annual_Revenue_Target FROM ecommerce_sales_dirty e JOIN region_targets r ON e.Region = r.Region GROUP BY e.Region;",
                "Rows=Region, Columns=Category, Values=Net_Revenue, Agg=sum with Grand Totals & Heatmap.",
                "Compute ROAS = Net_Revenue / Ad_Spend and find top 5 profitable Category+Channel combos.",
                "Ask in Hinglish: 'Is dataset mein sabse zyada revenue kis anomaly/month mein gira aur risk kya hai?'",
            ],
        }
    )


def main() -> None:
    rng = np.random.default_rng(2026)
    samples_dir = Path(__file__).resolve().parent.parent / "data" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    out_path = samples_dir / "trendforge_stress_test.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        build_ecommerce_dirty_sheet(rng).to_excel(writer, sheet_name="Ecommerce_Sales_Dirty", index=False)
        build_market_stress_sheet(rng).to_excel(writer, sheet_name="Market_NIFTY_Tech_Stress", index=False)
        build_region_targets_sheet().to_excel(writer, sheet_name="Region_Targets", index=False)
        build_test_checklist_sheet().to_excel(writer, sheet_name="Test_Checklist", index=False)

    desktop_copy = Path.home() / "Desktop" / "trendforge_stress_test.xlsx"
    shutil.copy2(out_path, desktop_copy)
    print(f"Created stress test workbook:\n  1) {out_path}\n  2) {desktop_copy}")


if __name__ == "__main__":
    main()
