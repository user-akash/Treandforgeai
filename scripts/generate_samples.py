"""Generate realistic sample Excel datasets for TrendForge AI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_business_sales(out_path: Path) -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=365, freq="D")
    t = np.arange(len(dates), dtype=float)

    # Trend + weekly seasonality + annual retail wave + noise
    trend = 42000 + 55.0 * t
    weekly = np.where(dates.day_of_week >= 5, 6500.0, np.where(dates.day_of_week == 4, 3200.0, -1400.0))
    yearly = 5000.0 * np.sin(2 * np.pi * t / 365.0 - 0.8)
    noise = rng.normal(0, 2200, size=len(dates))
    revenue = np.maximum(15000.0, trend + weekly + yearly + noise)

    # Inject 4 realistic anomalies (festival spikes + outage drop)
    revenue[95] += 26000  # Flash sale spike
    revenue[210] -= 21000  # Supply outage
    revenue[300] += 32000  # Holiday peak
    revenue[330] += 28000  # Year-end promo

    orders = np.round(revenue / rng.uniform(52, 62, size=len(dates))).astype(int)
    marketing_spend = np.round(3500 + 0.08 * revenue + rng.normal(0, 400, size=len(dates)), 2)
    profit = np.round(revenue * rng.uniform(0.21, 0.28, size=len(dates)) - marketing_spend * 0.4, 2)

    df_daily = pd.DataFrame(
        {
            "Date": dates,
            "Revenue": np.round(revenue, 2),
            "Orders": orders,
            "Marketing_Spend": marketing_spend,
            "Profit": profit,
        }
    )

    # Inject a few realistic missing values to showcase cleaning pipeline
    df_daily.loc[[14, 102, 250], "Revenue"] = np.nan

    # Second sheet: monthly regional summary
    df_monthly = (
        df_daily.set_index("Date")[["Revenue", "Orders", "Marketing_Spend", "Profit"]]
        .resample("ME")
        .sum()
        .reset_index()
    )

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_daily.to_excel(writer, sheet_name="Daily_Sales", index=False)
        df_monthly.to_excel(writer, sheet_name="Monthly_Summary", index=False)


def generate_stock_ohlcv(out_path: Path) -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=320)
    n = len(dates)

    # Regime-switching drift: rally -> pullback -> breakout
    drift = np.concatenate(
        [
            np.full(100, 0.0014),
            np.full(70, -0.0018),
            np.full(150, 0.0016),
        ]
    )
    shocks = rng.normal(drift, 0.0155, size=n)
    close = 1450.0 * np.exp(np.cumsum(shocks))
    open_ = np.concatenate([[close[0] * 0.996], close[:-1] * (1 + rng.normal(0, 0.003, size=n - 1))])
    spread = np.abs(rng.normal(0.011, 0.005, size=n))
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread * 0.95)
    volume = np.round(rng.lognormal(mean=13.5, sigma=0.35, size=n)).astype(int)

    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": np.round(open_, 2),
            "High": np.round(high, 2),
            "Low": np.round(low, 2),
            "Close": np.round(close, 2),
            "Volume": volume,
        }
    )

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="OHLCV_Daily", index=False)


if __name__ == "__main__":
    samples_dir = Path(__file__).resolve().parent.parent / "data" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    generate_business_sales(samples_dir / "business_sales.xlsx")
    generate_stock_ohlcv(samples_dir / "stock_ohlcv.xlsx")
    print(f"Generated sample Excel datasets in {samples_dir}")
