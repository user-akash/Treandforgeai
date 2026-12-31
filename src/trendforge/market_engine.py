"""Market / OHLCV Technical Indicators, Trend Regime, Risk Metrics & Signal Backtest Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class MarketAnalysisResult:
    date_col: str
    price_col: str
    has_ohlc: bool
    has_volume: bool
    data: pd.DataFrame
    signals_table: pd.DataFrame
    backtest_equity: pd.DataFrame
    backtest_stats: dict[str, Any]
    risk_metrics: dict[str, Any]
    levels: dict[str, float]
    regime: str
    confluence_score: int
    kpis: dict[str, Any] = field(default_factory=dict)

    def to_agent_context(self) -> dict[str, Any]:
        """Compact, grounded JSON-serializable summary for the LLM agent."""
        latest = self.data.iloc[-1]
        return {
            "domain": "market_technical_analysis",
            "disclaimer": "Educational technical analysis only — not financial or investment advice.",
            "price_column": self.price_col,
            "date_range": {
                "start": str(pd.to_datetime(self.data["date"].iloc[0]).date()),
                "end": str(pd.to_datetime(self.data["date"].iloc[-1]).date()),
                "bars": int(len(self.data)),
            },
            "latest_price": round(float(latest["close"]), 2),
            "regime": self.regime,
            "confluence_score_minus100_to_plus100": self.confluence_score,
            "indicators": {
                "SMA_20": round(float(latest["sma_20"]), 2) if pd.notna(latest["sma_20"]) else None,
                "SMA_50": round(float(latest["sma_50"]), 2) if pd.notna(latest["sma_50"]) else None,
                "EMA_20": round(float(latest["ema_20"]), 2) if pd.notna(latest["ema_20"]) else None,
                "RSI_14": round(float(latest["rsi_14"]), 2) if pd.notna(latest["rsi_14"]) else None,
                "MACD": round(float(latest["macd"]), 4) if pd.notna(latest["macd"]) else None,
                "MACD_Signal": round(float(latest["macd_signal"]), 4) if pd.notna(latest["macd_signal"]) else None,
                "BB_Upper": round(float(latest["bb_upper"]), 2) if pd.notna(latest["bb_upper"]) else None,
                "BB_Lower": round(float(latest["bb_lower"]), 2) if pd.notna(latest["bb_lower"]) else None,
                "ATR_14": round(float(latest["atr_14"]), 2) if pd.notna(latest["atr_14"]) else None,
            },
            "key_levels": {k: round(float(v), 2) for k, v in self.levels.items()},
            "risk_metrics": self.risk_metrics,
            "signal_checklist": self.signals_table.to_dict(orient="records"),
            "strategy_backtest_sma_rsi": self.backtest_stats,
        }


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=1, adjust=False).mean()


def run_market_analysis(
    df: pd.DataFrame,
    date_col: str,
    ohlcv_map: dict[str, str],
    price_col_override: str | None = None,
    rsi_period: int = 14,
    sma_fast: int = 20,
    sma_slow: int = 50,
    bb_window: int = 20,
    bb_std: float = 2.0,
) -> MarketAnalysisResult:
    """Compute technical indicators, risk metrics, regime, and rule-based strategy backtest."""
    close_col = price_col_override or ohlcv_map.get("close")
    if not close_col or close_col not in df.columns:
        raise ValueError("Please select a valid Close / Price column for Market Analysis.")

    work = pd.DataFrame()
    work["date"] = pd.to_datetime(df[date_col], errors="coerce")
    work["close"] = pd.to_numeric(df[close_col], errors="coerce")

    has_ohlc = all(k in ohlcv_map and ohlcv_map[k] in df.columns for k in ("open", "high", "low"))
    if has_ohlc:
        work["open"] = pd.to_numeric(df[ohlcv_map["open"]], errors="coerce")
        work["high"] = pd.to_numeric(df[ohlcv_map["high"]], errors="coerce")
        work["low"] = pd.to_numeric(df[ohlcv_map["low"]], errors="coerce")
    else:
        work["open"] = work["close"]
        work["high"] = work["close"]
        work["low"] = work["close"]

    has_volume = "volume" in ohlcv_map and ohlcv_map["volume"] in df.columns
    if has_volume:
        work["volume"] = pd.to_numeric(df[ohlcv_map["volume"]], errors="coerce").fillna(0.0)
    else:
        work["volume"] = 0.0

    work = work.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    if len(work) < 25:
        raise ValueError("Market Technical Analysis requires at least 25 price bars.")

    # Core indicators
    work["returns"] = work["close"].pct_change().fillna(0.0)
    work["log_returns"] = np.log(work["close"] / work["close"].shift(1)).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    work["sma_20"] = work["close"].rolling(sma_fast, min_periods=1).mean()
    work["sma_50"] = work["close"].rolling(sma_slow, min_periods=1).mean()
    work["ema_20"] = work["close"].ewm(span=sma_fast, adjust=False).mean()
    work["ema_12"] = work["close"].ewm(span=12, adjust=False).mean()
    work["ema_26"] = work["close"].ewm(span=26, adjust=False).mean()

    work["macd"] = work["ema_12"] - work["ema_26"]
    work["macd_signal"] = work["macd"].ewm(span=9, adjust=False).mean()
    work["macd_hist"] = work["macd"] - work["macd_signal"]

    work["rsi_14"] = _compute_rsi(work["close"], period=rsi_period)

    bb_mid = work["close"].rolling(bb_window, min_periods=1).mean()
    bb_s = work["close"].rolling(bb_window, min_periods=1).std(ddof=0).fillna(0.0)
    work["bb_mid"] = bb_mid
    work["bb_upper"] = bb_mid + bb_std * bb_s
    work["bb_lower"] = bb_mid - bb_std * bb_s

    work["atr_14"] = _compute_atr(work, period=14)
    work["cum_max"] = work["close"].cummax()
    work["drawdown_pct"] = (work["close"] / work["cum_max"] - 1.0) * 100.0
    work["rolling_vol_20"] = work["returns"].rolling(20, min_periods=5).std(ddof=0) * np.sqrt(252) * 100.0

    # Key support & resistance from recent 60 bars (quantiles + extrema)
    lookback = work.tail(min(60, len(work)))
    levels = {
        "resistance_major": float(lookback["high"].max()),
        "resistance_pivot": float(lookback["high"].quantile(0.85)),
        "support_pivot": float(lookback["low"].quantile(0.15)),
        "support_major": float(lookback["low"].min()),
    }

    # Latest indicator signals + Confluence score (-100 to +100)
    last = work.iloc[-1]
    prev = work.iloc[-2]
    signals: list[dict[str, Any]] = []
    score = 0

    # 1. Price vs SMA fast
    if last["close"] > last["sma_20"]:
        signals.append({"Indicator": f"Price vs SMA({sma_fast})", "Reading": f"{last['close']:.2f} > {last['sma_20']:.2f}", "Signal": "Bullish", "Weight": "+20"})
        score += 20
    else:
        signals.append({"Indicator": f"Price vs SMA({sma_fast})", "Reading": f"{last['close']:.2f} < {last['sma_20']:.2f}", "Signal": "Bearish", "Weight": "-20"})
        score -= 20

    # 2. Golden / Death alignment
    if last["sma_20"] > last["sma_50"]:
        signals.append({"Indicator": f"SMA({sma_fast}) vs SMA({sma_slow})", "Reading": f"{last['sma_20']:.2f} > {last['sma_50']:.2f}", "Signal": "Bullish", "Weight": "+25"})
        score += 25
    else:
        signals.append({"Indicator": f"SMA({sma_fast}) vs SMA({sma_slow})", "Reading": f"{last['sma_20']:.2f} < {last['sma_50']:.2f}", "Signal": "Bearish", "Weight": "-25"})
        score -= 25

    # 3. RSI
    rsi_val = float(last["rsi_14"])
    if rsi_val >= 70:
        signals.append({"Indicator": f"RSI({rsi_period})", "Reading": f"{rsi_val:.1f} (Overbought)", "Signal": "Caution / Pullback", "Weight": "-15"})
        score -= 15
    elif rsi_val <= 30:
        signals.append({"Indicator": f"RSI({rsi_period})", "Reading": f"{rsi_val:.1f} (Oversold)", "Signal": "Mean-Reversion Watch", "Weight": "+15"})
        score += 15
    elif rsi_val >= 52:
        signals.append({"Indicator": f"RSI({rsi_period})", "Reading": f"{rsi_val:.1f} (Bullish Momentum)", "Signal": "Bullish", "Weight": "+15"})
        score += 15
    elif rsi_val <= 48:
        signals.append({"Indicator": f"RSI({rsi_period})", "Reading": f"{rsi_val:.1f} (Weak Momentum)", "Signal": "Bearish", "Weight": "-15"})
        score -= 15
    else:
        signals.append({"Indicator": f"RSI({rsi_period})", "Reading": f"{rsi_val:.1f} (Neutral)", "Signal": "Neutral", "Weight": "0"})

    # 4. MACD
    if last["macd"] > last["macd_signal"]:
        cross = " (Fresh Bull Cross)" if prev["macd"] <= prev["macd_signal"] else ""
        signals.append({"Indicator": "MACD(12,26,9)", "Reading": f"{last['macd']:.3f} > {last['macd_signal']:.3f}{cross}", "Signal": "Bullish", "Weight": "+25"})
        score += 25
    else:
        cross = " (Fresh Bear Cross)" if prev["macd"] >= prev["macd_signal"] else ""
        signals.append({"Indicator": "MACD(12,26,9)", "Reading": f"{last['macd']:.3f} < {last['macd_signal']:.3f}{cross}", "Signal": "Bearish", "Weight": "-25"})
        score -= 25

    # 5. Bollinger position
    bb_range = float(last["bb_upper"] - last["bb_lower"])
    bb_pct_b = ((float(last["close"]) - float(last["bb_lower"])) / bb_range) if bb_range > 1e-9 else 0.5
    if bb_pct_b > 0.95:
        signals.append({"Indicator": "Bollinger %B", "Reading": f"{bb_pct_b:.2f} (Upper Band Test)", "Signal": "Extended / Overbought", "Weight": "-15"})
        score -= 15
    elif bb_pct_b < 0.05:
        signals.append({"Indicator": "Bollinger %B", "Reading": f"{bb_pct_b:.2f} (Lower Band Test)", "Signal": "Extended / Oversold", "Weight": "+15"})
        score += 15
    else:
        signals.append({"Indicator": "Bollinger %B", "Reading": f"{bb_pct_b:.2f} (Inside Bands)", "Signal": "Neutral", "Weight": "0"})

    confluence_score = int(np.clip(score, -100, 100))
    if confluence_score >= 45:
        regime = "Strong Bullish Bias"
    elif confluence_score >= 15:
        regime = "Mild Bullish Bias"
    elif confluence_score <= -45:
        regime = "Strong Bearish Bias"
    elif confluence_score <= -15:
        regime = "Mild Bearish Bias"
    else:
        regime = "Sideways / Range-Bound"

    signals_table = pd.DataFrame(signals)

    # Risk metrics (annualized assuming daily bars)
    rets = work["returns"].iloc[1:]
    ann_return = float(rets.mean() * 252 * 100.0)
    ann_vol = float(rets.std(ddof=0) * np.sqrt(252) * 100.0)
    sharpe = float((rets.mean() / rets.std(ddof=0)) * np.sqrt(252)) if rets.std(ddof=0) > 1e-9 else 0.0
    max_dd = float(work["drawdown_pct"].min())
    var_95 = float(np.percentile(rets, 5) * 100.0) if len(rets) > 5 else 0.0

    risk_metrics = {
        "total_return_pct": round(float((work["close"].iloc[-1] / work["close"].iloc[0] - 1.0) * 100.0), 2),
        "annualized_return_pct": round(ann_return, 2),
        "annualized_volatility_pct": round(ann_vol, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "daily_var_95_pct": round(var_95, 2),
        "atr_pct_of_price": round(float(last["atr_14"] / last["close"] * 100.0), 2),
    }

    # Historical rule-based strategy backtest (Long when SMA fast > SMA slow & RSI < 75, no lookahead!)
    raw_pos = ((work["sma_20"] > work["sma_50"]) & (work["rsi_14"] < 75)).astype(float)
    work["position"] = raw_pos.shift(1).fillna(0.0)  # Execute next bar to avoid lookahead bias
    work["strategy_ret"] = work["position"] * work["returns"]
    work["buy_hold_equity"] = (1.0 + work["returns"]).cumprod() * 100.0
    work["strategy_equity"] = (1.0 + work["strategy_ret"]).cumprod() * 100.0

    strat_total = float(work["strategy_equity"].iloc[-1] - 100.0)
    bh_total = float(work["buy_hold_equity"].iloc[-1] - 100.0)
    active_bars = work[work["position"] > 0]
    win_rate = float((active_bars["strategy_ret"] > 0).mean() * 100.0) if len(active_bars) > 0 else 0.0
    strat_peak = work["strategy_equity"].cummax()
    strat_dd = float(((work["strategy_equity"] / strat_peak) - 1.0).min() * 100.0)
    entries = int(((work["position"] == 1) & (work["position"].shift(1).fillna(0) == 0)).sum())

    backtest_equity = work[["date", "buy_hold_equity", "strategy_equity", "position"]].copy()
    backtest_stats = {
        "strategy_rule": f"Long when SMA({sma_fast}) > SMA({sma_slow}) & RSI({rsi_period}) < 75",
        "strategy_return_pct": round(strat_total, 2),
        "buy_hold_return_pct": round(bh_total, 2),
        "alpha_vs_buy_hold_pct": round(strat_total - bh_total, 2),
        "active_bar_win_rate_pct": round(win_rate, 1),
        "strategy_max_drawdown_pct": round(strat_dd, 2),
        "trade_entries": entries,
        "time_in_market_pct": round(float(work["position"].mean() * 100.0), 1),
    }

    change_1d = float((last["close"] / prev["close"] - 1.0) * 100.0)
    kpis = {
        "latest_price": round(float(last["close"]), 2),
        "last_bar_change_pct": round(change_1d, 2),
        "rsi_14": round(rsi_val, 1),
        "macd_hist": round(float(last["macd_hist"]), 4),
        "regime": regime,
        "confluence_score": confluence_score,
        "annualized_vol_pct": risk_metrics["annualized_volatility_pct"],
        "max_drawdown_pct": risk_metrics["max_drawdown_pct"],
    }

    return MarketAnalysisResult(
        date_col=date_col,
        price_col=close_col,
        has_ohlc=has_ohlc,
        has_volume=has_volume,
        data=work,
        signals_table=signals_table,
        backtest_equity=backtest_equity,
        backtest_stats=backtest_stats,
        risk_metrics=risk_metrics,
        levels=levels,
        regime=regime,
        confluence_score=confluence_score,
        kpis=kpis,
    )
