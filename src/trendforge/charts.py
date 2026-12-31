"""Technical Dark-Theme Plotly Visualizers for Business Forecasting & Market Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from trendforge.business_engine import BusinessAnalysisResult
from trendforge.market_engine import MarketAnalysisResult

BG_COLOR = "#0B0F17"
PANEL_COLOR = "#111827"
GRID_COLOR = "#1F2937"
TEXT_COLOR = "#E5E7EB"
MUTED_COLOR = "#9CA3AF"
ACCENT_CYAN = "#00D4AA"
ACCENT_BLUE = "#38BDF8"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#F43F5E"
ACCENT_VIOLET = "#A78BFA"


def _apply_analyst_layout(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="monospace", size=14, color=TEXT_COLOR), x=0.01),
        height=height,
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=PANEL_COLOR,
        font=dict(family="monospace", size=11, color=TEXT_COLOR),
        margin=dict(l=52, r=24, t=48, b=42),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(17,24,39,0.7)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
            font=dict(size=10),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, linecolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, linecolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def plot_business_forecast(res: BusinessAnalysisResult) -> go.Figure:
    fig = go.Figure()
    hist = res.history
    fc = res.forecast

    # 95% confidence band
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc["date"], fc["date"].iloc[::-1]]),
            y=pd.concat([fc["upper_95"], fc["lower_95"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(0, 212, 170, 0.10)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% CI",
            hoverinfo="skip",
        )
    )
    # 80% confidence band
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc["date"], fc["date"].iloc[::-1]]),
            y=pd.concat([fc["upper_80"], fc["lower_80"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(0, 212, 170, 0.20)",
            line=dict(color="rgba(0,0,0,0)"),
            name="80% CI",
            hoverinfo="skip",
        )
    )
    # Actual history
    fig.add_trace(
        go.Scatter(
            x=hist["date"],
            y=hist["value"],
            mode="lines",
            name="Actual",
            line=dict(color=ACCENT_BLUE, width=2),
        )
    )
    # Forecast line bridged from last actual
    bridge_x = pd.concat([pd.Series([hist["date"].iloc[-1]]), fc["date"]], ignore_index=True)
    bridge_y = pd.concat([pd.Series([hist["value"].iloc[-1]]), fc["forecast"]], ignore_index=True)
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines",
            name=f"Forecast ({res.best_model})",
            line=dict(color=ACCENT_CYAN, width=2.4, dash="dash"),
        )
    )
    # Anomalies overlay
    if not res.anomalies.empty:
        fig.add_trace(
            go.Scatter(
                x=res.anomalies["date"],
                y=res.anomalies["value"],
                mode="markers",
                name="Anomalies",
                marker=dict(color=ACCENT_RED, size=8, symbol="diamond", line=dict(width=1, color="#FFFFFF")),
            )
        )
    return _apply_analyst_layout(
        fig,
        f"FORECAST // {res.target_col.upper()} [{res.best_model} | {res.resample_rule}]",
        height=450,
    )


def plot_business_backtest(res: BusinessAnalysisResult) -> go.Figure:
    fig = go.Figure()
    bt = res.backtest_df
    fig.add_trace(
        go.Scatter(
            x=bt["date"],
            y=bt["actual"],
            mode="lines+markers",
            name="Actual (Holdout)",
            line=dict(color="#F9FAFB", width=2.2),
            marker=dict(size=5),
        )
    )
    palette = [ACCENT_CYAN, ACCENT_BLUE, ACCENT_AMBER, ACCENT_VIOLET]
    model_cols = [c for c in bt.columns if c not in ("date", "actual")]
    for i, col in enumerate(model_cols):
        width = 2.4 if col == res.best_model else 1.4
        dash = "solid" if col == res.best_model else "dot"
        fig.add_trace(
            go.Scatter(
                x=bt["date"],
                y=bt[col],
                mode="lines",
                name=f"{col}" + (" ★" if col == res.best_model else ""),
                line=dict(color=palette[i % len(palette)], width=width, dash=dash),
            )
        )
    return _apply_analyst_layout(fig, "HOLDOUT BACKTEST // MODEL COMPARISON", height=360)


def plot_seasonal_decomposition(decomp: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=("Trend Component", "Seasonal Component", "Residuals"),
    )
    fig.add_trace(go.Scatter(x=decomp["date"], y=decomp["trend"], line=dict(color=ACCENT_CYAN, width=2), name="Trend"), row=1, col=1)
    fig.add_trace(go.Scatter(x=decomp["date"], y=decomp["seasonal"], line=dict(color=ACCENT_BLUE, width=1.6), name="Seasonal"), row=2, col=1)
    fig.add_trace(
        go.Bar(x=decomp["date"], y=decomp["residual"], marker_color=np.where(decomp["residual"] >= 0, ACCENT_AMBER, ACCENT_RED), name="Residual"),
        row=3,
        col=1,
    )
    fig = _apply_analyst_layout(fig, "ADDITIVE SEASONAL DECOMPOSITION", height=480)
    fig.update_layout(showlegend=False)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: list[str]) -> go.Figure:
    corr = df[numeric_cols].corr().round(2)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale=[[0.0, ACCENT_RED], [0.5, "#1E293B"], [1.0, ACCENT_CYAN]],
            zmin=-1,
            zmax=1,
            text=corr.values,
            texttemplate="%{text:.2f}",
            textfont=dict(size=10, color=TEXT_COLOR),
            hoverongaps=False,
        )
    )
    return _apply_analyst_layout(fig, "FEATURE CORRELATION MATRIX (PEARSON r)", height=360)


def plot_market_chart(res: MarketAnalysisResult) -> go.Figure:
    df = res.data
    rows = 3 if res.has_volume else 2
    row_heights = [0.58, 0.16, 0.26] if res.has_volume else [0.68, 0.32]

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=row_heights,
        subplot_titles=(
            ("Price Action, Moving Averages & Bollinger Bands", "Volume", "MACD (12, 26, 9)")
            if res.has_volume
            else ("Price Action, Moving Averages & Bollinger Bands", "MACD (12, 26, 9)")
        ),
    )

    if res.has_ohlc:
        fig.add_trace(
            go.Candlestick(
                x=df["date"],
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                name="OHLC",
                increasing_line_color=ACCENT_CYAN,
                decreasing_line_color=ACCENT_RED,
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["close"], name="Close", line=dict(color=ACCENT_BLUE, width=2)),
            row=1,
            col=1,
        )

    fig.add_trace(go.Scatter(x=df["date"], y=df["sma_20"], name="SMA 20", line=dict(color=ACCENT_AMBER, width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["sma_50"], name="SMA 50", line=dict(color=ACCENT_VIOLET, width=1.4)), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["bb_upper"], name="BB Upper", line=dict(color="rgba(56,189,248,0.45)", width=1, dash="dot")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["bb_lower"],
            name="BB Lower",
            fill="tonexty",
            fillcolor="rgba(56,189,248,0.06)",
            line=dict(color="rgba(56,189,248,0.45)", width=1, dash="dot"),
        ),
        row=1,
        col=1,
    )

    # Pivot support/resistance lines
    fig.add_hline(y=res.levels["resistance_pivot"], line_dash="dash", line_color="rgba(244,63,94,0.55)", row=1, col=1)
    fig.add_hline(y=res.levels["support_pivot"], line_dash="dash", line_color="rgba(0,212,170,0.55)", row=1, col=1)

    macd_row = 2
    if res.has_volume:
        vol_colors = np.where(df["close"] >= df["open"], "rgba(0,212,170,0.65)", "rgba(244,63,94,0.65)")
        fig.add_trace(go.Bar(x=df["date"], y=df["volume"], name="Volume", marker_color=vol_colors), row=2, col=1)
        macd_row = 3

    hist_colors = np.where(df["macd_hist"] >= 0, ACCENT_CYAN, ACCENT_RED)
    fig.add_trace(go.Bar(x=df["date"], y=df["macd_hist"], name="MACD Hist", marker_color=hist_colors), row=macd_row, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["macd"], name="MACD", line=dict(color=ACCENT_BLUE, width=1.5)), row=macd_row, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["macd_signal"], name="Signal", line=dict(color=ACCENT_AMBER, width=1.3)), row=macd_row, col=1)

    fig = _apply_analyst_layout(
        fig,
        f"TECHNICAL TERMINAL // {res.price_col.upper()} [{res.regime} | Score {res.confluence_score:+d}]",
        height=640,
    )
    fig.update_layout(xaxis_rangeslider_visible=False)
    return fig


def plot_rsi_drawdown(res: MarketAnalysisResult) -> go.Figure:
    df = res.data
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        subplot_titles=("RSI (14) — Momentum Oscillator", "Underwater Drawdown (%)"),
    )
    fig.add_trace(go.Scatter(x=df["date"], y=df["rsi_14"], name="RSI(14)", line=dict(color=ACCENT_CYAN, width=1.9)), row=1, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color=ACCENT_RED, row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color=ACCENT_CYAN, row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["drawdown_pct"],
            name="Drawdown %",
            fill="tozeroy",
            fillcolor="rgba(244,63,94,0.22)",
            line=dict(color=ACCENT_RED, width=1.6),
        ),
        row=2,
        col=1,
    )
    return _apply_analyst_layout(fig, "OSCILLATOR & RISK PROFILE", height=400)


def plot_strategy_backtest(res: MarketAnalysisResult) -> go.Figure:
    eq = res.backtest_equity
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eq["date"],
            y=eq["buy_hold_equity"],
            name="Buy & Hold (Base=100)",
            line=dict(color=MUTED_COLOR, width=1.8, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eq["date"],
            y=eq["strategy_equity"],
            name="SMA+RSI Rule Strategy (Base=100)",
            line=dict(color=ACCENT_CYAN, width=2.4),
        )
    )
    return _apply_analyst_layout(
        fig,
        f"STRATEGY BACKTEST (NO LOOKAHEAD) // {res.backtest_stats['strategy_rule']}",
        height=360,
    )
