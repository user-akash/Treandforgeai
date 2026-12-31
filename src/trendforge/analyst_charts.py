"""Additional Data Analyst visualizers: Distribution, Boxplot, and SQL Auto-Chart."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from trendforge.charts import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_CYAN,
    ACCENT_RED,
    _apply_analyst_layout,
)


def plot_distribution_and_box(df: pd.DataFrame, col: str) -> go.Figure:
    vals = pd.to_numeric(df[col], errors="coerce").dropna()
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.28, 0.72],
        vertical_spacing=0.06,
        subplot_titles=(f"Box Plot & Outliers — {col}", f"Distribution Histogram — {col}"),
    )
    fig.add_trace(
        go.Box(x=vals, name=col, marker_color=ACCENT_AMBER, line_color=ACCENT_CYAN, boxmean=True),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(x=vals, nbinsx=30, name="Count", marker_color=ACCENT_BLUE, opacity=0.82),
        row=2,
        col=1,
    )
    fig = _apply_analyst_layout(fig, f"EDA DISTRIBUTION // {col.upper()}", height=380)
    fig.update_layout(showlegend=False)
    return fig


def plot_sql_auto_chart(df: pd.DataFrame) -> go.Figure | None:
    """Automatically plot a clean bar/line chart if a SQL result has 1 label + >=1 numeric col."""
    if df.empty or df.shape[1] < 2:
        return None
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    non_num = [c for c in df.columns if c not in num_cols]
    if not num_cols:
        return None
    x_col = non_num[0] if non_num else df.columns[0]
    y_col = num_cols[0] if num_cols[0] != x_col else (num_cols[1] if len(num_cols) > 1 else None)
    if y_col is None:
        return None

    plot_df = df.head(40)
    is_series = any(k in str(x_col).lower() for k in ("date", "month", "day", "week", "year", "time"))
    if is_series and len(plot_df) >= 4:
        fig = px.line(plot_df, x=x_col, y=y_col, markers=True, color_discrete_sequence=[ACCENT_CYAN])
    else:
        fig = px.bar(plot_df, x=x_col, y=y_col, color_discrete_sequence=[ACCENT_BLUE])
    fig.update_traces(marker_line_width=0)
    return _apply_analyst_layout(fig, f"QUERY VISUALIZATION // {y_col} BY {x_col}", height=320)


def plot_pivot_heatmap(pivot_df: pd.DataFrame, index_col: str) -> go.Figure | None:
    """Render a quick visual bar/heatmap summary for a computed Pivot Table."""
    work = pivot_df[pivot_df[index_col] != "TOTAL"].copy()
    val_cols = [c for c in work.columns if c not in (index_col, "TOTAL") and pd.api.types.is_numeric_dtype(work[c])]
    if work.empty or not val_cols:
        return None
    if len(val_cols) == 1:
        y = val_cols[0]
        fig = go.Figure(
            data=go.Bar(
                x=work[index_col].astype(str),
                y=work[y],
                marker_color=ACCENT_CYAN,
            )
        )
        return _apply_analyst_layout(fig, f"PIVOT CHART // {y} BY {index_col}", height=320)

    z = work[val_cols].values
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[str(c) for c in val_cols],
            y=work[index_col].astype(str).tolist(),
            colorscale=[[0.0, "#1E293B"], [0.5, ACCENT_BLUE], [1.0, ACCENT_CYAN]],
        )
    )
    return _apply_analyst_layout(fig, f"PIVOT HEATMAP // {index_col}", height=340)


def plot_anomaly_magnitude(anoms: pd.DataFrame) -> go.Figure | None:
    if anoms.empty:
        return None
    colors = [ACCENT_RED if z >= 0 else ACCENT_AMBER for z in anoms["z_score"]]
    fig = go.Figure(
        data=go.Bar(x=pd.to_datetime(anoms["date"]).dt.strftime("%Y-%m-%d"), y=anoms["z_score"], marker_color=colors)
    )
    return _apply_analyst_layout(fig, "ANOMALY SEVERITY (MAD Z-SCORE)", height=280)
