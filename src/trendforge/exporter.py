"""Multi-sheet Excel (.xlsx) & Markdown Executive Report Exporters."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import pandas as pd

from trendforge.business_engine import BusinessAnalysisResult
from trendforge.market_engine import MarketAnalysisResult
from trendforge.profiler import DataProfile


def _style_workbook(writer: pd.ExcelWriter) -> None:
    """Apply crisp technical dark-header styling and auto column widths."""
    from openpyxl.styles import Alignment, Font, PatternFill

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    header_font = Font(name="Consolas", size=10, bold=True, color="00D4AA")
    body_font = Font(name="Consolas", size=10, color="111827")

    for sheet in writer.sheets.values():
        sheet.freeze_panes = "A2"
        for cell in sheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for col in sheet.columns:
            max_len = 0
            col_letter = col[0].column_letter
            for cell in col:
                if cell.row > 1:
                    cell.font = body_font
                val_len = len(str(cell.value)) if cell.value is not None else 0
                if val_len > max_len:
                    max_len = val_len
            sheet.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 42)


def export_business_excel(
    profile: DataProfile,
    result: BusinessAnalysisResult,
    ai_summary: str = "",
) -> bytes:
    """Generate a formatted multi-sheet .xlsx deliverable for business forecasting."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_rows: list[dict[str, Any]] = [
            {"Metric": "Source File", "Value": profile.source_name},
            {"Metric": "Domain", "Value": "Business Forecasting"},
            {"Metric": "Target Column", "Value": result.target_col},
            {"Metric": "Data Quality Score", "Value": f"{profile.quality_score}/100"},
            {"Metric": "Winning Model", "Value": result.best_model},
            {"Metric": "Backtest MAPE (%)", "Value": round(result.best_metrics.mape, 2)},
            {"Metric": "Backtest RMSE", "Value": round(result.best_metrics.rmse, 2)},
            {"Metric": "Backtest R²", "Value": round(result.best_metrics.r2, 4)},
            {"Metric": "Directional Accuracy (%)", "Value": round(result.best_metrics.directional_accuracy, 1)},
        ]
        for k, v in result.kpis.items():
            summary_rows.append({"Metric": k.replace("_", " ").title(), "Value": v})
        if ai_summary:
            summary_rows.append({"Metric": "AI Analyst Executive Brief", "Value": ai_summary[:4000]})

        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Executive_Summary", index=False)
        result.metrics_table.to_excel(writer, sheet_name="Model_Backtest", index=False)
        result.forecast.to_excel(writer, sheet_name="Forecast", index=False)
        result.history.to_excel(writer, sheet_name="Historical_Series", index=False)
        if not result.anomalies.empty:
            result.anomalies.to_excel(writer, sheet_name="Anomalies", index=False)
        profile.column_stats.to_excel(writer, sheet_name="Data_Profile", index=False)
        _style_workbook(writer)
    buf.seek(0)
    return buf.getvalue()


def export_market_excel(
    profile: DataProfile,
    result: MarketAnalysisResult,
    ai_summary: str = "",
) -> bytes:
    """Generate a formatted multi-sheet .xlsx deliverable for market technical analysis."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_rows: list[dict[str, Any]] = [
            {"Metric": "Source File", "Value": profile.source_name},
            {"Metric": "Domain", "Value": "Market Technical Analysis"},
            {"Metric": "Price Column", "Value": result.price_col},
            {"Metric": "Regime Bias", "Value": result.regime},
            {"Metric": "Confluence Score (-100..+100)", "Value": result.confluence_score},
        ]
        for k, v in result.risk_metrics.items():
            summary_rows.append({"Metric": f"Risk: {k.replace('_', ' ').title()}", "Value": v})
        for k, v in result.levels.items():
            summary_rows.append({"Metric": f"Level: {k.replace('_', ' ').title()}", "Value": round(v, 2)})
        for k, v in result.backtest_stats.items():
            summary_rows.append({"Metric": f"Backtest: {k.replace('_', ' ').title()}", "Value": v})
        if ai_summary:
            summary_rows.append({"Metric": "AI Analyst Technical Brief", "Value": ai_summary[:4000]})

        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Executive_Summary", index=False)
        result.signals_table.to_excel(writer, sheet_name="Signal_Checklist", index=False)
        result.data.tail(500).to_excel(writer, sheet_name="Indicators_Data", index=False)
        result.backtest_equity.to_excel(writer, sheet_name="Strategy_Backtest", index=False)
        profile.column_stats.to_excel(writer, sheet_name="Data_Profile", index=False)
        _style_workbook(writer)
    buf.seek(0)
    return buf.getvalue()


def export_cleaned_excel(df: pd.DataFrame, sheet_name: str = "Cleaned_Data") -> bytes:
    """Export the cleaned DataFrame as a styled single-sheet .xlsx workbook."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name[:31] or "Cleaned_Data", index=False)
        _style_workbook(writer)
    buf.seek(0)
    return buf.getvalue()


def export_html_report(
    profile: DataProfile,
    context: dict[str, Any],
    ai_summary: str,
    figures: list[Any] | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
) -> bytes:
    """Build a standalone, print/PDF-ready dark-theme HTML report with interactive Plotly charts."""
    import html as _html
    import json as _json

    chart_blocks: list[str] = []
    if figures:
        for idx, fig in enumerate(figures):
            if fig is None:
                continue
            chart_html = fig.to_html(
                full_html=False,
                include_plotlyjs=("cdn" if idx == 0 else False),
                config={"displaylogo": False, "responsive": True},
            )
            chart_blocks.append(f'<div class="card">{chart_html}</div>')

    table_blocks: list[str] = []
    if tables:
        for title, tdf in tables.items():
            if tdf is None or tdf.empty:
                continue
            t_html = tdf.head(60).to_html(index=False, border=0, classes="tf-tbl")
            table_blocks.append(f'<div class="card"><h3>{_html.escape(title)}</h3><div class="tbl-wrap">{t_html}</div></div>')

    ai_block = (
        f'<div class="card"><h3>AI Analyst Briefing</h3><pre class="brief">{_html.escape(ai_summary)}</pre></div>'
        if ai_summary
        else ""
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TrendForge AI Report — {_html.escape(profile.source_name)}</title>
<style>
  body {{ background:#0B0F17; color:#E5E7EB; font-family:'Consolas','Courier New',monospace; margin:0; padding:24px; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  .hdr {{ background:#111827; border:1px solid #1E293B; border-left:4px solid #00D4AA; border-radius:6px; padding:18px 22px; margin-bottom:18px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
  .hdr h1 {{ margin:0; font-size:20px; color:#F9FAFB; }}
  .meta {{ color:#9CA3AF; font-size:12px; margin-top:4px; }}
  .btn {{ background:#00D4AA; color:#0B0F17; border:none; border-radius:4px; padding:8px 14px; font-weight:700; cursor:pointer; font-family:inherit; }}
  .card {{ background:#111827; border:1px solid #1E293B; border-radius:6px; padding:16px; margin-bottom:16px; }}
  h3 {{ margin:0 0 10px 0; color:#00D4AA; font-size:13px; letter-spacing:.06em; text-transform:uppercase; }}
  .brief {{ white-space:pre-wrap; font-family:inherit; font-size:12.5px; line-height:1.55; margin:0; color:#E5E7EB; }}
  .tbl-wrap {{ overflow-x:auto; }}
  table.tf-tbl {{ width:100%; border-collapse:collapse; font-size:12px; }}
  table.tf-tbl th {{ background:#0F172A; color:#00D4AA; padding:8px; text-align:left; border-bottom:1px solid #1E293B; }}
  table.tf-tbl td {{ padding:6px 8px; border-bottom:1px solid #1E293B; }}
  @media print {{ body {{ background:#fff; color:#111; }} .btn {{ display:none; }} .card,.hdr {{ border-color:#ccc; background:#fff; }} h3 {{ color:#0F766E; }} table.tf-tbl th {{ background:#f1f5f9; color:#0f172a; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>◈ TRENDFORGE AI — ANALYTICAL REPORT</h1>
      <div class="meta">Source: {_html.escape(profile.source_name)} | Domain: {profile.detected_domain.upper()} | Rows: {profile.rows:,} | Quality: {profile.quality_score}/100 | Range: {profile.date_min} → {profile.date_max}</div>
    </div>
    <button class="btn" onclick="window.print()">Print / Save PDF</button>
  </div>
  {ai_block}
  {''.join(chart_blocks)}
  {''.join(table_blocks)}
  <div class="card">
    <h3>Verified Metrics Snapshot (JSON)</h3>
    <pre class="brief">{_html.escape(_json.dumps(context, indent=2, default=str))}</pre>
  </div>
</div>
</body>
</html>"""
    return page.encode("utf-8")


def export_markdown_report(
    profile: DataProfile,
    context: dict[str, Any],
    ai_summary: str,
) -> str:
    """Export a clean portfolio-ready Markdown analyst report."""
    lines = [
        "# TrendForge AI — Analytical Briefing",
        "",
        f"- **Source:** `{profile.source_name}`" + (f" (sheet: `{profile.sheet_name}`)" if profile.sheet_name else ""),
        f"- **Rows / Columns:** `{profile.rows}` × `{profile.cols}`",
        f"- **Data Quality Score:** `{profile.quality_score}/100`",
        f"- **Detected Domain:** `{profile.detected_domain.upper()}` ({int(profile.domain_confidence * 100)}% confidence)",
        f"- **Date Range:** `{profile.date_min}` → `{profile.date_max}` ({profile.inferred_freq})",
        "",
        "## AI Analyst Narrative",
        "",
        ai_summary or "_No AI narrative generated yet._",
        "",
        "## Verified Metrics Snapshot",
        "",
        "```json",
        pd.Series(context).to_json(indent=2),
        "```",
    ]
    return "\n".join(lines)
