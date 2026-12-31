"""Multi-sheet Excel (.xlsx), HTML & Markdown Executive Report Exporters."""

from __future__ import annotations

from datetime import date, datetime
from io import BytesIO
from typing import Any

import pandas as pd

from trendforge.business_engine import BusinessAnalysisResult
from trendforge.market_engine import MarketAnalysisResult
from trendforge.profiler import DataProfile

_MAX_EXCEL_ROWS = 100_000
_MAX_STYLED_CELL_ROWS = 2_500


def _style_workbook(writer: pd.ExcelWriter) -> None:
    """Apply crisp technical dark-header styling, AutoFilter, zebra rows & number formats."""
    from openpyxl.styles import Alignment, Font, PatternFill

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    zebra_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    header_font = Font(name="Consolas", size=10, bold=True, color="00D4AA")
    body_font = Font(name="Consolas", size=10, color="111827")

    for sheet in writer.sheets.values():
        sheet.freeze_panes = "A2"
        if sheet.max_row >= 1 and sheet.max_column >= 1:
            sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

        # Keep large 25k-100k row exports fast on Streamlit Cloud
        if sheet.max_row <= _MAX_STYLED_CELL_ROWS:
            for row_idx in range(2, sheet.max_row + 1):
                use_zebra = row_idx % 2 == 1
                for cell in sheet[row_idx]:
                    cell.font = body_font
                    if use_zebra:
                        cell.fill = zebra_fill
                    val = cell.value
                    if isinstance(val, (datetime, date)):
                        cell.number_format = "yyyy-mm-dd"
                    elif isinstance(val, bool):
                        pass
                    elif isinstance(val, int):
                        cell.number_format = "#,##0"
                    elif isinstance(val, float):
                        cell.number_format = "#,##0.00"

        for col_cells in sheet.iter_cols(min_row=1, max_row=min(sheet.max_row, 200)):
            max_len = 0
            col_letter = col_cells[0].column_letter
            for cell in col_cells:
                val_len = len(str(cell.value)) if cell.value is not None else 0
                if val_len > max_len:
                    max_len = val_len
            sheet.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 46)


def _strip_tz(df: pd.DataFrame) -> pd.DataFrame:
    """Remove timezone info from datetime columns so openpyxl writes cleanly."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            try:
                if getattr(out[col].dt, "tz", None) is not None:
                    out[col] = out[col].dt.tz_localize(None)
            except Exception:
                pass
    return out


def _build_cleaning_audit_df(
    profile: DataProfile,
    raw_df: pd.DataFrame | None,
    cleaned_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build a structured Before-vs-After + Step-by-Step Cleaning Audit table."""
    rows: list[dict[str, Any]] = []
    if raw_df is not None and cleaned_df is not None:
        raw_missing = int(raw_df.isna().sum().sum())
        clean_missing = int(cleaned_df.isna().sum().sum())
        raw_dupes = int(raw_df.duplicated().sum())
        clean_dupes = int(cleaned_df.duplicated().sum())
        rows.extend(
            [
                {"Section": "BEFORE vs AFTER", "Step / Metric": "Total Rows", "Details": f"{len(raw_df):,} → {len(cleaned_df):,}"},
                {"Section": "BEFORE vs AFTER", "Step / Metric": "Total Columns", "Details": f"{raw_df.shape[1]} → {cleaned_df.shape[1]}"},
                {"Section": "BEFORE vs AFTER", "Step / Metric": "Missing Cells", "Details": f"{raw_missing:,} → {clean_missing:,}"},
                {"Section": "BEFORE vs AFTER", "Step / Metric": "Duplicate Rows", "Details": f"{raw_dupes:,} → {clean_dupes:,}"},
                {"Section": "BEFORE vs AFTER", "Step / Metric": "Data Quality Score", "Details": f"{profile.quality_score}/100"},
                {"Section": "BEFORE vs AFTER", "Step / Metric": "Detected Domain", "Details": f"{profile.detected_domain.upper()} ({int(profile.domain_confidence * 100)}%)"},
            ]
        )
    for idx, step in enumerate(profile.cleaning_log, start=1):
        rows.append({"Section": "CLEANING STEP", "Step / Metric": f"Step {idx}", "Details": step})
    for idx, warn in enumerate(getattr(profile, "quality_warnings", []), start=1):
        rows.append({"Section": "QUALITY WARNING", "Step / Metric": f"Alert {idx}", "Details": warn})
    return pd.DataFrame(rows)


def _write_audit_sheets(
    writer: pd.ExcelWriter,
    profile: DataProfile | None = None,
    raw_df: pd.DataFrame | None = None,
    cleaned_df: pd.DataFrame | None = None,
) -> None:
    """Append Cleaned_Data, Raw_Data, and Cleaning_Log sheets for full auditability."""
    if cleaned_df is not None:
        _strip_tz(cleaned_df.head(_MAX_EXCEL_ROWS)).to_excel(writer, sheet_name="Cleaned_Data", index=False)
    if raw_df is not None:
        _strip_tz(raw_df.head(_MAX_EXCEL_ROWS)).to_excel(writer, sheet_name="Raw_Data", index=False)
    if profile is not None:
        audit_df = _build_cleaning_audit_df(profile, raw_df, cleaned_df)
        audit_df.to_excel(writer, sheet_name="Cleaning_Log", index=False)


def export_business_excel(
    profile: DataProfile,
    result: BusinessAnalysisResult,
    ai_summary: str = "",
    raw_df: pd.DataFrame | None = None,
    cleaned_df: pd.DataFrame | None = None,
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
        _strip_tz(result.forecast).to_excel(writer, sheet_name="Forecast", index=False)
        _strip_tz(result.history).to_excel(writer, sheet_name="Historical_Series", index=False)
        if not result.anomalies.empty:
            _strip_tz(result.anomalies).to_excel(writer, sheet_name="Anomalies", index=False)
        profile.column_stats.to_excel(writer, sheet_name="Data_Profile", index=False)
        _write_audit_sheets(writer, profile=profile, raw_df=raw_df, cleaned_df=cleaned_df)
        _style_workbook(writer)
    buf.seek(0)
    return buf.getvalue()


def export_market_excel(
    profile: DataProfile,
    result: MarketAnalysisResult,
    ai_summary: str = "",
    raw_df: pd.DataFrame | None = None,
    cleaned_df: pd.DataFrame | None = None,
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
        _strip_tz(result.data.tail(500)).to_excel(writer, sheet_name="Indicators_Data", index=False)
        _strip_tz(result.backtest_equity).to_excel(writer, sheet_name="Strategy_Backtest", index=False)
        profile.column_stats.to_excel(writer, sheet_name="Data_Profile", index=False)
        _write_audit_sheets(writer, profile=profile, raw_df=raw_df, cleaned_df=cleaned_df)
        _style_workbook(writer)
    buf.seek(0)
    return buf.getvalue()


def export_cleaned_excel(
    df: pd.DataFrame,
    sheet_name: str = "Cleaned_Data",
    raw_df: pd.DataFrame | None = None,
    profile: DataProfile | None = None,
) -> bytes:
    """Export Cleaned_Data + optional untouched Raw_Data & Cleaning_Log audit workbook."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        _strip_tz(df.head(_MAX_EXCEL_ROWS)).to_excel(writer, sheet_name="Cleaned_Data", index=False)
        if raw_df is not None:
            _strip_tz(raw_df.head(_MAX_EXCEL_ROWS)).to_excel(writer, sheet_name="Raw_Data", index=False)
        if profile is not None:
            audit_df = _build_cleaning_audit_df(profile, raw_df, df)
            audit_df.to_excel(writer, sheet_name="Cleaning_Log", index=False)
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
