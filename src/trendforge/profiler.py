"""Excel/CSV ingestion, data quality profiling, cleaning, and auto Domain Router."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
import pandas as pd

DomainType = Literal["business", "market"]

_DATE_HINTS = ("date", "time", "timestamp", "day", "month", "week", "period", "dt")
_MARKET_OHLC_ALIASES = {
    "open": ("open", "open_price", "opening"),
    "high": ("high", "high_price", "day_high"),
    "low": ("low", "low_price", "day_low"),
    "close": ("close", "adj close", "adj_close", "close_price", "closing", "ltp", "last"),
    "volume": ("volume", "vol", "qty", "shares"),
}
_BUSINESS_HINTS = (
    "sales",
    "revenue",
    "rev",
    "profit",
    "margin",
    "cost",
    "expense",
    "order",
    "orders",
    "units",
    "demand",
    "customers",
    "mrr",
    "arr",
    "gmv",
    "income",
    "amount",
    "quantity",
)


@dataclass
class DataProfile:
    """Summary profile and domain routing decision for a loaded dataset."""

    source_name: str
    sheet_name: str | None
    rows: int
    cols: int
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    quality_score: float
    date_col: str | None
    date_min: str | None
    date_max: str | None
    inferred_freq: str | None
    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    detected_domain: DomainType = "business"
    domain_confidence: float = 0.0
    domain_reasons: list[str] = field(default_factory=list)
    ohlcv_map: dict[str, str] = field(default_factory=dict)
    default_target_col: str | None = None
    column_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    cleaning_log: list[str] = field(default_factory=list)


def list_excel_sheets(source: str | Path | bytes | BinaryIO, filename: str = "") -> list[str]:
    """Return Excel sheet names if the source is an .xlsx/.xls file, else []."""
    name = str(source) if isinstance(source, (str, Path)) else filename
    if not name.lower().endswith((".xlsx", ".xls", ".xlsm")):
        return []
    if isinstance(source, bytes):
        buf: Any = BytesIO(source)
    else:
        buf = source
        if hasattr(buf, "seek"):
            buf.seek(0)
    excel = pd.ExcelFile(buf)
    if hasattr(buf, "seek"):
        buf.seek(0)
    return list(excel.sheet_names)


def load_tabular(
    source: str | Path | bytes | BinaryIO,
    filename: str = "",
    sheet_name: str | None = None,
) -> tuple[pd.DataFrame, str, str | None]:
    """Load an Excel or CSV file into a raw DataFrame."""
    name = Path(str(source)).name if isinstance(source, (str, Path)) else (filename or "uploaded_data")
    lower = name.lower()

    if isinstance(source, bytes):
        buf: Any = BytesIO(source)
    else:
        buf = source
        if hasattr(buf, "seek"):
            buf.seek(0)

    if lower.endswith((".xlsx", ".xls", ".xlsm")):
        chosen_sheet = sheet_name
        excel = pd.ExcelFile(buf)
        if chosen_sheet is None or chosen_sheet not in excel.sheet_names:
            chosen_sheet = excel.sheet_names[0]
        df = pd.read_excel(excel, sheet_name=chosen_sheet)
        return df, name, chosen_sheet

    df = pd.read_csv(buf)
    return df, name, None


def _normalize_col(name: Any) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def _detect_ohlcv_map(columns: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    norm_to_orig = {_normalize_col(c): c for c in columns}
    for key, aliases in _MARKET_OHLC_ALIASES.items():
        for alias in aliases:
            norm_alias = _normalize_col(alias)
            if norm_alias in norm_to_orig:
                mapping[key] = norm_to_orig[norm_alias]
                break
        if key not in mapping:
            for norm_col, orig_col in norm_to_orig.items():
                tokens = set(norm_col.split("_"))
                if any(_normalize_col(a) in tokens for a in aliases):
                    mapping[key] = orig_col
                    break
    return mapping


def _detect_date_column(df: pd.DataFrame) -> tuple[str | None, pd.Series | None]:
    best_col: str | None = None
    best_parsed: pd.Series | None = None
    best_score = 0.0

    for col in df.columns:
        series = df[col]
        col_norm = _normalize_col(col)
        is_hint = any(h in col_norm for h in _DATE_HINTS)

        if pd.api.types.is_datetime64_any_dtype(series):
            parsed = pd.to_datetime(series, errors="coerce")
            valid_ratio = float(parsed.notna().mean())
            score = valid_ratio + (0.5 if is_hint else 0.0)
            if valid_ratio >= 0.7 and score > best_score:
                best_col, best_parsed, best_score = col, parsed, score
            continue

        if pd.api.types.is_numeric_dtype(series):
            continue

        sample = series.dropna().astype(str).head(100)
        if sample.empty:
            continue
        parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
        sample_ratio = float(parsed_sample.notna().mean())
        if sample_ratio >= 0.75:
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            valid_ratio = float(parsed.notna().mean())
            score = valid_ratio + (0.5 if is_hint else 0.0)
            if score > best_score:
                best_col, best_parsed, best_score = col, parsed, score

    return best_col, best_parsed


def _coerce_numeric_strings(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convert numeric-looking object columns (e.g. '$1,234.50', '12%') cleanly."""
    log: list[str] = []
    out = df.copy()
    for col in out.columns:
        if not (pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col])):
            continue
        non_null = out[col].dropna().astype(str).str.strip()
        if len(non_null) < 5:
            continue
        cleaned = (
            non_null.str.replace(",", "", regex=False)
            .str.replace(r"^[\$₹€£]\s*", "", regex=True)
            .str.replace(r"%$", "", regex=True)
        )
        converted = pd.to_numeric(cleaned, errors="coerce")
        if converted.notna().mean() >= 0.9:
            full_clean = (
                out[col]
                .astype(str)
                .str.strip()
                .str.replace(",", "", regex=False)
                .str.replace(r"^[\$₹€£]\s*", "", regex=True)
                .str.replace(r"%$", "", regex=True)
            )
            out[col] = pd.to_numeric(full_clean, errors="coerce")
            log.append(f"Converted formatted text column '{col}' to numeric.")
    return out, log


def _infer_frequency(dt_series: pd.Series) -> str:
    unique_dates = dt_series.dropna().sort_values().drop_duplicates()
    if len(unique_dates) < 3:
        return "Irregular"
    median_days = unique_dates.diff().dropna().dt.total_seconds().median() / 86400.0
    if median_days <= 0.05:
        return "Intraday"
    if 0.7 <= median_days <= 1.5:
        return "Daily"
    if 5.5 <= median_days <= 8.5:
        return "Weekly"
    if 26 <= median_days <= 34:
        return "Monthly"
    if 80 <= median_days <= 100:
        return "Quarterly"
    if 340 <= median_days <= 390:
        return "Yearly"
    return f"~{median_days:.1f}d"


def _route_domain(
    df: pd.DataFrame,
    ohlcv_map: dict[str, str],
    numeric_cols: list[str],
) -> tuple[DomainType, float, list[str]]:
    reasons: list[str] = []
    market_score = 0.0
    business_score = 0.0

    ohlc_keys = {"open", "high", "low", "close"}
    found_ohlc = sorted(ohlc_keys.intersection(ohlcv_map.keys()))
    if len(found_ohlc) >= 3:
        market_score += 0.65
        reasons.append(f"Detected OHLC price columns: {', '.join(found_ohlc)}.")
    elif "close" in ohlcv_map:
        market_score += 0.35
        reasons.append(f"Detected price/close column: '{ohlcv_map['close']}'.")

    if "volume" in ohlcv_map:
        market_score += 0.25
        reasons.append(f"Detected trading volume column: '{ohlcv_map['volume']}'.")

    norm_cols = [_normalize_col(c) for c in df.columns]
    matched_biz = [
        c for c, n in zip(df.columns, norm_cols) if any(h in n for h in _BUSINESS_HINTS)
    ]
    if matched_biz:
        business_score += min(0.85, 0.35 + 0.15 * len(matched_biz))
        reasons.append(f"Detected business KPI columns: {', '.join(matched_biz[:4])}.")

    if not matched_biz and len(found_ohlc) < 3:
        if numeric_cols:
            business_score += 0.45
            reasons.append("Defaulting to Business Forecasting for generic numeric time-series.")

    if market_score > business_score:
        conf = min(0.99, round(market_score / max(market_score + business_score, 0.01), 2))
        return "market", conf, reasons
    conf = min(0.99, round(business_score / max(market_score + business_score, 0.01), 2))
    return "business", max(0.55, conf), reasons


def profile_and_clean(
    raw_df: pd.DataFrame,
    source_name: str = "dataset",
    sheet_name: str | None = None,
    drop_duplicates: bool = True,
    fill_missing: Literal["interpolate", "median", "zero", "keep"] = "interpolate",
) -> tuple[pd.DataFrame, DataProfile]:
    """Clean a raw DataFrame and return the cleaned DataFrame plus a rich DataProfile."""
    cleaning_log: list[str] = []
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    raw_missing = int(df.isna().sum().sum())
    raw_total_cells = max(1, int(df.shape[0] * df.shape[1]))
    raw_missing_pct = round(100.0 * raw_missing / raw_total_cells, 2)
    raw_dupes = int(df.duplicated().sum())

    # Remove completely empty rows/cols
    before_rows, before_cols = df.shape
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.shape[0] < before_rows:
        cleaning_log.append(f"Dropped {before_rows - df.shape[0]} completely empty rows.")
    if df.shape[1] < before_cols:
        cleaning_log.append(f"Dropped {before_cols - df.shape[1]} completely empty columns.")

    # Convert currency / percentage strings to numbers
    df, coerce_log = _coerce_numeric_strings(df)
    cleaning_log.extend(coerce_log)

    # Deduplicate
    if drop_duplicates and raw_dupes > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        cleaning_log.append(f"Removed {raw_dupes} duplicate rows.")

    # Detect and sort date column
    date_col, parsed_dates = _detect_date_column(df)
    inferred_freq: str | None = None
    date_min: str | None = None
    date_max: str | None = None
    if date_col is not None and parsed_dates is not None:
        df[date_col] = parsed_dates
        invalid_dates = int(df[date_col].isna().sum())
        if invalid_dates > 0:
            df = df.dropna(subset=[date_col])
            cleaning_log.append(f"Dropped {invalid_dates} rows with unparseable '{date_col}'.")
        df = df.sort_values(date_col).reset_index(drop=True)
        inferred_freq = _infer_frequency(df[date_col])
        if not df.empty:
            date_min = str(df[date_col].min().date())
            date_max = str(df[date_col].max().date())
        cleaning_log.append(f"Parsed & sorted datetime column '{date_col}' ({inferred_freq}).")

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [
        c for c in df.columns if c not in numeric_cols and c != date_col
    ]

    # Handle missing numeric values
    if fill_missing != "keep" and numeric_cols:
        filled_total = int(df[numeric_cols].isna().sum().sum())
        if filled_total > 0:
            if fill_missing == "interpolate":
                df[numeric_cols] = df[numeric_cols].interpolate(method="linear").bfill().ffill()
                cleaning_log.append(f"Interpolated {filled_total} missing numeric values.")
            elif fill_missing == "median":
                for col in numeric_cols:
                    df[col] = df[col].fillna(df[col].median())
                cleaning_log.append(f"Imputed {filled_total} missing numeric values with median.")
            elif fill_missing == "zero":
                df[numeric_cols] = df[numeric_cols].fillna(0.0)
                cleaning_log.append(f"Filled {filled_total} missing numeric values with 0.")

    # Column stats table
    stats_rows: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        row: dict[str, Any] = {
            "column": col,
            "dtype": str(s.dtype),
            "non_null": int(s.notna().sum()),
            "missing": int(s.isna().sum()),
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            row["min"] = round(float(s.min()), 4)
            row["mean"] = round(float(s.mean()), 4)
            row["std"] = round(float(s.std(ddof=0)), 4)
            row["max"] = round(float(s.max()), 4)
        else:
            row["min"] = "-"
            row["mean"] = "-"
            row["std"] = "-"
            row["max"] = "-"
        stats_rows.append(row)
    col_stats_df = pd.DataFrame(stats_rows)

    # Data quality score (0 - 100)
    dupe_penalty = min(20.0, 100.0 * raw_dupes / max(1, len(raw_df)))
    missing_penalty = min(45.0, raw_missing_pct * 1.8)
    date_bonus = 5.0 if date_col is not None else -10.0
    quality_score = float(np.clip(100.0 - missing_penalty - dupe_penalty + date_bonus, 0.0, 100.0))

    # Auto Domain Router
    ohlcv_map = _detect_ohlcv_map(list(df.columns))
    detected_domain, domain_confidence, domain_reasons = _route_domain(df, ohlcv_map, numeric_cols)

    # Default target column
    default_target: str | None = None
    if detected_domain == "market" and "close" in ohlcv_map:
        default_target = ohlcv_map["close"]
    else:
        for col in numeric_cols:
            if any(h in _normalize_col(col) for h in _BUSINESS_HINTS):
                default_target = col
                break
        if default_target is None and numeric_cols:
            default_target = numeric_cols[0]

    profile = DataProfile(
        source_name=source_name,
        sheet_name=sheet_name,
        rows=int(df.shape[0]),
        cols=int(df.shape[1]),
        missing_cells=raw_missing,
        missing_pct=raw_missing_pct,
        duplicate_rows=raw_dupes,
        quality_score=round(quality_score, 1),
        date_col=date_col,
        date_min=date_min,
        date_max=date_max,
        inferred_freq=inferred_freq,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        detected_domain=detected_domain,
        domain_confidence=domain_confidence,
        domain_reasons=domain_reasons,
        ohlcv_map=ohlcv_map,
        default_target_col=default_target,
        column_stats=col_stats_df,
        cleaning_log=cleaning_log or ["Dataset was already clean — no transformations needed."],
    )
    return df, profile
