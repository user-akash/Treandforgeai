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
    quality_warnings: list[str] = field(default_factory=list)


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


def _clean_text_columns(
    df: pd.DataFrame,
    categorical_cols: list[str],
    fill_missing: str,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Trim whitespace, fix case collisions, fill categorical NaNs & audit IDs/suspicious tokens."""
    import re

    out = df.copy()
    log: list[str] = []
    warnings: list[str] = []

    _id_code_hints = ("_id", "sku", "promo", "coupon", "code", "email", "url", "phone", "zip", "pin")
    _suspicious_re = re.compile(r"^(invalid|test|dummy|fake|error|err|corrupt|bad)", re.IGNORECASE)

    # 1. Trim whitespace & collapse multiple internal spaces on all text columns
    for col in categorical_cols:
        mask = out[col].notna()
        if not mask.any():
            continue
        raw_vals = out.loc[mask, col].astype(str)
        trimmed = raw_vals.str.strip().str.replace(r"\s+", " ", regex=True)
        changed = int((raw_vals != trimmed).sum())
        if changed > 0:
            out.loc[mask, col] = trimmed
            log.append(f"Trimmed/normalized whitespace in {changed} cells of '{col}'.")

        # 2. Smart case standardization ONLY when case-collisions exist (skip IDs/codes!)
        norm_col = _normalize_col(col)
        is_code_like = any(norm_col.endswith(h) or h in norm_col for h in _id_code_hints)
        if not is_code_like:
            non_null = out.loc[mask, col].astype(str)
            lower_uniq = int(non_null.str.lower().nunique())
            exact_uniq = int(non_null.nunique())
            if lower_uniq < exact_uniq:
                # Pick the most frequent observed casing for each lowercase key (fallback: Title Case)
                vc = non_null.value_counts()
                canonical_map: dict[str, str] = {}
                for val in vc.index:
                    k = val.lower()
                    if k not in canonical_map:
                        canonical_map[k] = val if not val.isupper() else val.title()
                mapped = non_null.str.lower().map(canonical_map)
                case_fixed = int((non_null != mapped).sum())
                if case_fixed > 0:
                    out.loc[mask, col] = mapped
                    log.append(
                        f"Standardized mixed casing in {case_fixed} cells of '{col}' ({exact_uniq} → {lower_uniq} unique values)."
                    )

        # 3. Categorical missing-value imputation (skip ID columns to avoid fake IDs)
        if fill_missing != "keep" and not norm_col.endswith("_id") and norm_col != "id":
            na_count = int(out[col].isna().sum())
            if na_count > 0:
                fill_val = "NONE" if any(k in norm_col for k in ("promo", "coupon", "voucher", "code")) else "Unknown"
                out[col] = out[col].fillna(fill_val)
                log.append(f"Filled {na_count} missing categorical values in '{col}' with '{fill_val}'.")

        # 4. Flag suspicious placeholder / invalid tokens (e.g. INVALID50, TEST, DUMMY)
        non_null_after = out[col].dropna().astype(str)
        suspicious_vals = non_null_after[non_null_after.str.match(_suspicious_re)]
        if not suspicious_vals.empty:
            top_bad = suspicious_vals.value_counts().head(3)
            desc = ", ".join(f"'{k}' ({v} rows)" for k, v in top_bad.items())
            warnings.append(f"Suspicious token(s) in '{col}': {desc} — verify business rule validity.")

    # 5. Primary-key / *_id conflicting duplicate detection (never auto-drop conflicting orders!)
    n_rows = len(out)
    if n_rows >= 5:
        for col in categorical_cols:
            norm_col = _normalize_col(col)
            if not (norm_col == "id" or norm_col.endswith("_id")):
                continue
            non_null = out[col].dropna()
            if non_null.empty:
                continue
            uniq_ratio = float(non_null.nunique() / max(1, len(non_null)))
            # Treat high-uniqueness IDs (>=90%) as candidate primary keys
            if 0.90 <= uniq_ratio < 1.0:
                dup_ids = non_null[non_null.duplicated(keep=False)].unique()
                diff_cols: set[str] = set()
                for did in dup_ids[:20]:
                    sub = out[out[col] == did]
                    for oc in out.columns:
                        if oc != col and sub[oc].nunique(dropna=False) > 1:
                            diff_cols.add(oc)
                sample_ids = ", ".join(str(x) for x in dup_ids[:5])
                diff_txt = f" differing on: {', '.join(sorted(diff_cols))}" if diff_cols else ""
                warnings.append(
                    f"Primary-key conflict in '{col}': {len(dup_ids)} duplicate ID(s) ({int(non_null.duplicated(keep=False).sum())} rows){diff_txt} — e.g. {sample_ids}. Kept for manual review."
                )

    return out, log, warnings


def profile_and_clean(
    raw_df: pd.DataFrame,
    source_name: str = "dataset",
    sheet_name: str | None = None,
    drop_duplicates: bool = True,
    fill_missing: Literal["interpolate", "median", "zero", "keep"] = "interpolate",
) -> tuple[pd.DataFrame, DataProfile]:
    """Clean a raw DataFrame and return the cleaned DataFrame plus a rich DataProfile."""
    cleaning_log: list[str] = []
    quality_warnings: list[str] = []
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

    # Trim whitespace & standardize categoricals BEFORE dedupe so hidden dupe rows are caught
    date_col, parsed_dates = _detect_date_column(df)
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in df.columns if c not in numeric_cols and c != date_col]
    df, text_log, quality_warnings = _clean_text_columns(df, categorical_cols, fill_missing=fill_missing)
    cleaning_log.extend(text_log)

    # Deduplicate (after text trimming/case normalization!)
    if drop_duplicates:
        after_text_dupes = int(df.duplicated().sum())
        if after_text_dupes > 0:
            df = df.drop_duplicates().reset_index(drop=True)
            cleaning_log.append(f"Removed {after_text_dupes} exact duplicate rows.")
            raw_dupes = max(raw_dupes, after_text_dupes)

    # Re-parse & sort date column after dedupe
    inferred_freq: str | None = None
    date_min: str | None = None
    date_max: str | None = None
    if date_col is not None and parsed_dates is not None:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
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
    warn_penalty = min(15.0, 4.0 * len(quality_warnings))
    date_bonus = 5.0 if date_col is not None else -10.0
    quality_score = float(np.clip(100.0 - missing_penalty - dupe_penalty - warn_penalty + date_bonus, 0.0, 100.0))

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
        quality_warnings=quality_warnings,
    )
    return df, profile
