"""Data Analyst Studio: SQL Query Engine (SQLite), Pivot Builder, EDA & Safe Pandas Runner."""

from __future__ import annotations

import ast
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from trendforge.llm_agent import _call_gemini, _call_ollama, get_secret, ProviderType

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|TRUNCATE)\b",
    re.IGNORECASE,
)

_FORBIDDEN_AST_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "exit",
    "quit",
    "breakpoint",
}


@dataclass
class SqlExecutionResult:
    sql: str
    df: pd.DataFrame | None
    row_count: int = 0
    error: str | None = None


@dataclass
class CodeExecutionResult:
    code: str
    result_df: pd.DataFrame | None = None
    result_value: Any = None
    error: str | None = None


def sanitize_table_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", name.strip()).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"tbl_{cleaned or 'data'}"
    return cleaned


def validate_readonly_sql(sql: str) -> str:
    """Validate that a SQL statement is strictly read-only (SELECT / WITH)."""
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        raise ValueError("SQL query is empty.")
    # Disallow multiple stacked statements
    if ";" in stripped:
        raise ValueError("Only a single read-only SELECT/WITH statement is allowed.")
    # Remove single-quoted literals & line comments before keyword check
    scrubbed = re.sub(r"--.*?$", "", stripped, flags=re.MULTILINE)
    scrubbed = re.sub(r"'(?:''|[^'])*'", "''", scrubbed)
    first_word = scrubbed.strip().split()[0].upper() if scrubbed.strip() else ""
    if first_word not in ("SELECT", "WITH"):
        raise ValueError("Only read-only SELECT or WITH CTE queries are permitted.")
    if _FORBIDDEN_SQL_PATTERN.search(scrubbed):
        raise ValueError("Write/DDL SQL keywords are blocked for safety.")
    return stripped


def run_sql_query(
    tables: dict[str, pd.DataFrame],
    sql: str,
    max_rows: int = 5000,
) -> SqlExecutionResult:
    """Load DataFrames into an in-memory SQLite DB and run a validated SELECT query."""
    try:
        clean_sql = validate_readonly_sql(sql)
        conn = sqlite3.connect(":memory:")
        try:
            for tbl_name, tbl_df in tables.items():
                safe_name = sanitize_table_name(tbl_name)
                copy_df = tbl_df.copy()
                # SQLite handles ISO date strings cleanly for sorting/strftime
                for col in copy_df.columns:
                    if pd.api.types.is_datetime64_any_dtype(copy_df[col]):
                        copy_df[col] = copy_df[col].dt.strftime("%Y-%m-%d")
                copy_df.to_sql(safe_name, conn, index=False, if_exists="replace")
            result_df = pd.read_sql_query(clean_sql, conn)
            if len(result_df) > max_rows:
                result_df = result_df.head(max_rows)
            return SqlExecutionResult(sql=clean_sql, df=result_df, row_count=len(result_df))
        finally:
            conn.close()
    except Exception as exc:
        return SqlExecutionResult(sql=sql, df=None, error=str(exc))


def build_sql_templates(
    table_name: str,
    date_col: str | None,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, str]:
    """Generate practical starter SQL queries tailored to the loaded dataset."""
    t = sanitize_table_name(table_name)
    num = f'"{numeric_cols[0]}"' if numeric_cols else "*"
    dcol = f'"{date_col}"' if date_col else None
    templates: dict[str, str] = {
        "Preview (Top 25 Rows)": f"SELECT * FROM {t} LIMIT 25;",
    }
    if numeric_cols:
        templates[f"Summary Stats ({numeric_cols[0]})"] = (
            f"SELECT COUNT(*) AS rows,\n"
            f"       ROUND(AVG({num}), 2) AS avg_val,\n"
            f"       ROUND(MIN({num}), 2) AS min_val,\n"
            f"       ROUND(MAX({num}), 2) AS max_val,\n"
            f"       ROUND(SUM({num}), 2) AS total_val\n"
            f"FROM {t};"
        )
        templates[f"Top 10 Highest ({numeric_cols[0]})"] = (
            f"SELECT * FROM {t}\nORDER BY {num} DESC\nLIMIT 10;"
        )
    if dcol and numeric_cols:
        templates[f"Monthly Aggregation ({numeric_cols[0]})"] = (
            f"SELECT strftime('%Y-%m', {dcol}) AS month,\n"
            f"       COUNT(*) AS records,\n"
            f"       ROUND(SUM({num}), 2) AS total_val,\n"
            f"       ROUND(AVG({num}), 2) AS avg_val\n"
            f"FROM {t}\n"
            f"GROUP BY month\n"
            f"ORDER BY month;"
        )
        templates[f"7-Row Rolling Average ({numeric_cols[0]})"] = (
            f"SELECT {dcol},\n"
            f"       ROUND({num}, 2) AS value,\n"
            f"       ROUND(AVG({num}) OVER (\n"
            f"           ORDER BY {dcol}\n"
            f"           ROWS BETWEEN 6 PRECEDING AND CURRENT ROW\n"
            f"       ), 2) AS rolling_7_avg\n"
            f"FROM {t}\n"
            f"ORDER BY {dcol} DESC\n"
            f"LIMIT 40;"
        )
    if categorical_cols and numeric_cols:
        ccol = f'"{categorical_cols[0]}"'
        templates[f"Breakdown by {categorical_cols[0]}"] = (
            f"SELECT {ccol},\n"
            f"       COUNT(*) AS records,\n"
            f"       ROUND(SUM({num}), 2) AS total_val,\n"
            f"       ROUND(AVG({num}), 2) AS avg_val\n"
            f"FROM {t}\n"
            f"GROUP BY {ccol}\n"
            f"ORDER BY total_val DESC;"
        )
    return templates


def _extract_code_block(text: str, lang_hint: str) -> str:
    pattern = re.compile(rf"```(?:{lang_hint})?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
    match = pattern.search(text)
    return match.group(1).strip() if match else text.strip()


def generate_sql_with_llm(
    question: str,
    schema_info: str,
    provider: ProviderType,
    gemini_api_key: str = "",
    gemini_model: str = "gemini-3.8-flash",
    ollama_base_url: str = "http://localhost:11434",
    ollama_model: str = "qwen3.5:2b",
) -> tuple[str | None, str | None]:
    """Ask Gemini API or Local Ollama to translate a natural-language question to SQLite SQL."""
    prompt = (
        "You are a senior SQL data analyst. Write ONLY ONE valid SQLite read-only SELECT query "
        "(CTE WITH allowed) inside a ```sql code block. Quote column names with double quotes if needed. "
        "No explanations outside the code block.\n\n"
        f"Schema:\n{schema_info}\n\n"
        f"Question: {question}"
    )
    try:
        if provider == "gemini":
            key = (gemini_api_key or get_secret("GEMINI_API_KEY") or "").strip()
            if not key:
                return None, "GEMINI_API_KEY not found in st.secrets. Add it in Streamlit Cloud Settings → Secrets or switch to Local Ollama."
            raw = _call_gemini(prompt=prompt, api_key=key, model=gemini_model)
        else:
            raw = _call_ollama(prompt=prompt, base_url=ollama_base_url, model=ollama_model)
        return _extract_code_block(raw, "sql"), None
    except Exception as exc:
        return None, str(exc)


def generate_pandas_with_llm(
    question: str,
    schema_info: str,
    provider: ProviderType,
    gemini_api_key: str = "",
    gemini_model: str = "gemini-3.8-flash",
    ollama_base_url: str = "http://localhost:11434",
    ollama_model: str = "qwen3.5:2b",
) -> tuple[str | None, str | None]:
    """Ask Gemini API or Local Ollama to write safe Pandas analysis code."""
    prompt = (
        "You are a senior Python Data Analyst. Write clean, concise Pandas code inside ONE ```python block.\n"
        "Rules:\n"
        "- Input DataFrame is already loaded as `df`. `pd` and `np` are already imported.\n"
        "- Do NOT write any import statements, file I/O, or print statements.\n"
        "- Assign your final table (DataFrame/Series) or summary scalar to a variable named `result`.\n"
        "- No explanations outside the code block.\n\n"
        f"Schema:\n{schema_info}\n\n"
        f"Task: {question}"
    )
    try:
        if provider == "gemini":
            key = (gemini_api_key or get_secret("GEMINI_API_KEY") or "").strip()
            if not key:
                return None, "GEMINI_API_KEY not found in st.secrets. Add it in Streamlit Cloud Settings → Secrets or switch to Local Ollama."
            raw = _call_gemini(prompt=prompt, api_key=key, model=gemini_model)
        else:
            raw = _call_ollama(prompt=prompt, base_url=ollama_base_url, model=ollama_model)
        return _extract_code_block(raw, "python"), None
    except Exception as exc:
        return None, str(exc)


def _validate_safe_python_ast(code: str) -> ast.Module:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Import statements are blocked — `df`, `pd`, and `np` are pre-loaded.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"Access to private/dunder attribute '{node.attr}' is blocked.")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_AST_NAMES:
            raise ValueError(f"Call/reference to '{node.id}' is blocked in the sandbox.")
    return tree


def run_safe_pandas_code(df: pd.DataFrame, code: str) -> CodeExecutionResult:
    """Execute validated Pandas code in a tightly restricted namespace."""
    try:
        tree = _validate_safe_python_ast(code)
        safe_builtins = {
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "float": float,
            "int": int,
            "len": len,
            "list": list,
            "max": max,
            "min": min,
            "range": range,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
        }
        ns: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "df": df.copy(),
            "pd": pd,
            "np": np,
        }
        exec(compile(tree, filename="<analyst_code>", mode="exec"), ns, ns)  # noqa: S102
        if "result" not in ns:
            return CodeExecutionResult(
                code=code,
                error="Code ran, but no variable named `result` was assigned. Assign your output to `result`.",
            )
        val = ns["result"]
        if isinstance(val, pd.DataFrame):
            return CodeExecutionResult(code=code, result_df=val.head(2000))
        if isinstance(val, pd.Series):
            return CodeExecutionResult(code=code, result_df=val.to_frame(name=val.name or "value").reset_index().head(2000))
        return CodeExecutionResult(code=code, result_value=val)
    except Exception as exc:
        return CodeExecutionResult(code=code, error=str(exc))


def build_pivot_table(
    df: pd.DataFrame,
    index_col: str,
    values_col: str,
    aggfunc: str = "sum",
    columns_col: str | None = None,
    add_totals: bool = True,
) -> pd.DataFrame:
    """Create a clean Excel-style Pivot Table with optional grand totals."""
    work = df.copy()
    if pd.api.types.is_datetime64_any_dtype(work[index_col]):
        work[index_col] = work[index_col].dt.strftime("%Y-%m")
    if columns_col and pd.api.types.is_datetime64_any_dtype(work[columns_col]):
        work[columns_col] = work[columns_col].dt.strftime("%Y-%m")

    pivot = pd.pivot_table(
        work,
        index=index_col,
        columns=columns_col if (columns_col and columns_col != "None") else None,
        values=values_col,
        aggfunc=aggfunc,
        fill_value=0,
        margins=add_totals,
        margins_name="TOTAL" if add_totals else "All",
    )
    return pivot.round(2).reset_index()


def describe_schema_for_llm(tables: dict[str, pd.DataFrame]) -> str:
    """Compact schema description for Text-to-SQL and Pandas code generation."""
    parts: list[str] = []
    for name, df in tables.items():
        safe = sanitize_table_name(name)
        cols = ", ".join(f'"{c}" ({df[c].dtype})' for c in df.columns)
        parts.append(f"Table `{safe}` ({len(df)} rows): {cols}")
    return "\n".join(parts)


def build_pandas_templates(date_col: str | None, numeric_cols: list[str]) -> dict[str, str]:
    """Quick starter Pandas snippets for the AI Code Lab."""
    num = numeric_cols[0] if numeric_cols else None
    templates: dict[str, str] = {
        "Missing Values & Dtypes Audit": (
            "result = pd.DataFrame({\n"
            "    'dtype': df.dtypes.astype(str),\n"
            "    'missing': df.isna().sum(),\n"
            "    'unique': df.nunique()\n"
            "})"
        ),
    }
    if num:
        templates[f"Top 10 by {num}"] = f"result = df.nlargest(10, '{num}')"
        templates[f"Quantiles & IQR ({num})"] = (
            f"s = df['{num}'].dropna()\n"
            "q1, med, q3 = s.quantile([0.25, 0.5, 0.75])\n"
            "iqr = q3 - q1\n"
            "result = pd.DataFrame({'metric': ['min', 'Q1', 'median', 'Q3', 'max', 'IQR', 'lower_fence', 'upper_fence'], "
            "'value': [s.min(), q1, med, q3, s.max(), iqr, q1 - 1.5*iqr, q3 + 1.5*iqr]}).round(2)"
        )
    if date_col and num:
        templates[f"Monthly Growth % ({num})"] = (
            f"m = df.set_index('{date_col}')['{num}'].resample('ME').sum()\n"
            "result = pd.DataFrame({'total': m.round(2), 'mom_pct': (m.pct_change() * 100).round(2)})"
        )
    return templates
