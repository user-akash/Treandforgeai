# ◈ TrendForge AI — Dual-Domain Excel Analytics & AI Forecasting Agent

**TrendForge AI** is a portfolio-grade Data Analyst workbench that ingests raw Excel/CSV spreadsheets, profiles & cleans the data, automatically routes to **Business Forecasting** or **Market Technical Analysis**, runs deterministic backtested Python engines, and pairs them with a **dual-brain AI Analyst Agent** (**Google Gemini API ⇄ Local Ollama**).

> **Core Engineering Principle:** *LLMs never guess math.* All forecasts, indicators, risk metrics, and backtests are computed deterministically in Python (`pandas`, `statsmodels`, `scikit-learn`). The AI Agent only orchestrates interpretation, storytelling, and grounded Q&A using the verified JSON payload.

---

## Architecture

```mermaid
flowchart TD
    A["Excel / CSV Upload (.xlsx, .csv)"] --> B["Data Profiler & Cleaner"]
    B --> C{"Auto Domain Router"}
    C -->|"Sales / Revenue / KPI"| D["Business Forecast Engine"]
    C -->|"OHLCV / Stock / Crypto"| E["Market Technical Engine"]
    D --> D1["Holt-Winters ETS / ARIMA / Linear / Seasonal Naive + Anomaly Detection"]
    E --> E1["SMA / EMA / RSI / MACD / Bollinger / ATR + VaR & Drawdown"]
    D1 --> F["Honest Holdout & No-Lookahead Backtesting"]
    E1 --> F
    F --> G["Dual AI Analyst Agent (Gemini API ⇄ Local Ollama)"]
    G --> H["Technical Dark-Theme Workbench (Streamlit + Plotly)"]
    G --> I["Formatted Excel (.xlsx) & Markdown (.md) Reports"]
```

---

## Features

- **Data Profiler & Cleaner:** Multi-sheet Excel support, currency/percentage string coercion (`$1,234.50` → numeric), deduplication, missing-value imputation, data quality score (`0–100`), Pearson correlation heatmap.
- **Auto Domain Router:** Automatically classifies datasets as `BUSINESS` or `MARKET` with confidence score and explicit routing reasons (manual override available).
- **Business Forecasting Engine:** Compares 4 models (`Holt-Winters ETS`, `ARIMA`, `Linear Trend`, `Seasonal Naive`) on a holdout split using `RMSE`, `MAE`, `MAPE`, `R²`, and `Directional Accuracy`. Plots 80%/95% confidence bands, MAD Z-score anomalies, and seasonal decomposition.
- **Market Technical Engine:** Candlestick + SMA/EMA/Bollinger Bands + Volume + MACD terminal, RSI(14), underwater drawdown, annualized volatility, Sharpe ratio, Daily 95% VaR, pivot support/resistance, confluence score (`-100` to `+100`), and a zero-lookahead SMA+RSI rule backtest vs Buy & Hold.
- **Dual AI Brain Switch:**
  - **Cloud:** Google Gemini API via the modern `google-genai` SDK (`client.interactions.create` with `gemini-3.8-flash`, `gemini-4-argon`, or `gemini-3.5-flash-lite`).
  - **Local / Offline:** Ollama (`/api/chat`, auto-detects installed local models such as `qwen3.5:2b`).
  - **Grounded Fallback:** If no key/daemon is active, produces a deterministic quantitative briefing with zero hallucination.
- **Export Deliverables:** Styled multi-sheet `.xlsx` report (`openpyxl`) and GitHub-ready `.md` executive briefing.

---

## Quickstart (Windows)

```powershell
# 1. Create Python 3.12 environment & install dependencies
uv venv --python 3.12 .venv
uv pip install -r requirements.txt

# 2. Generate sample Excel datasets
.\.venv\Scripts\python.exe scripts\generate_samples.py

# 3. Run automated tests
.\.venv\Scripts\pytest.exe -v

# 4. Launch the workbench (or double-click start_trendforge.bat)
.\.venv\Scripts\streamlit.exe run app.py
```

### Optional: Gemini API Key
Copy `.env.example` to `.env` and add `GEMINI_API_KEY=...`, or paste your key directly in the sidebar UI (kept in memory, `store=False` on API calls).

---

## Disclaimer
Market technical analysis outputs and backtests are provided strictly for **educational and portfolio demonstration purposes** and do **not** constitute financial or investment advice.
