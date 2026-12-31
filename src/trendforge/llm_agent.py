"""Dual-Brain AI Analyst Agent: Google Gemini API + Local Ollama switch with grounded fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import httpx

ProviderType = Literal["gemini", "ollama"]


def get_secret(key: str, default: str = "") -> str:
    """Read configuration strictly from Streamlit `st.secrets` (safe when run outside Streamlit)."""
    try:
        import streamlit as st

        val = st.secrets.get(key, default)
        return str(val).strip() if val is not None else default
    except Exception:
        return default

SYSTEM_INSTRUCTION = """You are TrendForge AI, a senior quantitative & business data analyst.
Rules (strict):
1. Use ONLY the exact numbers provided in the JSON analysis context. Never invent, round wildly, or hallucinate metrics.
2. Distinguish clearly between deterministic statistical results (backtested Python metrics) and interpretation.
3. For market/OHLCV analysis, frame outputs as technical trend, momentum, and risk analysis — NEVER guarantee future prices or give personalized financial advice. Include a brief educational disclaimer.
4. Keep answers sharp, structured, and technical — like a senior analyst briefing a hiring manager or portfolio reviewer (Executive Summary, Key Quantitative Drivers, Risk/Caveats, Actionable Next Steps).
5. Reply in the same language the user asks in (English, Hindi, or Hinglish).
"""

DEFAULT_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-argon",
    "gemini-3.5-flash-lite",
]


@dataclass
class AgentResponse:
    text: str
    provider_used: str
    model_used: str
    is_fallback: bool = False
    error: str | None = None


def list_ollama_models(base_url: str = "http://localhost:11434", timeout: float = 2.0) -> list[str]:
    """Probe local Ollama server and return installed model tags."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        resp = httpx.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", []) if "name" in m]
    except Exception:
        return []


def check_ollama_online(base_url: str = "http://localhost:11434", timeout: float = 1.5) -> bool:
    """Return True if the Ollama daemon is reachable."""
    try:
        resp = httpx.get(base_url.rstrip("/") + "/api/tags", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _format_grounded_fallback(context: dict[str, Any], question: str) -> str:
    """Deterministic, zero-hallucination analyst summary when no LLM is reachable."""
    domain = context.get("domain", "business_forecasting")
    lines: list[str] = [
        "### Deterministic Quantitative Brief *(Offline Rule-Based Fallback)*",
        "",
        f"> Query: *{question}*",
        "",
    ]

    if domain == "business_forecasting":
        kpis = context.get("kpis", {})
        bm = context.get("backtest_metrics", {})
        fc = context.get("forecast_summary", {})
        lines.extend(
            [
                f"- **Selected Model:** `{context.get('best_model')}` (lowest holdout RMSE across tested candidates).",
                f"- **Backtest Accuracy:** MAPE **{bm.get('MAPE_pct')}%** | RMSE **{bm.get('RMSE')}** | MAE **{bm.get('MAE')}** | R² **{bm.get('R2')}** | Directional Accuracy **{bm.get('directional_accuracy_pct')}%** ({bm.get('test_points')} test points).",
                f"- **Historical Signal:** Latest value **{kpis.get('latest_value')}**, overall change **{kpis.get('overall_growth_pct')}%**, recent momentum **{kpis.get('recent_momentum_pct')}%**.",
                f"- **Forecast Horizon ({fc.get('horizon_steps')} steps, {fc.get('start_date')} → {fc.get('end_date')}):** Average **{fc.get('avg_forecast')}**, ending value **{fc.get('last_forecast')}** (**{kpis.get('trend_label')}**, {kpis.get('forecast_end_change_pct')}% vs latest). 95% CI at end: `[{fc.get('lower_95_end')}, {fc.get('upper_95_end')}]`.",
                f"- **Anomalies Flagged:** **{context.get('anomalies_count')}** statistically significant outliers (MAD Z-score check).",
            ]
        )
        anoms = context.get("recent_anomalies", [])
        if anoms:
            lines.append("- **Most Recent Anomalies:** " + ", ".join(f"{a['date']} ({a['type']}: {a['value']}, z={a['z_score']})" for a in anoms[:3]))
        lines.extend(
            [
                "",
                "**Analyst Note:** Connect a Gemini API key or start local Ollama in the sidebar for deep conversational Q&A and Hinglish/custom executive storytelling.",
            ]
        )
    else:
        ind = context.get("indicators", {})
        rm = context.get("risk_metrics", {})
        bt = context.get("strategy_backtest_sma_rsi", {})
        lv = context.get("key_levels", {})
        lines.extend(
            [
                f"- **Market Regime:** **{context.get('regime')}** (Confluence Score: **{context.get('confluence_score_minus100_to_plus100')} / 100**).",
                f"- **Latest Price:** **{context.get('latest_price')}** | Support Pivot: **{lv.get('support_pivot')}** | Resistance Pivot: **{lv.get('resistance_pivot')}**.",
                f"- **Indicators:** SMA(20) `{ind.get('SMA_20')}` | SMA(50) `{ind.get('SMA_50')}` | RSI(14) `{ind.get('RSI_14')}` | MACD `{ind.get('MACD')}` vs Signal `{ind.get('MACD_Signal')}` | ATR(14) `{ind.get('ATR_14')}`.",
                f"- **Risk Profile:** Annualized Volatility **{rm.get('annualized_volatility_pct')}%** | Sharpe **{rm.get('sharpe_ratio')}** | Max Drawdown **{rm.get('max_drawdown_pct')}%** | Daily 95% VaR **{rm.get('daily_var_95_pct')}%**.",
                f"- **Strategy Backtest (`{bt.get('strategy_rule')}`):** Strategy Return **{bt.get('strategy_return_pct')}%** vs Buy & Hold **{bt.get('buy_hold_return_pct')}%** (Alpha: **{bt.get('alpha_vs_buy_hold_pct')}%**, Win Rate: **{bt.get('active_bar_win_rate_pct')}%**, Entries: **{bt.get('trade_entries')}**).",
                "",
                "> *Disclaimer: Technical analysis summary for educational portfolio demonstration only — not financial advice.*",
            ]
        )
    return "\n".join(lines)


def _call_gemini(
    prompt: str,
    api_key: str,
    model: str,
) -> str:
    """Call Google Gemini API using the modern google-genai Interactions SDK."""
    from google import genai

    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(
        model=model,
        system_instruction=SYSTEM_INSTRUCTION,
        input=prompt,
        store=False,
    )
    text = getattr(interaction, "output_text", None)
    if not text:
        raise RuntimeError("Gemini returned an empty response.")
    return text.strip()


def _call_ollama(
    prompt: str,
    base_url: str,
    model: str,
    history: list[dict[str, str]] | None = None,
    timeout: float = 120.0,
) -> str:
    """Call local Ollama /api/chat endpoint."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
    if history:
        for msg in history[-6:]:
            if msg.get("role") in ("user", "assistant") and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2},
    }
    url = base_url.rstrip("/") + "/api/chat"
    resp = httpx.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    content = data.get("message", {}).get("content", "")
    if not content:
        raise RuntimeError("Ollama returned an empty response.")
    return content.strip()


def generate_analyst_response(
    question: str,
    context: dict[str, Any],
    provider: ProviderType = "gemini",
    gemini_api_key: str | None = None,
    gemini_model: str = "gemini-3.8-flash",
    ollama_base_url: str = "http://localhost:11434",
    ollama_model: str = "qwen3.5:2b",
    chat_history: list[dict[str, str]] | None = None,
) -> AgentResponse:
    """Generate a grounded AI analyst answer using Gemini API, Ollama, or deterministic fallback."""
    context_json = json.dumps(context, indent=2, default=str)
    prompt = (
        f"Verified Python Analysis Context (JSON):\n```json\n{context_json}\n```\n\n"
        f"User Question: {question}"
    )

    if provider == "gemini":
        key = (gemini_api_key or get_secret("GEMINI_API_KEY") or "").strip()
        if not key:
            return AgentResponse(
                text=_format_grounded_fallback(context, question),
                provider_used="Offline Fallback",
                model_used="deterministic-rules",
                is_fallback=True,
                error="Gemini API key not configured. Enter your key in the sidebar or switch to Local Ollama.",
            )
        try:
            if chat_history:
                recent = "\n".join(
                    f"{m['role'].upper()}: {m['content'][:500]}"
                    for m in chat_history[-4:]
                    if m.get("role") in ("user", "assistant")
                )
                prompt = f"Recent Conversation:\n{recent}\n\n{prompt}"
            text = _call_gemini(prompt=prompt, api_key=key, model=gemini_model)
            return AgentResponse(text=text, provider_used="Gemini API", model_used=gemini_model)
        except Exception as exc:
            return AgentResponse(
                text=_format_grounded_fallback(context, question),
                provider_used="Offline Fallback",
                model_used="deterministic-rules",
                is_fallback=True,
                error=f"Gemini API error: {exc}",
            )

    # Local Ollama branch
    try:
        text = _call_ollama(
            prompt=prompt,
            base_url=ollama_base_url,
            model=ollama_model,
            history=chat_history,
        )
        return AgentResponse(text=text, provider_used="Local Ollama", model_used=ollama_model)
    except Exception as exc:
        return AgentResponse(
            text=_format_grounded_fallback(context, question),
            provider_used="Offline Fallback",
            model_used="deterministic-rules",
            is_fallback=True,
            error=f"Ollama error ({ollama_base_url}): {exc}",
        )
