"""Business / Sales Time-Series Forecasting, Backtesting, Seasonality & Anomaly Engine."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings("ignore")


@dataclass
class BacktestMetrics:
    model_name: str
    mae: float
    rmse: float
    mape: float
    r2: float
    directional_accuracy: float
    test_size: int


@dataclass
class BusinessAnalysisResult:
    target_col: str
    date_col: str
    resample_rule: str
    history: pd.DataFrame
    forecast: pd.DataFrame
    backtest_df: pd.DataFrame
    metrics_table: pd.DataFrame
    best_model: str
    best_metrics: BacktestMetrics
    anomalies: pd.DataFrame
    decomposition: pd.DataFrame | None
    kpis: dict[str, Any] = field(default_factory=dict)

    def to_agent_context(self) -> dict[str, Any]:
        """Compact, grounded JSON-serializable summary for the LLM agent."""
        recent_anoms = []
        if not self.anomalies.empty:
            for _, r in self.anomalies.tail(5).iterrows():
                recent_anoms.append(
                    {
                        "date": str(pd.to_datetime(r["date"]).date()),
                        "value": round(float(r["value"]), 2),
                        "z_score": round(float(r["z_score"]), 2),
                        "type": str(r["type"]),
                    }
                )
        return {
            "domain": "business_forecasting",
            "target_column": self.target_col,
            "date_column": self.date_col,
            "frequency": self.resample_rule,
            "best_model": self.best_model,
            "backtest_metrics": {
                "MAPE_pct": round(self.best_metrics.mape, 2),
                "RMSE": round(self.best_metrics.rmse, 2),
                "MAE": round(self.best_metrics.mae, 2),
                "R2": round(self.best_metrics.r2, 4),
                "directional_accuracy_pct": round(self.best_metrics.directional_accuracy, 1),
                "test_points": self.best_metrics.test_size,
            },
            "all_models": self.metrics_table.to_dict(orient="records"),
            "kpis": self.kpis,
            "anomalies_count": int(len(self.anomalies)),
            "recent_anomalies": recent_anoms,
            "forecast_summary": {
                "horizon_steps": int(len(self.forecast)),
                "start_date": str(pd.to_datetime(self.forecast["date"].iloc[0]).date()),
                "end_date": str(pd.to_datetime(self.forecast["date"].iloc[-1]).date()),
                "first_forecast": round(float(self.forecast["forecast"].iloc[0]), 2),
                "last_forecast": round(float(self.forecast["forecast"].iloc[-1]), 2),
                "avg_forecast": round(float(self.forecast["forecast"].mean()), 2),
                "total_forecast": round(float(self.forecast["forecast"].sum()), 2),
                "lower_95_end": round(float(self.forecast["lower_95"].iloc[-1]), 2),
                "upper_95_end": round(float(self.forecast["upper_95"].iloc[-1]), 2),
            },
        }


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) > 1e-9
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def _directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, last_train: float) -> float:
    if len(y_true) == 0:
        return 0.0
    prev = np.concatenate([[last_train], y_true[:-1]])
    actual_dir = np.sign(y_true - prev)
    pred_dir = np.sign(y_pred - prev)
    return float(np.mean(actual_dir == pred_dir) * 100.0)


def _choose_seasonal_period(rule: str, n_obs: int) -> int | None:
    if rule == "D" and n_obs >= 21:
        return 7
    if rule == "W" and n_obs >= 104:
        return 52
    if rule == "ME" and n_obs >= 24:
        return 12
    if rule == "QE" and n_obs >= 8:
        return 4
    return None


def _fit_ets(train: pd.Series, steps: int, seasonal_period: int | None) -> tuple[np.ndarray, float]:
    values = train.astype(float).values
    try:
        if seasonal_period is not None and len(values) >= 2 * seasonal_period:
            model = ExponentialSmoothing(
                values,
                trend="add",
                seasonal="add",
                seasonal_periods=seasonal_period,
                damped_trend=True,
                initialization_method="estimated",
            ).fit(optimized=True)
        else:
            model = ExponentialSmoothing(
                values,
                trend="add",
                damped_trend=True,
                initialization_method="estimated",
            ).fit(optimized=True)
        preds = np.asarray(model.forecast(steps), dtype=float)
        resid_std = float(np.std(model.resid)) if len(model.resid) > 2 else float(np.std(np.diff(values)))
        return preds, max(resid_std, 1e-6)
    except Exception:
        return _fit_linear_trend(train, steps)


def _fit_arima(train: pd.Series, steps: int) -> tuple[np.ndarray, float]:
    values = train.astype(float).values
    try:
        order = (2, 1, 2) if len(values) >= 35 else (1, 1, 1)
        model = ARIMA(values, order=order).fit()
        preds = np.asarray(model.forecast(steps), dtype=float)
        resid_std = float(np.std(model.resid)) if len(model.resid) > 2 else float(np.std(np.diff(values)))
        return preds, max(resid_std, 1e-6)
    except Exception:
        try:
            model = ARIMA(values, order=(1, 1, 0)).fit()
            preds = np.asarray(model.forecast(steps), dtype=float)
            resid_std = float(np.std(model.resid))
            return preds, max(resid_std, 1e-6)
        except Exception:
            return _fit_linear_trend(train, steps)


def _fit_linear_trend(train: pd.Series, steps: int) -> tuple[np.ndarray, float]:
    values = train.astype(float).values
    x = np.arange(len(values), dtype=float)
    slope, intercept = np.polyfit(x, values, 1)
    fitted = slope * x + intercept
    future_x = np.arange(len(values), len(values) + steps, dtype=float)
    preds = slope * future_x + intercept
    resid_std = float(np.std(values - fitted)) if len(values) > 2 else 1.0
    return preds, max(resid_std, 1e-6)


def _fit_seasonal_naive(train: pd.Series, steps: int, seasonal_period: int | None) -> tuple[np.ndarray, float]:
    values = train.astype(float).values
    period = seasonal_period if (seasonal_period and len(values) >= seasonal_period) else min(7, max(1, len(values)))
    tail = values[-period:]
    reps = int(np.ceil(steps / period))
    preds = np.tile(tail, reps)[:steps]
    diff_vals = values[period:] - values[:-period] if len(values) > period else np.diff(values)
    resid_std = float(np.std(diff_vals)) if len(diff_vals) > 1 else 1.0
    return preds, max(resid_std, 1e-6)


def _detect_anomalies(df: pd.DataFrame, z_threshold: float = 2.5) -> pd.DataFrame:
    vals = df["value"].astype(float)
    rolling_window = min(14, max(5, len(vals) // 6))
    rolling_med = vals.rolling(rolling_window, center=True, min_periods=3).median()
    resid = vals - rolling_med
    mad = float(np.median(np.abs(resid.dropna() - np.median(resid.dropna())))) if resid.notna().any() else 0.0
    if mad > 1e-9:
        z_scores = 0.6745 * (resid - float(resid.median())) / mad
    else:
        std = float(resid.std(ddof=0)) or 1.0
        z_scores = (resid - float(resid.mean())) / std

    out = df.copy()
    out["z_score"] = z_scores.fillna(0.0)
    anoms = out[out["z_score"].abs() >= z_threshold].copy()
    anoms["type"] = np.where(anoms["z_score"] >= 0, "Spike", "Drop")
    return anoms.reset_index(drop=True)


def run_business_analysis(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    resample_rule: str = "auto",
    horizon: int = 30,
    test_ratio: float = 0.2,
    z_threshold: float = 2.5,
) -> BusinessAnalysisResult:
    """Aggregate, backtest multiple models, detect anomalies, and generate forecast."""
    work = df[[date_col, target_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna().sort_values(date_col)
    if len(work) < 12:
        raise ValueError("Business forecasting needs at least 12 valid timestamped rows.")

    # Auto-detect aggregation frequency
    if resample_rule == "auto":
        median_days = work[date_col].drop_duplicates().diff().dropna().dt.total_seconds().median() / 86400.0
        if pd.isna(median_days) or median_days <= 2:
            resample_rule = "D"
        elif median_days <= 10:
            resample_rule = "W"
        elif median_days <= 45:
            resample_rule = "ME"
        else:
            resample_rule = "QE"

    ts = work.set_index(date_col)[target_col].resample(resample_rule).sum()
    # Preserve continuity for empty intervals via interpolation
    ts = ts.replace(0, np.nan) if (ts > 0).mean() > 0.8 else ts
    ts = ts.interpolate(method="linear").bfill().ffill()
    if len(ts) < 12:
        raise ValueError(f"After '{resample_rule}' aggregation, only {len(ts)} periods remain (need >= 12).")

    history = pd.DataFrame({"date": ts.index, "value": ts.values.astype(float)})
    seasonal_period = _choose_seasonal_period(resample_rule, len(history))

    # Train/test split for honest walk-forward holdout backtest
    test_size = max(4, min(int(round(len(history) * test_ratio)), max(4, len(history) // 3)))
    train_s = ts.iloc[:-test_size]
    test_s = ts.iloc[-test_size:]
    y_true = test_s.values.astype(float)
    last_train = float(train_s.iloc[-1])

    candidates = {
        "Holt-Winters ETS": lambda s, h: _fit_ets(s, h, seasonal_period),
        "ARIMA": _fit_arima,
        "Linear Trend": _fit_linear_trend,
        "Seasonal Naive": lambda s, h: _fit_seasonal_naive(s, h, seasonal_period),
    }

    backtest_df = pd.DataFrame({"date": test_s.index, "actual": y_true})
    metrics_list: list[BacktestMetrics] = []
    for name, fn in candidates.items():
        preds, _ = fn(train_s, test_size)
        if np.any(~np.isfinite(preds)):
            continue
        backtest_df[name] = preds
        mae = float(mean_absolute_error(y_true, preds))
        rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
        mape = _safe_mape(y_true, preds)
        r2 = float(r2_score(y_true, preds)) if np.std(y_true) > 1e-9 else 0.0
        dir_acc = _directional_accuracy(y_true, preds, last_train)
        metrics_list.append(
            BacktestMetrics(
                model_name=name,
                mae=mae,
                rmse=rmse,
                mape=mape,
                r2=r2,
                directional_accuracy=dir_acc,
                test_size=test_size,
            )
        )

    if not metrics_list:
        raise RuntimeError("All candidate forecasting models failed to converge on this series.")

    metrics_list.sort(key=lambda m: (m.rmse, m.mape))
    best_metrics = metrics_list[0]
    best_model = best_metrics.model_name

    metrics_table = pd.DataFrame(
        [
            {
                "Model": m.model_name,
                "RMSE": round(m.rmse, 2),
                "MAE": round(m.mae, 2),
                "MAPE (%)": round(m.mape, 2),
                "R²": round(m.r2, 4),
                "Dir. Acc (%)": round(m.directional_accuracy, 1),
            }
            for m in metrics_list
        ]
    )

    # Fit winner on full series for forward forecast with widening uncertainty fan
    horizon = max(3, min(int(horizon), 180))
    fc_preds, resid_std = candidates[best_model](ts, horizon)
    # Blend residual std with out-of-sample RMSE for realistic intervals
    sigma = max(resid_std, best_metrics.rmse * 0.85, 1e-6)
    steps_idx = np.arange(1, horizon + 1, dtype=float)
    half_80 = 1.2816 * sigma * np.sqrt(1.0 + 0.08 * (steps_idx - 1))
    half_95 = 1.9600 * sigma * np.sqrt(1.0 + 0.08 * (steps_idx - 1))

    future_dates = pd.date_range(start=ts.index[-1], periods=horizon + 1, freq=resample_rule)[1:]
    forecast_df = pd.DataFrame(
        {
            "date": future_dates,
            "forecast": fc_preds,
            "lower_80": fc_preds - half_80,
            "upper_80": fc_preds + half_80,
            "lower_95": fc_preds - half_95,
            "upper_95": fc_preds + half_95,
        }
    )

    # Anomaly detection
    anomalies_df = _detect_anomalies(history, z_threshold=z_threshold)

    # Seasonal decomposition
    decomp_df: pd.DataFrame | None = None
    if seasonal_period is not None and len(ts) >= 2 * seasonal_period:
        try:
            res = seasonal_decompose(ts, model="additive", period=seasonal_period, extrapolate_trend="period")
            decomp_df = pd.DataFrame(
                {
                    "date": ts.index,
                    "observed": res.observed.values,
                    "trend": res.trend.values,
                    "seasonal": res.seasonal.values,
                    "residual": res.resid.values,
                }
            )
        except Exception:
            decomp_df = None

    # Executive KPIs
    first_val = float(ts.iloc[0])
    last_val = float(ts.iloc[-1])
    total_val = float(ts.sum())
    avg_val = float(ts.mean())
    std_val = float(ts.std(ddof=0))
    growth_pct = ((last_val - first_val) / abs(first_val) * 100.0) if abs(first_val) > 1e-9 else 0.0
    fc_change_pct = (
        ((float(fc_preds[-1]) - last_val) / abs(last_val) * 100.0) if abs(last_val) > 1e-9 else 0.0
    )
    window = min(len(ts) // 2, 7 if resample_rule == "D" else 3)
    recent_avg = float(ts.iloc[-window:].mean())
    prev_avg = float(ts.iloc[-2 * window : -window].mean()) if len(ts) >= 2 * window else recent_avg
    mom_change_pct = ((recent_avg - prev_avg) / abs(prev_avg) * 100.0) if abs(prev_avg) > 1e-9 else 0.0

    kpis = {
        "total_value": round(total_val, 2),
        "average_value": round(avg_val, 2),
        "std_dev": round(std_val, 2),
        "cv_pct": round((std_val / abs(avg_val) * 100.0) if abs(avg_val) > 1e-9 else 0.0, 2),
        "latest_value": round(last_val, 2),
        "overall_growth_pct": round(growth_pct, 2),
        "recent_momentum_pct": round(mom_change_pct, 2),
        "forecast_end_change_pct": round(fc_change_pct, 2),
        "trend_label": "Upward" if fc_change_pct > 2.0 else ("Downward" if fc_change_pct < -2.0 else "Stable"),
        "periods": int(len(ts)),
    }

    return BusinessAnalysisResult(
        target_col=target_col,
        date_col=date_col,
        resample_rule=resample_rule,
        history=history,
        forecast=forecast_df,
        backtest_df=backtest_df,
        metrics_table=metrics_table,
        best_model=best_model,
        best_metrics=best_metrics,
        anomalies=anomalies_df,
        decomposition=decomp_df,
        kpis=kpis,
    )
