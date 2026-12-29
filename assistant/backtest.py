"""Test a trading rule with the same engine as "Try a strategy" on the front page."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from api.index import _load_deployment_results, _split_complete_day_holdout
from intraday_power_quant.custom_strategy import CustomStrategyRequest, prepare_custom_signals, run_custom_strategy
from intraday_power_quant.formulas import DAILY_FORECAST_VARIABLES
from intraday_power_quant.lab_presets import load_presets, preset_request

VARIABLES = sorted((DAILY_FORECAST_VARIABLES - {"best_plan_reserves"}) | {"forecast", "wind", "solar", "demand"})


@lru_cache(maxsize=1)
def history() -> pd.DataFrame:
    return _load_deployment_results()[0]


def run_strategy(name: str | None = None, formula: str | None = None, buy_when: str = "low", lower: float | None = None,
                 upper: float | None = None, days: int | None = None) -> dict:
    preset = next((p for p in load_presets() if p["name"] == name), None)
    if name and not preset:
        raise ValueError(f"Unknown strategy. Choose one of: {'; '.join(p['name'] for p in load_presets())}. Or give a formula.")
    if preset:
        request = preset_request(preset, "battery")
    elif formula and lower is not None and upper is not None:
        request = CustomStrategyRequest(name="Own rule", trading_setup="battery", signal="formula", formula=formula, forecast_col="Prediction",
                                        direction="buy_high" if buy_when == "high" else "buy_low", lower=lower, upper=upper, evaluation="full")
    else:
        raise ValueError("Give the name of a ready-made strategy, or a formula with lower and upper.")
    frame = prepare_custom_signals(history(), request)
    if days:
        frame = _split_complete_day_holdout(frame, max(1, min(int(days), 100)))[1]
    intervals, summary = run_custom_strategy(frame, request)
    local = pd.to_datetime(intervals["HourUTC"], utc=True).dt.tz_convert("Europe/Copenhagen").dt.date
    daily = intervals["Cashflow"].groupby(local).sum()
    return {"strategy": request.name, "rule": f"{request.formula if request.signal == 'formula' else 'signal = forecast change over an hour'}; "
            f"{request.direction}; lower {request.lower}, upper {request.upper}", "first_day": str(daily.index[0]), "last_day": str(daily.index[-1]),
            "days": len(daily), "profit_dkk": round(float(daily.sum())), "losing_days": int((daily < 0).sum()),
            "worst_day_dkk": round(float(daily.min())), "largest_drop_dkk": round(summary["max_drawdown"]),
            "battery": "100 MWh, 25 MW, loses 15%, grid fees paid, wear not counted. Starts empty.",
            "note": "Historical test, worked out afterwards. The period is fixed by the saved data and differs from the paper trading."}
