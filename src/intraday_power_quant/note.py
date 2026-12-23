"""The morning note: what moves the forecast from today to tomorrow, and why the last forecast missed.

Both ask the trained model again with something changed. For tomorrow: what would it say if the wind were like today's?
For a miss: what would it have said with the wind and sun that Energinet expected?
"""
from __future__ import annotations

import pandas as pd

from .daily import fit_hours, predict_hours
from .stages import DANISH

HOME = ("", "_day", "_against_yesterday")
REASONS = {"Wind in Denmark": tuple(f"wind{end}" for end in HOME), "Wind abroad": ("wind_abroad", "wind_abroad_against_yesterday"),
           "Sun": (*(f"sun{end}" for end in HOME), "sun_abroad"), "Temperature": ("heat", "heat_day"), "Gas": ("gas", "gas_change"), "Day of the week": ("weekday", "free")}
LEVEL_DAYS = 90
PARTS = {"night": (0, 6), "morning": (6, 12), "afternoon": (12, 18), "evening": (18, 24)}


def day_rows(hours: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    return hours[(hours.index >= day) & (hours.index < day + pd.DateOffset(days=1))].drop(columns="price")


def like_today(rows: pd.DataFrame, today: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Tomorrow's inputs, but with these ones as they are today at the same time of day, so nothing changes from today."""
    hour = rows.index.tz_convert(DANISH).hour
    before = today.groupby(today.index.tz_convert(DANISH).hour).mean().reindex(range(24)).ffill().bfill()  # clocks change twice a year
    changed = rows.copy()
    for column in rows.columns.intersection(columns):
        changed[column] = 0.0 if column.endswith("_against_yesterday") else before[column].reindex(hour).to_numpy()
    return changed


def with_wind_and_sun(rows: pd.DataFrame, wind: pd.Series | None = None, sun: pd.Series | None = None) -> pd.DataFrame:
    """The same day with another forecast of Danish wind or sun, in MWh per hour, in every input that holds it."""
    changed = rows.copy()
    for name, new in (("wind", wind), ("sun", sun)):
        if new is None:
            continue
        new = new.reindex(rows.index)
        changed[f"{name}_against_yesterday"] = rows[f"{name}_against_yesterday"] + new - rows[name]
        changed[name] = new
        changed[f"{name}_day"] = new.groupby(new.index.tz_convert(DANISH).date).transform("mean")
    return changed


def tomorrow(hours: pd.DataFrame, day: pd.Timestamp, forecast: pd.Series, today_price: float) -> dict:
    """The note for ``day``, the first day after the prices that are known."""
    models = fit_hours(hours, day)
    today, rows = day_rows(hours, day - pd.DateOffset(days=1)), day_rows(hours, day)
    usual, average = predict_hours(models, rows), float(forecast.mean())
    effects = {name: round(float((usual - predict_hours(models, like_today(rows, today, columns))).mean()), 1) for name, columns in REASONS.items()}
    effects["Other"] = round(average - today_price - sum(effects.values()), 1)  # such as today being unusual, or the model's own miss for it
    weak = predict_hours(models, with_wind_and_sun(rows, wind=rows["wind"] * 0.75))
    strong = predict_hours(models, with_wind_and_sun(rows, wind=rows["wind"] * 1.25))
    earlier = hours[(hours.index >= day - pd.DateOffset(days=30)) & (hours.index < day)]
    return {"average": round(average, 1), "today": round(today_price, 1), "effects": effects,
            "wind": {"tomorrow": round(float(rows["wind"].mean())), "today": round(float(today["wind"].mean())), "usual": round(float(earlier["wind"].mean()))},
            "heat": {"tomorrow": round(float(rows["heat"].mean()), 1), "today": round(float(today["heat"].mean()), 1)},
            "gas": {"now": round(float(rows["gas"].iloc[0]), 1), "week_before": round(float(rows["gas"].iloc[0] - rows["gas_change"].iloc[0]), 1)},
            "weaker_wind": round(average + float(weak.mean() - usual.mean()), 1), "stronger_wind": round(average + float(strong.mean() - usual.mean()), 1),
            "free": bool(rows["free"].iloc[0])}


def adjusted(hours: pd.DataFrame, models: dict, first: pd.Timestamp, last: pd.Timestamp, market: pd.DataFrame) -> pd.DataFrame:
    """How the hourly forecast would have moved with the wind and sun that Energinet forecast before the day."""
    rows = hours[(hours.index >= first) & (hours.index < last)].drop(columns="price")
    known = market.reindex(rows.index)
    own = rows[["wind", "sun"]]
    # Energinet counts output a little differently, so its forecasts are first put on the same level as the project's own.
    before = hours[(hours.index >= first - pd.Timedelta(days=LEVEL_DAYS)) & (hours.index < first)][["wind", "sun"]]
    both = before.join(market.add_suffix("_market")).dropna()
    level = both[["wind", "sun"]].sum() / both[["wind_market", "sun_market"]].sum().to_numpy()
    known = (known * level).fillna(own)
    base = predict_hours(models, rows)
    wind = predict_hours(models, with_wind_and_sun(rows, wind=known["wind"]))
    both = predict_hours(models, with_wind_and_sun(rows, wind=known["wind"], sun=known["sun"]))
    return pd.DataFrame({"wind": wind - base, "sun": both - wind, "own_wind": own["wind"], "market_wind": known["wind"], "own_sun": own["sun"], "market_sun": known["sun"]}, rows.index)


def why(day: pd.Timestamp, forecast: pd.Series, price: pd.Series, moved: pd.DataFrame) -> dict:
    """The miss of one published day: its size, its direction, when it happened, and how much a better wind and sun forecast removes."""
    real = price.reindex(forecast.index)
    away = moved[["wind", "sun"]].reindex(forecast.index.floor("h")).set_axis(forecast.index)
    error, hour = forecast - real, forecast.index.tz_convert(DANISH).hour
    size = lambda values: round(float(values.abs().mean()), 1)
    return {"day": f"{day:%Y-%m-%d}", "forecast": round(float(forecast.mean()), 1), "price": round(float(real.mean()), 1), "miss": size(error),
            "miss_with_market_wind": size(error + away["wind"]), "miss_with_both": size(error + away["wind"] + away["sun"]),
            "wind_moves": round(float(away["wind"].mean()), 1), "sun_moves": round(float(away["sun"].mean()), 1),
            "parts": {name: round(float(error[(hour >= a) & (hour < b)].mean()), 1) for name, (a, b) in PARTS.items()},
            "own_wind": round(float(moved["own_wind"].mean())), "market_wind": round(float(moved["market_wind"].mean()))}
