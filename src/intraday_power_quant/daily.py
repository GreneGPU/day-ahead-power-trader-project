"""Tomorrow's quarter-hour prices in western Denmark, from data anyone can fetch before the auction closes at 12:00.

Two steps, as in the thesis: a model learns the price of each hour from almost three years of hourly prices, and a
second one learns how the four quarters differ from their hour, which only exists since 1 October 2025.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .stages import DANISH, calendar, reservoir_known

MEASURED_DELAY = pd.Timedelta(days=16)  # settled wind and sun output is up to 15 days late
OWN_FROM = pd.Timestamp("2024-05-01", tz="UTC")
QUARTERS_FROM = pd.Timestamp("2025-10-01", tz=DANISH)
NEIGHBOURS = ["DE", "NO2", "SE3"]
ABROAD = ["hamburg", "german_bight", "berlin", "amsterdam"]


def easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    e = (32 + 2 * (b % 4) + 2 * (c // 4) - d - c % 4) % 7
    f = d + e - 7 * ((a + 11 * d + 22 * e) // 451) + 114
    return date(year, f // 31, f % 31 + 1)


def free_days(years) -> set[date]:
    """Days when most Danes are off, besides weekends."""
    found = set()
    for year in years:
        sunday = easter(year)
        found |= {sunday + timedelta(days=n) for n in (-3, -2, 1, 39, 50)}
        found |= {date(year, 1, 1), date(year, 6, 5), date(year, 12, 24), date(year, 12, 25), date(year, 12, 26), date(year, 12, 31)}
    return found


def _tree(target_is_small: bool = False):
    import lightgbm as lgb

    return lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=15 if target_is_small else 31, min_child_samples=40,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=1, n_jobs=4, verbose=-1)


def own_wind_and_sun(weather: pd.DataFrame, measured: pd.DataFrame, done: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hourly output expected from the weather forecasts. Each month is forecast by a model trained on what was
    settled before it began, and months in ``done`` that are already complete are not made again."""
    parts = []
    for name, kind in (("wind", "wind"), ("sun", "sun")):
        inputs = weather[[c for c in weather if f"_{kind}_" in c or (kind == "sun" and "_heat_" in c)]]
        for model in ("ico", "gfs"):
            inputs = inputs.assign(**{f"mean_{model}": inputs[[c for c in inputs if c.endswith(f"_{kind}_{model}")]].mean(axis=1)})
        inputs = inputs.join(calendar(inputs.index))
        target, found = measured[name].reindex(inputs.index), pd.Series(np.nan, inputs.index)
        if done is not None:
            found = done[name].reindex(inputs.index)
        for start in pd.date_range(OWN_FROM, inputs.index[-1], freq="MS"):
            rows = (inputs.index >= start) & (inputs.index < start + pd.offsets.MonthBegin(1)) & found.isna().to_numpy()
            if rows.any():
                learn = (inputs.index < start - MEASURED_DELAY) & target.notna().to_numpy()
                found[rows] = _tree().fit(inputs[learn], target[learn]).predict(inputs[rows]).clip(min=0)
        found[inputs[["mean_ico", "mean_gfs"]].isna().all(axis=1)] = np.nan  # no weather forecast, so no guess either
        parts.append(found.rename(name))
    return pd.concat(parts, axis=1)


def hourly_table(prices: pd.DataFrame, weather: pd.DataFrame, own: pd.DataFrame, gas: pd.Series, reservoirs: pd.DataFrame) -> pd.DataFrame:
    """One row per hour with everything known the morning before, and the price to learn (empty for tomorrow)."""
    index = own.dropna().index
    hourly = prices.resample("h").mean().reindex(index.union(prices.index.floor("h").unique()))
    local = index.tz_convert(DANISH)
    day = pd.Series(local.tz_localize(None).normalize(), index)
    table = calendar(index)
    off = free_days(range(local[0].year, local[-1].year + 1))
    table["free"] = [int(d.weekday() >= 5 or d.date() in off) for d in day]
    table["wind"], table["sun"] = own["wind"].reindex(index), own["sun"].reindex(index)
    for name in ("wind", "sun"):
        table[f"{name}_day"] = table[name].groupby(day).transform("mean")
        table[f"{name}_against_yesterday"] = table[name] - own[name].shift(24, freq="h").reindex(index)
    w = weather.reindex(index)
    table["wind_abroad"] = w[[c for c in w if c.split("_wind_")[0] in ABROAD and "_wind_" in c]].mean(axis=1)
    table["sun_abroad"] = w[[c for c in w if c.split("_sun_")[0] in ABROAD and "_sun_" in c]].mean(axis=1)
    table["wind_abroad_against_yesterday"] = table["wind_abroad"] - table["wind_abroad"].shift(24, freq="h").reindex(index)
    table["heat"] = w[[c for c in w if "_heat_" in c]].mean(axis=1)
    table["heat_day"] = table["heat"].groupby(day).transform("mean")
    for area in ["DK1", *NEIGHBOURS]:
        table[f"{area}_1"] = hourly[area].shift(24, freq="h").reindex(index)
    for back in (2, 7):
        table[f"DK1_{back}"] = hourly["DK1"].shift(24 * back, freq="h").reindex(index)
    known_day = pd.Series(hourly.index.tz_convert(DANISH).tz_localize(None).normalize(), hourly.index)
    daily = hourly["DK1"].groupby(known_day).agg(["mean", "min", "max"])
    yesterday = daily.set_axis(daily.index + pd.Timedelta(days=1))
    for name in ("mean", "min", "max"):
        table[f"yesterday_{name}"] = day.map(yesterday[name])
    week = daily["mean"].rolling(7, min_periods=5).mean()
    table["week_mean"] = day.map(week.set_axis(week.index + pd.Timedelta(days=1)))
    price = gas.copy()
    price.index = pd.DatetimeIndex(price.index).tz_localize(None).normalize()
    price = price.asfreq("D").ffill(limit=7)
    table["gas"] = (day - pd.Timedelta(days=3)).map(price)
    table["gas_change"] = table["gas"] - (day - pd.Timedelta(days=10)).map(price)
    levels = reservoirs.copy()
    levels.index = pd.DatetimeIndex(levels.index).tz_localize(None)
    table["reservoirs"] = reservoir_known(levels, index)["reservoir_against_usual"]
    table["price"] = hourly["DK1"].reindex(index)
    return table


def quarter_table(prices: pd.Series, own: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per quarter-hour: what shapes the price inside the hour, and how far it was from the hour's average."""
    away = prices - prices.groupby(prices.index.floor("h")).transform("mean")
    away = away[away.index >= QUARTERS_FROM]
    hours, local = index.floor("h"), index.tz_convert(DANISH)
    table = pd.DataFrame({"quarter": local.minute // 15, "hour": local.hour, "free": (local.dayofweek >= 5).astype(int), "month": local.month}, index)
    for name in ("wind", "sun"):
        change = (own[name].shift(-1) - own[name].shift(1)) / 2
        table[f"{name}_change"] = change.reindex(hours).to_numpy()
    lags = pd.concat([away.reindex(index - pd.Timedelta(days=n)).set_axis(index) for n in range(1, 8)], axis=1)
    table["yesterday"], table["week"] = lags.iloc[:, 0], lags.mean(axis=1)
    table["away"] = away.reindex(index)
    return table


def hour_models(names: tuple[str, ...] = ("lgb", "xgb", "cat")) -> dict:
    found = {}
    if "lgb" in names:
        import lightgbm as lgb
        found["lgb"] = lgb.LGBMRegressor(objective="l1", n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8,
                                         subsample_freq=1, colsample_bytree=0.6, random_state=1, n_jobs=4, verbose=-1)
    if "xgb" in names:
        import xgboost as xgb
        found["xgb"] = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=600, learning_rate=0.04, max_depth=6, min_child_weight=10, subsample=0.8,
                                        colsample_bytree=0.6, random_state=1, n_jobs=4)
    if "cat" in names:
        import catboost
        found["cat"] = catboost.CatBoostRegressor(loss_function="MAE", iterations=1000, learning_rate=0.05, depth=6, random_seed=1, thread_count=4, verbose=0,
                                                  allow_writing_files=False)
    return found


def fit_hours(hours: pd.DataFrame, first: pd.Timestamp) -> dict:
    """The three models for the price of an hour, trained only on prices before ``first``."""
    learn = hours[(hours.index < first) & hours["price"].notna()]
    return {name: model.fit(learn.drop(columns="price"), learn["price"]) for name, model in hour_models().items()}


def predict_hours(models: dict, rows: pd.DataFrame) -> pd.Series:
    return pd.DataFrame({name: model.predict(rows) for name, model in models.items()}, rows.index).mean(axis=1)


def forecast(hours: pd.DataFrame, quarters: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Forecast the quarter-hours from ``first`` up to ``last``, learning only from prices before ``first``.

    Each hour's inputs already hold only what was known the morning before that hour's own day.
    """
    ask = hours[(hours.index >= first) & (hours.index < last)].drop(columns="price")
    level = pd.DataFrame({name: model.predict(ask) for name, model in fit_hours(hours, first).items()}, ask.index)
    level["average"] = level.mean(axis=1)
    inside = [c for c in quarters if c != "away"]
    shape_learn = quarters[(quarters.index < first) & quarters["away"].notna()]
    now = quarters[(quarters.index >= first) & (quarters.index < last)]
    away = pd.Series(_tree(True).fit(shape_learn[inside], shape_learn["away"]).predict(now[inside]), now.index)
    away -= away.groupby(now.index.floor("h")).transform("mean")  # the four quarters must still average to the hour
    found = level.reindex(now.index.floor("h")).set_axis(now.index)
    return found.assign(flat=found["average"], forecast=found["average"] + away)
