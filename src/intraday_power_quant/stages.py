"""Inputs for a model on every stage of the power system, limited to what was public when the auction closed.

The day-ahead auction closes at 12:00 Danish time the day before. Energinet's own wind and sun forecast for that day
comes out at 18:00, six hours too late, so it is only used as something to compare with.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DANISH = "Europe/Copenhagen"
LAST_KNOWN_HOUR = 11  # measured values from this hour of the day before had not happened yet
LATE = ["gen_fc", "solar_fc", "wind_offshore_fc", "wind_onshore_fc", "wind_total_fc", "renewable_total_fc"]
MEASURED = ["GrossConsumptionMWh", "wind_total_MWh", "solar_total_MWh", "exchange_total_MWh", "gen_actual", "load_actual",
            "temperature", "humidity", "wind_max", "weather_wind_speed"]
MEASURED_ONCE = ["PowerToHeatMWh_known_lag24", "prod_total_MWh_known_lag24", "system_balance_MWh_known_lag24"]
GAS = ["gas_price_change_1d_known_lag24", "gas_price_roll_mean_7d_known_lag24"]


def earlier(values, index: pd.DatetimeIndex, hours: int):
    """The values this many hours before each time, empty where there is no such row."""
    return values.reindex(index - pd.Timedelta(hours=hours)).set_axis(index)


def known_before_auction(hourly: pd.DataFrame) -> pd.DataFrame:
    """The price model's inputs without anything that came out after the auction closed."""
    inputs = hourly.drop(columns=[*LATE, "HourUTC", "price_DK1"], errors="ignore").select_dtypes("number").copy()
    late = hourly.index.tz_convert(DANISH).hour >= LAST_KNOWN_HOUR
    for name in MEASURED:
        inputs.loc[late, f"{name}_lag_24"] = inputs.loc[late, f"{name}_lag_48"]
    for name in MEASURED_ONCE:
        inputs.loc[late, name] = earlier(hourly[name], hourly.index, 24)[late]
    inputs["gas_price_lag_24"] = inputs["gas_price_lag_48"]
    for name in GAS:
        inputs[name] = earlier(hourly[name], hourly.index, 24)
    return inputs


def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(DANISH)
    year = 2 * np.pi * local.dayofyear / 365.25
    return pd.DataFrame({"hour": local.hour, "weekday": local.dayofweek, "season_sin": np.sin(year), "season_cos": np.cos(year)}, index)


def past_values(actual: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """The same hour two, three and seven days back, and the average of the last whole day known."""
    average = actual.rolling("24h", min_periods=20).mean()
    return pd.DataFrame({"back_2": earlier(actual, index, 48), "back_3": earlier(actual, index, 72), "back_7": earlier(actual, index, 168),
                         "day_average": earlier(average, index, 48)})


def walk_forward(inputs: pd.DataFrame, target: pd.Series, starts: list[pd.Timestamp], make_model) -> pd.Series:
    """Forecast each period with a model that has only seen what was measured two days before the period began."""
    found = pd.Series(np.nan, inputs.index)
    for start, stop in zip(starts, [*starts[1:], inputs.index[-1] + pd.Timedelta(hours=1)]):
        learn = (inputs.index < start - pd.Timedelta(days=2)) & target.notna().to_numpy()
        test = (inputs.index >= start) & (inputs.index < stop)
        if test.any():
            found[test] = make_model().fit(inputs[learn], target[learn]).predict(inputs[test])
    return found


def reservoir_forecast(levels: pd.DataFrame, first_year: int = 2005) -> pd.DataFrame:
    """Next week's change in stored energy: the usual change for that week, plus a share of last week's surprise."""
    stored = levels["stored_twh"]
    change = stored.diff()
    week = stored.index.isocalendar().week.clip(upper=52).to_numpy()
    table = pd.DataFrame({"change": change, "week": week, "year": stored.index.year}, stored.index)
    usual = table.groupby("week")["change"].transform(lambda past: past.shift().expanding(5).mean())
    surprise = (change - usual).shift()
    rows = []
    for year in range(first_year, stored.index[-1].year + 1):
        old = (table["year"] < year) & surprise.notna() & usual.notna()
        now = (table["year"] == year) & surprise.notna()
        share = float((surprise[old] * (change - usual)[old]).sum() / (surprise[old] ** 2).sum())
        rows.append(pd.DataFrame({"actual": change[now], "usual": usual[now], "model": usual[now] + share * surprise[now]}))
    return pd.concat(rows)


def gas_known(gas: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """How much gas was stored two days before each delivery day, and how that compares with earlier years."""
    daily = gas.asfreq("D").ffill(limit=7)
    normal = daily.groupby([daily.index.month, daily.index.day]).transform(lambda past: past.shift().expanding(3).median())
    table = pd.DataFrame({"gas_stored": daily, "gas_against_usual": daily - normal})
    local = index.tz_convert(DANISH).tz_localize(None).normalize()
    return table.reindex(local - pd.Timedelta(days=2)).set_axis(index)


def reservoir_known(levels: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """How full Norway's reservoirs were against earlier years, from the last level published before each auction.

    A week ends on Sunday and is published the Wednesday after at 13:00, so it is first used for Friday's prices.
    """
    week = levels.index.isocalendar().week.clip(upper=52).to_numpy()
    normal = levels.groupby(week)["share_full"].transform(lambda past: past.shift().expanding(5).median())
    table = pd.DataFrame({"reservoir_full": levels["share_full"], "reservoir_against_usual": levels["share_full"] - normal})
    table.index = pd.DatetimeIndex(levels.index).tz_localize(DANISH) + pd.DateOffset(days=5)
    table = table.sort_index()
    return table.reindex(index.tz_convert(DANISH), method="ffill").set_axis(index)


def only_known_in_time(frame: pd.DataFrame, own: pd.DataFrame, rows_per_hour: int = 1) -> pd.DataFrame:
    """The modeling data with everything that came out after the auction replaced, same column names.

    ``own`` holds the hourly wind and sun forecasts made in time. Where they do not exist yet the late official
    ones stay, which is only allowed for data a model learns from. ``frame`` is indexed by time.
    """
    index, day, two = frame.index, 24 * rows_per_hour, 48 * rows_per_hour
    late = index.tz_convert(DANISH).hour >= LAST_KNOWN_HOUR
    found = frame.drop(columns=["gen_fc", "wind_offshore_fc", "wind_onshore_fc"])  # only the total is forecast in time
    hours = index.floor("h")
    for column, name in (("wind_total_fc", "wind"), ("solar_fc", "sun")):
        found[column] = own[name].reindex(hours).set_axis(index).fillna(frame[column])
    found["renewable_total_fc"] = found["wind_total_fc"] + found["solar_fc"]
    if rows_per_hour > 1:  # how fast each is changing around the hour, because the forecasts themselves are hourly
        for column, name in (("wind_change_fc", "wind"), ("solar_change_fc", "sun")):
            change = (own[name].shift(-1) - own[name].shift(1)) / 2
            found[column] = change.reindex(hours).set_axis(index)
    for name in MEASURED:
        if f"{name}_lag_{day}" in found:
            found.loc[late, f"{name}_lag_{day}"] = found.loc[late, f"{name}_lag_{two}"]
    found[f"gas_price_lag_{day}"] = found[f"gas_price_lag_{two}"]
    for names, rows in ((MEASURED_ONCE, late), (GAS, np.ones(len(index), bool))):
        for name in names:
            column = name.replace("lag24", f"lag{day}")
            older = earlier(frame[column], index, 24).fillna(frame[column])  # the first day has nothing older
            found.loc[rows, column] = older[rows]
    return found
