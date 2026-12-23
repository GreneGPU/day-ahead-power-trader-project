"""A model for each stage of the power system, and whether each one helps the price forecast. Hourly, western Denmark.

    python scripts/collect_stages.py
    python scripts/build_stage_test.py                 # trains for a few minutes
    python scripts/build_stage_test.py --saved         # only recount from the saved forecasts

Everything the models see was public by 11:30 the day before. Writes public/data/stage-test.json.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_outage_test import resampled  # noqa: E402
from intraday_power_quant.stages import (  # noqa: E402
    DANISH, calendar, gas_known, known_before_auction, past_values, reservoir_forecast, reservoir_known, walk_forward,
)

HOURLY = ROOT / "data" / "processed" / "final_day_ahead_safe_modeling_dataset.csv"
FOLDER = ROOT / "data" / "stages"
OUTPUT = ROOT / "public" / "data" / "stage-test.json"
CABLES = ["norway", "sweden", "germany", "netherlands", "britain", "east_denmark"]
OWN_FROM = pd.Timestamp("2024-05-01", tz="UTC")  # the first own wind and sun forecasts, after ten weeks of weather to learn from
TEST_FROM = pd.Timestamp("2024-07-01", tz="UTC")
LEARN_FROM = pd.Timestamp("2021-01-01", tz="UTC")
SEEDS = (1, 2)


def small_model():
    import lightgbm as lgb

    return lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.5, random_state=1, n_jobs=3, verbose=-1)


def price_model(seed: int):
    import lightgbm as lgb

    return lgb.LGBMRegressor(objective="l1", n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=60, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.6, random_state=seed, n_jobs=3, verbose=-1)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hourly = pd.read_csv(HOURLY)
    hourly.index = pd.DatetimeIndex(pd.to_datetime(hourly["HourUTC"], utc=True), name="time")
    tables = []
    for name in ("system", "weather"):
        table = pd.read_csv(FOLDER / f"{name}.csv", index_col=0)
        table.index = pd.to_datetime(table.index, utc=True)
        tables.append(table)
    levels = pd.read_csv(FOLDER / "reservoirs.csv", index_col=0, parse_dates=True)
    return hourly, *tables, levels


def production(job: tuple) -> pd.Series:
    """Wind or sun output from the weather forecasts issued two days before."""
    name, index = job
    _, system, weather, _ = load()
    kind = "wind" if name == "wind" else "sun"
    inputs = weather.loc[:, [c for c in weather if f"_{kind}_" in c or (kind == "sun" and "_heat_" in c)]]
    for model in ("ico", "gfs"):
        inputs = inputs.assign(**{f"mean_{model}": inputs[[c for c in inputs if c.endswith(f"_{kind}_{model}")]].mean(axis=1)})
    inputs = inputs.join(calendar(inputs.index)).join(past_values(system[name], inputs.index)[["day_average"]])
    starts = list(pd.date_range(OWN_FROM, inputs.index[-1], freq="MS"))
    return walk_forward(inputs, system[name].reindex(inputs.index), starts, small_model).clip(lower=0).reindex(index).rename(name)


def later_stage(job: tuple) -> pd.Series:
    """Demand or the flow on one cable, from expected wind and sun, the official demand forecast and the past."""
    name, expected, actual = job
    inputs = expected.join(calendar(expected.index)).join(past_values(actual, expected.index))
    first = actual.first_valid_index()
    starts = [t for t in pd.date_range(LEARN_FROM, expected.index[-1], freq="QS") if t >= first + pd.Timedelta(days=120)]
    return walk_forward(inputs, actual.reindex(expected.index), starts, small_model).rename(name)


def price_test(job: tuple) -> pd.Series:
    name, inputs, price = job
    starts = list(pd.date_range(TEST_FROM, inputs.index[-1], freq="QS"))
    return (sum(walk_forward(inputs, price, starts, lambda seed=seed: price_model(seed)) for seed in SEEDS) / len(SEEDS)).rename(name)


def shuffled_days(frame: pd.DataFrame) -> pd.DataFrame:
    """The same values on other days, to show what extra columns do by chance. Days stay within their own quarter."""
    local = frame.index.tz_convert(DANISH)
    day, hour = local.normalize(), local.hour
    rng, found = np.random.default_rng(1), frame.copy()
    lookup = frame.groupby([day, hour]).first()
    for _, days in pd.Series(day.unique()).groupby(lambda i: (day.unique()[i].year, day.unique()[i].quarter)):
        moved = dict(zip(days, rng.permutation(days.to_numpy())))
        rows = day.isin(days)
        keys = pd.MultiIndex.from_arrays([pd.DatetimeIndex([moved[d] for d in day[rows]]), hour[rows]])
        found.loc[rows] = lookup.reindex(keys).to_numpy()
    return found


def train() -> tuple[pd.DataFrame, pd.DataFrame]:
    hourly, system, _, levels = load()
    index = hourly.index
    demand = hourly["load_actual_lag_24"].reindex(index + pd.Timedelta(hours=24)).set_axis(index)
    actual = system.reindex(index).assign(demand=demand)
    with ProcessPoolExecutor(3) as pool:
        own = pd.concat(pool.map(production, [("wind", index), ("sun", index)]), axis=1)
        # Before the weather archive starts, the late official forecast stands in, only for learning.
        expected = pd.DataFrame({"wind_expected": own["wind"].fillna(hourly["wind_total_fc"]), "sun_expected": own["sun"].fillna(hourly["solar_fc"]),
                                 "load_fc": hourly["load_fc"]})
        stages = pd.concat([own, *pool.map(later_stage, [(name, expected, system[name] if name in CABLES else demand.dropna()) for name in (*CABLES, "demand")])], axis=1)
        print("stages trained", flush=True)
        known = known_before_auction(hourly)
        made = known.join(expected[["wind_expected", "sun_expected"]])
        gas = pd.read_csv(FOLDER / "gas.csv", index_col=0, parse_dates=True)["stored_gwh"]
        flows, need, water = stages[CABLES], stages[["demand"]], reservoir_known(levels, index).join(gas_known(gas, index))
        extra = pd.concat([flows, need, water], axis=1)
        sets = {"no weather": known, "production": made, "late official": known.join(hourly[["wind_total_fc", "solar_fc"]].set_axis(["wind_expected", "sun_expected"], axis=1)),
                "transport": made.join(flows), "demand": made.join(need), "storage": made.join(water), "all": made.join(extra), "shuffled": made.join(shuffled_days(extra))}
        prices = pd.concat([hourly["price_DK1"], *pool.map(price_test, [(name, inputs, hourly["price_DK1"]) for name, inputs in sets.items()])], axis=1)
    stages = pd.concat({"forecast": stages, "actual": actual[stages.columns]}, axis=1)
    stages.to_pickle(FOLDER / "stage_forecasts.pkl")
    prices.to_csv(FOLDER / "price_forecasts.csv")
    return stages, prices


def summarise(stages: pd.DataFrame, prices: pd.DataFrame) -> dict:
    hourly, system, _, levels = load()
    tested = prices.dropna()
    day = tested.index.tz_convert(DANISH).normalize()
    official = {"wind": hourly["wind_total_fc"], "sun": hourly["solar_fc"], "demand": hourly["load_fc"]}
    # The official forecasts again, with their usual error taken out by the same kind of model: a fairer rival.
    starts = list(pd.date_range(OWN_FROM, hourly.index[-1], freq="MS"))
    corrected = {name: walk_forward(series.to_frame().join(calendar(hourly.index)), stages["actual"][name], starts, small_model) for name, series in official.items()}
    rows = []
    for name in stages["forecast"].columns:
        truth = stages["actual"][name].reindex(tested.index)
        columns = {"model": stages["forecast"][name].reindex(tested.index),
                   "two_days_ago": stages["actual"][name].reindex(tested.index - pd.Timedelta(hours=48)).set_axis(tested.index)}
        if name in official:
            columns["official"] = official[name].reindex(tested.index)
            columns["official_corrected"] = corrected[name].reindex(tested.index)
        both = pd.DataFrame(columns).assign(truth=truth).dropna()
        misses = both[list(columns)].sub(both["truth"], axis=0).abs().mean()
        rows.append({"stage": name, "average": round(float(both["truth"].abs().mean())), **{k: round(float(v), 1) for k, v in misses.items()}})
    water = reservoir_forecast(levels)
    miss = water[["model", "usual"]].sub(water["actual"], axis=0).abs().mean()
    errors = tested.drop(columns="price_DK1").sub(tested["price_DK1"], axis=0).abs()
    daily = errors.groupby(day).mean()
    changes = {name: {"against": base, "change": round(float((daily[name] - daily[base]).mean()), 2), "range": resampled((daily[name] - daily[base]).to_numpy(), lambda s: s.mean())}
               for name, base in (("production", "no weather"), ("late official", "production"), ("transport", "production"), ("demand", "production"),
                                  ("storage", "production"), ("all", "production"), ("shuffled", "production"))}
    return {"first_day": f"{daily.index[0]:%Y-%m-%d}", "last_day": f"{daily.index[-1]:%Y-%m-%d}", "days": len(daily), "stages": rows,
            "reservoirs": {"unit": "TWh", "weeks": len(water), "first_year": int(water.index[0].year), "model": round(float(miss["model"]), 2),
                           "usual_change": round(float(miss["usual"]), 2), "unchanged": round(float(water["actual"].abs().mean()), 2)},
            "price_error": {name: round(float(errors[name].mean()), 2) for name in errors}, "changes": changes}


def main() -> None:
    if "--saved" in sys.argv:
        stages = pd.read_pickle(FOLDER / "stage_forecasts.pkl")
        prices = pd.read_csv(FOLDER / "price_forecasts.csv", index_col=0)
        prices.index = pd.to_datetime(prices.index, utc=True)
    else:
        stages, prices = train()
    result = summarise(stages, prices)
    OUTPUT.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
