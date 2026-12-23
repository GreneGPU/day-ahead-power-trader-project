"""Score the daily forecast on days it never saw, the way it would have been made each morning.

    python scripts/collect_daily.py
    python scripts/build_daily_test.py design     # January to June 2026 only, for making choices
    python scripts/build_daily_test.py            # the chosen model on every day since January 2026

The model is trained again every 14 days on earlier prices only. The daily job trains every day, so this is slightly strict.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from collect_daily import FOLDER, read  # noqa: E402
from intraday_power_quant.daily import forecast, hourly_table, own_wind_and_sun, quarter_table  # noqa: E402
from intraday_power_quant.price_range import price_ranges  # noqa: E402
from intraday_power_quant.stages import DANISH  # noqa: E402

START, FINAL = pd.Timestamp("2026-01-01", tz=DANISH), pd.Timestamp("2026-07-01", tz=DANISH)
SUMMARY = ROOT / "public" / "data" / "daily" / "test.json"
HISTORY = ROOT / "deployment_data" / "daily_test.csv.gz"


def load_own() -> pd.DataFrame:
    """The project's own wind and sun forecasts; months already made are kept as they were."""
    done, weather = read("own"), read("weather")
    if done is not None:
        done = done[done.index < weather.index[-1] - pd.Timedelta(days=5)]  # the newest days may have been made with gaps
    own = own_wind_and_sun(weather, read("measured"), done)
    own.to_csv(FOLDER / "own.csv")
    return own


def tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    own, prices = load_own(), read("prices")
    hours = hourly_table(prices, read("weather"), own, read("gas")["gas"], read("reservoirs"))
    index = pd.date_range(pd.Timestamp("2025-09-30 22:00", tz="UTC"), hours.index[-1] + pd.Timedelta(minutes=45), freq="15min")
    return hours, quarter_table(prices["DK1"], own, index), prices["DK1"]


def block(job: tuple) -> pd.DataFrame:
    return forecast(*job)


def walk(hours: pd.DataFrame, quarters: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    starts = list(pd.date_range(first, last, freq="14D", inclusive="left"))
    jobs = [(hours, quarters, a, min(b, last)) for a, b in zip(starts, [*starts[1:], last])]
    with ProcessPoolExecutor(3) as pool:
        return pd.concat(pool.map(block, jobs))


def score(found: pd.DataFrame, price: pd.Series) -> dict:
    actual = price.reindex(found.index)
    guess = price.shift(1, freq="D").reindex(found.index)
    both = actual.notna() & guess.notna()
    table = found.assign(repeat=guess)[both].sub(actual[both], axis=0).abs().mean()
    return {"quarters": int(both.sum()), "average_price": round(float(actual[both].mean()), 1), **{k: round(float(v), 2) for k, v in table.items()}}


def range_check(found: pd.Series, price: pd.Series) -> float:
    """Share of prices since FINAL inside the range that should hold 80% of them."""
    times = found.index.to_series().reset_index(drop=True)
    ranges = price_ranges(times, found.reset_index(drop=True), price.reindex(found.index).reset_index(drop=True)).set_axis(found.index)
    use = (found.index >= FINAL) & price.reindex(found.index).notna().to_numpy()
    actual = price.reindex(found.index)[use]
    return round(float(((actual >= ranges["P10"][use]) & (actual <= ranges["P90"][use])).mean()), 3)


def main() -> None:
    hours, quarters, price = tables()
    if "design" in sys.argv:
        print(json.dumps(score(walk(hours, quarters, START, FINAL), price)))
        return
    end = price.dropna().index[-1].tz_convert(DANISH).normalize()
    found = walk(hours, quarters, START, end)
    unseen = found[found.index >= FINAL]
    result = {"unit": "EUR/MWh", "first_day": f"{FINAL:%Y-%m-%d}", "last_day": f"{end - pd.Timedelta(days=1):%Y-%m-%d}", "days": int((end - FINAL).days), **score(unseen, price), "in_range": range_check(found["forecast"], price)}
    print("January to June, used for choices", json.dumps(score(found[found.index < FINAL], price)))
    print("From July, never looked at before", json.dumps(result))
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    out = found[["forecast"]].round(2).assign(actual=price.reindex(found.index).round(2))
    out.index.name = "time_utc"
    out.to_csv(HISTORY, compression={"method": "gzip", "mtime": 0}, date_format="%Y-%m-%dT%H:%M:%SZ")


if __name__ == "__main__":
    main()
