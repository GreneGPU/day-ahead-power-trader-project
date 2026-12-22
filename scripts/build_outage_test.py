"""Does knowing about outages before the auction improve the price forecast? Hourly prices, 2021 to 2025.

    python scripts/collect_outages.py
    python scripts/build_outage_test.py                # trains for about ten minutes
    python scripts/build_outage_test.py --saved        # only recount from the saved forecasts

The same model is trained three times for each year, on earlier years only: without outages, with the megawatts
known to be missing before each auction, and with the outages of a random other day. The last one shows how much
five extra columns change the score by chance. Writes public/data/outage-test.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from intraday_power_quant.outages import AUCTION_CUTOFF, DANISH, GROUPS, message_rows, missing_capacity  # noqa: E402

HOURLY = ROOT / "data" / "raw" / "final_day_ahead_safe_modeling_dataset.csv"
FOLDER = ROOT / "data" / "outages"
OUTPUT = ROOT / "public" / "data" / "outage-test.json"
YEARS = range(2021, 2026)
LARGE = 500  # MW newly missing compared with the same hour the day before
BLOCK = 7  # days drawn together when resampling, because errors last for days


def train(hourly: pd.DataFrame) -> pd.DataFrame:
    import lightgbm as lgb
    from collect_outages import load_messages

    price = hourly["price_DK1"]
    inputs = hourly.drop(columns=["HourUTC", "price_DK1"]).select_dtypes("number")
    known = missing_capacity(message_rows(load_messages()), hourly.index)
    known.to_csv(FOLDER / "hourly_known.csv")
    row = np.arange(len(hourly))
    whole_days = len(hourly) // 24
    order = np.random.default_rng(1).permutation(whole_days)
    other = np.where(row // 24 < whole_days, order[np.minimum(row // 24, whole_days - 1)] * 24 + row % 24, row)
    shuffled = pd.DataFrame(known.to_numpy()[other], hourly.index, GROUPS)
    sets = {"without": inputs, "with outages": inputs.join(known), "placebo": inputs.join(shuffled)}
    found = pd.DataFrame(np.nan, hourly.index, list(sets))
    for year in YEARS:
        before, during = hourly.index.year < year, hourly.index.year == year
        for name, frame in sets.items():
            total = 0
            for seed in (1, 2):
                model = lgb.LGBMRegressor(objective="l1", n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=60,
                                          subsample=0.8, subsample_freq=1, colsample_bytree=0.6, random_state=seed, n_jobs=4, verbose=-1)
                total = total + model.fit(frame[before], price[before]).predict(frame[during]) / 2
            found.loc[during, name] = total
        print(year, "trained", flush=True)
    found = found.join(price)
    found.to_csv(FOLDER / "test_forecasts.csv")
    return found


def resampled(values: np.ndarray, measure, draws: int = 4000) -> list[float]:
    """The middle 95% of a measure when whole weeks of days are drawn again."""
    rng = np.random.default_rng(2)
    starts = rng.integers(0, len(values) - BLOCK, (draws, len(values) // BLOCK))
    drawn = values[(starts[..., None] + np.arange(BLOCK)).reshape(draws, -1)]
    return [round(float(q), 2) for q in np.nanquantile([measure(sample) for sample in drawn], [0.025, 0.975])]


def summarise(found: pd.DataFrame, known: pd.DataFrame) -> dict:
    tested = found.dropna()
    day = tested.index.tz_convert(DANISH).normalize()
    errors = tested[["without", "with outages", "placebo"]].sub(tested["price_DK1"], axis=0).abs()
    daily = errors.groupby(day).mean()
    average = lambda sample: sample.mean()  # noqa: E731
    changes = {}
    for name in ("with outages", "placebo"):
        change = (daily[name] - daily["without"]).to_numpy()
        changes[name] = {"change": round(float(change.mean()), 2), "range": resampled(change, average)}
    years = [{"year": year, "days": int((daily.index.year == year).sum()),
              **{name: round(float(errors.loc[tested.index.year == year, name].mean()), 2) for name in errors}} for year in YEARS]

    # Did prices end above the forecast when a large outage was new? The forecast's own yearly bias is taken out first.
    miss = tested["price_DK1"] - tested["without"]
    miss = miss - miss.groupby(tested.index.year).transform("mean")
    new = (known - known.shift(24)).reindex(tested.index)
    effects = []
    for group in ("cables_in", "cables_out", "plants"):
        large = new[group] >= LARGE
        table = pd.DataFrame({"with_sum": miss.where(large).groupby(day).sum(), "with_count": large.groupby(day).sum(),
                              "rest_sum": miss.where(~large).groupby(day).sum(), "rest_count": (~large).groupby(day).sum()}).to_numpy(float)

        def difference(sample: np.ndarray) -> float:
            total = sample.sum(axis=0)
            return total[0] / total[1] - total[2] / total[3] if total[1] else np.nan

        effects.append({"group": group, "days": int((table[:, 1] > 0).sum()), "hours": int(table[:, 1].sum()),
                        "price_change": round(float(difference(table)), 2), "range": resampled(table, difference)})
    return {"unit": "EUR/MWh", "first_day": f"{daily.index[0]:%Y-%m-%d}", "last_day": f"{daily.index[-1]:%Y-%m-%d}", "days": len(daily),
            "auction_cutoff": f"{AUCTION_CUTOFF.components.hours}:{AUCTION_CUTOFF.components.minutes:02d}", "large_mw": LARGE,
            "changes": changes, "years": years, "effects": effects}


def main() -> None:
    hourly = pd.read_csv(HOURLY)
    hourly.index = pd.DatetimeIndex(pd.to_datetime(hourly["HourUTC"], utc=True), name="time")
    if "--saved" in sys.argv:
        found = pd.read_csv(FOLDER / "test_forecasts.csv", index_col=0)
        found.index = pd.to_datetime(found.index, utc=True)
    else:
        found = train(hourly)
    known = pd.read_csv(FOLDER / "hourly_known.csv", index_col=0)
    known.index = pd.to_datetime(known.index, utc=True)
    result = summarise(found, known)
    OUTPUT.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
