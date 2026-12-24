"""Options on tomorrow's prices: value them before the auction, trade them on paper, and settle the earlier ones.

    python scripts/collect_daily.py
    python scripts/build_options.py past   # once: the days from 24 October 2026, from forecasts made without later prices
    python scripts/build_options.py        # every morning, after run_daily.py

Each day is one file in public/data/options, saved before 12:00 Danish time and never changed.
"""
from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_daily_test import FINAL, START, tables  # noqa: E402
from build_paper import FIRST_DAY, FIRST_LIVE, day_range, forecasts  # noqa: E402
from collect_daily import read  # noqa: E402
from intraday_power_quant.daily import fit_hours, predict_hours  # noqa: E402
from intraday_power_quant.options import CONTRACTS, POWER_MW, day_hours, quotes, settle  # noqa: E402
from intraday_power_quant.paper import summary  # noqa: E402
from intraday_power_quant.stages import DANISH  # noqa: E402
from run_daily import AUCTION_CLOSES, FOLDER as FORECASTS, clock, write  # noqa: E402

FOLDER = ROOT / "public" / "data" / "options"
PAST, BOARD = FOLDER / "past.json", FOLDER / "summary.json"
GAPS = ROOT / "deployment_data" / "gap_test.csv.gz"


def known_prices() -> dict[str, pd.Series]:
    hourly = read("prices").resample("h").mean()
    return {"price": hourly["DK1"].dropna(), "gap": (hourly["DE"] - hourly["DK1"]).dropna()}


def gap_forecast(hours: pd.DataFrame, gap: pd.Series, first: pd.Timestamp, last: pd.Timestamp) -> pd.Series:
    """Germany minus western Denmark, from the daily model's inputs and models, trained on earlier gaps only."""
    table = hours.assign(price=gap.reindex(hours.index))
    rows = table[(table.index >= first) & (table.index < last)].drop(columns="price")
    return predict_hours(fit_hours(table, first), rows)


def files() -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(FOLDER.glob("20??-??-??.json"))}


def our_forecasts() -> dict[str, pd.Series]:
    gaps = pd.read_csv(GAPS, index_col=0)["forecast"]
    gaps.index = pd.to_datetime(gaps.index, utc=True)
    live = [pd.Series(file["gap_forecast"], day_hours(day), dtype=float) for day, file in files().items()]
    return {"price": forecasts().resample("h").mean().dropna(), "gap": pd.concat([gaps, *live]).sort_index()}


def make_past(hours: pd.DataFrame, real: dict[str, pd.Series]) -> None:
    if files():
        raise SystemExit("Live days follow from these, so they can no longer be changed.")
    end = pd.Timestamp(FIRST_LIVE, tz=DANISH)
    starts = list(pd.date_range(START, end, freq="14D"))
    blocks = [(a, min(b, end)) for a, b in zip(starts, [*starts[1:], end]) if b > FINAL and a < end]
    found = pd.concat([gap_forecast(hours, real["gap"], a, b) for a, b in blocks])
    found.round(2).rename("forecast").rename_axis("time_utc").to_csv(GAPS, compression={"method": "gzip", "mtime": 0}, date_format="%Y-%m-%dT%H:%M:%SZ")
    ours = our_forecasts()
    last = f"{end - pd.Timedelta(days=1):%Y-%m-%d}"
    write(PAST, {"first": FIRST_DAY, "last": last, "days": {day: quotes(day, ours, real) for day in day_range(FIRST_DAY, last)}})


def place(now: pd.Timestamp, hours: pd.DataFrame, real: dict[str, pd.Series]) -> None:
    day = f"{now.date() + timedelta(days=1)}"
    path = FOLDER / f"{day}.json"
    if path.exists() or now.hour >= AUCTION_CLOSES or not (FORECASTS / f"{day}.json").exists():
        return
    first = now.normalize() + pd.DateOffset(days=1)
    gap = gap_forecast(hours, real["gap"], first, first + pd.DateOffset(days=1)).round(2)
    ours = our_forecasts()
    ours["gap"] = pd.concat([ours["gap"], gap])
    quote = quotes(day, ours, real)
    made = clock()
    if made.date() == now.date() and made.hour < AUCTION_CLOSES:
        write(path, {"day": day, "made": made.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "unit": "EUR/MWh", **quote, "gap_forecast": [float(v) for v in gap]})
        print(day, json.dumps(quote))


def board(real: dict[str, pd.Series]) -> dict:
    live = files()
    days = {**json.loads(PAST.read_text(encoding="utf-8"))["days"], **live}
    rows = {day: settle(day, quote, real) for day, quote in days.items() if all(series.reindex(day_hours(day)).notna().all() for series in real.values())}
    profit = pd.DataFrame({day: {name: r["profit"] for name, r in row.items()} for day, row in rows.items()}).T.sort_index()
    contracts = {}
    for name in CONTRACTS:
        asked = [days[day]["contracts"][name] for day in profit.index]
        paid = pd.Series([rows[day][name]["paid"] for day in profit.index])
        value, price = (pd.Series([a[key] for a in asked]) for key in ("value", "price"))
        # Selling every day whatever the model says: a result has to beat this before the model deserves credit.
        always = sum(settle(day, {**days[day], "contracts": {n: {**c, "trade": -1} for n, c in days[day]["contracts"].items()}}, real)[name]["profit"] for day in profit.index)
        contracts[name] = {**summary(profit[name]), "always_sell": always, "bought": sum(a["trade"] > 0 for a in asked), "sold": sum(a["trade"] < 0 for a in asked),
                           "average_value": round(float(value.mean()), 1), "average_price": round(float(price.mean()), 1), "average_paid": round(float(paid.mean()), 1),
                           "value_miss": round(float((value - paid).abs().mean()), 1), "price_miss": round(float((price - paid).abs().mean()), 1)}
    done = [day for day in profit.index if day in live]
    return {"unit": "DKK", "power_mw": POWER_MW, "first": profit.index[0], "last": profit.index[-1], "live_from": min(live, default=None),
            "contracts": contracts, "live_days": len(done), "latest": max(live, default=None)}


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    now, (hours, _, _), real = clock(), tables(), known_prices()
    if "past" in sys.argv:
        make_past(hours, real)
    place(now, hours, real)
    result = board(real)
    write(BOARD, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
