"""Paper trading with the daily forecast: write tomorrow's orders before the auction, and count what earlier ones earned.

    python scripts/collect_daily.py
    python scripts/build_paper.py replay    # once: the two months before live orders began, from forecasts made without later prices
    python scripts/build_paper.py           # every morning, after run_daily.py

Orders are saved in public/data/paper as one file per day, before 12:00 Danish time, and never changed. The two months
before them were worked out again once, when the battery's efficiency was lowered from 90% to 85%. The live orders made
before that stand as they were, and so does what was in the battery when they began ("live_start" in replay.json). A day
without orders earns nothing.

Which strategy the battery follows is in strategy.json, a log of every change. scripts/change_strategy.py adds to it.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_daily_test import HISTORY  # noqa: E402
from collect_daily import read  # noqa: E402
from intraday_power_quant.paper import BOOK, EFFICIENCY, NOW, OTHERS, RESERVES, TOGETHER, TRADED, day_times, expected_demand, follow, gas_known, lab_results, orders, profit, reserve_pay, reserve_results, rules_on, strategy_on, summary, trade, with_reserves  # noqa: E402
from intraday_power_quant.reserves import still_open  # noqa: E402
from run_daily import AUCTION_CLOSES, FOLDER as FORECASTS, clock, saved, write  # noqa: E402

FOLDER = ROOT / "public" / "data" / "paper"
REPLAY, BOARD, LOG, LAB = (FOLDER / f"{name}.json" for name in ("replay", "summary", "strategy", "lab"))
START, FIRST_DAY, FIRST_LIVE = "2026-01-01", "2026-10-24", "2026-12-25"  # orders have been saved before the auction since FIRST_LIVE


def day_range(first: str, last: str) -> list[str]:
    return [f"{d:%Y-%m-%d}" for d in pd.date_range(first, last)]


def day_before(day: str) -> str:
    return f"{pd.Timestamp(day) - pd.Timedelta(days=1):%Y-%m-%d}"


def forecasts() -> pd.Series:
    test = pd.read_csv(HISTORY, index_col=0)["forecast"]
    test.index = pd.to_datetime(test.index, utc=True)
    live = saved(FORECASTS)["forecast"].astype(float)
    return pd.concat([test[~test.index.isin(live.index)], live]).sort_index()


def inputs() -> pd.DataFrame | None:
    """Wind and sun as forecast by the project, and the demand to expect, for the rules that look at them."""
    own, measured = read("own"), read("measured")
    if own is None or measured is None or "demand" not in measured:
        return None
    return own.assign(demand=expected_demand(measured["demand"], own.index))


def replay(forecast: pd.Series, gas: pd.Series, price: pd.Series) -> dict:
    last = day_before(FIRST_LIVE)
    daily, left = trade(day_range(FIRST_DAY, last), forecast, gas, price)
    return {"unit": "DKK", "first": FIRST_DAY, "last": last, "days": {name: [round(v) for v in daily[name]] for name in daily}, "stored": {k: round(v, 4) for k, v in left.items()}}


def order_files() -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(FOLDER.glob("20??-??-??.json"))]


def changes() -> list[dict]:
    return json.loads(LOG.read_text(encoding="utf-8"))["changes"]


def place(now: pd.Timestamp, forecast: pd.Series, gas: pd.Series) -> None:
    """Tomorrow's orders, if there is a forecast, they are not written yet and the auction is still open."""
    day = f"{now.date() + timedelta(days=1)}"
    path = FOLDER / f"{day}.json"
    if path.exists() or now.hour >= AUCTION_CLOSES or day < FIRST_LIVE or not (FORECASTS / f"{day}.json").exists():
        return
    files = order_files()
    stored = files[-1]["stored"] if files else json.loads(REPLAY.read_text(encoding="utf-8"))["live_start"]
    battery = files[-1].get("battery", stored[TOGETHER]) if files else stored[TOGETHER]
    strategy = strategy_on(day, changes())
    rules, known = rules_on(day, changes()), inputs()
    done, left = orders(day, forecast, float(gas[day]), stored, rules=rules, inputs=known)
    extra = {}
    if strategy == RESERVES:
        capacity, offered = read("capacity"), still_open(now)
        if capacity is None or not len(capacity.reindex(day_times(f"{now.date()}")).dropna(how="all")):
            offered = ()  # without today's reserve prices there is nothing to choose from
        trades, chosen, battery = with_reserves(day, forecast, pd.DataFrame(columns=["fcr", "mfrr"], dtype=float) if capacity is None else capacity, battery, offered=offered)
        extra = {"reserves": chosen}
    else:
        trades, battery = follow(strategy, battery, day, forecast, float(gas[day]), stored, inputs=known, rules=rules)
    made = clock()
    if made.date() != now.date() or made.hour >= AUCTION_CLOSES:
        return
    write(path, {"day": day, "made": made.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "unit": "MW, selling is positive", "efficiency": EFFICIENCY, "gas": round(float(gas[day]), 2),
                 "orders": {name: [round(float(v), 3) for v in power] for name, power in done.items()}, "stored": {k: round(v, 4) for k, v in left.items()},
                 "strategy": strategy, "rules": rules, "trades": [round(float(v), 3) for v in trades], "battery": round(battery, 4), **extra})
    print(f"Orders for {day}, {strategy}: {np.abs(trades).sum() / 4:.0f} MWh bought and sold")


def lab(days: list[str], daily: pd.DataFrame, forecast: pd.Series, gas: pd.Series, price: pd.Series) -> dict:
    """What each ready-made rule in the front page's lab has made up to now, for the note under it."""
    imbalance = read("imbalance")
    found = lab_results(days, forecast, gas, price, inputs(), None if imbalance is None else imbalance["imbalance"])
    result = {"unit": "DKK", "first": days[0]}
    for setup, results in found.items():
        if len(results):
            result[setup] = {"last": results.index[-1], "days": len(results), "rules": {name: {"total": round(float(results[name].sum())), "losing_days": int((results[name] < 0).sum())} for name in results}}
    for name in BOOK:  # these have orders saved before the auction, so those count
        row = summary(daily[name].loc[days])
        result["battery"]["rules"][name] = {key: row[key] for key in ("total", "losing_days")}
    return result


def accounts(price: pd.Series) -> pd.DataFrame:
    """DKK for each day whose prices are out, for every strategy and for the battery that trades."""
    past = json.loads(REPLAY.read_text(encoding="utf-8"))
    daily = pd.DataFrame(past["days"], day_range(past["first"], past["last"]), dtype=float)
    daily[TRADED] = daily[strategy_on(past["last"], changes())]
    files = {file["day"]: file for file in order_files()}
    last = max(files, default=past["last"])
    for day in day_range(FIRST_LIVE, last) if files else []:
        real = price.reindex(day_times(day))
        if real.isna().any():
            break  # its auction has not been held yet
        file = files.get(day)
        power = {**file["orders"], TRADED: file.get("trades", file["orders"][TOGETHER])} if file else {}
        daily.loc[day] = {name: profit(power[name], real) if file else 0.0 for name in daily}
        if file and "reserves" in file:
            daily.loc[day, TRADED] += reserve_pay(day, file["reserves"], read("capacity"))
    return daily


def others(days: list[str], gas: pd.Series, price: pd.Series) -> pd.DataFrame:
    """The rules outside the book, and the five in use if one has been swapped. All their days are worked out afterwards."""
    forecast, known, five = forecasts(), inputs(), rules_on("9999", changes())
    found = lab_results(days, forecast, gas, price, known)["battery"]
    found = found[[name for name in OTHERS if name in found]]
    if five != BOOK:
        found[NOW] = trade(days, forecast, gas, price, changes=[{"first_day": days[0], "strategy": TOGETHER, "rules": five}], inputs=known)[0][TRADED]
    capacity = read("capacity")
    if capacity is not None:
        found[RESERVES] = reserve_results(days, forecast, capacity, price)
    return found


def whole_year(gas: pd.Series, price: pd.Series) -> pd.DataFrame:
    """DKK for each day since START, for every strategy and for the battery that trades. The days before FIRST_DAY are
    worked out in the same way as the ones in replay.json, from forecasts made without later prices."""
    earlier, since = day_range(START, day_before(FIRST_DAY)), accounts(price)
    with ProcessPoolExecutor() as pool:
        first = pool.submit(trade, earlier, forecasts(), gas, price)
        added = [pool.submit(others, days, gas, price) for days in (earlier, list(since.index))]
        before = first.result()[0]
        before[TRADED] = before[strategy_on(START, changes())]
        return pd.concat([before.join(added[0].result()), since.join(added[1].result())])


def with_earlier_days(log: list[dict]) -> list[dict]:
    """The log, with the strategy the days before the live ones are shown with: the last change marked "earlier".

    Those days are worked out afterwards anyway. The live days always count as their saved orders say.
    """
    marked = [change for change in log if change.get("earlier")]
    return [{**marked[-1], "first_day": START}, *log] if marked else log


def board(daily: pd.DataFrame, gas: pd.Series, price: pd.Series) -> dict:
    daily, log = daily.copy(), changes()
    files = {file["day"] for file in order_files()}
    days = list(daily.index)
    marked, log = log, with_earlier_days(log)
    earlier = [day for day in days if day < FIRST_LIVE]
    # The same strategies with a naive forecast, and with one that is always right, on the same days.
    with ProcessPoolExecutor() as pool:
        shown, naive, right = [done.result()[0][TRADED] for done in [pool.submit(trade, span, forecast, gas, price, changes=log, inputs=inputs(), capacity=read("capacity"))
                               for span, forecast in ((earlier, forecasts()), (days, price.shift(1, freq="D")), (days, price))]]
    if log != marked:
        daily.loc[earlier, TRADED] = shown
    live = daily[TRADED][daily.index >= FIRST_LIVE]
    results = {name: {**summary(daily[name]), "last_day": round(float(daily[name].iloc[-1])), "last_week": round(float(daily[name].iloc[-7:].sum()))} for name in daily}
    return {"unit": "DKK", "first": days[0], "last": days[-1], "live_from": FIRST_LIVE, "book": [round(v) for v in daily[TRADED]],
            "naive": [round(v) for v in naive], "traded": results[TRADED], "together": results[TOGETHER], "now": results.get(NOW), "rules": {name: results[name] for name in [*BOOK, *OTHERS, RESERVES] if name in results}, "yesterdays_prices": summary(naive), "perfect_forecast": summary(right),
            "live": {"days": len(live), "without_orders": sum(day not in files for day in live.index), "total": round(float(live.sum()))}, "latest_orders": max(files, default=None)}


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    forecast, gas, price = forecasts(), gas_known(read("gas")["gas"]), read("prices")["DK1"]
    if "replay" in sys.argv:
        if order_files():
            raise SystemExit("Live orders follow from the replay, so it can no longer be changed.")
        write(REPLAY, replay(forecast, gas, price))
    place(clock(), forecast, gas)
    daily = whole_year(gas, price)
    result = board(daily, gas, price)
    write(BOARD, result)
    try:
        write(LAB, lab(day_range(FIRST_DAY, result["last"]), daily, forecast, gas, price))
    except (KeyError, ValueError) as error:  # only a note in the lab, so the orders and accounts go on without it
        print(f"::warning::the lab's results up to now were not updated: {error!r}")
    print(json.dumps({k: v for k, v in result.items() if k not in ("book", "naive")}))


if __name__ == "__main__":
    main()
