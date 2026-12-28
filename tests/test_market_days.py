"""What the market was like each day, and the strategies' results in each kind of market."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from intraday_power_quant.market_days import by_kind, by_month, outage_days, price_days
from intraday_power_quant.outages import DANISH
from intraday_power_quant.paper import NOW, STRATEGIES

PAPER = Path(__file__).resolve().parents[1] / "public" / "data" / "paper"
DAYS = ["2026-11-01", "2026-11-02", "2026-11-03"]


def message(name, published, start, stop, missing=300, kind=1, version=1):
    return {"messageId": name, "version": version, "publicationDate": published, "eventStatus": 1, "messageType": 1, "unavailabilityType": kind,
            "transmissionUnits": [{"name": "DK1→NO2", "timePeriods": [{"eventStart": start, "eventStop": stop, "unavailableCapacity": missing}]}]}


def test_prices_are_described_by_danish_day():
    times = pd.date_range(pd.Timestamp(DAYS[0], tz=DANISH), periods=192, freq="15min").tz_convert("UTC")
    found = price_days(pd.Series([-10.0] * 4 + [50.0] * 91 + [400.0] + [70.0] * 96, times))
    assert list(found.index) == DAYS[:2] and found["negative"].tolist() == [1, 0]
    assert found.loc[DAYS[0], ["swing", "top"]].tolist() == [410, 400] and found.loc[DAYS[1], "price"] == 70


def test_only_unannounced_large_losses_are_failures_and_outages_are_as_known_before_the_auction():
    failure = message("a", "2026-11-02T10:05:00Z", "2026-11-02T10:00:00Z", "2026-11-04T00:00:00Z")
    others = [message("small", "2026-11-01T10:05:00Z", "2026-11-01T10:00:00Z", "2026-11-01T12:00:00Z", missing=40),
              message("planned", "2026-11-01T10:05:00Z", "2026-11-01T10:00:00Z", "2026-11-01T12:00:00Z", kind=2),
              message("announced", "2026-10-20T10:00:00Z", "2026-11-01T10:00:00Z", "2026-11-01T12:00:00Z", missing=0)]
    found = outage_days([failure, message("a", "2026-11-02T18:00:00Z", "2026-11-02T10:00:00Z", "2026-11-04T00:00:00Z", version=2), *others], DAYS)
    assert found["failures"].tolist() == [0, 1, 0]
    assert found.loc["2026-11-02", "out"] == 0 and found.loc["2026-11-03", "out"] == 300  # published at 11:05 Danish time, before the auction for the 3rd


def test_kinds_and_months_add_up():
    days = [f"{day:%Y-%m-%d}" for day in pd.date_range("2026-09-01", periods=50)]
    values = np.arange(50.0)
    market = pd.DataFrame({"price": values, "swing": values, "top": values * 10, "negative": 0.0, "out": values, "failures": 0.0}, days)
    daily = pd.DataFrame({"A": values, "B": -values}, days)
    kinds = {kind["name"]: kind for kind in by_kind(daily, market)}
    assert kinds["Every day"]["days"] == 50 and kinds["High prices"]["days"] == kinds["Low prices"]["days"] == 10 and kinds["High prices"]["recent"] == 7
    assert kinds["High prices"]["profit"] == {"A": round(np.mean(values[40:])), "B": -round(np.mean(values[40:]))}
    assert kinds["Price spikes"]["days"] == 19 and kinds["Sudden failures"]["profit"] == {"A": None, "B": None}
    months = by_month(daily, market)
    assert [m["days"] for m in months] == [30, 20] and sum(m["profit"]["A"] for m in months) == values.sum()


def test_the_published_history_matches_the_paper_trading():
    history, replay = (json.loads((PAPER / f"{name}.json").read_text(encoding="utf-8")) for name in ("history", "replay"))
    days = [f"{day:%Y-%m-%d}" for day in pd.date_range(history["first"], history["last"])]
    start = days.index(replay["first"])
    assert [name for name in history["daily"] if name != NOW] == STRATEGIES
    for name, daily in history["daily"].items():
        assert len(daily) == len(days)
        if name in replay["days"]:
            assert daily[start:start + len(replay["days"][name])] == replay["days"][name]
        assert abs(sum(daily) - sum(month["profit"][name] for month in history["months"])) <= len(days)
