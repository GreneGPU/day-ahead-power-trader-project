import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
from intraday_power_quant.ships_from_space import before_and_after, find_ships, trace  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOON = pd.Timestamp("2026-06-01 12:00")


def _sea() -> np.ndarray:
    image = np.full((1000, 1000), 200, dtype=np.uint16)
    image[:, :200] = 3000  # land
    image[500:503, 600:620] = 2500  # a ship 200 metres long
    image[500:503, 215:235] = 2500  # another, less than 500 metres from the coast
    return image


def test_a_ship_on_open_water_is_found_and_measured():
    ships = find_ships(_sea())
    assert len(ships) == 1
    assert ships["length"][0] == pytest.approx(200, abs=10) and ships["width"][0] == pytest.approx(30, abs=5)
    assert (ships["row"][0], ships["column"][0]) == pytest.approx((501, 609.5))


def test_nothing_is_reported_among_clouds():
    image = _sea()
    for row in range(400, 640, 40):
        for column in range(480, 760, 40):
            image[row:row + 20, column:column + 20] = 1100
    image[500:503, 600:620] = 2500
    assert not ((ships := find_ships(image))["row"].between(440, 580) & ships["column"].between(520, 700)).any()


def _sailing(ship: int, lat: float, knots: float, quiet: range = range(0)) -> list[tuple]:
    """North from ``lat`` for two hours, one signal a minute."""
    return [(ship, NOON + pd.Timedelta(minutes=m), lat + knots * 1.852 / 111.2 * m / 60, 11.0, knots) for m in range(-60, 61) if m not in quiet]


def test_the_ship_that_was_silent_there_is_named():
    signals = pd.DataFrame(_sailing(1, 55.0, 12, range(-10, 25)) + _sailing(2, 55.2, 12, range(-10, 25)) + _sailing(3, 55.0, 12, range(-10, 25)),
                           columns=["mmsi", "t", "lat", "lon", "sog"])
    found = trace(before_and_after(signals, NOON), pd.Series({1: 250.0, 2: 250.0, 3: 90.0}), 55.0, 11.0, 245)
    assert list(found.index) == [1]  # the second is elsewhere and the third is too small
    assert found.loc[1, ["before", "after"]].tolist() == pytest.approx([12, 12], abs=0.1)


def test_hiding_signals_removes_exactly_those():
    ends = before_and_after(pd.DataFrame(_sailing(1, 55.0, 12), columns=["mmsi", "t", "lat", "lon", "sog"]), NOON, (600, 1450))
    assert ends.loc[1, ["seconds_before", "seconds_after"]].tolist() == [-600, 1500]


def test_published_trace_is_consistent():
    data = json.loads((ROOT / "public" / "data" / "ship-trace.json").read_text(encoding="utf-8"))
    assert data["last"] < data["photo"] < data["next"] and data["candidates"] >= 1
    assert all(abs(needed - reported) < 2 for needed, reported in zip(data["needed"], data["reported"]))
    test = data["test"]
    assert test["right"] + test["wrong"] + test["none"] == test["ships"] > 100 and test["right"] > 20 * test["wrong"]
    assert data["inbound"]["day"] < data["day"] and data["inbound"]["draught"] < data["draught"]
    assert not [at for at, *_ in data["route"] if data["last"] < at < data["next"]]
