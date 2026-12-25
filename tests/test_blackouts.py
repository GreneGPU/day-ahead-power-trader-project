import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from intraday_power_quant.blackouts import (
    balancing_after, blackout_cost, border, cable_step, capacity_changes, failures, furthest, price_per_gigawatt)

ROOT = Path(__file__).resolve().parents[1]
FAILED = pd.Timestamp("2026-01-10 12:00")


def readings(area: str = "DK1") -> pd.DataFrame:
    times = pd.date_range("2026-01-10 00:00", "2026-01-11 00:00", freq="5min")
    table = pd.DataFrame({"Minutes5UTC": times, "PriceArea": area, "ProductionGe100MW": 500.0})
    for name in ("Norway", "Sweden", "Netherlands", "GreatBritain", "GreatBelt", "Germany"):
        table[f"Exchange{name}"] = 100.0
    table["ExchangeNorway"] = np.where(times < FAILED, 1600.0, 900.0)
    table["ExchangeGreatBritain"] = np.where(times < FAILED, -1000.0, 0.0)
    return table


def message(**changes) -> dict:
    return {"id": "a", "version": 1, "published": FAILED + pd.Timedelta(minutes=20), "unplanned": True, "cable": True, "name": "NO2 → DK1", "area": "NO2",
            "to": "DK1", "fuel": None, "missing": 700.0, "start": FAILED, "reason": "Trip", **changes}


def test_a_failure_is_found_once_with_its_direction():
    messages = pd.DataFrame([message(), message(id="b", area="DK1", to="NO2"), message(id="c", area="DK1", to="GB")])
    found = failures(messages, readings()).set_index("unit")
    assert found["lost"].to_dict() == {"Norway": 700, "GreatBritain": -1000}  # power lost, and a way out lost


@pytest.mark.parametrize("changes", [{"unplanned": False}, {"published": FAILED - pd.Timedelta(hours=3)}, {"start": FAILED - pd.Timedelta(hours=4)}])
def test_planned_announced_or_invisible_outages_do_not_count(changes):
    assert failures(pd.DataFrame([message(**changes)]), readings()).empty


def test_a_slow_change_or_a_turn_is_not_a_failure():
    times = pd.date_range("2026-01-10 09:00", periods=72, freq="5min")
    assert cable_step(pd.Series(np.linspace(1500, 0, 72), times), FAILED) is None
    assert cable_step(pd.Series(np.where(times < FAILED, 700.0, -700.0), times), FAILED) is None


def test_borders():
    assert border("NO2", "DK1") == ("DK1", "Norway") and border("DK2", "DE-LU") == ("DK2", "Germany")
    assert border("DK1", "DE-LU") is None and border("SE4", "DK2") is None and border("NO1", "SE3") is None


def test_balancing_price_is_measured_against_the_auction():
    times = pd.date_range("2026-01-10 08:00", periods=48, freq="15min")
    during = (times >= FAILED) & (times < FAILED + pd.Timedelta(hours=2))
    prices = pd.DataFrame({"TimeUTC": times, "PriceArea": "DK1", "SpotPriceEUR": 100.0, "ImbalancePriceEUR": np.where(during, 400.0, 100.0)})
    found = balancing_after(pd.DataFrame({"area": ["DK1"], "time": [FAILED + pd.Timedelta(minutes=5)]}), prices).iloc[0]
    assert (found["hour_before"], found["first_two"], found["h1"], found["h2"]) == (0, 300, 300, 0)


def test_price_effect_has_the_right_signs_and_size():
    rng, hours = np.random.default_rng(0), pd.date_range("2026-01-01", periods=24 * 200, freq="h")
    walk = lambda scale: pd.Series(rng.normal(0, scale, len(hours)), hours)  # noqa: E731
    prices = pd.DataFrame({name: 100 + walk(5) for name in ("DE", "NO2", "SE3", "SE4", "DK2")})
    own = pd.DataFrame({"wind_and_sun": 2000 + walk(500), "demand": 3000 + walk(100)})
    other = pd.DataFrame({"wind_and_sun": 1000 + walk(200), "demand": 2000 + walk(100)})
    way_in, way_out = 1600 - 800 * (walk(1) > 1), 1600 - 800 * (walk(1) > 1)
    gap = pd.Series(np.where(rng.random(len(hours)) > .5, 20.0, -20.0), hours)
    prices["DK1"] = prices["NO2"] + gap  # the direction of the flow is known from the day before
    changes = capacity_changes("DK1", prices, {"NO2": (way_in, way_out)})
    effect = -10 * own["wind_and_sun"].diff(24) / 1000 - 8 * changes["way_in"] + 6 * changes["way_out"]
    level = pd.Series(np.zeros(len(hours)), hours)
    for n in range(24, len(hours)):
        level.iloc[n] = level.iloc[n - 24] + effect.iloc[n]
    prices["DK1"] = 100 + level + walk(.1)
    found = price_per_gigawatt("DK1", prices, own, other, changes)
    assert found["plant"]["middle"] == pytest.approx(10, abs=.3) and found["cable_in"]["middle"] == pytest.approx(8, abs=.3)
    assert found["cable_out"]["middle"] == pytest.approx(-6, abs=.3)
    assert found["plant"]["range"][0] <= found["plant"]["middle"] <= found["plant"]["range"][1]


def limits(rows: list[tuple[dict, float]]) -> pd.DataFrame:
    hubs = ["DK1", "DK1_SK", "DK1_KS", "DK1_SB", "DK2", "DK2_SB", "NO2", "NO2_SK", "SE3", "SE3_KS", "SE3_FS", "FI_FS", "SE3_SWL", "SE4_SWL"]
    return pd.DataFrame([{"ram": ram, **{f"ptdf_{h}": use.get(h, 0.0) for h in hubs}} for use, ram in rows])


def test_losing_a_cable_can_cost_less_than_its_size():
    pytest.importorskip("scipy")
    sides = [({hub: sign}, 1000.0) for hub in ("DK1_SK", "DK1_KS", "DK1_SB", "SE3_FS", "SE3_SWL") for sign in (1, -1)]
    assert furthest(limits(sides), "DK1") == pytest.approx((3000, 3000))
    assert furthest(limits(sides), "DK1", ("DK1_SK",)) == pytest.approx((2000, 2000))
    shared = limits([*sides, ({"DK1": -1}, 2400.0)])  # a line inside the area that all import has to pass
    assert furthest(shared, "DK1")[0] == pytest.approx(2400)
    assert furthest(shared, "DK1", ("DK1_SK",))[0] == pytest.approx(2000)


def test_blackout_cost():
    assert blackout_cost(1000, 2, 174) == 348e6


def test_published_numbers_hang_together():
    data = json.loads((ROOT / "public" / "data" / "blackouts.json").read_text(encoding="utf-8"))
    day, market = data["same_day"], data["flow_based"]
    assert day["short"]["count"] + day["long"]["count"] == len(day["events"])
    assert day["per_mw_range"][0] < day["per_mw"] < day["per_mw_range"][1]
    assert day["short"]["largest_mw"] == max(event["lost"] for event in day["events"])
    assert market["largest_miss_mw"] < 2  # the calculation still agrees with JAO's own
    assert len(market["left"]) == 64 and all(len(row) == 4 for row in market["left"].values())
    assert all(left <= whole + 1 for row in market["left"].values() for left, whole in zip(row, market["left"]["0"]))
    for area in ("DK1", "DK2"):
        assert data["days_after"][area]["plant"]["middle"] > 0 > data["days_after"][area]["cable_out"]["middle"]
    for moment in data["situations"].values():
        assert abs(moment["DK1"]["cables"]["GreatBelt"] + moment["DK2"]["cables"]["GreatBelt"]) < 20
