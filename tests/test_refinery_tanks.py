import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ndimage = pytest.importorskip("scipy.ndimage")
from intraday_power_quant.refinery_tanks import changes, roof_depth, stock, tankers_at_jetty, visits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TANK = (20.3, 20.1, 3.4)


def _tank(depth: float, elevation: float, azimuth: float) -> np.ndarray:
    """A tank of 68 metres seen from above, drawn finely, blurred as in a satellite's camera and averaged to 10 metre pixels."""
    grid = (np.arange(400) + 0.5) / 10
    x, y = np.meshgrid(grid, grid)
    away = depth / np.tan(np.radians(elevation)) / 10
    inside = np.hypot(x - TANK[0], y - TANK[1]) < TANK[2]
    lit = inside & (np.hypot(x - TANK[0] + away * np.sin(np.radians(azimuth)), y - TANK[1] - away * np.cos(np.radians(azimuth))) < TANK[2])
    fine = np.where(lit, 6000.0, np.where(inside, 1200.0, 2000.0))
    return ndimage.gaussian_filter(fine, 7.5).reshape(40, 10, 40, 10).mean((1, 3))


@pytest.mark.parametrize("elevation, azimuth", [(35, 170), (57, 160)])
def test_the_depth_of_the_roof_is_read_from_the_shadow(elevation, azimuth):
    found = [roof_depth(_tank(depth, elevation, azimuth), TANK, elevation, azimuth)[0] for depth in (4, 9, 14)]
    assert found == pytest.approx([4, 9, 14], abs=3) and found == sorted(found)


def test_the_stock_fills_in_one_unread_tank_and_refuses_an_unclear_photo():
    radii = np.array([3.0, 3.0, 3.0])
    clear = np.array([0.1, 0.1, 0.1])
    whole = stock(np.array([10.0, 10.0, 10.0]), clear, radii)
    assert whole == pytest.approx(3 * np.pi * 900 * 10 / 1000)
    assert stock(np.array([10.0, np.nan, 10.0]), clear, radii) == pytest.approx(whole)
    assert stock(np.array([10.0, np.nan, np.nan]), clear, radii) is None
    assert stock(np.array([10.0, 10.0, 10.0]), np.array([0.4, 0.4, 0.4]), radii) is None


def _row(ship, lat, lon, speed, kind, length, draught, name="A SHIP"):
    return f"25/06/2026 00:00:01,Class A,{ship},{lat},{lon},Moored,0,{speed},0,0,1,X,{name},{kind},,44,{length},GPS,{draught},DKKAL,,AIS,,,,"


def test_only_large_tankers_lying_at_the_jetty_count():
    rows = [_row(1, 55.667, 11.098, 0.0, "Tanker", 250, 13.5), _row(2, 55.667, 11.098, 9.0, "Tanker", 250, 13.5), _row(3, 55.667, 11.098, 0.0, "Tanker", 120, 7),
            _row(4, 55.667, 11.098, 0.0, "Cargo", 250, 13), _row(5, 55.65, 11.3, 0.0, "Tanker", 250, 13)]
    assert tankers_at_jetty(rows) == [{"ship": "1", "name": "A Ship", "length": 250.0, "draught": 13.5}]


def test_nights_in_a_row_are_one_visit_and_empty_ships_are_left_out():
    def ship(number, draught):
        return {"ship": number, "name": number, "length": 250.0, "draught": draught}
    found = visits({"2026-01-01": [ship("a", 13.0)], "2026-01-02": [ship("a", 8.0), ship("b", 9.0)], "2026-02-01": [ship("a", 13.0)]})
    assert [(visit["ship"], visit["first"], visit["last"]) for visit in found] == [("a", "2026-01-01", "2026-01-02"), ("a", "2026-02-01", "2026-02-01")]


def test_changes_count_the_tankers_between_two_photos():
    stocks = pd.Series([100.0, 180.0, 150.0, 90.0], pd.to_datetime(["2026-01-01", "2026-01-06", "2026-01-10", "2026-03-01"]))
    found = changes(stocks, [{"last": "2026-01-03", "length": 250, "draught": 13.0}])
    assert found["tankers"].tolist() == [1, 0] and found["change"].tolist() == [80, -30]


def test_published_refinery_data_is_complete():
    data = json.loads((ROOT / "public" / "data" / "kalundborg.json").read_text(encoding="utf-8"))
    days = [day for day, _ in data["stock"]]
    assert days == sorted(set(days)) and len(days) > 60 and all(0 <= value <= 400 for _, value in data["stock"])
    nights = pd.to_datetime(list(data["nights"]))
    assert (nights[1:] - nights[:-1] == pd.Timedelta(days=1)).all()
    assert len(data["tankers"]) > 50 and data["test"]["by_tankers"][0]["change"] < data["test"]["by_tankers"][1]["change"]
