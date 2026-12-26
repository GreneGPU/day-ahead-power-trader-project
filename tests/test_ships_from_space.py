import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from intraday_power_quant.ships_from_space import find_ships  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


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


def test_published_map_and_photo_exist():
    data = json.loads((ROOT / "public" / "data" / "hormuz-tanker.json").read_text(encoding="utf-8"))
    west, south, east, north = data["box"]
    assert len(data["land"]) > 500 and all(west <= lon <= east and south <= lat <= north for lon, lat in data["land"])
    assert (ROOT / "public" / "data" / "gulf-tankers.webp").stat().st_size > 50_000
