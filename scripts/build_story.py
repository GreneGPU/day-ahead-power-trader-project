"""Data for the front page's map and its picture of one day, from data to range.

    python scripts/build_story.py            # fetch outlines and wind turbines once, then build
    python scripts/build_story.py --offline  # rebuild from what was fetched before

Outlines and turbine positions come from OpenStreetMap (ODbL); the day comes from the saved forecasts.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
CACHE = ROOT / "data" / "map"
REGIONS = ("Nordjylland", "Midtjylland", "Syddanmark")  # together they are the DK1 price area
STEP_LON, STEP_LAT = 0.088, 0.049  # about 5.4 km both ways


def fetch() -> None:
    def read(url: str, form: dict | None = None) -> bytes:
        data = urlencode(form).encode() if form else None
        with urlopen(Request(url, data=data, headers={"User-Agent": "power-map-research"}), timeout=90) as response:  # noqa: S310
            return response.read()

    CACHE.mkdir(parents=True, exist_ok=True)
    for name in REGIONS:
        query = urlencode({"q": f"Region {name}", "format": "jsonv2", "polygon_geojson": 1, "polygon_threshold": 0.004,
                           "limit": 1, "countrycodes": "dk"})
        (CACHE / f"n_{name}.json").write_bytes(read(f"https://nominatim.openstreetmap.org/search?{query}"))
        time.sleep(1.5)  # the service asks for at most one request a second
    query = '[out:json][timeout:70];node["generator:source"="wind"](54.7,7.0,57.9,11.4);out skel;'
    found = json.loads(read("https://overpass-api.de/api/interpreter", {"data": query}))["elements"]
    (CACHE / "turbines.json").write_text(json.dumps([[round(n["lat"], 4), round(n["lon"], 4)] for n in found]), encoding="utf-8")


def inside(polygons: list, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    result = np.zeros(lon.shape, dtype=bool)
    for polygon in polygons:
        within = np.zeros(lon.shape, dtype=bool)
        for ring in polygon:
            points = np.array(ring)
            for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
                if y1 != y2:
                    within ^= ((y1 > lat) != (y2 > lat)) & (lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1)
        result |= within
    return result


def build_map() -> dict:
    polygons = []
    for name in REGIONS:
        shape = json.loads((CACHE / f"n_{name}.json").read_text(encoding="utf-8"))[0]["geojson"]
        polygons += shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
    turbines = np.array(json.loads((CACHE / "turbines.json").read_text(encoding="utf-8")))
    lat, lon = turbines.T
    on_land = inside(polygons, lon, lat)
    # Danish waters west of the Great Belt; German farms lie south of this and Zealand's to the east.
    at_sea = ~on_land & (lat >= 55.3) & ~((lon > 10.9) & (lat < 55.95))
    turbines = turbines[on_land | at_sea]
    lons, lats = np.arange(7.4, 11.4, STEP_LON), np.arange(57.85, 54.65, -STEP_LAT)
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    land = inside(polygons, grid_lon, grid_lat)
    count = np.zeros(land.shape, dtype=int)
    rows = np.rint((lats[0] - turbines[:, 0]) / STEP_LAT).astype(int)
    cols = np.rint((turbines[:, 1] - lons[0]) / STEP_LON).astype(int)
    keep = (rows >= 0) & (rows < len(lats)) & (cols >= 0) & (cols < len(lons))
    np.add.at(count, (rows[keep], cols[keep]), 1)
    shown = land | (count > 0)
    return {"turbines": int(len(turbines)), "at_sea": int(at_sea.sum()),
            "dots": [[round(float(grid_lon[r, c]), 3), round(float(grid_lat[r, c]), 3), int(count[r, c])]
                     for r, c in zip(*np.nonzero(shown))]}


def weather_points() -> list:
    """The places whose weather forecasts the wind and sun models read."""
    from scripts.collect_stages import PLACES

    return [[lon, lat] for lat, lon in PLACES.values()]


def build_day() -> dict:
    """The forecast day whose average miss is closest to the usual one, so the picture is neither lucky nor unlucky."""
    from api.index import _complete_dates, _load_deployment_results

    history = _load_deployment_results()[0]
    local = history["HourUTC"].dt.tz_convert("Europe/Copenhagen")
    history = history.assign(day=local.dt.date, slot=local.dt.hour * 4 + local.dt.minute // 15)
    ranged = history[history["Range_P50"].notna() & history["day"].isin(_complete_dates(history))]
    miss = (ranged["Actual_Price_EUR"] - ranged["Prediction_EUR"]).abs()
    by_day = miss.groupby(ranged["day"]).mean()
    day = (by_day - miss.mean()).abs().idxmin()
    rows = history[history["day"] == day]
    earlier = history[(history["day"] < day) & (history["day"] >= day - pd.Timedelta(days=21))]
    habit = earlier.groupby("slot")["Actual_Price_EUR"].mean().reindex(rows["slot"]).to_numpy()
    numbers = {"wind": rows["Wind_Total_DayAhead_MW"], "solar": rows["Solar_DayAhead_MW"],
               "habit": habit, "forecast": rows["Prediction_EUR"], "low": rows["Range_P10"], "high": rows["Range_P90"],
               "actual": rows["Actual_Price_EUR"]}
    return {"day": str(day), "miss": round(float(by_day[day]), 1), "usual_miss": round(float(miss.mean()), 1),
            **{name: [round(float(v), 1) for v in values] for name, values in numbers.items()}}


if __name__ == "__main__":
    if "--offline" not in sys.argv:
        fetch()
    story = {"map": {**build_map(), "weather": weather_points()}, "day": build_day()}
    path = ROOT / "public" / "data" / "story.json"
    path.write_text(json.dumps(story, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(len(story["map"]["dots"]), "dots", story["map"]["turbines"], "turbines", story["map"]["at_sea"], "at sea",
          {k: story["day"][k] for k in ("day", "miss", "usual_miss")}, path.stat().st_size, "bytes")
