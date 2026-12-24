"""How full the crude oil tanks at Kalundborg refinery are, from the shadows inside them, and the tankers that fill them.

The roof floats on the oil. The tank's wall throws a shadow on it, and the lower the roof, the longer the shadow. Unlike
at Cushing there are no official figures to learn from, so the height is worked out from the sun and the shadow alone.
"""
from __future__ import annotations

import csv
from datetime import date

import numpy as np
import pandas as pd
from scipy import ndimage

PIXEL_M, FINE = 10, 5  # each pixel is split in 5 by 5 to draw the edge of a shadow
WALL_M = 20  # assumed height of the tanks; it moves the level up or down but not the changes
DEPTHS = np.arange(0, 24, 0.5)
LOWEST_SUN = 28  # degrees; below this the shadow covers most of the roof
UNCLEAR, UNLIKE = 0.3, 0.5  # share of the picture the drawn shadow does not explain: for the whole site, for one tank
LARGE_TANKER, LOADED = 225, 11.5  # metres long, metres deep
JETTY = (55.66, 55.675, 11.094, 11.105)  # south, north, west, east


def _circle(x: float, y: float, radius: float, left: int, top: int, size: int) -> np.ndarray:
    grid = (np.arange(size * FINE) + 0.5) / FINE
    across, down = np.meshgrid(grid + left, grid + top)
    return np.hypot(across - x, down - y) <= radius


def _seen(shape: np.ndarray, size: int) -> np.ndarray:
    """As the satellite sees it: blurred over about a pixel."""
    return ndimage.gaussian_filter(shape.astype(float), 0.75 * FINE).reshape(size, FINE, size, FINE).mean((1, 3))


def roof_depth(image: np.ndarray, tank: tuple[float, float, float], elevation: float, azimuth: float) -> tuple[float, float]:
    """Metres from the top of the wall down to the roof, and how much of the picture that leaves unexplained.

    ``tank`` is the centre (column, row) and radius in pixels. North is up.
    """
    x, y, radius = tank
    left, top, size = int(x) - 8, int(y) - 8, 17
    picture = image[top:top + size, left:left + size]
    down, across = np.mgrid[top:top + size, left:left + size] + 0.5
    inside = np.hypot(across - x, down - y) < radius * 0.95
    values = picture[inside]
    step = 1 / np.tan(np.radians(elevation)) / PIXEL_M
    east, north = np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth))
    whole, best = _circle(x, y, radius, left, top, size), (np.inf, np.nan)
    for depth in DEPTHS:
        lit = whole & _circle(x - east * depth * step, y + north * depth * step, radius, left, top, size)
        drawn = np.column_stack([_seen(lit, size)[inside], np.ones(len(values))])
        light = np.linalg.lstsq(drawn, values, rcond=None)[0]
        if light[0] > 200:  # the lit part must be the bright part
            best = min(best, (float(((drawn @ light - values) ** 2).sum()), float(depth)))
    return best[1], best[0] / float(((values - values.mean()) ** 2).sum())


def stock(depths: np.ndarray, unexplained: np.ndarray, radii: np.ndarray) -> float | None:
    """Thousand cubic metres in all tanks. Tanks that could not be read count as the average of the others."""
    if np.nanmedian(unexplained) >= UNCLEAR:
        return None
    area = np.pi * (np.asarray(radii) * PIXEL_M) ** 2
    read = np.isfinite(depths) & (unexplained < UNLIKE)
    if read.sum() < len(area) - 1:
        return None
    full = WALL_M - np.minimum(depths[read], WALL_M)
    return float((full * area[read]).sum() * area.sum() / area[read].sum() / 1000)


def tankers_at_jetty(rows: list[str]) -> list[dict]:
    """Large loaded tankers lying at the refinery's crude jetty in the first minutes of a day's position file."""
    ships: dict[str, dict] = {}
    for row in csv.reader(rows):
        if len(row) < 20 or row[1] != "Class A":
            continue
        try:
            lat, lon, speed = float(row[3]), float(row[4]), float(row[7] or 0)
        except ValueError:
            continue
        if not (JETTY[0] < lat < JETTY[1] and JETTY[2] < lon < JETTY[3] and speed < 1):
            continue
        ship = ships.setdefault(row[2], {"ship": row[2]})
        if row[12]:
            ship["name"] = row[12].title()
        for name, column in (("length", 16), ("draught", 18)):
            if row[column]:
                ship[name] = float(row[column])
        ship["tanker"] = ship.get("tanker") or row[13] == "Tanker"
    return [ship for ship in ships.values() if ship.pop("tanker") and ship.get("length", 0) >= LARGE_TANKER and ship.get("draught")]


def visits(days: dict[str, list[dict]]) -> list[dict]:
    """Loaded tankers that lay there at midnight. Nights at most four days apart are one visit."""
    found: list[dict] = []
    for day in sorted(days):
        for ship in days[day]:
            same = next((v for v in reversed(found) if v["ship"] == ship["ship"] and (date.fromisoformat(day) - date.fromisoformat(v["last"])).days <= 4), None)
            if same:
                same["last"], same["draught"] = day, max(same["draught"], ship["draught"])
            else:
                found.append({"ship": ship["ship"], "name": ship.get("name", ""), "first": day, "last": day, "length": ship["length"], "draught": ship["draught"]})
    return [visit for visit in found if visit["draught"] >= LOADED]


def cargo(length: float, draught: float) -> float:
    """Roughly how much crude, in thousand cubic metres: a hull's displacement less the empty ship, and some spare."""
    return length * 44 * 0.82 * (draught - 3.3) / 0.86 * 0.88 / 1000


def changes(stocks: pd.Series, arrivals: list[dict], longest: int = 14) -> pd.DataFrame:
    """Between each two photos at most two weeks apart: how the stock changed and how many tankers had been in."""
    ends = pd.to_datetime([visit["last"] for visit in arrivals])
    carried = np.array([cargo(visit["length"], visit["draught"]) for visit in arrivals])
    rows = []
    for (start, before), (end, after) in zip(stocks.items(), stocks.iloc[1:].items()):
        between = np.asarray((ends >= start) & (ends < end))
        if (end - start).days <= longest:
            rows.append(((end - start).days, after - before, int(between.sum()), float(carried[between].sum())))
    return pd.DataFrame(rows, columns=["days", "change", "tankers", "carried"])
