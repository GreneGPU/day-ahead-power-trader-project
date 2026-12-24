"""Ships in satellite photos, matched with the position signals (AIS) of the same minute.

A ship in the photo without a signal is traced by looking at every ship that was heard both before and after: which of
them, sailing straight on at the speed it reported, would have been at that spot when the photo was taken?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

BLOCK = 10  # pixels: the water around a ship is judged in blocks of 100 metres
BRIGHTER = 400  # than the water around it, in the image's own units (10,000 is a perfect white)
KNOT = 1.852  # km/h
SPEED_OFF = 2.0  # knots between the speed needed and the speed reported
LENGTH_OFF = 45.0  # metres between the photo and the signal; a wake makes a ship look longer


def _large(blocks: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(blocks, BLOCK, 0), BLOCK, 1)


def find_ships(image: np.ndarray, smallest: int = 8) -> pd.DataFrame:
    """Bright objects on open water in a near-infrared image with 10 m pixels, where water is almost black."""
    size = image.shape[0] // BLOCK
    image = image[:size * BLOCK, :size * BLOCK].astype(np.int32)
    blocks = np.median(image.reshape(size, BLOCK, size, BLOCK).swapaxes(1, 2).reshape(size, size, -1), axis=2)
    around = ndimage.median_filter(blocks, 9)
    if not (blocks > 0).any():
        return pd.DataFrame(columns=["row", "column", "length", "width"])
    dry, _ = ndimage.label(blocks > np.percentile(blocks[blocks > 0], 1) + 700)
    land = (np.bincount(dry.ravel())[dry] > 60) & (dry > 0)
    shore = ndimage.binary_dilation(land, iterations=4) | ndimage.binary_dilation(blocks == 0, iterations=3)
    cloudy = ndimage.uniform_filter((blocks - around > 60).astype(float), 9)  # share of the nearest 900 metres
    extra = image - _large(around)
    objects, _ = ndimage.label((extra > BRIGHTER) & ~_large(shore), np.ones((3, 3)))
    found = []
    for number, place in enumerate(ndimage.find_objects(objects), 1):
        own = objects[place] == number
        if not smallest <= own.sum() <= 600:
            continue
        light = np.where(own, extra[place], 0)
        row, column = np.nonzero(light > max(BRIGHTER, 0.35 * light.max()))  # the hull without the fainter wake
        if len(row) < 4:
            continue
        middle = np.array([column.mean(), row.mean()])
        points = np.column_stack([column, row]) - middle
        along = points @ np.linalg.eigh(np.cov(points.T))[1][:, 1]
        length = np.ptp(along) + 1
        at = place[0].start + middle[1], place[1].start + middle[0]
        if cloudy[min(int(at[0] / BLOCK), size - 1), min(int(at[1] / BLOCK), size - 1)] <= 0.12:
            found.append((at[0], at[1], 10 * length, 10 * len(row) / length))
    return pd.DataFrame(found, columns=["row", "column", "length", "width"])


def distance(lat: float, lon: float, lats: pd.Series, lons: pd.Series) -> pd.Series:
    """Kilometres along the surface."""
    a, b = np.radians(lat), np.radians(lats)
    half = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(lons - lon) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(half))


def before_and_after(signals: pd.DataFrame, when: pd.Timestamp, silent: tuple[int, int] = (0, 0)) -> pd.DataFrame:
    """Each ship's last signal before a moment and its first one after, ignoring ``silent`` seconds on either side."""
    seconds = (signals["t"] - when).dt.total_seconds()
    signals = signals.assign(seconds=seconds).sort_values("seconds")
    last = signals[signals["seconds"] <= -silent[0]].groupby("mmsi").last()
    first = signals[signals["seconds"] > silent[1]].groupby("mmsi").first()
    return last.add_suffix("_before").join(first.add_suffix("_after"), how="inner")


def trace(ends: pd.DataFrame, lengths: pd.Series, lat: float, lon: float, length: float) -> pd.DataFrame:
    """The ships that could be the one in the photo, best first, with the speed each would have needed."""
    needed = {side: distance(lat, lon, ends[f"lat_{side}"], ends[f"lon_{side}"]) / (ends[f"seconds_{side}"].abs() / 3600) / KNOT
              for side in ("before", "after")}
    off = {side: (needed[side] - ends[f"sog_{side}"]).abs() for side in needed}
    possible = (ends["sog_before"] > 5) & (off["before"] < SPEED_OFF) & (off["after"] < SPEED_OFF)
    possible &= (lengths.reindex(ends.index) - length).abs() < LENGTH_OFF
    found = pd.DataFrame({"before": needed["before"], "after": needed["after"], "off": off["before"] + off["after"]})
    return found[possible].sort_values("off")
