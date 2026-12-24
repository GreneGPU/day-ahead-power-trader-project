"""Data for the Danish refinery on the oil page (public/oil.html): its tanks from space, and the tankers that call there.

    python scripts/build_kalundborg.py        # the daily job: add new photos and days, never change old ones
    python scripts/build_kalundborg.py --all  # read every photo and day since 27 February 2025 again

Needs rasterio and scipy. Free sources, no keys: Sentinel-2 images (Element 84's copy on AWS) and the ship positions
the Danish Maritime Authority publishes. Only the first minutes of each day are read: 8 MB instead of 700.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
import json
import os
from pathlib import Path
import re
import struct
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zlib

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intraday_power_quant.refinery_tanks import LOWEST_SUN, cargo, changes, roof_depth, stock, tankers_at_jetty, visits  # noqa: E402

FILE = ROOT / "public" / "data" / "kalundborg.json"
IMAGES = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
TILE = "sentinel-s2-l2a-cogs/32/U/PG"
SIGNALS = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk"
FIRST_DAY = date(2025, 2, 27)  # the oldest day the Maritime Authority keeps online
SITE = (631240, 6168600, 632840, 6170200)  # metres, UTM zone 32: the refinery
# Column, row and radius of the crude tanks in 10 m pixels of that square, fitted to the photos with the highest sun.
TANKS = [(39.1, 19.4, 2.6), (67.3, 19.8, 3.4), (81.7, 19.3, 3.8), (38.8, 32.3, 2.8), (52.5, 32.2, 2.8), (35.1, 41.7, 2.8), (35.9, 51.4, 2.6)]
FIELDS_BLUE = 926  # fields beside the refinery look brighter than this in blue only through haze
os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")


def _read(url: str, first_bytes: int | None = None) -> bytes:
    request = Request(url, headers={"Range": f"bytes=0-{first_bytes}"} if first_bytes else {})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=90) as response:  # noqa: S310
                return response.read()
        except OSError as error:
            if attempt == 3 or (isinstance(error, HTTPError) and error.code in (403, 404)):
                raise
            time.sleep(3 * (attempt + 1))
    raise AssertionError


def scenes(month: date) -> list[str]:
    listing = _read(f"{IMAGES}/?list-type=2&prefix={TILE}/{month.year}/{month.month}/&delimiter=/").decode()
    return re.findall(r"<Prefix>([^<]*L2A)/</Prefix>", listing)


def photo(scene: str) -> tuple[str, float | None] | None:
    """When a photo was taken and the stock in it, or no stock when cloud, haze or a low sun hide the shadows."""
    try:
        info = json.loads(_read(f"{IMAGES}/{scene}/{scene.split('/')[-1]}.json"))["properties"]
    except (HTTPError, ValueError):
        return None  # still being written
    taken, elevation, azimuth = info["datetime"][:19], info.get("view:sun_elevation"), info.get("view:sun_azimuth")
    if elevation is None or elevation <= LOWEST_SUN:
        return taken, None

    def part(band: str) -> np.ndarray:
        with rasterio.open(f"{IMAGES}/{scene}/{band}.tif") as source:
            return source.read(1, window=from_bounds(*SITE, source.transform)).astype(float)
    kinds = part("SCL")
    if kinds.size == 0 or (kinds == 0).mean() > 0.02 or np.isin(kinds, [3, 8, 9, 10, 11]).mean() > 0.12:
        return taken, None
    colours = np.array([part(band) for band in ("B02", "B03", "B04")])
    if colours[0, 60:, :30].mean() >= FIELDS_BLUE:
        return taken, None
    image = colours.mean(axis=0)
    read = np.array([roof_depth(image, tank, elevation, azimuth) for tank in TANKS])
    return taken, stock(read[:, 0], read[:, 1], np.array([tank[2] for tank in TANKS]))


def first_rows(day: date) -> list[str]:
    """The ship positions of the first minutes of a day. The file is sorted by time, so its start is enough."""
    start = _read(f"{SIGNALS}/aisdk-{day}.zip", 8_000_000)
    name, extra = struct.unpack("<HH", start[26:30])
    return zlib.decompressobj(-15).decompress(start[30 + name + extra:]).decode("utf-8", "replace").split("\n")[1:-1]


def night(day: date) -> list[dict] | None:
    """Large tankers at the crude jetty just after midnight, or nothing when the day is not published yet."""
    try:
        rows = first_rows(day)
    except HTTPError as error:
        if error.code in (403, 404):
            return None
        raise
    # Splitting all 300,000 rows into columns is slow, so only those at the jetty's latitude are.
    return tankers_at_jetty([row for row in rows if ",55.66" in row or ",55.67" in row])


def test(stocks: pd.Series, arrivals: list[dict], nights: int) -> dict:
    """Do the tanks fill when a tanker has been in? Against what it carried, less the refinery's average use."""
    pairs = changes(stocks, arrivals)
    use = sum(cargo(visit["length"], visit["draught"]) for visit in arrivals) / nights
    expected = (pairs["carried"] - use * pairs["days"]).to_numpy()
    change, rng = pairs["change"].to_numpy(), np.random.default_rng(0)
    link = float(np.corrcoef(change, expected)[0, 1])
    luck = np.mean([abs(np.corrcoef(rng.permutation(change), expected)[0, 1]) >= abs(link) for _ in range(10000)])
    groups = pairs.assign(tankers=pairs["tankers"].clip(upper=2)).groupby("tankers")["change"].agg(["mean", "count"])
    return {"pairs": len(pairs), "link": round(link, 2), "luck": round(float(luck), 4),
            "by_tankers": [{"tankers": int(number), "change": round(row["mean"], 1), "pairs": int(row["count"])} for number, row in groups.iterrows()]}


def update(everything: bool) -> dict:
    saved = {"photos": {}, "nights": {}} if everything or not FILE.exists() else json.loads(FILE.read_text(encoding="utf-8"))
    photos, nights, today = saved["photos"], saved["nights"], date.today()
    months = pd.period_range(FIRST_DAY if everything else today - timedelta(days=20), today, freq="M")
    names = [name for month in months for name in scenes(month.to_timestamp().date()) if name.split("/")[-1] not in photos]
    with ProcessPoolExecutor(4) as pool:
        for name, found in zip(names, pool.map(photo, names)):
            if found:
                photos[name.split("/")[-1]] = [found[0], None if found[1] is None else round(found[1], 1)]
    first = FIRST_DAY if not nights else date.fromisoformat(max(nights)) + timedelta(days=1)
    days = [first + timedelta(days=i) for i in range((today - first).days)]
    with ProcessPoolExecutor(4) as pool:
        for day, found in zip(days, pool.map(night, days)):
            if found is None:
                break  # days are published in order, so the rest is not there either
            nights[day.isoformat()] = found
    read = pd.Series({pd.Timestamp(taken): value for taken, value in photos.values() if value is not None}).sort_index()
    stocks, arrivals = read.groupby(read.index.normalize()).mean(), visits(nights)
    twice = read.groupby(read.index.date).agg(lambda same: same.max() - same.min() if len(same) > 1 else np.nan).dropna()
    return {"photos": dict(sorted(photos.items(), key=lambda item: item[1][0])), "nights": nights,
            "stock": [[day.date().isoformat(), round(float(value), 1)] for day, value in stocks.items()],
            "tankers": [{key: visit[key] for key in ("name", "first", "last", "length", "draught")} for visit in arrivals],
            "until": max(nights), "newest_photo": max(taken for taken, _ in photos.values())[:10], "twice": round(float(twice.mean()), 1), "twice_days": len(twice), "test": test(stocks, arrivals, len(nights))}


if __name__ == "__main__":
    result = update("--all" in sys.argv)
    FILE.write_text(json.dumps(result, separators=(",", ":"), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(len(result["photos"]), "photos,", len(result["stock"]), "days with a stock,", len(result["tankers"]), "tankers until", result["until"], result["test"], result["twice"])
