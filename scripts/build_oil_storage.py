"""Collect satellite images of the Cushing oil tanks and estimate the stock from their shadows.

    python scripts/build_oil_storage.py            # collect what is missing, then rebuild the page's data
    python scripts/build_oil_storage.py --offline  # rebuild from the images already collected
    python scripts/build_oil_storage.py --update   # the daily job: add new images, never change old estimates
    python scripts/build_oil_storage.py --tanks    # also fetch the tank outlines again

A rebuild needs Pillow for the pictures. Images are kept in data/satellite (not in git). Free sources, no keys:
Sentinel-2 through Microsoft's Planetary Computer, tank outlines from OpenStreetMap, stocks from the
US Energy Information Administration.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import io
import json
from pathlib import Path
import struct
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intraday_power_quant.oil_storage import (  # noqa: E402
    PUBLISHED_AFTER_DAYS, cut_out_tanks, estimate_as_known, fit_predict, hide_missing_tanks, image_shift,
    roof_brightness, score, shadow_depth,
)

CACHE = ROOT / "data" / "satellite"
TANKS = Path(__file__).with_name("cushing_tanks.json")  # in git, so every run measures the same tanks
OUTPUT = ROOT / "public" / "data"
PLANETARY = "https://planetarycomputer.microsoft.com/api"
LEFT, BOTTOM, RIGHT, TOP = 701300, 3977800, 706300, 3988600  # metres, UTM zone 14 north
SERIES = "PET.W_EPC0_SAX_YCUOK_MBBL.W"
SMALLEST_TANK_M = 35
FIRST_YEAR, FIRST_ESTIMATE = 2018, "2021-01-01"
TILE = "14SPE"
WORST_MISS = 4.0  # million barrels; an update that scores worse than this is stopped


def _read(url: str, body: dict | None = None, form: dict | None = None) -> bytes:
    data = json.dumps(body).encode() if body is not None else urlencode(form).encode() if form is not None else None
    headers = {"User-Agent": "oil-storage-research"} | ({"Content-Type": "application/json"} if body is not None else {})
    for attempt in range(4):
        try:
            with urlopen(Request(url, data=data, headers=headers), timeout=90) as response:  # noqa: S310
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def scene_details(item: dict) -> dict:
    """What is needed from one catalogue entry. The names of the sun's position changed in December 2026."""
    info = item["properties"]
    zenith, azimuth = info.get("s2:mean_solar_zenith"), info.get("s2:mean_solar_azimuth")
    if zenith is None and info.get("view:sun_elevation") is not None:
        zenith = 90 - info["view:sun_elevation"]
    return {"id": item["id"], "date": info["datetime"], "zen": zenith,
            "azi": azimuth if azimuth is not None else info.get("view:sun_azimuth"),
            "base": info.get("s2:processing_baseline", "0")}


def collect_scenes() -> None:
    """The newest processing of every image with under 35% cloud over the whole tile."""
    newest: dict[str, tuple] = {}
    for year in range(FIRST_YEAR, date.today().year + 1):
        found = json.loads(_read(f"{PLANETARY}/stac/v1/search", body={
            "collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [-96.74, 35.97]},
            "datetime": f"{year}-01-01/{year}-12-31", "limit": 500,
            "query": {"eo:cloud_cover": {"lt": 35}}}))
        for item in found["features"]:
            if f"_T{TILE}_" not in item["id"]:  # the neighbouring tile overlaps this one
                continue
            scene = scene_details(item)
            key, day = (scene["base"], scene["id"]), scene["date"][:10]
            if day not in newest or key > newest[day][0]:
                newest[day] = (key, scene)
    if not newest:
        raise ValueError("The image catalogue gave no images.")
    scenes = [entry for _, (_, entry) in sorted(newest.items())]
    (CACHE / "scenes.json").write_text(json.dumps(scenes), encoding="utf-8")

    def band(item: str, asset: str, width: int, height: int) -> np.ndarray:
        query = urlencode({"collection": "sentinel-2-l2a", "item": item, "assets": asset, "asset_as_band": "true",
                           "coord_crs": "EPSG:32614", "dst_crs": "EPSG:32614", "resampling": "nearest"})
        url = f"{PLANETARY}/data/v1/item/bbox/{LEFT},{BOTTOM},{RIGHT},{TOP}/{width}x{height}.npy?{query}"
        return np.load(io.BytesIO(_read(url)))[0]

    def save(scene: dict) -> None:
        path = CACHE / "images" / f"{scene['date'][:10]}.npz"
        if not path.exists():
            np.savez_compressed(path, b=band(scene["id"], "B04", 500, 1080),
                                s=band(scene["id"], "SCL", 250, 540).astype("uint8"))

    (CACHE / "images").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, scenes))


def collect_tanks() -> None:
    query = '[out:json][timeout:60];(way["man_made"="storage_tank"](35.89,-96.82,36.03,-96.70););out geom tags;'
    found = json.loads(_read("https://overpass-api.de/api/interpreter", form={"data": query}))
    save_tanks(found["elements"])


def collect_stock() -> None:
    """Read one series from the official bulk file as it streams past."""
    request = Request("https://www.eia.gov/opendata/bulk/PET.zip", headers={"User-Agent": "oil-storage-research"})
    with urlopen(request, timeout=90) as response:  # noqa: S310
        head = response.read(1 << 16)
        name, extra = struct.unpack("<HH", head[26:30])
        unzip = zlib.decompressobj(-15)
        chunk, rest = head[30 + name + extra:], b""
        while chunk:
            *lines, rest = (rest + unzip.decompress(chunk)).split(b"\n")
            for line in lines:
                if SERIES.encode() + b'"' in line[:120]:
                    rows = [[day, value] for day, value in json.loads(line)["data"] if value is not None]
                    (CACHE / "stock.json").write_text(json.dumps(rows), encoding="utf-8")
                    return
            chunk = response.read(1 << 20)
    raise ValueError(f"{SERIES} was not found in the official file.")


def to_metres(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude (WGS84) to UTM zone 14 north."""
    flattening = 1 / 298.257223563
    n = flattening / (2 - flattening)
    scale = 0.9996 * 6378137.0 / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    series = [n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16, 13 * n**2 / 48 - 3 * n**3 / 5, 61 * n**3 / 240]
    phi, lam = np.radians(lat), np.radians(np.asarray(lon) + 99)
    e = 2 * np.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(phi)) - e * np.arctanh(e * np.sin(phi)))
    xi, eta = np.arctan2(t, np.cos(lam)), np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))
    x = eta + sum(a * np.cos(2 * k * xi) * np.sinh(2 * k * eta) for k, a in enumerate(series, 1))
    y = xi + sum(a * np.sin(2 * k * xi) * np.cosh(2 * k * eta) for k, a in enumerate(series, 1))
    return 500000 + scale * x, scale * y


def save_tanks(ways: list[dict]) -> None:
    """Middle and diameter in metres of every tank large enough to measure."""
    rows = []
    for way in ways:
        x, y = to_metres(np.array([p["lat"] for p in way["geometry"]]), np.array([p["lon"] for p in way["geometry"]]))
        rows.append(((x.min() + x.max()) / 2, (y.min() + y.max()) / 2, (np.ptp(x) + np.ptp(y)) / 2))
    tanks = np.array(rows)
    edge = 200
    inside = ((tanks[:, 0] > LEFT + edge) & (tanks[:, 0] < RIGHT - edge)
              & (tanks[:, 1] > BOTTOM + edge) & (tanks[:, 1] < TOP - edge))
    TANKS.write_text(json.dumps(np.round(tanks[inside & (tanks[:, 2] >= SMALLEST_TANK_M)], 2).tolist()), encoding="utf-8")


def load_tanks() -> np.ndarray:
    return np.array(json.loads(TANKS.read_text(encoding="utf-8")))


def measure(tanks: np.ndarray):
    """Shadow depth per clear image and tank, and the median picture of the area."""
    scenes, images = [], []
    for scene in json.loads((CACHE / "scenes.json").read_text(encoding="utf-8")):
        path = CACHE / "images" / f"{scene['date'][:10]}.npz"
        if scene["azi"] is None or not path.exists():
            continue
        with np.load(path) as saved:
            kind, red = saved["s"], saved["b"].astype("float32")
        cloud, snow, empty = np.isin(kind, [3, 8, 9, 10]).mean(), (kind == 11).mean(), (kind == 0).mean()
        if cloud < 0.05 and snow < 0.02 and empty < 0.01:
            scenes.append(scene)
            images.append(red - (1000 if scene["base"] >= "04.00" else 0))  # newer files add 1000 to every value
    reference = np.median(np.array(images[::3]), axis=0)
    pictures = [cut_out_tanks(image, tanks, LEFT, TOP, scene["azi"], image_shift(image, reference))
                for scene, image in zip(scenes, images)]
    depth = np.array([shadow_depth(picture, scene["zen"]) for picture, scene in zip(pictures, scenes)])
    depth = hide_missing_tanks(depth, np.array([roof_brightness(picture) for picture in pictures]))
    days = pd.to_datetime([scene["date"][:10] for scene in scenes])
    return days, np.array([scene["zen"] for scene in scenes]), depth, reference, images


def check_update(old: dict, new: dict) -> None:
    """Stop rather than publish when something went missing or the numbers make no sense."""
    problems = []
    if not set(old["days"]) <= set(new["days"]):
        problems.append("images used before are missing")
    if len(new["stock"]) < len(old["stock"]) or new["stock"][-1][0] < old["stock"][-1][0]:
        problems.append("official figures are missing")
    highest = max(value for _, value in new["stock"])
    if any(not 0 < value < 1.3 * highest for _, value in new["estimates"]):
        problems.append("an estimate is outside what the tanks could hold")
    if new["scores"]["estimate"]["miss"] > WORST_MISS:
        problems.append("the estimates miss by too much")
    if new["tanks"] != old["tanks"]:
        problems.append("the number of tanks changed")
    if problems:
        raise ValueError("Not updated: " + "; ".join(problems) + ".")


def stock_is_due(newest: str, today: date) -> bool:
    """A Friday's figure is published the Wednesday after, so the next one is out 12 days after the newest Friday."""
    return (today - date.fromisoformat(newest)).days >= 7 + PUBLISHED_AFTER_DAYS


def refresh_stock(old: dict) -> None:
    """Ask for official figures only when a new one is due, and go on with the published ones if that fails."""
    if stock_is_due(old["stock"][-1][0], date.today()):
        try:
            collect_stock()
            return
        except (OSError, ValueError, zlib.error) as error:
            print(f"::warning::No new official figures: {error}")
    rows = [[day.replace("-", ""), value * 1000] for day, value in old["stock"]]
    (CACHE / "stock.json").write_text(json.dumps(rows), encoding="utf-8")


def build(old: dict | None = None) -> dict:
    """The page's data. With ``old``, only add to it: estimates that were published stay as they were."""
    tanks = load_tanks()
    days, zenith, depth, reference, images = measure(tanks)
    rows = json.loads((CACHE / "stock.json").read_text(encoding="utf-8"))
    stock = pd.Series({pd.Timestamp(day): float(value) / 1000 for day, value in rows}).sort_index()
    start = pd.Timestamp(f"{FIRST_YEAR}-01-01")
    number = (days - start).days.to_numpy().astype(float)
    place = stock.index.get_indexer(days, method="nearest")
    actual, actual_day = stock.to_numpy()[place], (stock.index[place] - start).days.to_numpy()
    known = stock.reindex(days - pd.Timedelta(days=PUBLISHED_AFTER_DAYS + 1), method="ffill").to_numpy()
    year_ago = stock.reindex(days - pd.Timedelta(days=365), method="nearest").to_numpy()
    # An image newer than the last official week has no figure to be scored against yet.
    scored = np.abs((stock.index[place] - days).days) <= 3
    estimate = estimate_as_known(number, depth, zenith, np.where(scored, actual, np.nan),
                                 np.where(scored, actual_day, np.inf), (pd.Timestamp(FIRST_ESTIMATE) - start).days)
    live = list(old.get("live", [])) if old else []
    if old:
        published = dict(old["estimates"])
        for index, day in enumerate(str(day.date()) for day in days):
            if day in published:
                estimate[index] = published[day]
            elif np.isfinite(estimate[index]):
                live.append([day, round(estimate[index], 2), date.today().isoformat()])
    use = np.isfinite(estimate) & scored
    train = (days.year <= 2022) & scored
    frozen = fit_predict(depth, zenith, actual, train, np.arange(len(days)))
    later = (days.year >= 2023) & scored
    low, high = np.nanquantile(depth, [0.03, 0.97], axis=0)
    full = np.clip(1 - (depth - low) / (high - low), 0, 1)
    result = {
        "built": date.today().isoformat(), "tanks": len(tanks), "images": len(days),
        "first": str(days[0].date()), "last": str(days[-1].date()),
        "scores": {"estimate": score(estimate[use], actual[use]), "last_week": score(known[use], actual[use]),
                   "year_ago": score(year_ago[use], actual[use]),
                   "frozen": score(frozen[later], actual[later]), "refitted_same": score(estimate[later], actual[later])},
        "stock": [[str(day.date()), round(value, 2)] for day, value in stock[start:].items()],
        "estimates": [[str(day.date()), round(value, 2)] for day, value in zip(days, estimate) if np.isfinite(value)],
        "picture": {"width": reference.shape[1], "height": reference.shape[0]},
        "circles": [[round((x - LEFT) / 10, 1), round((TOP - y) / 10, 1), round(d / 20, 1)] for x, y, d in tanks],
        "days": [str(day.date()) for day in days],
        # One character per tank: 0 to 9, from the emptiest to the fullest it has been, or - when it was not there.
        "full": ["".join(str(min(9, int(v * 10))) if np.isfinite(v) else "-" for v in row) for row in full],
        "missing": int(np.isnan(depth).any(axis=0).sum()),
        # Estimates made by the daily job: the image's day, the estimate and the day it was made.
        "live": live,
    }
    if old:
        result["example"] = old["example"]
        check_update(old, result)
        return result
    from PIL import Image

    OUTPUT.mkdir(parents=True, exist_ok=True)
    # One large tank with a low sun, at its fullest and its emptiest.
    winter = np.flatnonzero(zenith > 50)
    large = np.flatnonzero((tanks[:, 2] >= 60) & np.isfinite(depth).all(axis=0))
    shade = np.sort(depth[np.ix_(winter, large)], axis=0)
    tank = large[np.argmax(shade[-3] - shade[2])]
    order = winter[np.argsort(depth[winter, tank], kind="stable")]
    result["example"] = {}
    for name, index in (("full", order[2]), ("empty", order[-3])):  # the third most extreme, to avoid a freak image
        result["example"][name] = str(days[index].date())
        row, col = int((TOP - tanks[tank, 1]) / 10), int((tanks[tank, 0] - LEFT) / 10)
        crop = np.clip(images[index][row - 9:row + 10, col - 9:col + 10] / 7000, 0, 1) ** 0.8 * 255
        Image.fromarray(crop.astype("uint8")).resize((380, 380), Image.Resampling.BICUBIC).save(OUTPUT / f"tank-{name}.webp", quality=80)
    picture = (np.clip(reference / 6000, 0, 1) ** 0.8 * 255).astype("uint8")
    Image.fromarray(picture).resize((1000, 2160), Image.Resampling.BICUBIC).save(OUTPUT / "cushing.webp", quality=72)
    return result


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    page = OUTPUT / "oil-storage.json"
    old = json.loads(page.read_text(encoding="utf-8")) if "--update" in sys.argv else None
    if "--offline" not in sys.argv:
        jobs = [collect_scenes, (lambda: refresh_stock(old)) if old else collect_stock] + ([collect_tanks] if "--tanks" in sys.argv or not TANKS.exists() else [])
        with ThreadPoolExecutor(3) as pool:
            for job in [pool.submit(job) for job in jobs]:
                job.result()
    built = build(old)
    if old and (built["days"], built["stock"]) == (old["days"], old["stock"]):
        print("Nothing new.")
        return
    page.write_text(json.dumps(built, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    if old:
        print("New images:", ", ".join(day for day in built["days"] if day not in old["days"]) or "none",
              "| newest official figure:", built["stock"][-1][0])
    else:
        print(json.dumps({key: built[key] for key in ("tanks", "images", "first", "last", "missing", "example", "scores")}, indent=1))


if __name__ == "__main__":
    main()
