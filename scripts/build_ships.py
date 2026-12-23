"""Data for the page about energy ships (public/ships.html).

    python scripts/build_ships.py        # fetch the last 14 months of daily tanker counts, keep the weeks before that
    python scripts/build_ships.py --all  # fetch every day since 2019 again
    python scripts/build_ships.py --map  # also rebuild the dotted maps, which never change

Tanker counts: IMF PortWatch, estimated from ships' position signals. Coastlines: Natural Earth (public domain).
"""
from __future__ import annotations

from datetime import date, timedelta
import io
import json
from pathlib import Path
import sys
import tarfile
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
DATA = ROOT / "public" / "data"
SOURCE = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Chokepoints_Data/FeatureServer/0/query"
FIRST_WEEK = date(2019, 1, 7)  # a Monday
WINDOW = 28
RECENT_DAYS = 430  # more than the 392 days the comparison with a year earlier needs; PortWatch also revises recent days
# PortWatch's number, name on the page, longitude, latitude.
STRAITS = {
    "chokepoint6": ("Strait of Hormuz", 56.4, 26.5), "chokepoint5": ("Malacca Strait", 101.0, 2.8),
    "chokepoint1": ("Suez Canal", 32.4, 30.5), "chokepoint4": ("Bab el-Mandeb", 43.4, 12.6),
    "chokepoint7": ("Cape of Good Hope", 18.5, -35.5), "chokepoint3": ("Bosporus", 29.1, 41.2),
    "chokepoint8": ("Strait of Gibraltar", -5.6, 35.9), "chokepoint9": ("Strait of Dover", 1.4, 51.0),
    "chokepoint10": ("Øresund", 12.7, 55.9), "chokepoint2": ("Panama Canal", -79.7, 9.1),
}


def fetch(strait: str, since: date) -> dict[date, int]:
    """Tankers a day through one strait, from one day on."""
    counts: dict[date, int] = {}
    while True:
        query = urlencode({"where": f"portid='{strait}' AND date>=DATE '{since}'", "outFields": "date,n_tanker", "orderByFields": "date", "f": "json",
                           "resultOffset": len(counts), "resultRecordCount": 1000})
        with urlopen(f"{SOURCE}?{query}", timeout=60) as response:  # noqa: S310
            answer = json.loads(response.read())
        if "error" in answer:
            raise ValueError(f"PortWatch refused: {answer['error']}")
        rows = [row["attributes"] for row in answer["features"]]
        before = len(counts)
        counts |= {date.fromisoformat(row["date"]): int(row["n_tanker"]) for row in rows}
        if not answer.get("exceededTransferLimit") or len(counts) == before:
            return counts


def summarise(counts: dict[date, int], saved: list | None = None) -> dict:
    """Weekly averages, and the last four weeks against the same four a year earlier (364 days, so weekdays match).

    ``saved`` holds the weeks of an earlier run, used where ``counts`` does not reach back."""
    last, first = max(counts), min(counts)
    weeks, start = [], FIRST_WEEK
    while start + timedelta(days=6) <= last:
        week = [counts[day] for i in range(7) if (day := start + timedelta(days=i)) in counts]
        old = saved[len(weeks)] if saved and start < first and len(weeks) < len(saved) else None
        weeks.append(round(sum(week) / 7, 1) if len(week) == 7 else old)
        start += timedelta(days=7)

    def average(end: date) -> float | None:
        window = [counts[day] for i in range(WINDOW) if (day := end - timedelta(days=i)) in counts]
        return round(sum(window) / WINDOW, 1) if len(window) == WINDOW else None

    return {"last_day": last.isoformat(), "now": average(last), "year_ago": average(last - timedelta(days=364)), "weeks": weeks}


def build_straits(everything: bool) -> None:
    path, straits = DATA / "straits.json", []
    saved = {} if everything else {row["name"]: row["weeks"] for row in json.loads(path.read_text(encoding="utf-8"))["straits"]}
    since = FIRST_WEEK if everything else date.today() - timedelta(days=RECENT_DAYS)
    for strait, (name, lon, lat) in STRAITS.items():
        found = summarise(fetch(strait, since), saved.get(name))
        if found["now"] is None or found["year_ago"] is None:
            raise ValueError(f"{name}: days are missing in the last four weeks or the year before.")
        straits.append({"name": name, "lon": lon, "lat": lat, **found})
        print(name, found["last_day"], found["now"], found["year_ago"], len(found["weeks"]), "weeks")
    # No time of fetching in the file, so it only changes when the figures do.
    path.write_text(json.dumps({"first_week": FIRST_WEEK.isoformat(), "straits": straits}, separators=(",", ":"), ensure_ascii=False, allow_nan=False), encoding="utf-8")


def coastline(archive: tarfile.TarFile, detail: str) -> list:
    """Land polygons as rings of longitude and latitude, unpacked from TopoJSON."""
    topology = json.loads(archive.extractfile(f"package/land-{detail}.json").read())
    scale, move = np.array(topology["transform"]["scale"]), np.array(topology["transform"]["translate"])
    arcs = [np.cumsum(np.array(arc), axis=0) * scale + move for arc in topology["arcs"]]
    polygons = []
    for shape in topology["objects"]["land"]["geometries"]:
        for polygon in shape["arcs"] if shape["type"] == "MultiPolygon" else [shape["arcs"]]:
            polygons.append([np.concatenate([arcs[i] if i >= 0 else arcs[~i][::-1] for i in ring]).tolist() for ring in polygon])
    return polygons


def build_maps() -> None:
    from intraday_power_quant.ships_now import BOX
    from scripts.build_story import inside

    with urlopen("https://registry.npmjs.org/world-atlas/-/world-atlas-2.0.2.tgz", timeout=60) as response:  # noqa: S310
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))

    def dots(detail: str, lons: np.ndarray, lats: np.ndarray, digits: int) -> list:
        lon, lat = np.meshgrid(lons, lats)
        west, east, south, north = lons.min(), lons.max(), lats.min(), lats.max()
        near = [p for p in coastline(archive, detail) if (box := np.array(p[0])) is not None
                and box[:, 0].max() >= west and box[:, 0].min() <= east and box[:, 1].max() >= south and box[:, 1].min() <= north]
        land = inside(near, lon, lat)
        return [[round(float(x), digits), round(float(y), digits)] for x, y in zip(lon[land], lat[land])]

    maps = {"box": BOX, "baltic": dots("10m", np.arange(BOX[0] + 0.05, BOX[2], 0.16), np.arange(BOX[1] + 0.04, BOX[3], 0.082), 2),
            "world": dots("50m", np.arange(-179, 180, 2.4), np.arange(-55, 78, 2.4), 1)}
    print(len(maps["baltic"]), "and", len(maps["world"]), "dots")
    (DATA / "ship-maps.json").write_text(json.dumps(maps, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    if "--map" in sys.argv:
        build_maps()
    build_straits("--all" in sys.argv)
