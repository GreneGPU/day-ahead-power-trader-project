"""Data for "A tanker without its signal" on the page about energy ships (public/ships.html). Run once, by hand.

    pip install duckdb rasterio scipy pillow
    python scripts/build_ship_trace.py

Sources, open and without a key: Sentinel-2 images (Element 84's copy on AWS) and the ship positions that the Danish
Maritime Authority publishes for every day. One day of positions is about 700 MB, so each is reduced to what is needed.
Files are kept in data/ships (not in git).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from urllib.request import urlopen

import duckdb
import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from intraday_power_quant.ships_from_space import before_and_after, find_ships, trace  # noqa: E402

CACHE = ROOT / "data" / "ships"
SIGNALS = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/aisdk-{}.zip"
IMAGES = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs"
DAY, SHIP = "2026-09-22", 241604000
PHOTO = "32/U/PF/2026/9/S2A_32UPF_20260922_1_L2A"
BOX = (9.6, 53.9, 14.6, 57.9)  # west, south, east, north: the map on the page
HIDDEN = (600, 1450)  # seconds without a signal before and after the photo, the same as for the ship on the page
LARGE = 120  # metres
os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")


def signals(day: str) -> Path:
    """One day of positions in Danish waters, as a small file."""
    kept = CACHE / f"{day}.parquet"
    if not kept.exists():
        folder = CACHE / day
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sSf", "--retry", "3", "-o", str(folder / "day.zip"), SIGNALS.format(day)], check=True)
        subprocess.run(["unzip", "-oq", "day.zip"], cwd=folder, check=True)
        files = [str(path) for path in folder.rglob("*.csv")]
        duckdb.execute(f"""copy (select strptime(column00, '%d/%m/%Y %H:%M:%S') t, column02::int64 mmsi, column03::double lat,
            column04::double lon, try_cast(column07 as float) sog, column12 as name, column13 as type,
            try_cast(column16 as float) length, try_cast(column18 as float) draught, column19 dest
            from read_csv({files}, header=false, skip=1, all_varchar=true, delim=',', quote='"')
            where column01 in ('Class A', 'Class B') and column03::double between 53.5 and 59 and column04::double between 7 and 17)
            to '{kept}' (format parquet)""")
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()
    return kept


def heard(day: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return duckdb.sql(f"select mmsi, t, lat, lon, sog from '{signals(day)}' where t between '{start}' and '{end}'").df()


def lengths(day: str) -> pd.Series:
    return duckdb.sql(f"select mmsi, max(length) length from '{signals(day)}' group by 1").df().set_index("mmsi")["length"]


def photographed(scene: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    """The ships in one image, with their positions, and when it was taken. Kept, so a broken run can go on."""
    name = scene.split("/")[-1]
    kept = CACHE / f"{name}.csv"
    if kept.exists():
        found = pd.read_csv(kept, parse_dates=["when"])
        return found.drop(columns="when").iloc[1:].reset_index(drop=True), found["when"][0]
    for attempt in range(4):
        try:
            with rasterio.open(f"{IMAGES}/{scene}/B08.tif") as source:
                image = source.read(1)
            break
        except rasterio.errors.RasterioIOError:
            if attempt == 3:
                raise
            time.sleep(5)
    ships = find_ships(image)
    with rasterio.open(f"{IMAGES}/{scene}/B08.tif") as source:
        x, y = source.transform * (ships["column"].to_numpy() + 0.5, ships["row"].to_numpy() + 0.5)
        lon, lat = transform(source.crs, "EPSG:4326", list(x), list(y))
    with urlopen(f"{IMAGES}/{scene}/{name}.json", timeout=60) as answer:  # noqa: S310
        when = pd.Timestamp(json.loads(answer.read())["properties"]["datetime"]).tz_localize(None).floor("s")
    ships = ships.assign(lat=lat, lon=lon)
    pd.concat([pd.DataFrame({"row": [-1.0]}), ships]).assign(when=when).to_csv(kept, index=False)  # the first row only holds the time
    return ships, when


def hide_and_seek(day: str, ships: pd.DataFrame, when: pd.Timestamp) -> list[tuple[int, bool | None]]:
    """Hide the signals of ships that were heard, and see whether the trace gives the right one."""
    found = heard(day, when - pd.Timedelta(minutes=45), when + pd.Timedelta(minutes=60))
    size, now, ends = lengths(day), before_and_after(found, when), before_and_after(found, when, HIDDEN)
    share = -now["seconds_before"] / (now["seconds_after"] - now["seconds_before"])
    now = now.assign(lat=now["lat_before"] + share * (now["lat_after"] - now["lat_before"]),
                     lon=now["lon_before"] + share * (now["lon_after"] - now["lon_before"]))[now["seconds_after"] - now["seconds_before"] < 300]
    results = []
    for ship in ships[ships["length"] >= LARGE].itertuples():
        away = np.hypot(now["lat"] - ship.lat, (now["lon"] - ship.lon) * np.cos(np.radians(ship.lat))) * 111.2
        if away.empty or away.min() > 0.15:
            continue
        own = away.idxmin()
        if not (size[own] >= LARGE and abs(size[own] - ship.length) < 45 and own in ends.index and ends["sog_before"][own] > 5):
            continue
        answer = trace(ends, size, ship.lat, ship.lon, ship.length)
        results.append((int(own), None if answer.empty else bool(answer.index[0] == own)))
    return results


def inbound(name_of_ship: int, before: str) -> dict:
    """The last time the ship was seen lying higher in the water, from the first minutes of each earlier day."""
    from scripts.build_kalundborg import first_rows

    day = pd.Timestamp(before)
    for _ in range(30):
        day -= pd.Timedelta(days=1)
        rows = [row for row in csv.reader(row for row in first_rows(day.date()) if f",{name_of_ship}," in row) if len(row) > 19 and row[18]]
        if rows and float(rows[-1][18]) < 10:
            return {"day": day.date().isoformat(), "draught": float(rows[-1][18]), "destination": rows[-1][19], "width": float(rows[-1][15])}
    raise ValueError("The ship was not seen on its way in.")


def tonnes_loaded(length: float, width: float, empty: float, loaded: float) -> int:
    """What a tanker carries, to the nearest 10,000 tonnes: its displacement less the ship itself and its fuel.

    A tanker without cargo sails with sea water in its tanks, so the two depths alone would give too little.
    """
    if loaded <= empty:
        raise ValueError("The ship is not loaded.")
    return int(round((0.82 * 0.97 * length * width * loaded * 1.025 - 20_000) / 10_000) * 10_000)


def picture(lat: float, lon: float, half: int = 32) -> None:
    layers = []
    for band in ("B04", "B03", "B02"):
        with rasterio.open(f"{IMAGES}/{PHOTO}/{band}.tif") as source:
            x, y = transform("EPSG:4326", source.crs, [lon], [lat])
            row, column = source.index(x[0], y[0])
            layers.append(source.read(1, window=Window(column - half, row - half, 2 * half, 2 * half)))
    photo = np.stack(layers, -1).astype(float)
    dark = np.percentile(photo, 3)
    photo = np.clip((photo - dark) / (np.percentile(photo, 99.7) - dark), 0, 1) ** 0.8
    Image.fromarray((photo * 255).astype("uint8")).resize((640, 640), Image.Resampling.BICUBIC).save(ROOT / "public" / "data" / "tanker.webp", quality=82)


def coast() -> list:
    from scripts.build_ships import coastline
    from scripts.build_story import inside

    with urlopen("https://registry.npmjs.org/world-atlas/-/world-atlas-2.0.2.tgz", timeout=60) as response:  # noqa: S310
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))
    west, south, east, north = BOX
    lon, lat = np.meshgrid(np.arange(west + 0.03, east, 0.075), np.arange(south + 0.02, north, 0.042))
    near = [p for p in coastline(archive, "10m") if (ring := np.array(p[0])) is not None
            and ring[:, 0].max() >= west and ring[:, 0].min() <= east and ring[:, 1].max() >= south and ring[:, 1].min() <= north]
    land = inside(near, lon, lat)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in zip(lon[land], lat[land])]


def build(scenes: dict[str, list[str]]) -> dict:
    ships, when = photographed(PHOTO)
    around = heard(DAY, when - pd.Timedelta(hours=1), when + pd.Timedelta(hours=1))
    ends, size = before_and_after(around, when), lengths(DAY)
    silent = ends[ends["seconds_after"] - ends["seconds_before"] > 900]
    named = [(ship, answer) for ship in ships[ships["length"] >= LARGE].itertuples()
             if len(answer := trace(silent, size, ship.lat, ship.lon, ship.length)) and answer.index[0] == SHIP]
    if len(named) != 1:
        raise ValueError("The photo does not lead to one ship.")
    ship, answer = named[0]
    own = duckdb.sql(f"select * from '{signals(DAY)}' where mmsi = {SHIP} order by t").df()
    end = ends.loc[SHIP]
    # One position every ten minutes, and the ones on either side of the silence.
    route = own.groupby(own["t"].dt.floor("10min")).first()
    route = [[row.t.strftime("%H:%M"), round(row.lon, 4), round(row.lat, 4)] for row in route.itertuples()]
    minutes = own.groupby(own["t"].dt.floor("min")).size()
    tested = []
    jobs = [(day, scene) for day, names in scenes.items() for scene in names]
    with ProcessPoolExecutor(3) as pool:
        for (day, _), (seen, taken) in zip(jobs, pool.map(photographed, [scene for _, scene in jobs])):
            tested += [(day, *result) for result in hide_and_seek(day, seen, taken)]
    tested = pd.DataFrame(tested, columns=["day", "ship", "right"]).drop_duplicates(["day", "ship"])
    picture(ship.lat, ship.lon)
    arrived, draught = inbound(SHIP, DAY), float(own["draught"].max())
    return {"name": own["name"].mode()[0].title(), "day": DAY, "photo": when.strftime("%H:%M"), "lat": round(ship.lat, 4), "lon": round(ship.lon, 4),
            "seen_length": round(ship.length), "length": round(float(size[SHIP])), "draught": round(draught, 1), "inbound": arrived, "cargo_tonnes": tonnes_loaded(float(size[SHIP]), arrived["width"], arrived["draught"], draught),
            "last": (when + pd.Timedelta(seconds=end["seconds_before"])).strftime("%H:%M"), "next": (when + pd.Timedelta(seconds=end["seconds_after"])).strftime("%H:%M"),
            "needed": [round(float(answer.iloc[0][side]), 1) for side in ("before", "after")], "reported": [round(float(end[f"sog_{side}"]), 1) for side in ("before", "after")],
            "minutes_heard": {hour: int((minutes.index.hour == hour).sum()) for hour in range(8, 15)},
            "candidates": len(answer), "test": {"ships": len(tested), "right": int((tested["right"] == True).sum()),  # noqa: E712
                                                "wrong": int((tested["right"] == False).sum()), "none": int(tested["right"].isna().sum()), "days": int(tested["day"].nunique())},  # noqa: E712
            "box": BOX, "land": coast(), "route": route}


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    chosen = json.loads(Path(__file__).with_name("ship_photos.json").read_text(encoding="utf-8"))
    result = build(chosen)
    (ROOT / "public" / "data" / "ship-trace.json").write_text(json.dumps(result, separators=(",", ":"), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print({key: value for key, value in result.items() if key not in ("land", "route")}, len(result["land"]), "dots", len(result["route"]), "positions")
