"""Photo and map for the tanker that crossed Hormuz without its signal (public/ships.html). Run once, by hand.

    pip install rasterio scipy pillow
    python scripts/build_hormuz_tanker.py

The photo is a Sentinel-2 image (Element 84's open copy on AWS) of the waters off Dubai on 9 May 2026, the day the
Eneos Endeavor's signal stopped there according to Kpler. It shows ships of that size, not which of them it is. The
facts about the voyage come from the news reports linked on the page.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import tarfile
from urllib.request import urlopen

import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from intraday_power_quant.ships_from_space import find_ships  # noqa: E402
from scripts.build_ships import coastline  # noqa: E402
from scripts.build_story import inside  # noqa: E402

DATA = ROOT / "public" / "data"
PHOTO = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/40/R/BP/2026/5/S2A_40RBP_20260509_0_L2A"
MIDDLE = (25.542, 54.916)  # latitude, longitude
HALF = 450  # pixels of 10 metres, so the photo is 9 km wide
LARGE = 310  # metres: the Eneos Endeavor is 340, and the measured lengths are up to 20 off
BOX = (52.5, 22.3, 59.5, 28.1)  # west, south, east, north: the map on the page
os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")


def cut(band: str) -> np.ndarray:
    with rasterio.open(f"{PHOTO}/{band}.tif") as source:
        x, y = transform("EPSG:4326", source.crs, [MIDDLE[1]], [MIDDLE[0]])
        row, column = source.index(x[0], y[0])
        return source.read(1, window=Window(column - HALF, row - HALF, 2 * HALF, 2 * HALF))


def picture() -> None:
    photo = np.stack([cut(band) for band in ("B04", "B03", "B02")], -1).astype("float32")
    dark = np.percentile(photo, 1)
    photo = np.clip((photo - dark) / (np.percentile(photo, 99.93) - dark), 0, 1) ** 0.85
    Image.fromarray((photo * 255).astype("uint8")).save(DATA / "gulf-tankers.webp", quality=80)


def land() -> list:
    with urlopen("https://registry.npmjs.org/world-atlas/-/world-atlas-2.0.2.tgz", timeout=60) as response:  # noqa: S310
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))
    west, south, east, north = BOX
    lon, lat = np.meshgrid(np.arange(west + 0.05, east, 0.117), np.arange(south + 0.05, north, 0.105))
    near = [p for p in coastline(archive, "10m") if (ring := np.array(p[0])) is not None
            and ring[:, 0].max() >= west and ring[:, 0].min() <= east and ring[:, 1].max() >= south and ring[:, 1].min() <= north]
    dry = inside(near, lon, lat)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in zip(lon[dry], lat[dry])]


if __name__ == "__main__":
    ships = find_ships(cut("B08"))
    print("Ships as long as the tanker, in metres:", ships["length"][ships["length"] >= LARGE].round().tolist())
    picture()
    (DATA / "hormuz-tanker.json").write_text(json.dumps({"box": BOX, "photo": "2026-05-09T07:02Z", "land": land()}, separators=(",", ":")), encoding="utf-8")
