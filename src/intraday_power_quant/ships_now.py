"""Tankers in the northern Baltic right now, from the position signals ships must send (AIS).

Source: Fintraffic / digitraffic.fi, licence CC BY 4.0. It covers what stations on the Finnish coast can hear.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from threading import Lock
import time
from urllib.request import Request, urlopen

BOX = (17.0, 57.3, 31.0, 61.2)  # west, south, east, north: the area of the map on the page
TANKER_TYPES = range(80, 90)  # oil, chemicals and gas; the signal does not say which
FRESH_SECONDS = 3600
MOVING_KNOTS = 1.0
KEEP_SECONDS = 60
_cache: dict | None = None
_expires = 0.0
_lock = Lock()


def _text(value: object) -> str:
    return "".join(c for c in str(value or "") if c.isprintable()).strip()[:24]


def summarise(vessels: list[dict], locations: dict, now: float) -> dict:
    """Tankers inside the box that were heard in the last hour, deepest in the water first."""
    tankers = {vessel["mmsi"]: vessel for vessel in vessels if vessel.get("shipType") in TANKER_TYPES}
    ships = []
    for feature in locations["features"]:
        vessel, signal = tankers.get(feature["mmsi"]), feature["properties"]
        lon, lat = feature["geometry"]["coordinates"][:2]
        age = now - signal["timestampExternal"] / 1000
        if vessel is None or age > FRESH_SECONDS or not (BOX[0] <= lon <= BOX[2] and BOX[1] <= lat <= BOX[3]):
            continue
        speed, course, draught = signal.get("sog"), signal.get("cog"), vessel.get("draught")
        ships.append({
            "name": _text(vessel.get("name")) or "No name sent", "lon": round(lon, 3), "lat": round(lat, 3),
            # 102.3 knots, 360 degrees and a draught of 0 are how AIS says "not known".
            "speed": speed if speed is not None and speed < 102.2 else None,
            "course": course if course is not None and course < 360 else None,
            "draught": draught / 10 if draught else None, "destination": _text(vessel.get("destination")),
        })
    ships.sort(key=lambda ship: (-(ship["draught"] or 0), ship["name"]))
    return {"updated_at": datetime.fromisoformat(locations["dataUpdatedTime"].replace("Z", "+00:00")).astimezone(timezone.utc).isoformat(),
            "moving": sum((ship["speed"] or 0) >= MOVING_KNOTS for ship in ships), "ships": ships}


def _read(name: str) -> object:
    request = Request(f"https://meri.digitraffic.fi/api/ais/v1/{name}", headers={"Accept-Encoding": "gzip", "Digitraffic-User": "open-data-page"})
    with urlopen(request, timeout=12) as response:  # noqa: S310
        body = response.read(20_000_000)
    return json.loads(gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body)


def ships_now() -> dict:
    global _cache, _expires
    with _lock:
        if _cache is None or time.monotonic() >= _expires:
            _cache = summarise(_read("vessels"), _read("locations"), time.time())
            _expires = time.monotonic() + KEEP_SECONDS
        return _cache
