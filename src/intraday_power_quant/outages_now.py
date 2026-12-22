"""Cables and power plants in western Denmark that are out of service right now, from Nord Pool's market messages."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from threading import Lock
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .outages import CANCELLED, _unit

KEEP_SECONDS = 600
PLANNED = 2
_cache: dict | None = None
_expires = 0.0
_lock = Lock()


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text[:19]).replace(tzinfo=timezone.utc)


def active(messages: list[dict], now: datetime) -> list[dict]:
    """One entry per cable or plant with the most capacity missing at this moment, largest first.

    A cable usually has one message per direction, and a unit can have several; the largest figure counts.
    """
    found: dict[tuple[str, str], dict] = {}
    for message in messages:
        if message.get("eventStatus") == CANCELLED or message.get("messageType") not in (1, 2, 3):
            continue
        for kind in ("transmissionUnits", "generationUnits" if message.get("generationUnits") else "productionUnits"):
            for unit in message.get(kind) or []:
                named = _unit(kind, unit)
                if not named:
                    continue
                cable = named[0].startswith("cables")
                key = ("cable" if cable else named[0], named[1])
                for period in unit.get("timePeriods") or []:
                    missing = period.get("unavailableCapacity") or 0
                    if missing <= 0 or not _time(period["eventStart"]) <= now < _time(period["eventStop"]):
                        continue
                    if key in found and found[key]["missing_mw"] >= missing:
                        continue
                    found[key] = {"kind": key[0], "name": key[1], "missing_mw": round(missing),
                                  "installed_mw": round(unit.get("installedCapacity") or 0) or None,
                                  "until": _time(period["eventStop"]).isoformat(), "planned": message.get("unavailabilityType") == PLANNED,
                                  "published_by": message.get("publisherName"), "published_at": _time(message["publicationDate"]).isoformat()}
    return sorted(found.values(), key=lambda item: -item["missing_mw"])


def outages_now() -> dict:
    global _cache, _expires
    with _lock:
        if _cache is not None and time.monotonic() < _expires:
            return _cache
        now = datetime.now(timezone.utc)
        query = urlencode({"limit": 1000, "areas": "10YDK-1--------W", "eventStartDate": f"{now:%Y-%m-%d}",
                           "eventStopDate": f"{now + timedelta(days=1):%Y-%m-%d}"})
        request = Request(f"https://ummapi.nordpoolgroup.com/messages?{query}", headers={"User-Agent": "research-script"})
        with urlopen(request, timeout=15) as response:  # noqa: S310
            messages = json.loads(response.read(5_000_000))["items"]
        _cache = {"checked_at": now.replace(microsecond=0).isoformat(), "outages": active(messages, now)}
        _expires = time.monotonic() + KEEP_SECONDS
        return _cache
