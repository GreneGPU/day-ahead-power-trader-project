"""Read-only, cached published day-ahead prices for DK1 (and Germany, to compare with).

Energinet takes about one request a minute per dataset, so everything that needs prices shares one download.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from threading import Lock
import time
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

EARLIER_DAYS = 30
KEEP_SECONDS = 600
LARGEST = 5_000_000
_records: list[dict] | None = None
_fetched: datetime | None = None
_expires = 0.0
_lock = Lock()


def energinet(dataset: str, query: dict) -> list[dict]:
    url = f"https://api.energidataservice.dk/dataset/{dataset}?" + urlencode(query)
    with urlopen(url, timeout=20) as response:  # noqa: S310
        raw = response.read(LARGEST + 1)
    if len(raw) > LARGEST:
        raise ValueError("Unexpectedly large response.")
    return json.loads(raw)["records"]


def price_records() -> tuple[list[dict], datetime]:
    """Quarter-hour prices from 30 days ago up to the last published day, and when they were fetched."""
    global _records, _fetched, _expires
    with _lock:
        now = datetime.now(timezone.utc)
        today = now.astimezone(ZoneInfo("Europe/Copenhagen")).date()
        same_day = _records is not None and _fetched.astimezone(ZoneInfo("Europe/Copenhagen")).date() == today
        if not same_day or time.monotonic() >= _expires:
            try:
                _records = energinet("DayAheadPrices", {
                    "start": (today - timedelta(days=EARLIER_DAYS)).isoformat(), "end": (today + timedelta(days=2)).isoformat(),
                    "filter": json.dumps({"PriceArea": ["DK1", "DE"]}), "columns": "TimeUTC,TimeDK,PriceArea,DayAheadPriceDKK",
                    "sort": "TimeUTC asc", "limit": 0})
                _fetched, _expires = now, time.monotonic() + KEEP_SECONDS
            except (OSError, ValueError, KeyError):
                if not same_day:
                    raise
                _expires = time.monotonic() + 60  # published prices do not change, so today's older copy is still right
        return _records, _fetched


def latest_prices() -> dict:
    """DK1's prices from the start of today, Danish time."""
    records, fetched = price_records()
    today = fetched.astimezone(ZoneInfo("Europe/Copenhagen")).date().isoformat()
    rows = []
    for row in records:
        if row["PriceArea"] != "DK1" or row["TimeDK"][:10] < today:
            continue
        price = float(row["DayAheadPriceDKK"])
        if not math.isfinite(price):
            raise ValueError("Invalid price response.")
        stamp = datetime.fromisoformat(row["TimeUTC"]).replace(tzinfo=timezone.utc)
        rows.append({"time_utc": stamp.isoformat(), "price_dkk_mwh": price})
    if not rows:
        raise ValueError("No prices for today.")
    return {"fetched_at": fetched.isoformat(), "area": "DK1", "rows": sorted(rows, key=lambda row: row["time_utc"])}
