"""Download every version of the outage messages for western Denmark (Nord Pool, free, no key).

    python scripts/collect_outages.py [first year]      # saved per year in data/outages/, which git ignores
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "outages"
AREA = "10YDK-1--------W"
KEEP = ("messageId", "version", "publicationDate", "eventStatus", "messageType", "unavailabilityType",
        "unavailabilityReason", "publisherName", "transmissionUnits", "generationUnits", "productionUnits")
PAGE = 2000


def page(start: str, stop: str, skip: int) -> dict:
    query = urlencode({"limit": PAGE, "skip": skip, "areas": AREA, "includeOutdated": "true",
                       "publicationStartDate": start, "publicationStopDate": stop})
    for attempt in range(4):
        try:
            with urlopen(Request(f"https://ummapi.nordpoolgroup.com/messages?{query}", headers={"User-Agent": "research-script"}), timeout=60) as r:  # noqa: S310
                return json.load(r)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def month(start: pd.Timestamp) -> list[dict]:
    first, last = f"{start:%Y-%m-%d}", f"{start + pd.offsets.MonthBegin(1):%Y-%m-%d}"
    items: list[dict] = []
    while True:
        found = page(first, last, len(items))
        items += found["items"]
        if not found["items"] or len(items) >= found["total"]:
            break
    if len(items) < found["total"]:
        raise RuntimeError(f"{first}: {len(items)} of {found['total']} messages")
    return [{key: item[key] for key in KEEP if key in item} for item in items if item["messageType"] in (1, 2, 3)]


def load_messages() -> list[dict]:
    """Everything collected, one entry per message version."""
    found = {}
    for path in sorted(FOLDER.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            found.update({(item["messageId"], item["version"]): item for item in json.load(handle)})
    return list(found.values())


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now()
    for year in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2019, today.year + 1):
        path = FOLDER / f"{year}.json.gz"
        if path.exists() and year < today.year:
            continue
        months = [m for m in pd.date_range(f"{year}-01-01", periods=12, freq="MS") if m <= today]
        with ThreadPoolExecutor(3) as pool:
            items = [item for part in pool.map(month, months) for item in part]
        part_path = path.with_suffix(".part")  # renamed when complete, so a stopped run leaves no half file
        with gzip.open(part_path, "wt", encoding="utf-8") as handle:
            json.dump(items, handle, ensure_ascii=False)
        part_path.replace(path)
        print(year, len(items), "versions", flush=True)


if __name__ == "__main__":
    main()
