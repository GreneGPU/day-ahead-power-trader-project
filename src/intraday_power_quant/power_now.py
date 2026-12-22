"""What the western Danish power system is doing right now, from Energinet's five-minute readings."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from threading import Lock
import time
from urllib.parse import urlencode
from urllib.request import urlopen

CABLES = {"NO": "ExchangeNorway", "SE": "ExchangeSweden", "DE": "ExchangeGermany", "NL": "ExchangeNetherlands",
          "GB": "ExchangeGreatBritain", "DK2": "ExchangeGreatBelt"}
KEEP_SECONDS = 60
_cache: dict | None = None
_expires = 0.0
_lock = Lock()


def summarise(record: dict) -> dict:
    """Production by kind, flow per cable (positive is import) and the demand that balances them, in MW."""
    def number(name: str) -> float:
        value = float(record[name])
        if not math.isfinite(value):
            raise ValueError(f"Invalid reading: {name}")
        return value

    if record["PriceArea"] != "DK1":
        raise ValueError("Unexpected price area.")
    production = {"wind": number("OffshoreWindPower") + number("OnshoreWindPower"), "sun": number("SolarPower"),
                  "plants": number("ProductionGe100MW") + number("ProductionLt100MW")}
    cables = {area: number(column) for area, column in CABLES.items()}
    net_import = sum(cables.values())
    measured = datetime.fromisoformat(record["Minutes5UTC"]).replace(tzinfo=timezone.utc)
    return {"measured_at": measured.isoformat(), "production": {k: round(v) for k, v in production.items()},
            "cables": {k: round(v) for k, v in cables.items()}, "net_import": round(net_import),
            "demand": round(sum(production.values()) + net_import)}


def power_now() -> dict:
    global _cache, _expires
    with _lock:
        if _cache is not None and time.monotonic() < _expires:
            return _cache
        url = "https://api.energidataservice.dk/dataset/ElectricityProdex5MinRealtime?" + urlencode({
            "filter": json.dumps({"PriceArea": ["DK1"]}), "sort": "Minutes5UTC desc", "limit": 1})
        with urlopen(url, timeout=12) as response:  # noqa: S310
            _cache = summarise(json.loads(response.read(100_000))["records"][0])
        _expires = time.monotonic() + KEEP_SECONDS
        return _cache
