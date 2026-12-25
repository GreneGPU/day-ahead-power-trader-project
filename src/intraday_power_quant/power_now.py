"""What the Danish power system is doing right now, from Energinet's five-minute readings."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from threading import Lock
import time
from urllib.parse import urlencode
from urllib.request import urlopen

CABLES = {"DK1": {"NO": "ExchangeNorway", "SE": "ExchangeSweden", "DE": "ExchangeGermany", "NL": "ExchangeNetherlands",
                  "GB": "ExchangeGreatBritain", "DK2": "ExchangeGreatBelt"},
          "DK2": {"SE": "ExchangeSweden", "DE": "ExchangeGermany", "DK1": "ExchangeGreatBelt"}}
KEEP_SECONDS = 60
_cache: dict[str, dict] | None = None  # the latest raw reading of each area
_expires = 0.0
_lock = Lock()


def summarise(record: dict, area: str = "DK1") -> dict:
    """Production by kind, flow per cable (positive is import) and the demand that balances them, in MW."""
    def number(name: str) -> float:
        value = float(record[name])
        if not math.isfinite(value):
            raise ValueError(f"Invalid reading: {name}")
        return value

    if record["PriceArea"] != area:
        raise ValueError("Unexpected price area.")
    production = {"wind": number("OffshoreWindPower") + number("OnshoreWindPower"), "sun": number("SolarPower"),
                  "plants": number("ProductionGe100MW") + number("ProductionLt100MW")}
    cables = {neighbour: number(column) for neighbour, column in CABLES[area].items()}
    net_import = sum(cables.values())
    measured = datetime.fromisoformat(record["Minutes5UTC"]).replace(tzinfo=timezone.utc)
    return {"measured_at": measured.isoformat(), "production": {k: round(v) for k, v in production.items()},
            "cables": {k: round(v) for k, v in cables.items()}, "net_import": round(net_import),
            "demand": round(sum(production.values()) + net_import)}


def power_now(area: str = "DK1") -> dict:
    """The reading for one area, or for ``both``. Energinet allows about one request a minute, so both are always fetched together."""
    global _cache, _expires
    with _lock:
        if _cache is None or time.monotonic() >= _expires:
            url = "https://api.energidataservice.dk/dataset/ElectricityProdex5MinRealtime?" + urlencode({
                "filter": json.dumps({"PriceArea": list(CABLES)}), "sort": "Minutes5UTC desc", "limit": 2})
            with urlopen(url, timeout=12) as response:  # noqa: S310
                records = json.loads(response.read(100_000))["records"]
            _cache = {record["PriceArea"]: record for record in reversed(records)}
            _expires = time.monotonic() + KEEP_SECONDS
        readings = _cache
    return {name: summarise(readings[name], name) for name in CABLES} if area == "both" else summarise(readings[area], area)
