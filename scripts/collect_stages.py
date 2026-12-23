"""Collect what each stage of the power system really did, and the weather forecasts that were out before each auction.

    python scripts/collect_stages.py                   # everything that is missing
    python scripts/collect_stages.py weather           # only this part, again

Free and without a key, from Energinet, the Norwegian regulator NVE and Open-Meteo's archive of earlier forecasts.
Writes data/stages/, which is not in git.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "data" / "stages"
LAST_DAY = "2026-04-01"
# Forecasts issued two days before the hour they are for, so always out before the auction. The archive starts here.
WEATHER_FROM, WEATHER_MODELS = "2024-02-18", ("icon_eu", "gfs_seamless")
WEATHER = {"wind_speed_100m": "wind", "shortwave_radiation": "sun", "temperature_2m": "heat"}
PLACES = {"thy": (56.95, 8.6), "ringkobing": (56.1, 8.4), "esbjerg": (55.5, 8.7), "viborg": (56.45, 9.5), "aalborg": (57.1, 10.0),
          "odense": (55.4, 10.4), "horns_rev": (55.6, 7.7), "anholt": (56.6, 11.2), "hamburg": (53.6, 9.9), "german_bight": (54.2, 7.0),
          "berlin": (52.5, 13.4), "amsterdam": (52.4, 4.9), "gothenburg": (57.7, 12.0), "stavanger": (58.9, 5.8)}
WIND = ["OffshoreWindLt100MW_MWh", "OffshoreWindGe100MW_MWh", "OnshoreWindLt50kW_MWh", "OnshoreWindGe50kW_MWh"]
SUN = ["SolarPowerLt10kW_MWh", "SolarPowerGe10Lt40kW_MWh", "SolarPowerGe40kW_MWh", "SolarPowerSelfConMWh"]
CABLES = {"norway": "ExchangeNO_MWh", "sweden": "ExchangeSE_MWh", "germany": "ExchangeGE_MWh", "netherlands": "ExchangeNL_MWh",
          "britain": "ExchangeGB_MWh", "east_denmark": "ExchangeGreatBelt_MWh"}


def ask(url: str, timeout: float = 300):
    with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read())


def collect_system() -> pd.DataFrame:
    """One request for all years, because Energinet allows only one every few minutes."""
    columns = ["HourUTC", *WIND, *SUN, *CABLES.values(), "GrossConsumptionMWh"]
    records = ask("https://api.energidataservice.dk/dataset/ProductionConsumptionSettlement?" + urlencode({
        "start": "2020-01-01", "end": LAST_DAY, "filter": json.dumps({"PriceArea": ["DK1"]}),
        "columns": ",".join(columns), "sort": "HourUTC asc", "limit": 0}))["records"]
    raw = pd.DataFrame(records).set_index("HourUTC").astype(float)
    raw.index = pd.to_datetime(raw.index, utc=True)
    found = pd.DataFrame({"wind": raw[WIND].sum(axis=1, min_count=1), "sun": raw[SUN].sum(axis=1, min_count=1), "demand": raw["GrossConsumptionMWh"]})
    return found.join(raw[list(CABLES.values())].set_axis(list(CABLES), axis=1))


def collect_reservoirs() -> pd.DataFrame:
    """Energy stored behind Norway's dams at the end of each week, in TWh."""
    records = ask("https://biapi.nve.no/magasinstatistikk/api/Magasinstatistikk/HentOffentligData")
    rows = [(row["dato_Id"], row["fylling_TWh"], row["fyllingsgrad"]) for row in records if row["omrType"] == "NO"]
    return pd.DataFrame(rows, columns=["week_end", "stored_twh", "share_full"]).sort_values("week_end").set_index("week_end")


def collect_gas() -> pd.DataFrame:
    """Gas in Denmark's two underground stores each morning, in GWh."""
    records = ask("https://api.energidataservice.dk/dataset/StorageUtilization?" + urlencode({"columns": "GasDay,StoredTotal", "sort": "GasDay asc", "limit": 0}))["records"]
    return pd.DataFrame([(row["GasDay"][:10], row["StoredTotal"] / 1000) for row in records], columns=["day", "stored_gwh"]).set_index("day")


def collect_weather() -> pd.DataFrame:
    """Wind, sun and temperature at each place, as forecast 48 hours earlier."""
    parts = []
    for place, (latitude, longitude) in PLACES.items():
        for model in WEATHER_MODELS:
            hourly = ask("https://previous-runs-api.open-meteo.com/v1/forecast?" + urlencode({
                "latitude": latitude, "longitude": longitude, "start_date": WEATHER_FROM, "end_date": LAST_DAY, "models": model,
                "wind_speed_unit": "ms", "hourly": ",".join(f"{name}_previous_day2" for name in WEATHER)}))["hourly"]
            times = pd.DatetimeIndex(pd.to_datetime(hourly["time"], utc=True), name="HourUTC")
            parts.append(pd.DataFrame({f"{place}_{short}_{model[:3]}": pd.Series(hourly[f"{name}_previous_day2"], times, dtype=float) for name, short in WEATHER.items()}))
            time.sleep(1.5)
        print(place, end=" ", flush=True)
    return pd.concat(parts, axis=1)


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, collect in (("reservoirs", collect_reservoirs), ("gas", collect_gas), ("weather", collect_weather), ("system", collect_system)):
        if name not in sys.argv[1:] and (sys.argv[1:] or (FOLDER / f"{name}.csv").exists()):
            continue
        table = collect()
        table.to_csv(FOLDER / f"{name}.csv")
        print(name, len(table), table.index[0], table.index[-1], table.isna().sum().loc[lambda n: n > 0].to_dict(), flush=True)


if __name__ == "__main__":
    main()
