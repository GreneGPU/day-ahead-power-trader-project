"""Numbers for the page about failures and blackouts (public/blackouts.html).

    python scripts/collect_blackouts.py
    python scripts/build_blackouts.py

Writes public/data/blackouts.json. The method is in src/intraday_power_quant/blackouts.py.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from intraday_power_quant.blackouts import (  # noqa: E402
    balancing_after, blackout_cost, capacity_changes, failures, furthest, likely, price_per_gigawatt)

FOLDER = ROOT / "data" / "blackouts"
OUTPUT = ROOT / "public" / "data" / "blackouts.json"
FLOW_BASED = pd.Timestamp("2024-10-31")  # the first delivery day with JAO's limits here
OFFICIAL_UNTIL = pd.Timestamp("2024-10-29")
CABLES = ["DK1_SK", "DK1_KS", "DK1_CO", "DK1_DE", "DK1_SB", "DK2_KO"]
HUBS = {"DK1": {"SK": "NO2", "KS": "SE3", "DE": "DE", "SB": "DK2"}, "DK2": {"KO": "DE", "SB": "DK1"}}
VOLL = 174  # DKK/kWh, Danish Energy Agency, March 2023, an hour without warning on a winter weekday
BLACKOUT_2003 = {"mw": 1850, "gwh": 8}  # eastern Denmark, 23 September 2003


def read(name: str, *times: str) -> pd.DataFrame:
    table = pd.read_csv(FOLDER / f"{name}.csv.gz", low_memory=False)
    for column in times:
        table[column] = pd.to_datetime(table[column], utc=True, format="ISO8601").dt.tz_localize(None)
    return table


def same_day() -> dict:
    events = failures(read("messages", "published", "start", "stop"), read("flows", "Minutes5UTC"))
    events = balancing_after(events, read("balancing", "TimeUTC"))
    hours = [f"h{n}" for n in range(-2, 6)]

    def side(rows: pd.DataFrame) -> dict:
        size = rows["lost"].abs()
        return {"count": len(rows), "mean_mw": round(size.mean()), "largest_mw": round(size.max()), "average": round(rows["first_two"].mean()),
                "range": [round(v) for v in likely(rows["first_two"].to_numpy(), np.mean)], "middle": round(rows["first_two"].median()),
                "over_100": round(float((rows["first_two"].abs() > 100).mean()), 2), "hours": [round(rows[h].mean()) for h in hours],
                "hours_middle": [round(rows[h].median()) for h in hours]}

    short, long = events[events["lost"] > 0], events[events["lost"] < 0]
    pairs = short[["first_two", "lost"]].to_numpy()
    ratio = lambda rows: rows[:, 0].sum() / rows[:, 1].sum()  # noqa: E731
    listed = [{"time": f"{e.time:%Y-%m-%dT%H:%MZ}", "area": e.area, "unit": e.unit, "kind": e.kind, "lost": round(e.lost), "price": round(e.first_two)}
              for e in events.sort_values("time", ascending=False).itertuples()]
    return {"first_day": f"{events['time'].min():%Y-%m-%d}", "last_day": f"{events['time'].max():%Y-%m-%d}", "short": side(short), "long": side(long),
            "per_mw": round(float(ratio(pairs)), 2), "per_mw_range": [round(v, 2) for v in likely(pairs, ratio)], "events": listed}


def days_after(limits: pd.DataFrame) -> dict:
    prices = read("prices", "time").pivot_table(index="time", columns="area", values="price").resample("h").mean()
    weather = {area: part.set_index("HourUTC")[["demand", "wind_and_sun"]].reindex(prices.index)
               for area, part in read("weather", "HourUTC").groupby("PriceArea")}
    lines, found = read("lines", "HourUTC"), {}
    for area, other in (("DK1", "DK2"), ("DK2", "DK1")):
        capacity = {}
        for hub, neighbour in HUBS[area].items():
            old = lines[(lines["PriceArea"] == area) & (lines["ConnectedArea"] == neighbour)].drop_duplicates("HourUTC").set_index("HourUTC")
            sides = []
            for before, after in ((old["ImportCapacity"], -limits[f"min_{area}_{hub}"]), (old["ExportCapacity"].abs(), limits[f"max_{area}_{hub}"])):
                joined = pd.concat([before[before.index < OFFICIAL_UNTIL], after[after.index >= FLOW_BASED]]).reindex(prices.index)
                sides.append(joined)
            capacity[neighbour] = tuple(sides)
        changes = capacity_changes(area, prices, capacity)
        # The two sources measure capacity differently, so the days across the change are not compared.
        changes[(changes.index >= OFFICIAL_UNTIL) & (changes.index < FLOW_BASED + pd.Timedelta(days=1))] = np.nan
        found[area] = price_per_gigawatt(area, prices, weather[area], weather[other], changes)
        since = changes.index >= FLOW_BASED + pd.Timedelta(days=1)
        found[area]["since_flow_based"] = price_per_gigawatt(area, prices[since], weather[area][since], weather[other][since], changes[since])["cable_in"]
    return {"first_day": f"{prices.index[0]:%Y-%m-%d}", "last_day": f"{prices.index[-1]:%Y-%m-%d}", **found}


def every_combination(hour: tuple[str, pd.DataFrame]) -> list[tuple]:
    rows = []
    for size in range(len(CABLES) + 1):
        for out in combinations(range(len(CABLES)), size):
            names = tuple(CABLES[i] for i in out)
            rows.append((hour[0], sum(1 << i for i in out), *furthest(hour[1], "DK1", names), *furthest(hour[1], "DK2", names)))
    return rows


def flow_based(limits: pd.DataFrame) -> dict:
    domain = read("domain")
    with ProcessPoolExecutor() as pool:
        rows = [row for part in pool.map(every_combination, list(domain.groupby("dateTimeUtc"))) for row in part]
    reach = pd.DataFrame(rows, columns=["time", "out", "west_in", "west_out", "east_in", "east_out"]).set_index(["out", "time"]).dropna()
    whole = reach.loc[0]
    published = limits.reindex(pd.to_datetime(whole.index, utc=True).tz_localize(None))
    ours = whole.to_numpy()
    theirs = np.column_stack([-published["min_DK1"], published["max_DK1"], -published["min_DK2"], published["max_DK2"]])
    miss = np.nanmax(np.abs(ours - theirs))
    # What is left, in the middle of the hours. Losses are taken within each hour first, so they cannot be mixed up.
    left = {str(out): [round(v) for v in (whole.median() - (whole - reach.loc[out]).median())] for out in range(1 << len(CABLES))}

    # The cable to Norway was partly out of service for much of the year, so also count only the hours when all of it could run.
    ready = (published["max_DK1_SK"] >= 1600).to_numpy()
    norway = {"hours": int(ready.sum()), "lost_import": round(float((whole["west_in"] - reach.loc[1, "west_in"])[ready].median()))}

    # Days when one cable's limit really fell or rose by 300 MW or more while the others stayed.
    daily = limits.groupby(limits.index.date).mean().diff()
    hubs = [f"min_{name}" for name in CABLES]
    real = {}
    for name in CABLES:
        others = [h for h in hubs if h != f"min_{name}" and h[:7] == f"min_{name}"[:7]]
        days = daily[(daily[f"min_{name}"].abs() >= 300) & (daily[others].abs().max(axis=1) < 150 if others else True)]
        # Weighted by direction: how far the total followed the cable, on average.
        follow = float((days[f"min_{name[:3]}"] * np.sign(days[f"min_{name}"])).sum() / days[f"min_{name}"].abs().sum()) if len(days) else None
        real[name] = {"days": len(days), "follow": None if follow is None else round(follow, 2)}

    shadow = read("shadow", "dateTimeUtc")
    danish = shadow[shadow["tso"].eq("ENERGINET")].copy()
    # Hours before 1 October 2025, quarter-hours after; count time and not rows.
    danish["hours"] = np.where(danish["dateTimeUtc"] < pd.Timestamp("2025-09-30 22:00"), 1.0, 0.25)
    times = pd.Series(shadow["dateTimeUtc"].unique())
    total = np.where(times < pd.Timestamp("2025-09-30 22:00"), 1.0, 0.25).sum()
    full = danish.drop_duplicates(["dateTimeUtc", "cnecName"]).groupby("cnecName")["hours"].sum() / total
    return {"first_day": f"{pd.to_datetime(whole.index[0]):%Y-%m-%d}", "last_day": f"{pd.to_datetime(whole.index[-1]):%Y-%m-%d}", "hours": len(whole),
            "largest_miss_mw": round(float(miss), 1), "cables": CABLES, "left": left, "norway_whole": norway, "real_days": real,
            "full": [{"name": name, "share": round(float(share), 3)} for name, share in full.sort_values(ascending=False).head(8).items()]}


def situations() -> dict:
    """Average flows and demand of the past year: all hours, the 5% with the least wind and sun for the demand, and the 5% with the most."""
    flows = read("flows", "Minutes5UTC")
    flows = flows[flows["Minutes5UTC"] >= flows["Minutes5UTC"].max() - pd.Timedelta(days=365)]
    found: dict = {"usual": {}, "calm": {}, "windy": {}}
    hourly = {}
    for area, part in flows.groupby("PriceArea"):
        hours = part.set_index("Minutes5UTC").drop(columns="PriceArea").resample("h").mean()
        cables = [c for c in hours if c.startswith("Exchange")]
        green = hours[["OffshoreWindPower", "OnshoreWindPower", "SolarPower"]].sum(axis=1)
        hours["demand"] = green + hours[["ProductionLt100MW", "ProductionGe100MW"]].sum(axis=1) + hours[cables].sum(axis=1)
        hours["needed"] = hours["demand"] - green
        hourly[area] = hours[hours["demand"].between(500, 7000)]  # leaves out hours with broken readings
    needed = (hourly["DK1"]["needed"] + hourly["DK2"]["needed"]).dropna()  # the same hours for both, so the flows between them agree
    picked = {"usual": needed.index, "calm": needed.index[needed >= needed.quantile(0.95)], "windy": needed.index[needed <= needed.quantile(0.05)]}
    for name, when in picked.items():
        for area, hours in hourly.items():
            row = hours.loc[when].mean()
            found[name][area] = {"demand": round(row["demand"]), "cables": {c[8:]: round(row[c]) for c in hours if c.startswith("Exchange") and np.isfinite(row[c])}}
    return found


def main() -> None:
    limits = read("limits", "dateTimeUtc").drop_duplicates("dateTimeUtc").set_index("dateTimeUtc")
    exact = limits[[c for c in limits if "DK" in c]].astype(float)
    hourly = exact.resample("h").mean()
    result = {"built": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}", "same_day": same_day(), "days_after": days_after(hourly), "flow_based": flow_based(exact),
              "situations": situations(),
              "blackout": {"dkk_per_kwh": VOLL, "event_2003": {**BLACKOUT_2003, "million_dkk": round(blackout_cost(BLACKOUT_2003["gwh"] * 1000, 1, VOLL) / 1e6)}}}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    result["same_day"]["events"] = result["same_day"]["events"][:4]
    result["flow_based"]["left"] = {k: v for k, v in result["flow_based"]["left"].items() if k in ("0", "1", "2", "4", "8", "16", "32", "63")}
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
