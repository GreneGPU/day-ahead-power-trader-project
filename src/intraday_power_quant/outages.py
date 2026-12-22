"""Outages of cables and power plants as they were known before each day-ahead auction.

Companies must publish outages as urgent market messages, and every later change is a new version with its own
publication time. For each delivery day only the versions published before the auction are used, so a cable that
failed in the afternoon, or a repair that was later moved, does not leak into the forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DANISH = "Europe/Copenhagen"
AUCTION_CUTOFF = pd.Timedelta(hours=11, minutes=30)  # half an hour before the auction closes at 12:00
CANCELLED = 3
PLANT_FUELS = {1, 2, 3, 4, 5, 6, 7, 8, 9}  # fuel codes for plants that burn something
FUEL_GROUPS = {16: "sun", 18: "wind", 19: "wind"}
GROUPS = ["cables_in", "cables_out", "plants", "wind", "sun"]


def _unit(kind: str, unit: dict) -> tuple[str, str] | None:
    """The group and a name for the unit; None when it is not part of western Denmark."""
    if kind == "transmissionUnits":
        source, target = unit.get("inAreaName") or "", unit.get("outAreaName") or ""
        if "→" in (unit.get("name") or ""):
            source, target = (part.strip() for part in unit["name"].split("→", 1))
        other = target if source == "DK1" else source
        if "DK1" not in (source, target):
            return None
        other = other.split("-")[0].rstrip("0123456789") if other != "DK2" else other  # DE-LU and DE-TenneT are one border
        return ("cables_out" if source == "DK1" else "cables_in"), other
    if unit.get("areaName") not in (None, "DK1"):
        return None
    fuel = unit.get("fuelType")
    group = FUEL_GROUPS.get(fuel, "plants" if fuel in PLANT_FUELS else None)
    return (group, unit.get("name") or "") if group else None


def message_rows(messages: list[dict]) -> pd.DataFrame:
    """One row per message version, unit and period, with the megawatts missing."""
    rows = []
    for message in messages:
        head = (message["messageId"], message["version"], message["publicationDate"], message.get("eventStatus") == CANCELLED)
        found = False
        # A message about a generating unit can also name its whole plant; count the unit only.
        kinds = ["transmissionUnits", "generationUnits" if message.get("generationUnits") else "productionUnits"]
        for kind in kinds:
            for unit in message.get(kind) or []:
                named = _unit(kind, unit)
                for period in (unit.get("timePeriods") or []) if named else []:
                    rows.append((*head, *named, period["eventStart"], period["eventStop"], period.get("unavailableCapacity") or 0.0))
                    found = True
        if not found:  # a version without periods still replaces the one before it
            rows.append((*head, "", "", None, None, 0.0))
    frame = pd.DataFrame(rows, columns=["id", "version", "published", "cancelled", "group", "unit", "start", "stop", "missing"])
    for column in ("published", "start", "stop"):
        frame[column] = pd.to_datetime(frame[column], utc=True, format="ISO8601")
    return frame


def with_replaced(rows: pd.DataFrame) -> pd.DataFrame:
    """Adds when each version was replaced by a later one."""
    versions = rows[["id", "version", "published"]].drop_duplicates(["id", "version"]).sort_values(["id", "version"], ascending=[True, False])
    # The earliest publication among all later versions, in case two arrived out of order.
    later = versions.groupby("id")["published"].cummin().groupby(versions["id"]).shift()
    versions["replaced"] = later.fillna(pd.Timestamp("2200-01-01", tz="UTC"))
    return rows.merge(versions[["id", "version", "replaced"]], on=["id", "version"])


def missing_capacity(rows: pd.DataFrame, times: pd.DatetimeIndex, cutoff: pd.Timedelta = AUCTION_CUTOFF) -> pd.DataFrame:
    """Megawatts missing per group at each delivery time, from what was published before that day's auction.

    Two messages about the same unit at the same time count once, with the larger figure.
    """
    result = pd.DataFrame(0.0, index=times, columns=GROUPS)
    rows = with_replaced(rows)
    rows = rows[~rows["cancelled"] & (rows["missing"] > 0)]
    days = times.tz_convert(DANISH).normalize()
    codes, unique_days = pd.factorize(days)
    order = np.argsort(codes, kind="stable")
    for where in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        day = unique_days[codes[where[0]]]
        closing = (day.tz_localize(None) - pd.Timedelta(days=1) + cutoff).tz_localize(DANISH).tz_convert("UTC")
        moments = times[where]
        known = rows[(rows["published"] <= closing) & (rows["replaced"] > closing)
                     & (rows["start"] <= moments.max()) & (rows["stop"] > moments.min())]
        for group, of_group in known.groupby("group"):
            total = np.zeros(len(where))
            for _, of_unit in of_group.groupby("unit"):
                worst = np.zeros(len(where))
                for start, stop, missing in of_unit[["start", "stop", "missing"]].drop_duplicates().itertuples(index=False):
                    worst = np.where((moments >= start) & (moments < stop), np.maximum(worst, missing), worst)
                total += worst
            result.iloc[where, result.columns.get_loc(group)] = total
    return result
