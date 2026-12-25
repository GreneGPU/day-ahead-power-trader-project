"""What it costs when a cable or a power plant in Denmark fails without warning.

Four questions, each with its own data:

1. The same day: what did the balancing price do after real failures? (Nord Pool's messages, Energinet's readings)
2. The days after: how much does the auction price move when capacity is missing? (Energinet, JAO)
3. The flow-based market: how much less can Denmark import and export? (JAO's published limits)
4. A blackout: energy not delivered, times what the Danish Energy Agency says a lost kilowatt-hour costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BORDERS = {"NO2": "Norway", "SE3": "Sweden", "NL": "Netherlands", "GB": "GreatBritain", "DK2": "GreatBelt"}
EAST_GERMANY = {"DE-LU", "DE-50Hertz"}
EAST_PLANTS = {"AVV1", "AVV2", "Blok 4", "KYV21", "KYV22", "Avedoerevaerket", "Amagervaerket", "Kyndbyvaerket"}
BURNS = {1, 2, 3, 4, 5, 6, 7}  # fuel codes for plants that burn something
SMALLEST = {"cable": 140, "plant": 120}  # MW that must disappear before it counts
NEIGHBOURS = ["DE", "NO2", "SE3", "SE4"]
# A cable shows up as one hub in each of the two areas it joins, and what leaves one arrives in the other.
SAME_CABLE = [("DK1_SK", "NO2_SK"), ("DK1_KS", "SE3_KS"), ("DK1_SB", "DK2_SB"), ("SE3_FS", "FI_FS"), ("SE3_SWL", "SE4_SWL")]


# 1. The same day

def border(area: str | None, to: str | None) -> tuple[str, str] | None:
    """The area and the reading that a message about a cable belongs to. Alternating-current borders are left out:
    their flow moves to the lines that are left, so a failure does not show in the reading."""
    ends = {area, to}
    if "DK1" in ends:
        other = next(iter(ends - {"DK1"}), None)
        return ("DK1", BORDERS[other]) if other in BORDERS else None
    if "DK2" in ends and ends & EAST_GERMANY:
        return "DK2", "Germany"
    return None


def cable_step(flow: pd.Series, said: pd.Timestamp) -> tuple[pd.Timestamp, float, float] | None:
    """The largest sudden and lasting fall in a cable's flow around the time the message gives: when, before and after."""
    minutes = lambda n: pd.Timedelta(minutes=n)  # noqa: E731
    window = flow[said - minutes(55):said + minutes(60)]
    values, best = window.to_numpy(float), None
    for k in range(3, len(values) - 6):
        if not said - minutes(35) <= window.index[k] <= said + minutes(20):
            continue
        before, after = np.median(values[k - 3:k]), np.median(values[k + 1:k + 6])
        lost = abs(before) - after * np.sign(before)
        if not np.isfinite(lost) or after * np.sign(before) < -80:  # the flow turned, which is a plan and not a failure
            continue
        at_once = max(abs(values[k] - values[k - 1]), abs(values[k + 1] - values[k - 1]))
        if lost >= SMALLEST["cable"] and at_once >= 0.75 * lost and (best is None or lost > best[3]):
            best = window.index[k], float(before), float(after), lost
    return best[:3] if best else None


def plant_step(output: pd.Series, said: pd.Timestamp) -> tuple[pd.Timestamp, float, float] | None:
    """The largest fall over 15 minutes in the area's large plants around the time the message gives."""
    change = output[said - pd.Timedelta(minutes=30):said + pd.Timedelta(minutes=45)].diff(3).dropna()
    if len(change) < 8 or -change.min() < SMALLEST["plant"]:
        return None
    end = change.idxmin()
    return end - pd.Timedelta(minutes=10), float(output[end - pd.Timedelta(minutes=15)]), float(output[end])


def failures(messages: pd.DataFrame, flows: pd.DataFrame) -> pd.DataFrame:
    """Failures that nobody was told about beforehand and that show in the readings.

    Megawatts lost are positive when Denmark lost power it was receiving, and negative when it lost a way out.
    """
    readings = {area: part.drop_duplicates("Minutes5UTC").set_index("Minutes5UTC").sort_index().drop(columns="PriceArea").asfreq("5min")
                for area, part in flows.groupby("PriceArea")}
    first = min(part.index[0] for part in readings.values()) + pd.Timedelta(hours=2)
    known = messages[messages["unplanned"] & (messages["start"] >= first)].sort_values(["version", "published"])
    found = []
    for (_, start, area, to), part in known[known["cable"]].groupby(["id", "start", "area", "to"], sort=False):
        place = border(area, to)
        step = cable_step(readings[place[0]][f"Exchange{place[1]}"], start) if place else None
        if step:
            found.append((*place, "cable", *step, part["published"].min(), part["reason"].iloc[0]))
    plants = known[~known["cable"] & known["fuel"].isin(BURNS) & (known["missing"] >= 140)]
    for _, part in plants.groupby("id", sort=False):
        row = part.iloc[0]
        area = "DK2" if row["name"] in EAST_PLANTS else row["area"]
        step = plant_step(readings[area]["ProductionGe100MW"], row["start"]) if area in readings else None
        if step:
            found.append((area, row["name"], "plant", *step, row["published"], row["reason"]))
    table = pd.DataFrame(found, columns=["area", "unit", "kind", "time", "before", "after", "published", "reason"])
    table["lost"] = table["before"] - table["after"]
    if table.empty:
        return table
    late = (table["published"] - table["time"]).dt.total_seconds() / 60
    table = table[late.between(-5, 150)].sort_values(["time", "published"])
    # One cable can have a message per direction and per company; count what happens within 90 minutes once.
    gap = table.groupby(["area", "unit"])["time"].diff()
    return table[~(gap < pd.Timedelta(minutes=90))].reset_index(drop=True)


def balancing_after(events: pd.DataFrame, balancing: pd.DataFrame) -> pd.DataFrame:
    """How far the balancing price was above the auction price, in the hour before and the hours after each failure."""
    above = {}
    for area, part in balancing.groupby("PriceArea"):
        part = part.drop_duplicates("TimeUTC").set_index("TimeUTC").sort_index().asfreq("15min")
        above[area] = part["ImbalancePriceEUR"] - part["SpotPriceEUR"]
    spans = {"hour_before": (-4, 0), "first_two": (0, 8), **{f"h{n}": (4 * n, 4 * n + 4) for n in range(-2, 6)}}
    rows = []
    for event in events.itertuples():
        start = event.time.floor("15min")
        rows.append({name: above[event.area].reindex(pd.date_range(start + a * pd.Timedelta(minutes=15), periods=b - a, freq="15min")).mean()
                     for name, (a, b) in spans.items()})
    return events.join(pd.DataFrame(rows, events.index)).dropna(subset="first_two")


def likely(values: np.ndarray, measure, draws: int = 4000) -> list[float]:
    """The middle 95% of a measure when the rows are drawn again."""
    picked = np.random.default_rng(1).integers(0, len(values), (draws, len(values)))
    return [float(q) for q in np.quantile([measure(values[rows]) for rows in picked], [0.025, 0.975])]


# 2. The days after

def regression(table: pd.DataFrame, target: str, inputs: list[str]) -> pd.DataFrame:
    """Ordinary least squares with standard errors that allow the errors of a whole week to hang together."""
    rows = table[[target, *inputs]].dropna()
    rows = rows - rows.mean()
    x, y = rows[inputs].to_numpy(), rows[target].to_numpy()
    size = np.linalg.lstsq(x, y, rcond=None)[0]
    week = (rows.index - pd.Timestamp("2020-01-06")).days // 7
    scores = pd.DataFrame(x * (y - x @ size)[:, None]).groupby(np.asarray(week)).sum().to_numpy()
    inverse = np.linalg.inv(x.T @ x)
    return pd.DataFrame({"size": size, "error": np.sqrt(np.diag(inverse @ scores.T @ scores @ inverse))}, inputs)


def capacity_changes(area: str, prices: pd.DataFrame, capacity: dict[str, tuple[pd.Series, pd.Series]]) -> pd.DataFrame:
    """Gigawatts of cable gained since the same hour the day before, on the borders where power flowed in and out.

    ``capacity`` holds import and export capacity per neighbour. The price gap of the day before gives the direction.
    """
    total = pd.DataFrame(0.0, prices.index, ["way_in", "way_out"])
    before = prices.shift(24)
    for neighbour, (way_in, way_out) in capacity.items():
        gap = before[area] - before[neighbour]
        total["way_in"] += (way_in.diff(24) / 1000).where(gap > 1, 0)
        total["way_out"] += (way_out.diff(24) / 1000).where(gap < -1, 0)
    return total


def price_per_gigawatt(area: str, prices: pd.DataFrame, own: pd.DataFrame, other: pd.DataFrame, changes: pd.DataFrame) -> dict:
    """EUR/MWh that the auction price moves when 1,000 MW is lost, as a low and a high answer.

    The low one holds the neighbours' prices still, so it only sees Denmark drift away from them. The high one lets
    them move too, and then picks up some weather that Denmark shares with them. The truth should be in between.
    """
    day = prices.diff(24)
    day["output"], day["output_other"] = own["wind_and_sun"].diff(24) / 1000, other["wind_and_sun"].diff(24) / 1000
    day["demand"] = own["demand"].diff(24) / 1000
    day = day.join(changes)
    inputs = ["output", "output_other", "demand", "way_in", "way_out"]
    low, high = regression(day, area, inputs + NEIGHBOURS), regression(day, area, inputs)
    # Losing output or a way in is a fall in the input, hence the sign. Losing a way out lowers the price.
    signs = {"plant": ("output", -1), "cable_in": ("way_in", -1), "cable_out": ("way_out", -1)}
    found = {"hours": int(day[[area, *inputs]].dropna().shape[0])}
    for name, (column, sign) in signs.items():
        a, b = low.loc[column], high.loc[column]
        ends = sorted([sign * a["size"], sign * b["size"]])
        limits = [sign * a["size"] - 1.96 * a["error"], sign * a["size"] + 1.96 * a["error"], sign * b["size"] - 1.96 * b["error"], sign * b["size"] + 1.96 * b["error"]]
        found[name] = {"middle": round(sum(ends) / 2, 1), "estimates": [round(v, 1) for v in ends], "range": [round(min(limits), 1), round(max(limits), 1)]}
    return found


# 3. The flow-based market

def furthest(limits: pd.DataFrame, hub: str, out: tuple[str, ...] = ()) -> tuple[float, float]:
    """The most an area can import and export within one hour's limits, with some of its cables out of service.

    Every limit says how much of each area's surplus runs over one line, and how much room that line has. Without
    cables taken out this gives the same numbers as JAO publishes.
    """
    from scipy.optimize import linprog

    columns = [c for c in limits if c.startswith("ptdf_")]
    hubs = [c[5:] for c in columns]
    place = {name: i for i, name in enumerate(hubs)}
    west = np.array([1.0 if name.startswith("DK1") else 0.0 for name in hubs])
    equal = [west, 1 - west]  # the two grids that are not joined by alternating current each add up to zero
    for pair in SAME_CABLE:
        row = np.zeros(len(hubs))
        row[[place[name] for name in pair]] = 1
        equal.append(row)
    for name in out:
        row = np.zeros(len(hubs))
        row[place[name]] = 1
        equal.append(row)
    found = []
    for direction in (1, -1):
        goal = np.zeros(len(hubs))
        goal[place[hub]] = direction
        answer = linprog(goal, A_ub=limits[columns].fillna(0).to_numpy(float), b_ub=limits["ram"].to_numpy(float), A_eq=np.array(equal),
                         b_eq=np.zeros(len(equal)), bounds=(None, None), method="highs")
        found.append(-answer.fun if answer.status == 0 else np.nan)
    return found[0], found[1]


# 4. A blackout

def blackout_cost(demand_mw: float, hours: float, per_kwh: float) -> float:
    """Kroner lost when nobody in an area has power."""
    return demand_mw * 1000 * hours * per_kwh
