"""What set today's price in western Denmark: the day against the past 30 days, from Energinet's open data.

Energinet publishes its wind forecast at 18:00, six hours after the auction closed, so it stands in for the morning
forecasts that bidders used. Wind is only named as the likely reason when its
forecast was far from usual and the price moved the other way. From August to December 2026 the price moved the
other way on 85% of the days with wind more than 25% from usual.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
import json
import math
from threading import Lock
import time
from zoneinfo import ZoneInfo

from .latest_prices import EARLIER_DAYS as USUAL_DAYS, energinet, price_records

FEWEST_DAYS = 20
FAR = 0.25  # wind this far from usual is worth naming
CLOSE = 0.10  # a price or wind forecast this near usual is called normal
WAIT_AFTER_ERROR = 60
WIND = ("Offshore Wind", "Onshore Wind")
_cache: dict | None = None
_retry_at = 0.0
_lock = Lock()


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _number(value: float) -> str:
    return f"{value:,.0f}".replace("-", "\u2212")


def explain(prices: list[dict], forecasts: list[dict], today: date) -> dict:
    """The day's figures and a few plain sentences. Raises ValueError when the data has holes."""
    by_day: dict[str, dict[str, list[tuple[int, float]]]] = {}
    for row in prices:
        value = float(row["DayAheadPriceDKK"])
        if not math.isfinite(value):
            raise ValueError("Invalid price.")
        by_day.setdefault(row["TimeDK"][:10], {}).setdefault(row["PriceArea"], []).append((int(row["TimeDK"][11:13]), value))
    power: dict[str, dict[str, list[float]]] = {}
    for row in forecasts:
        if row["ForecastDayAhead"] is not None:
            power.setdefault(row["HourDK"][:10], {}).setdefault(row["ForecastType"], []).append(float(row["ForecastDayAhead"]))
    name = today.isoformat()
    home = by_day.get(name, {}).get("DK1", [])
    kinds = (*WIND, "Solar")
    if len(home) < 92 or any(len(power.get(name, {}).get(kind, [])) < 23 for kind in kinds):
        raise ValueError("Today's figures are not complete yet.")
    earlier = [(today - timedelta(days=back)).isoformat() for back in range(1, USUAL_DAYS + 1)]
    price_days = [_mean([v for _, v in by_day[day]["DK1"]]) for day in earlier if len(by_day.get(day, {}).get("DK1", [])) >= 92]
    wind_days = [sum(_mean(power[day][kind]) for kind in WIND) for day in earlier if all(len(power.get(day, {}).get(kind, [])) >= 23 for kind in WIND)]
    if min(len(price_days), len(wind_days)) < FEWEST_DAYS:
        raise ValueError("Too few earlier days to compare with.")

    price, usual_price = _mean([v for _, v in home]), _mean(price_days)
    wind, usual_wind = sum(_mean(power[name][kind]) for kind in WIND), _mean(wind_days)
    change = price / usual_price - 1 if usual_price > 0 else math.nan
    windier = wind / usual_wind - 1
    hours = {hour: _mean([v for h, v in home if h == hour]) for hour in {h for h, _ in home}}
    dearest, cheapest = max(hours, key=hours.get), min(hours, key=hours.get)

    level = f"Power costs {_number(price)} DKK/MWh on average today"
    if math.isnan(change):
        level += "."
    elif abs(change) < CLOSE:
        level += ", close to the past 30 days."
    else:
        level += f", {abs(change):.0%} {'more' if change > 0 else 'less'} than over the past 30 days."
    amount = f"{abs(windier):.0%} {'more' if windier > 0 else 'less'} wind than usual"
    normal_price = math.isnan(change) or abs(change) < CLOSE
    if abs(windier) < CLOSE:
        reason = "The wind forecast was close to usual" + ("." if normal_price else ", so the reason lies elsewhere.")
    elif abs(windier) < FAR and not normal_price and (windier > 0) != (change > 0):
        reason = f"The forecast had {amount}, which is probably only part of the reason."
    elif normal_price:
        reason = f"The forecast had {amount}, but the price hardly moved."
    elif (windier > 0) != (change > 0):
        reason = f"The likely reason is wind: the forecast had {amount}."
    else:
        reason = f"Wind does not explain it: the forecast had {amount}, which normally moves the price the other way."
    sentences = [level, reason]
    germany = [v for _, v in by_day[name].get("DE", [])]
    german_price = _mean(germany) if len(germany) == len(home) else None
    if german_price is not None:
        near = abs(german_price - price) < max(20, 0.03 * abs(price))
        sentences.append("Germany paid almost the same." if near else
                         f"Germany paid {_number(abs(german_price - price))} DKK {'more' if german_price > price else 'less'}.")
    sentences.append(f"The most expensive hour starts at {dearest:02d}:00 ({_number(hours[dearest])}), the cheapest at {cheapest:02d}:00 ({_number(hours[cheapest])}).")
    return {"day": name, "text": " ".join(sentences), "price": round(price), "usual_price": round(usual_price), "wind_mw": round(wind),
            "usual_wind_mw": round(usual_wind), "german_price": None if german_price is None else round(german_price), "compared_days": len(price_days)}


def price_today() -> dict:
    """Worked out once per Danish day and server, because the auction's prices do not change."""
    global _cache, _retry_at
    with _lock:
        today = datetime.now(ZoneInfo("Europe/Copenhagen")).date()
        if _cache is not None and _cache["day"] == today.isoformat():
            return _cache
        if time.monotonic() < _retry_at:
            raise ValueError("Waiting before asking again.")
        try:
            forecasts = energinet("Forecasts_Hour", {
                "start": (today - timedelta(days=USUAL_DAYS)).isoformat(), "end": (today + timedelta(days=1)).isoformat(),
                "filter": json.dumps({"PriceArea": ["DK1"]}), "columns": "HourDK,ForecastType,ForecastDayAhead", "limit": 0})
            _cache = explain(price_records()[0], forecasts, today)
        except (OSError, ValueError, KeyError, TypeError):
            _retry_at = time.monotonic() + WAIT_AFTER_ERROR
            raise
        return _cache
