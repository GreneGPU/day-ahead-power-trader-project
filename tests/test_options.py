"""Options: values from the past only, payments that match the contract, trades saved in time."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from intraday_power_quant.options import CONTRACTS, MARGIN, POWER_MW, day_hours, quotes, settle
from intraday_power_quant.paper import DKK
from intraday_power_quant.stages import DANISH

FOLDER = Path(__file__).resolve().parents[1] / "public" / "data" / "options"
DAY = "2026-11-20"


def series(noise=8.0, seed=1):
    index = pd.date_range("2026-08-01", periods=24 * 130, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    price = pd.Series(100 + 30 * np.sin(np.arange(len(index)) / 24 * 2 * np.pi) + np.repeat(rng.normal(0, 25, 130), 24), index)
    gap = pd.Series(np.repeat(rng.normal(5, 20, 130), 24), index)
    real = {"price": price, "gap": gap}
    return real, {name: s + rng.normal(0, noise, len(s)) for name, s in real.items()}


def test_a_quote_never_sees_the_day_itself():
    real, ours = series()
    later = {name: s.where(s.index < day_hours(DAY)[0], 900.0) for name, s in real.items()}
    assert quotes(DAY, ours, real) == quotes(DAY, ours, later)


def test_the_days_when_the_clocks_change_can_be_valued():
    real, ours = series()
    assert len(day_hours("2026-10-25")) == 25 and set(quotes("2026-10-25", ours, real)["contracts"]) == set(CONTRACTS)


def test_values_fit_together():
    real, ours = series()
    found = quotes(DAY, ours, real)["contracts"]
    for key in ("value", "price"):
        assert found["Cap"][key] + found["Floor"][key] == pytest.approx(found["Straddle"][key], abs=0.02)
    assert set(found) == set(CONTRACTS) and all(c["value"] >= 0 for c in found.values())


def test_a_good_forecast_is_worth_what_it_pays():
    real, ours = series(noise=2.0)
    for day in ("2026-11-10", "2026-11-15", DAY):
        quote = quotes(day, ours, real)
        for name, result in settle(day, quote, real).items():
            assert quote["contracts"][name]["value"] == pytest.approx(result["paid"], abs=2.5)


def test_settlement_pays_the_contract_less_its_price_and_the_margin():
    real = {"price": pd.Series(130.0, day_hours(DAY)), "gap": pd.Series(-4.0, day_hours(DAY))}
    quote = {"strike": 100.0, "contracts": {name: {"value": 0, "price": 10.0, "trade": trade} for name, trade in zip(CONTRACTS, (1, -1, 0, 1, 1))}}
    found = settle(DAY, quote, real)
    whole = POWER_MW * 24 * DKK
    assert [found[name]["paid"] for name in CONTRACTS] == [30, 0, 30, 0, 4]
    assert [found[name]["profit"] for name in CONTRACTS] == [round(whole * v) for v in (20 - 10 * MARGIN, 10 - 10 * MARGIN, 0, -10 - 10 * MARGIN, -6 - 10 * MARGIN)]


def test_published_options_were_saved_in_time_and_add_up():
    board = json.loads((FOLDER / "summary.json").read_text(encoding="utf-8"))
    days = len(pd.date_range(board["first"], board["last"]))
    for contract in board["contracts"].values():
        assert contract["total"] == pytest.approx(contract["per_day"] * days, abs=days) and contract["bought"] + contract["sold"] <= days
        sold = (contract["average_price"] * (1 - MARGIN) - contract["average_paid"]) * POWER_MW * 24 * DKK * days
        assert contract["always_sell"] == pytest.approx(sold, abs=25_000)  # the averages are rounded
    for path in FOLDER.glob("20??-??-??.json"):
        file = json.loads(path.read_text(encoding="utf-8"))
        made = pd.Timestamp(file["made"]).tz_convert(DANISH)
        assert file["day"] == path.stem and made.date() == (pd.Timestamp(path.stem) - pd.Timedelta(days=1)).date() and made.hour < 12
        assert len(file["gap_forecast"]) == len(day_hours(path.stem))
