"""Paper trading and the morning note: orders made in time from the forecast alone, honest accounts, reasons that add up."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from intraday_power_quant.note import REASONS, adjusted, day_rows, tomorrow, why, with_wind_and_sun  # noqa: E402
from intraday_power_quant.paper import BATTERY, BOOK, DKK, EMPTY, FIRST_EFFICIENCY, OTHERS, RESERVES, STRATEGIES, TOGETHER, TRADED, change_strategy, day_times, expected_demand, follow, gas_known, lab_results, orders, profit, reserve_pay, rules_on, strategy_on, trade, with_reserves  # noqa: E402
from intraday_power_quant.stages import DANISH  # noqa: E402

PAPER, NOTES = ROOT / "public" / "data" / "paper", ROOT / "public" / "data" / "notes"
ORDERS = sorted(PAPER.glob("20??-??-??.json"))
LOG = json.loads((PAPER / "strategy.json").read_text(encoding="utf-8"))["changes"]


def prices(days=4, seed=1):
    times = pd.date_range(pd.Timestamp("2026-11-01", tz=DANISH), periods=96 * days, freq="15min").tz_convert("UTC")
    return pd.Series(90 + 40 * np.sin(np.arange(len(times)) / 96 * 2 * np.pi) + np.random.default_rng(seed).normal(0, 8, len(times)), times)


def test_the_battery_keeps_within_its_limits_and_the_orders_do_not_see_later_forecasts():
    price, stored = prices(), dict(EMPTY)
    changed = price.copy()
    changed[changed.index >= day_times("2026-11-03")[0]] += 300
    for day in ("2026-11-01", "2026-11-02"):
        done, left = orders(day, price, 28.0, stored)
        again, _ = orders(day, changed, 28.0, stored)
        for name, power in done.items():
            assert (power == again[name]).all() and np.abs(power).max() <= BATTERY.power_mw + 1e-9
            level = stored[name] + np.cumsum(np.where(power < 0, -power * BATTERY.charge_efficiency, -power / BATTERY.discharge_efficiency) / 4)
            assert level.min() > -1e-6 and level.max() < BATTERY.capacity_mwh + 1e-6 and level[-1] == pytest.approx(left[name], abs=1e-6)
        stored = left


def test_day_by_day_gives_the_same_orders_as_one_long_run():
    from intraday_power_quant.custom_strategy import prepare_custom_signals
    from intraday_power_quant.lab_presets import load_presets, preset_request
    from intraday_power_quant.trading import _simulate_battery_dispatch

    price, stored = prices(), dict(EMPTY)
    frame = pd.DataFrame({"HourUTC": price.index, "Prediction_DKK": price.to_numpy() * DKK, "Hourly_Baseline_DKK": 0.0, "Actual_Price_DKK": 0.0, "gas_price_lag_96": 28.0})
    daily = {name: [] for name in BOOK}
    for day in ("2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"):
        done, stored = orders(day, price, 28.0, stored)
        for name in BOOK:
            daily[name].append(done[name])
    for preset in load_presets():
        if preset["name"] in BOOK:
            signals = prepare_custom_signals(frame, preset_request(preset, "battery"))
            whole = _simulate_battery_dispatch(signals, BATTERY, "HourUTC", "Actual_Price", "Requested_Action")[0]["Dispatch_MW"]
            np.testing.assert_allclose(np.concatenate(daily[preset["name"]]), whole, atol=1e-9)


def test_profit_pays_for_the_energy_and_the_fees():
    power = np.array([-20.0, 0.0, 20.0, 0.0])  # 5 MWh bought at 50, 5 MWh sold at 100
    assert profit(power, np.array([50.0, 1.0, 100.0, 1.0])) == pytest.approx(5 * 50 * DKK - 5 * 115.41 - 5 * 10.71)


def test_gas_is_three_days_old_and_clock_changes_are_handled():
    gas = pd.Series([30.0, 31.0], pd.to_datetime(["2026-11-01", "2026-11-02"], utc=True))
    assert gas_known(gas)["2026-11-05"] == 31.0
    assert len(day_times("2026-10-25")) == 100 and len(day_times("2026-03-29")) == 92


@pytest.mark.parametrize("path", ORDERS, ids=lambda p: p.stem)
def test_saved_orders_were_made_in_time_from_the_published_forecast(path):
    from build_paper import forecasts

    file = json.loads(path.read_text(encoding="utf-8"))
    made = pd.Timestamp(file["made"]).tz_convert(DANISH)
    assert file["day"] == path.stem and made.date() == (pd.Timestamp(path.stem) - pd.Timedelta(days=1)).date() and made.hour < 12
    before = [p for p in ORDERS if p.stem < path.stem]
    earlier = json.loads((before[-1] if before else PAPER / "replay.json").read_text(encoding="utf-8"))
    done, left = orders(path.stem, forecasts(), file["gas"], earlier["stored" if before else "live_start"], file.get("efficiency", FIRST_EFFICIENCY))
    five = file.get("rules", BOOK)
    assert five == rules_on(path.stem, LOG) and set(file["orders"]) == {TOGETHER, *BOOK, *five}
    for name, power in done.items():
        if name not in ("Power vs gas", TOGETHER):  # the gas price is rounded in the file
            np.testing.assert_allclose(file["orders"][name], power, atol=2e-3)
    if "trades" in file:
        assert file["strategy"] == strategy_on(path.stem, LOG)
        start = earlier.get("battery", earlier["stored"][TOGETHER])
        if file["strategy"] not in ("Power vs gas", TOGETHER, "Wind fade", "Residual demand", RESERVES):  # the wind, demand and reserve prices are not in the file
            trades, battery = follow(file["strategy"], start, path.stem, forecasts(), file["gas"], earlier["stored"], file["efficiency"])
            np.testing.assert_allclose(file["trades"], trades, atol=2e-3)
            assert file["battery"] == pytest.approx(battery, abs=2e-3)
    else:  # files from before the strategy could be changed
        assert strategy_on(path.stem, LOG) == TOGETHER


def test_a_change_of_strategy_starts_on_its_day_and_keeps_the_energy_in_the_battery():
    price, days = prices(), ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"]
    gas, night = pd.Series(28.0, days), "Night long, evening short"
    log = [{"first_day": days[0], "strategy": "Forecast momentum"}, {"first_day": days[2], "strategy": night}]
    daily = trade(days, price, gas, price, changes=log)[0]
    assert (daily[TRADED][:2] == daily["Forecast momentum"][:2]).all()
    left = dict(EMPTY)
    for day in days[:2]:
        left = orders(day, price, 28.0, left)[1]
    power, battery = follow(night, left["Forecast momentum"], days[2], price, 28.0, left)
    assert profit(power, price.reindex(day_times(days[2]))) == pytest.approx(daily[TRADED].iloc[2])
    level = left["Forecast momentum"] + np.cumsum(np.where(power < 0, -power * BATTERY.charge_efficiency, -power / BATTERY.discharge_efficiency) / 4)
    assert level.min() > -1e-6 and level.max() < BATTERY.capacity_mwh + 1e-6 and level[-1] == pytest.approx(battery, abs=1e-6)


def test_a_swap_of_one_of_the_five_starts_on_its_day_and_keeps_the_energy_in_the_battery():
    price, days = prices(), ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"]
    gas, out, into = pd.Series(28.0, days), "Forecast momentum", "Wide-spread days only"
    five = [into if name == out else name for name in BOOK]
    log = [{"first_day": days[0], "strategy": TOGETHER}, {"first_day": days[2], "strategy": TOGETHER, "rules": five}]
    assert rules_on(days[1], log) == BOOK and rules_on(days[2], log) == five
    daily = trade(days, price, gas, price, changes=log)[0]
    assert (daily[TRADED][:2] == daily[TOGETHER][:2]).all() and set(daily) == {*BOOK, TOGETHER, TRADED}
    stored = dict(EMPTY)
    for day in days[:2]:
        stored = orders(day, price, 28.0, stored)[1]
    battery = stored[TOGETHER]
    for day in days[2:]:  # as the daily job does it, from what the day before saved
        power, battery = follow(TOGETHER, battery, day, price, 28.0, stored, rules=five)
        done, stored = orders(day, price, 28.0, stored, rules=five)
        assert set(done) == {*BOOK, TOGETHER, into} and np.abs(power).max() <= BATTERY.power_mw + 1e-9
        assert profit(power, price.reindex(day_times(day))) == pytest.approx(daily[TRADED][day])


def test_only_a_rule_among_the_five_can_be_swapped_and_only_for_one_that_is_not():
    now, start = pd.Timestamp("2026-12-28 09:00", tz=DANISH), [{"made": "", "first_day": "2026-12-25", "strategy": TOGETHER, "note": ""}]
    log = change_strategy(start, TOGETHER, "", now, "2026-12-28", "Forecast momentum", "Wind fade")
    assert log[-1]["rules"] == ["Wind fade" if name == "Forecast momentum" else name for name in BOOK] and rules_on("2026-12-28", log) == BOOK
    for strategy, out, into in [(TOGETHER, "Forecast momentum", "Residual demand"), (TOGETHER, "Wind fade", "Power vs gas"), (TOGETHER, "Wind fade", ""), (TOGETHER, "", "Residual demand"), ("Wind fade", "Wind fade", "Residual demand"), (TOGETHER, "Wind fade", TOGETHER), (TOGETHER, "Wind fade", RESERVES)]:
        with pytest.raises(ValueError):
            change_strategy(log, strategy, "", now, "2026-12-28", out, into)


def hourly_inputs(price):
    hours = price.index[::4]
    rng = np.random.default_rng(3)
    return pd.DataFrame({"wind": rng.uniform(0, 4000, len(hours)), "sun": 200.0, "demand": 3000.0}, hours)


@pytest.mark.parametrize("name", OTHERS)
def test_every_other_rule_can_be_traded_and_day_by_day_equals_its_result_in_one_run(name):
    price, days = prices(), ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"]
    gas, inputs, battery, profits = pd.Series(28.0, days), hourly_inputs(price), 0.0, []
    for day in days:
        power, left = follow(name, battery, day, price, 28.0, dict(EMPTY), inputs=inputs)
        level = battery + np.cumsum(np.where(power < 0, -power * BATTERY.charge_efficiency, -power / BATTERY.discharge_efficiency) / 4)
        assert np.abs(power).max() <= BATTERY.power_mw + 1e-9 and level.min() > -1e-6 and level.max() < BATTERY.capacity_mwh + 1e-6
        profits.append(profit(power, price.reindex(day_times(day))))
        battery = left
    np.testing.assert_allclose(lab_results(days, price, gas, price, inputs)["battery"][name], profits, atol=1e-6)


def test_rules_with_sizes_use_full_power_only_at_the_extremes():
    power, _ = follow("20% / 20% · 2× in the extreme 5%", 0.0, "2026-11-02", prices(), 28.0, dict(EMPTY))
    assert {12.5, 25.0} <= set(np.abs(power).round(6))


def test_a_rule_is_not_traded_without_what_it_looks_at_and_demand_uses_only_settled_weeks():
    with pytest.raises(ValueError, match="missing"):
        follow("Wind fade", 0.0, "2026-11-02", prices(), 28.0, dict(EMPTY))
    settled = pd.Series(1000.0, pd.date_range("2026-10-01", "2026-10-20", freq="h", tz="UTC"))
    hours = pd.date_range("2026-11-01", periods=24, freq="h", tz="UTC")
    guess = expected_demand(settled, hours)
    assert guess.notna().all() and guess.nunique() == 1 and guess.iloc[0] < 1000
    assert (expected_demand(settled[settled.index < hours[0] - pd.Timedelta(days=20)], hours) == guess).all()


def test_the_lab_results_match_the_paper_trading_and_the_trader_waits_for_the_imbalance_price():
    price, days = prices(), ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"]
    gas, inputs = pd.Series(28.0, days), hourly_inputs(price)
    imbalance = price + 5
    imbalance[day_times("2026-11-03")[-1]] = np.nan  # not out yet
    found = lab_results(days, price, gas, price, inputs, imbalance)
    book = trade(days, price, gas, price)[0]
    for name in BOOK:
        np.testing.assert_allclose(found["battery"][name], book[name], atol=1e-6)
    assert list(found["battery"].index) == days and list(found["prop"].index) == days[:2]
    assert set(found["battery"]) == set(found["prop"]) == {*BOOK, *OTHERS}
    without = lab_results(days, price, gas, price)
    assert not {"Wind fade", "Residual demand"} & set(without["battery"]) and without["prop"].empty
    missing = price[~price.index.isin(day_times(days[1]))]  # a day without a forecast earns nothing
    assert (lab_results(days, missing, gas, price, inputs, imbalance)["prop"].loc[days[1]] == 0).all()


@pytest.mark.parametrize("clock, last_orders, first", [
    ("2026-12-28 09:00", "2026-12-28", "2026-12-29"),  # tomorrow's orders are not written yet
    ("2026-12-28 09:00", "2026-12-29", "2026-12-30"),  # they are
    ("2026-12-28 12:00", "2026-12-28", "2026-12-30"),  # they are not, but the auction is over
])
def test_a_change_never_reaches_orders_already_made(clock, last_orders, first):
    start = [{"made": "", "first_day": "2026-12-25", "strategy": TOGETHER, "note": ""}]
    log = change_strategy(start, "Power vs gas", "a\nreason", pd.Timestamp(clock, tz=DANISH), last_orders)
    assert log[:1] == start and log[1]["first_day"] == first and log[1]["note"] == "a reason"
    assert strategy_on("2026-12-28", log) == TOGETHER and strategy_on(first, log) == "Power vs gas"
    for wrong in ("Power vs gas", "No such rule"):
        with pytest.raises(ValueError):
            change_strategy(log, wrong, "", pd.Timestamp(clock, tz=DANISH), last_orders)


def test_the_log_of_changes_is_in_order_and_the_menu_on_github_has_every_strategy():
    assert LOG[0]["first_day"] == "2026-12-25" and all(change["strategy"] in STRATEGIES for change in LOG)
    assert LOG == sorted(LOG, key=lambda change: change["made"]) == sorted(LOG, key=lambda change: change["first_day"])
    for change in LOG:
        made = pd.Timestamp(change["made"]).tz_convert(DANISH)
        assert made < pd.Timestamp(change["first_day"], tz=DANISH) - pd.Timedelta(hours=12)
    menu = (ROOT / ".github" / "workflows" / "strategy.yml").read_text(encoding="utf-8")
    assert [line.split('"')[1] for line in menu.splitlines() if line.strip().startswith('- "')] == [*STRATEGIES, *BOOK, *OTHERS, *BOOK, *OTHERS]
    assert all(len(set(change["rules"])) == 5 and set(change["rules"]) < {*BOOK, *OTHERS} for change in LOG if "rules" in change)


def test_the_published_accounts_add_up():
    history, board = (json.loads((PAPER / f"{name}.json").read_text(encoding="utf-8")) for name in ("history", "summary"))
    days = pd.date_range(board["first"], board["last"])
    assert board["first"] == history["first"] == "2026-01-01" and len(board["book"]) == len(board["naive"]) == len(days)
    before = (days < board["live_from"]).sum()
    assert (board["book"][:before] == history["daily"][TOGETHER][:before]) != any(change.get("earlier") for change in LOG)
    for day, made in zip(days[before:], board["book"][before:]):  # live days count as their saved orders say, whatever comes before them
        file = PAPER / f"{day:%Y-%m-%d}.json"
        if day < pd.Timestamp("2026-12-28") and file.exists():
            assert made == history["daily"][TOGETHER][(day - pd.Timestamp(history["first"])).days]
    assert abs(sum(board["book"]) - board["traded"]["total"]) <= len(days) and set(board["rules"]) == {*BOOK, *OTHERS, RESERVES}
    assert board["live"]["days"] == (days >= board["live_from"]).sum()
    assert board["perfect_forecast"]["total"] > board["traded"]["total"]
    assert board["traded"]["last_day"] == board["book"][-1] and abs(board["traded"]["last_week"] - sum(board["book"][-7:])) <= 7


def test_the_battery_that_trades_is_paid_for_reserves_from_the_day_it_follows_that_strategy():
    price, days = prices(), ["2026-11-02", "2026-11-03", "2026-11-04"]
    gas, capacity = pd.Series(28.0, days), pd.DataFrame({"fcr": 40.0, "mfrr": 30.0}, price.index[::4])
    log = [{"first_day": days[0], "strategy": "Power vs gas"}, {"first_day": days[1], "strategy": RESERVES}]
    daily = trade(days, price, gas, price, changes=log, capacity=capacity)[0]
    battery = orders(days[0], price, 28.0, dict(EMPTY))[1]["Power vs gas"]
    assert daily[TRADED].iloc[0] == daily["Power vs gas"].iloc[0]
    for day in days[1:]:
        power, chosen, battery = with_reserves(day, price, capacity, battery)
        assert set(chosen) & {"fcr", "mfrr"} and reserve_pay(day, chosen, capacity) > 0
        assert daily[TRADED][day] == pytest.approx(profit(power, price.reindex(day_times(day))) + reserve_pay(day, chosen, capacity))
    with pytest.raises(ValueError, match="reserve prices"):
        trade(days, price, gas, price, changes=log)


def test_orders_with_reserves_are_saved_and_counted(tmp_path, monkeypatch):
    import build_paper

    price, day, now = prices(), "2026-11-03", pd.Timestamp("2026-11-02 04:00", tz=DANISH)
    capacity = pd.DataFrame({"fcr": 40.0, "mfrr": 30.0}, price.index[::4])
    (tmp_path / "forecasts").mkdir(), (tmp_path / "forecasts" / f"{day}.json").write_text("{}")
    (tmp_path / "replay.json").write_text(json.dumps({"first": "2026-11-02", "last": "2026-11-02", "days": {name: [0] for name in EMPTY}, "live_start": EMPTY}))
    for name, value in {"FOLDER": tmp_path, "FORECASTS": tmp_path / "forecasts", "REPLAY": tmp_path / "replay.json", "FIRST_LIVE": day, "clock": lambda: now, "inputs": lambda: None,
                        "changes": lambda: [{"first_day": "2026-11-01", "strategy": TOGETHER}, {"first_day": day, "strategy": RESERVES}], "read": lambda name: capacity}.items():
        monkeypatch.setattr(build_paper, name, value)
    build_paper.place(now, price, pd.Series(28.0, [day]))
    file = json.loads((tmp_path / f"{day}.json").read_text())
    power, chosen, _ = with_reserves(day, price, capacity, 0.0)
    assert file["strategy"] == RESERVES and file["reserves"] == chosen and set(chosen) != {"none"}
    np.testing.assert_allclose(file["trades"], power, atol=1e-3)
    assert build_paper.accounts(price).loc[day, TRADED] == pytest.approx(profit(power, price.reindex(day_times(day))) + reserve_pay(day, chosen, capacity), abs=5)
    (tmp_path / f"{day}.json").unlink()
    monkeypatch.setattr(build_paper, "read", lambda name: None)  # no reserve prices this morning: it still trades
    build_paper.place(now, price, pd.Series(28.0, [day]))
    assert set(json.loads((tmp_path / f"{day}.json").read_text())["reserves"]) == {"none"}


def test_only_the_days_before_the_live_ones_are_shown_with_a_later_choice():
    from build_paper import FIRST_LIVE, START, with_earlier_days

    log = [{"first_day": FIRST_LIVE, "strategy": TOGETHER, "rules": BOOK}, {"first_day": "2026-12-30", "strategy": "Wind fade", "earlier": True}]
    shown = with_earlier_days(log)
    assert [strategy_on(day, shown) for day in (START, "2026-12-24", FIRST_LIVE, "2026-12-29", "2026-12-30")] == ["Wind fade", "Wind fade", TOGETHER, TOGETHER, "Wind fade"]
    assert with_earlier_days(log[:1]) == log[:1]


def test_the_lab_note_is_updated_while_the_traders_days_wait_for_the_imbalance_price(monkeypatch):
    import build_paper

    price, days = prices(), ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"]
    gas, imbalance = pd.Series(28.0, days), (price + 5).to_frame("imbalance")
    monkeypatch.setattr(build_paper, "read", lambda name: imbalance[imbalance.index < day_times(days[2])[0]])
    monkeypatch.setattr(build_paper, "inputs", lambda: hourly_inputs(price))
    saved = pd.DataFrame(7.0, days, BOOK)
    lab = build_paper.lab(days, saved, price, gas, price)
    assert lab["battery"]["last"] == days[-1] and lab["prop"]["last"] == days[1]
    assert all(lab["battery"]["rules"][name] == {"total": 28, "losing_days": 0} for name in BOOK)


def test_the_lab_note_agrees_with_the_paper_trading():
    lab, board, history = (json.loads((PAPER / f"{name}.json").read_text(encoding="utf-8")) for name in ("lab", "summary", "history"))
    assert lab["first"] == "2026-10-24" and lab["battery"]["last"] == board["last"] >= lab["prop"]["last"]
    for name in BOOK:
        before = history["daily"][name][:(pd.Timestamp(lab["first"]) - pd.Timestamp(history["first"])).days]
        assert abs(lab["battery"]["rules"][name]["total"] + sum(before) - board["rules"][name]["total"]) <= len(before)


def table():
    index = pd.date_range(pd.Timestamp("2026-10-01", tz=DANISH), periods=24 * 41, freq="h").tz_convert("UTC")
    rng = np.random.default_rng(2)
    wind, sun = rng.uniform(0, 4000, len(index)), rng.uniform(0, 1500, len(index))
    hours = pd.DataFrame({"hour": index.hour, "wind": wind, "sun": sun, "wind_day": wind, "sun_day": sun, "wind_against_yesterday": 0.0, "sun_against_yesterday": 0.0,
                          "heat": rng.normal(5, 3, len(index)), "gas": 30.0, "gas_change": 0.0, "free": 0, "DK1_1": rng.normal(90, 20, len(index))}, index)
    return hours.assign(price=150 - wind / 40 - sun / 60 + rng.normal(0, 2, len(index)))


@pytest.fixture(scope="module", autouse=True)
def one_thread_each():
    """Smaller models on one thread: tests run side by side, and models that all want every core wait for each other."""
    from intraday_power_quant import daily

    original = daily.hour_models
    threads = {"lgb": {"n_jobs": 1, "n_estimators": 200}, "xgb": {"n_jobs": 1, "n_estimators": 200}, "cat": {"thread_count": 1, "iterations": 300}}
    daily.hour_models = lambda: {name: model.set_params(**threads[name]) for name, model in original().items()}
    yield
    daily.hour_models = original


@pytest.fixture(scope="module")
def trained():
    pytest.importorskip("lightgbm"), pytest.importorskip("xgboost"), pytest.importorskip("catboost")
    from intraday_power_quant.daily import fit_hours

    hours, day = table(), pd.Timestamp("2026-11-09", tz=DANISH)
    return hours, day, fit_hours(hours, day)


def test_no_input_counts_for_two_reasons():
    listed = [column for columns in REASONS.values() for column in columns]
    assert len(listed) == len(set(listed))


def test_the_reasons_add_up_and_steady_wind_is_not_a_reason(trained):
    hours, day, _ = trained
    today, next_day = ((hours.index >= day + pd.DateOffset(days=n)) & (hours.index < day + pd.DateOffset(days=n + 1)) for n in (-1, 0))
    steady, windy = hours.copy(), hours.copy()
    for column in ("wind", "wind_day"):
        steady.loc[next_day, column] = hours.loc[today, column].to_numpy()
        windy.loc[today, column], windy.loc[next_day, column] = 500.0, 3500.0
    found = {}
    for name, table in (("steady", steady), ("windy", windy)):
        guess = pd.Series(80.0, table.index[next_day])
        found[name] = tomorrow(table, day, guess, 95.0)
        assert sum(found[name]["effects"].values()) == pytest.approx(-15, abs=0.2)
    assert abs(found["steady"]["effects"]["Wind in Denmark"]) < 0.5 and found["windy"]["effects"]["Wind in Denmark"] < -30
    assert found["windy"]["weaker_wind"] > found["windy"]["average"]


def test_a_wrong_wind_forecast_is_found_as_the_reason(trained):
    from intraday_power_quant.daily import predict_hours

    hours, day, models = trained
    market = hours[["wind", "sun"]].copy()
    wrong = hours.copy()
    rows = wrong.index >= day
    wrong.loc[rows] = with_wind_and_sun(hours[rows], wind=hours["wind"][rows] * 0.3)
    market *= 0.85  # counted differently, which is not a reason for a miss
    after = day + pd.DateOffset(days=1)
    quarters = pd.date_range(day, after, freq="15min", inclusive="left").tz_convert("UTC")
    guess = predict_hours(models, day_rows(wrong, day)).reindex(quarters.floor("h")).set_axis(quarters)
    real = hours["price"].reindex(quarters.floor("h")).set_axis(quarters)
    found = why(day, guess, real, adjusted(wrong, models, day, after, market))
    assert found["miss_with_market_wind"] < found["miss"] / 2 and found["wind_moves"] < 0 and found["market_wind"] > found["own_wind"]


def test_published_notes_add_up_and_were_made_in_time():
    for path in NOTES.glob("20??-??-??.json"):
        note = json.loads(path.read_text(encoding="utf-8"))
        made = pd.Timestamp(note["made"]).tz_convert(DANISH)
        assert made.date() == (pd.Timestamp(note["day"]) - pd.Timedelta(days=1)).date() and made.hour < 12
        assert sum(note["effects"].values()) == pytest.approx(note["average"] - note["today"], abs=0.2)
