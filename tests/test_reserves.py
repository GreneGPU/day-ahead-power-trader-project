"""Best plan plus reserves: room for the reserve it has promised, and nothing chosen from what is not known yet."""
import numpy as np
import pandas as pd
import pytest

from intraday_power_quant.paper import BATTERY, DKK, day_times, profit, reserve_pay, reserve_results, with_reserves
from intraday_power_quant.reserves import RESERVE_MW, block_numbers, block_pay, blocks, plan, reserve_prices, stand_ready, still_open
from intraday_power_quant.stages import DANISH

DAYS = ["2026-10-24", "2026-10-25", "2026-10-26"]  # the middle one has 25 hours


def market(days=DAYS, seed=1):
    times = day_times(days[0]).append([day_times(day) for day in days[1:]])
    rng, clock = np.random.default_rng(seed), times.tz_convert(DANISH).hour
    price = pd.Series(90 + 50 * np.sin((clock - 13) / 24 * 4 * np.pi) + rng.normal(0, 8, len(times)), times)
    hours = times[::4]
    return price, pd.DataFrame({"fcr": rng.uniform(5, 45, len(hours)), "mfrr": rng.uniform(5, 45, len(hours))}, hours)


@pytest.mark.parametrize("day", [DAYS[1], DAYS[2], "2026-03-29"])
@pytest.mark.parametrize("stored", [0.0, 3.3, 55.0, 100.0])
def test_the_battery_can_always_deliver_the_reserve_it_is_paid_for(day, stored):
    price, capacity = market([f"{pd.Timestamp(day) - pd.Timedelta(days=1):%Y-%m-%d}", day])
    power, chosen, left = with_reserves(day, price, capacity, stored)
    change = np.where(power < 0, -power * BATTERY.charge_efficiency, -power / BATTERY.discharge_efficiency) / 4
    level = stored + np.concatenate([[0], np.cumsum(change)])
    assert level.min() > -1e-6 and level.max() < BATTERY.capacity_mwh + 1e-6 and level[-1] == pytest.approx(left) and np.abs(power).max() <= BATTERY.power_mw + 1e-6
    kept = np.array(chosen)[blocks(day_times(day))]
    assert len(power) == len(day_times(day)) and set(chosen) - {"none"}
    for quarter, kind in enumerate(kept):
        low, high = level[quarter:quarter + 2].min(), level[quarter:quarter + 2].max()
        if kind == "fcr":  # half an hour both ways, and power both ways
            assert abs(power[quarter]) <= BATTERY.power_mw - 1.25 * RESERVE_MW + 1e-6
            assert low * BATTERY.discharge_efficiency >= RESERVE_MW / 2 - 1e-6 and (BATTERY.capacity_mwh - high) / BATTERY.charge_efficiency >= RESERVE_MW / 2 - 1e-6
        if kind == "mfrr":  # two hours of selling
            assert power[quarter] <= BATTERY.power_mw - RESERVE_MW + 1e-6 and low * BATTERY.discharge_efficiency >= 2 * RESERVE_MW - 1e-6


def test_the_choice_uses_only_yesterdays_reserve_prices_and_the_pay_only_the_days_own():
    price, capacity = market()
    later = capacity.copy()
    later[later.index >= day_times(DAYS[1])[0]] *= 3
    first, again = (with_reserves(DAYS[1], price, table, 20.0) for table in (capacity, later))
    assert (first[0] == again[0]).all() and first[1] == again[1]
    assert reserve_pay(DAYS[1], first[1], later) == pytest.approx(3 * reserve_pay(DAYS[1], first[1], capacity)) and reserve_pay(DAYS[1], first[1], capacity) > 0


def test_reserve_pay_is_the_price_for_each_hour_times_the_power():
    hours = day_times("2026-10-25")[::4]  # its first block has five hours
    pay = block_pay(pd.DataFrame({"fcr": 2.0, "mfrr": [np.nan] + [1.0] * 24}, hours), day_times("2026-10-25"))
    assert pay["fcr"].tolist() == [2.0 * RESERVE_MW * n for n in (5, 4, 4, 4, 4, 4)] and pay["mfrr"][0] == 4 * RESERVE_MW


def test_no_plan_with_the_same_steps_earns_more_and_reserves_never_make_the_plan_worse():
    price, block = np.repeat([20.0, 900.0, 100.0, 1200.0, 300.0, 50.0], 1), np.arange(6)
    without = plan(price, block, {}, 24.0, BATTERY)
    paid = plan(price, block, {"fcr": np.full(6, 10.0), "mfrr": np.full(6, 500.0)}, 24.0, BATTERY)
    value = lambda done: profit(done[0], price / DKK)  # noqa: E731
    assert without[1] == ["none"] * 6 and value(without) >= value(paid) - 1e-6
    assert value(paid) + 500 * paid[1].count("mfrr") + 10 * paid[1].count("fcr") >= value(without)
    rng, level, best = np.random.default_rng(0), without[2], -np.inf
    for _ in range(20000):  # random days that keep to the steps and end at the same level
        moves = rng.integers(-8, 8, 6) * 0.8
        at = 24.0 + np.cumsum(moves)
        if abs(at[-1] - level) < 1e-9 and at.min() >= 0 and at.max() <= 100:
            best = max(best, profit(np.where(moves > 0, -moves / BATTERY.charge_efficiency, -moves * BATTERY.discharge_efficiency) * 4, price / DKK))
    assert np.isfinite(best) and value(without) >= best - 1e-6


def test_reserves_are_only_offered_before_they_close():
    at = lambda clock: still_open(pd.Timestamp(f"2026-12-28 {clock}", tz=DANISH))  # noqa: E731
    assert set(at("03:58")) == {"fcr", "mfrr"} and at("07:45") == ("fcr",) and at("08:40") == ()


def test_the_battery_carries_its_energy_from_day_to_day():
    price, capacity = market()
    found, battery = reserve_results(DAYS[1:], price, capacity, price), 0.0
    for day in DAYS[1:]:
        power, chosen, battery = with_reserves(day, price, capacity, battery)
        assert found[day] == pytest.approx(profit(power, price.reindex(day_times(day))) + reserve_pay(day, chosen, capacity))


def standing(power, stored=50.0, fcr=20.0, mfrr=10.0, offered=("fcr", "mfrr")):
    """What a battery with these trades on the last day is kept ready for, with fixed prices the day before."""
    times = day_times(DAYS[2])
    change = np.where(power < 0, -power * BATTERY.charge_efficiency, -power / BATTERY.discharge_efficiency) / 4
    hours = day_times(DAYS[1]).append(times)[::4]
    capacity = pd.DataFrame({"fcr": fcr, "mfrr": mfrr}, hours)
    return stand_ready(times, power, stored + np.cumsum(change), reserve_prices(capacity, times), BATTERY, offered, stored)


def test_a_battery_stands_ready_only_in_the_blocks_its_trades_leave_free():
    power = np.zeros(96)
    kind, pay = standing(power)
    assert set(kind) == {"fcr"} and pay.sum() == pytest.approx(24 * 20 * RESERVE_MW)
    power[16:18] = -25.0  # charging at full power from 04:00 leaves no room for the frequency reserve, but does for the manual one
    power[32:34] = 20.0  # selling 20 of 25 MW from 08:00 leaves room for neither
    kind, _ = standing(power)
    assert [set(block) for block in kind.reshape(6, 16)] == [{"fcr"}, {"mfrr"}, {"none"}, {"fcr"}, {"fcr"}, {"fcr"}]
    assert set(standing(np.zeros(96), stored=0.0)[0]) == {"none"} and set(standing(np.zeros(96), stored=100.0)[0]) == {"mfrr"}
    assert set(standing(np.zeros(96), offered=("mfrr",))[0]) == {"mfrr"}  # the other auction has closed
    assert set(standing(np.zeros(96), fcr=np.nan, mfrr=np.nan)[0]) == {"none"}


def test_standing_ready_is_chosen_from_yesterday_and_paid_at_the_days_own_price():
    times, (_, capacity) = day_times(DAYS[2]), market()
    later = capacity.copy()
    later.loc[later.index >= times[0]] *= 3
    (kind, pay), (again, more) = (stand_ready(times, np.zeros(96), np.full(96, 50.0), reserve_prices(table, times), BATTERY, start=50.0) for table in (capacity, later))
    assert kind.tolist() == again.tolist() and more.sum() == pytest.approx(3 * pay.sum()) and pay.sum() > 0


def test_a_block_that_is_only_partly_there_is_not_offered():
    times = day_times(DAYS[1])  # 25 hours
    assert (np.bincount(block_numbers(times)) == [20, 16, 16, 16, 16, 16]).all()
    assert block_numbers(times[4:-4]).min() == -1 and (block_numbers(times[4:-4]) == -1).sum() == 16 + 12
