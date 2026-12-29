"""Bounded, declarative strategy rules over forecast-time inputs."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from functools import lru_cache
import re
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .trading import BatteryConfig, _simulate_battery_dispatch
from .prop_trading import PropConfig, simulate_prop_positions_with_eod_imbalance
from .formulas import THESIS_FEATURES, evaluate_formula
from .range_trading import plan_battery_day
from .reserves import KINDS, RESERVE_COLUMNS, plan as plan_with_reserves, reserve_mw, stand_ready


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SignalRecord(StrictModel):
    HourUTC: datetime
    Signal: float

    @model_validator(mode="after")
    def timezone_required(self):
        if self.HourUTC.utcoffset() is None:
            raise ValueError("CSV timestamps must include a timezone (use Z for UTC).")
        return self


class CustomBattery(StrictModel):
    capacity_mwh: float = Field(default=100, gt=0, le=100000)
    power_mw: float = Field(default=25, gt=0, le=100000)
    initial_soc_mwh: float = Field(default=0, ge=0)
    charge_efficiency: float = Field(default=0.85**0.5, gt=0, le=1)
    discharge_efficiency: float = Field(default=0.85**0.5, gt=0, le=1)
    charge_fee_per_mwh: float = Field(default=115.41, ge=0, le=100000)
    discharge_fee_per_mwh: float = Field(default=10.71, ge=0, le=100000)

    @model_validator(mode="after")
    def empty_start(self):
        if self.initial_soc_mwh != 0:
            raise ValueError("Custom battery tests start empty, so there is no free initial inventory.")
        return self


class FundamentalRecord(StrictModel):
    HourUTC: datetime
    demand: float | None = None
    outages: float | None = None
    wind: float | None = None
    solar: float | None = None

    @model_validator(mode="after")
    def valid_row(self):
        if self.HourUTC.utcoffset() is None:
            raise ValueError("Fundamentals timestamps must include a timezone.")
        if all(getattr(self, key) is None for key in ("demand", "outages", "wind", "solar")):
            raise ValueError("Each fundamentals row needs at least one numeric input.")
        return self


class CustomProp(StrictModel):
    initial_capital_dkk: float = Field(default=1000000, gt=0, le=1e12)
    position_size_mwh: float = Field(default=10, gt=0, le=100000)
    transaction_cost_dkk_per_mwh: float = Field(default=0.41, ge=0, le=100000)
    imbalance_fee_dkk_per_mwh: float = Field(default=1.0, ge=0, le=100000)
    max_daily_loss_dkk: float | None = Field(default=None, gt=0, le=1e12)


class CustomStrategyRequest(StrictModel):
    name: str = Field(default="Custom strategy", min_length=1, max_length=80)
    trading_setup: Literal["battery", "prop"] = "battery"
    forecast_col: Literal["Prediction", "Hourly_Baseline", "Direct_15min_Prediction", "Transfer_Residual_Prediction"] = "Prediction"
    signal: Literal["formula", "forecast", "baseline_spread", "forecast_change", "csv"] = "baseline_spread"
    formula: str = Field(default="signal = -wind", min_length=1, max_length=500)
    fundamental_records: list[FundamentalRecord] | None = Field(default=None, max_length=20000)
    lower: float = Field(default=-20, ge=-1e6, le=1e6)
    upper: float = Field(default=20, ge=-1e6, le=1e6)
    direction: Literal["buy_low", "buy_high"] = "buy_low"
    lookback: int = Field(default=4, ge=1, le=672)
    evaluation: Literal["full", "last_10_days", "last_30_days"] = "last_10_days"
    battery: CustomBattery = Field(default_factory=CustomBattery)
    # Battery only: whatever the trades leave free is offered as a reserve, and the pay is added to the profit.
    reserves: bool = False
    prop: CustomProp = Field(default_factory=CustomProp)
    signal_records: list[SignalRecord] | None = Field(default=None, max_length=20000)
    # Dynamic sizing (Prop only): beyond the entry thresholds, size grows towards max_multiplier at the
    # outer thresholds — in one jump ("step") or linearly ("scaled").
    sizing: Literal["fixed", "step", "scaled"] = "fixed"
    outer_lower: float | None = Field(default=None, ge=-1e6, le=1e6)
    outer_upper: float | None = Field(default=None, ge=-1e6, le=1e6)
    max_multiplier: float = Field(default=2.0, gt=1, le=10)

    @model_validator(mode="after")
    def consistent_rules(self):
        if self.lower >= self.upper:
            raise ValueError("Lower threshold must be below upper threshold.")
        if self.sizing != "fixed":
            if self.trading_setup != "prop":
                raise ValueError("Dynamic sizing is available for the Prop proxy only.")
            if self.outer_lower is None or self.outer_upper is None:
                raise ValueError("Dynamic sizing needs outer lower and upper thresholds.")
            if not (self.outer_lower < self.lower and self.upper < self.outer_upper):
                raise ValueError("Outer thresholds must lie beyond the entry thresholds: outer lower < lower and outer upper > upper.")
        if self.trading_setup != "battery" and self.reserves:
            raise ValueError("Only a battery can stand ready as a reserve.")
        if not self.reserves and self.signal == "formula" and re.search(r"\bbest_plan_reserves\b", self.formula):
            raise ValueError("best_plan_reserves needs a battery that also stands ready as a reserve.")
        if self.signal == "csv" and not self.signal_records:
            raise ValueError("Upload a CSV with HourUTC and Signal columns first.")
        if self.signal != "csv" and self.signal_records is not None:
            raise ValueError("Uploaded signals can only be used with the CSV signal source.")
        if self.signal != "formula" and self.fundamental_records is not None:
            raise ValueError("Fundamentals uploads require the formula signal source.")
        return self


MARKET_TIMEZONE = "Europe/Copenhagen"
DAILY_FORECAST_COLUMNS = {"forecast_rank": "Forecast_Daily_Rank", "forecast_z": "Forecast_Daily_Z",
                          "forecast_spread": "Forecast_Daily_Spread", "forecast_mean": "Forecast_Daily_Mean",
                          "forecast_nearby": "Forecast_Nearby_Mean", "half_day_rank": "Forecast_Half_Day_Rank", "hour": "Local_Hour"}
NEARBY = 49  # quarter-hours: six hours to each side, less at the ends of the day


def daily_forecast_features(times: pd.Series, forecast: pd.Series) -> pd.DataFrame:
    """Shape of each delivery day's forecast curve, all known before the day-ahead auction.

    forecast_rank is 0 for the day's cheapest forecast interval and 100 for the priciest. half_day_rank is the same
    within the hours before noon or after it.
    """
    local = pd.to_datetime(times, utc=True).dt.tz_convert(MARKET_TIMEZONE)
    grouped = forecast.groupby(local.dt.date)
    count = grouped.transform("count")
    rank = (grouped.rank(method="average") - 1) / (count - 1).where(count > 1) * 100
    std = grouped.transform("std")
    half = forecast.groupby([local.dt.date, local.dt.hour >= 12])
    half_count = half.transform("count")
    half_rank = (half.rank(method="average") - 1) / (half_count - 1).where(half_count > 1) * 100
    return pd.DataFrame({
        "Forecast_Daily_Rank": rank.fillna(50.0),
        "Forecast_Daily_Z": ((forecast - grouped.transform("mean")) / std.where(std > 0)).fillna(0.0),
        "Forecast_Daily_Spread": grouped.transform("max") - grouped.transform("min"),
        "Forecast_Daily_Mean": grouped.transform("mean"),
        "Forecast_Nearby_Mean": grouped.transform(lambda day: day.rolling(NEARBY, center=True, min_periods=1).mean()),
        "Forecast_Half_Day_Rank": half_rank.fillna(50.0),
        "Local_Hour": local.dt.hour + local.dt.minute / 60,
    }, index=forecast.index)


@lru_cache(maxsize=4096)
def _plan_day(prices: tuple[float, ...], battery: BatteryConfig) -> tuple[int, ...]:
    # Three levels for each quarter-hour of charging is as good as more, and a day cannot fill more than a day's charging.
    charge = battery.power_mw * 0.25 * battery.charge_efficiency
    battery = replace(battery, capacity_mwh=min(battery.capacity_mwh, charge * len(prices)))
    bought, sold = plan_battery_day(np.array(prices), np.array(prices), battery, states=min(int(np.ceil(3 * battery.capacity_mwh / charge)) + 1, 121))
    return tuple(int(v) for v in np.sign(sold) - np.sign(bought))


def best_plan(times: pd.Series, forecast: pd.Series, battery: BatteryConfig) -> pd.Series:
    """What the battery would do each day to earn the most if the forecast were right: -1 buys, 1 sells, 0 rests.

    Each day starts and ends empty, and fees and losses are counted. Days with a gap in the forecast are left out.
    """
    day = pd.to_datetime(times, utc=True).dt.tz_convert(MARKET_TIMEZONE).dt.date
    plan = pd.Series(0.0, index=forecast.index)
    for _, prices in forecast.groupby(day):
        if np.isfinite(prices).all():
            plan[prices.index] = _plan_day(tuple(prices), battery)
    return plan


@lru_cache(maxsize=4096)
def _plan_reserve_day(prices: tuple[float, ...], block: tuple[int, ...], pay: tuple[tuple[str, tuple[float, ...]], ...],
                      stored: float, battery: BatteryConfig) -> tuple[tuple[float, ...], float]:
    power, _, left = plan_with_reserves(np.array(prices), np.array(block), {kind: np.array(blocks) for kind, blocks in pay}, stored, battery)
    return tuple(power.tolist()), left


def best_plan_reserves(frame: pd.DataFrame, forecast: pd.Series, battery: BatteryConfig) -> pd.Series:
    """Like ``best_plan``, but made together with which blocks to keep ready as a reserve. In MW, selling is positive.

    The energy left at the end of a day is carried to the next. Days with a gap in the forecast are left out.
    """
    local = pd.to_datetime(frame["HourUTC"], utc=True).dt.tz_convert(MARKET_TIMEZONE)
    block, ready, stored = local.dt.hour // 4, reserve_mw(battery), battery.initial_soc_mwh
    # A day cannot fill more than a day's charging, so a very large battery is planned as a smaller one.
    charge = battery.power_mw * 0.25 * battery.charge_efficiency
    battery = replace(battery, capacity_mwh=min(battery.capacity_mwh, charge * 96))
    plan = pd.Series(0.0, index=forecast.index)
    for _, prices in forecast.groupby(local.dt.date):
        if not np.isfinite(prices).all():
            continue
        day = block[prices.index]
        pay = tuple((kind, tuple(np.bincount(day, frame.loc[prices.index, f"{kind}_before"].fillna(0) * ready / 4, 6).tolist())) for kind in KINDS[1:])
        power, stored = _plan_reserve_day(tuple(prices), tuple(day), pay, stored, battery)
        plan[prices.index] = power
    return plan


def size_multipliers(signal: pd.Series, request: CustomStrategyRequest) -> pd.Series:
    """Position-size multiplier per interval: 1 at the entry threshold, max_multiplier at or beyond the outer one."""
    if request.sizing == "fixed":
        return pd.Series(1.0, index=signal.index)
    # Depth into each trade zone: 0 at the entry threshold, 1 at the outer threshold. Both sides are symmetric,
    # whichever of them is the long side for the chosen direction.
    low_depth = (request.lower - signal) / (request.lower - request.outer_lower)
    high_depth = (signal - request.upper) / (request.outer_upper - request.upper)
    depth = pd.Series(np.where(signal <= request.lower, low_depth, np.where(signal >= request.upper, high_depth, 0.0)),
                      index=signal.index).fillna(0.0).clip(0.0, 1.0)
    if request.sizing == "step":
        depth = (depth >= 1.0).astype(float)
    return 1.0 + (request.max_multiplier - 1.0) * depth


def prepare_custom_signals(history: pd.DataFrame, request: CustomStrategyRequest) -> pd.DataFrame:
    frame = history.copy().sort_values("HourUTC").reset_index(drop=True)
    # All custom tests use DKK consistently, including battery settlement and fees.
    frame["Actual_Price"] = frame["Actual_Price_DKK"]
    forecast = frame[f"{request.forecast_col}_DKK"]
    frame[list(DAILY_FORECAST_COLUMNS.values())] = daily_forecast_features(frame["HourUTC"], forecast)
    if request.signal == "formula":
        inputs = {"forecast": forecast, "baseline": frame["Hourly_Baseline_DKK"],
                  **{name: frame[column] for name, column in DAILY_FORECAST_COLUMNS.items()}}
        for name, column in {"wind": "Wind_Total_DayAhead_MW", "solar": "Solar_DayAhead_MW", "demand": "load_fc", **{name: name for name in THESIS_FEATURES}}.items():
            if column in frame:
                inputs[name] = frame[column]
        if re.search(r"\bbest_plan\b", request.formula):
            inputs["best_plan"] = best_plan(frame["HourUTC"], forecast, BatteryConfig(**request.battery.model_dump()))
        if re.search(r"\bbest_plan_reserves\b", request.formula):
            _needs_reserve_prices(frame)
            battery = BatteryConfig(**request.battery.model_dump())
            power = best_plan_reserves(frame, forecast, battery)
            inputs["best_plan_reserves"] = np.sign(power)
            frame["Requested_Power_MW"] = power.abs().where(power != 0, battery.power_mw)
        if request.fundamental_records:
            records = pd.DataFrame([row.model_dump() for row in request.fundamental_records])
            records["HourUTC"] = pd.to_datetime(records["HourUTC"], utc=True)
            if records["HourUTC"].duplicated().any():
                raise ValueError("Fundamentals CSV contains duplicate timestamps.")
            if not records["HourUTC"].isin(frame["HourUTC"]).all():
                raise ValueError("Fundamentals timestamps must match the saved dataset. Download the template.")
            for name in ("demand", "outages", "wind", "solar"):
                if records[name].notna().any():
                    inputs[name] = frame["HourUTC"].map(records.set_index("HourUTC")[name])
        signal = evaluate_formula(request.formula, inputs, frame.index)
    elif request.signal == "forecast":
        signal = forecast
    elif request.signal == "baseline_spread":
        signal = forecast - frame["Hourly_Baseline_DKK"]
    elif request.signal == "forecast_change":
        signal = forecast - forecast.shift(request.lookback)
    else:
        records = pd.DataFrame([row.model_dump() for row in request.signal_records])
        records["HourUTC"] = pd.to_datetime(records["HourUTC"], utc=True)
        if records["HourUTC"].duplicated().any():
            raise ValueError("CSV contains duplicate timestamps.")
        if not records["HourUTC"].isin(frame["HourUTC"]).all():
            raise ValueError("CSV timestamps must match the saved dataset. Download the template.")
        signal = frame["HourUTC"].map(records.set_index("HourUTC")["Signal"])
    frame["Custom_Signal"] = signal
    frame["Requested_Action"] = requested_actions(signal, request)
    return frame


def _needs_reserve_prices(frame: pd.DataFrame) -> None:
    if not set(RESERVE_COLUMNS) <= set(frame):
        raise ValueError("There are no reserve prices for these days.")


def add_reserve_pay(intervals: pd.DataFrame, prices: pd.DataFrame, battery: BatteryConfig) -> pd.DataFrame:
    """A battery's result with the pay for standing ready added. Its trades stay as they are.

    ``prices`` has ``HourUTC`` and the columns of ``reserve_prices`` in DKK.
    """
    _needs_reserve_prices(prices)
    first, level = float(intervals["Dispatch_MW"].iloc[0]) / 4, float(intervals["State_Of_Charge_MWh"].iloc[0])
    start = level + (first * battery.charge_efficiency if first < 0 else first / battery.discharge_efficiency)
    known = prices.set_index("HourUTC")[RESERVE_COLUMNS].reindex(intervals["HourUTC"])
    found = intervals.copy()
    found["Reserve"], found["Reserve_Pay"] = stand_ready(pd.DatetimeIndex(intervals["HourUTC"]), intervals["Dispatch_MW"], intervals["State_Of_Charge_MWh"], known, battery, start=start)
    found["Cashflow"] = found["Cashflow"] + found["Reserve_Pay"]
    found["Cumulative_Cashflow"] = found["Cashflow"].cumsum()
    return found


def requested_actions(signal: pd.Series, request: CustomStrategyRequest) -> np.ndarray:
    """Thresholds -> charge (long) / discharge (short) / hold for each interval."""
    buy = signal <= request.lower if request.direction == "buy_low" else signal >= request.upper
    sell = signal >= request.upper if request.direction == "buy_low" else signal <= request.lower
    return np.select([buy, sell], ["charge", "discharge"], default="hold")


def run_custom_strategy(frame: pd.DataFrame, request: CustomStrategyRequest,
                        battery: BatteryConfig | None = None, prop: PropConfig | None = None):
    """Backtest the rule. ``battery``/``prop`` override the request's own settings (used by the benchmarks)."""
    if request.signal == "formula" and not np.isfinite(frame["Custom_Signal"]).all():
        raise ValueError("Formula inputs must cover every interval in the selected test period with finite values.")
    if request.signal == "csv" and frame["Custom_Signal"].isna().any():
        raise ValueError("CSV must supply a signal for every interval in the selected test period.")
    if request.trading_setup == "battery":
        intervals, summary = _simulate_battery_dispatch(
            frame, battery or BatteryConfig(**request.battery.model_dump()),
            "HourUTC", "Actual_Price", "Requested_Action",
        )
        if request.reserves:
            intervals = add_reserve_pay(intervals, frame, battery or BatteryConfig(**request.battery.model_dump()))
            summary["trading_cashflow"], summary["reserve_pay"] = summary["total_cashflow"], float(intervals["Reserve_Pay"].sum())
            summary["total_cashflow"] = float(intervals["Cashflow"].sum())
    else:
        frame = frame.copy()
        frame["Signal_Action"] = frame["Requested_Action"]
        frame["Size_Multiplier"] = size_multipliers(frame["Custom_Signal"], request)
        intervals, summary = simulate_prop_positions_with_eod_imbalance(
            frame, prop or PropConfig(**request.prop.model_dump()),
        )
    cumulative = intervals["Cumulative_Cashflow"]
    # Include starting cashflow of zero in drawdown, including a first-interval loss.
    summary["max_drawdown"] = float((cumulative.cummax().clip(lower=0) - cumulative).max())
    summary["active_intervals"] = int((intervals["Dispatch_MW"].abs() > 0).sum())
    summary["warmup_intervals"] = int(frame["Custom_Signal"].isna().sum())
    return intervals, summary
