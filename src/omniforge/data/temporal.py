"""Typed single-series time axes for forecasting and return estimation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from omniforge.core.exceptions import DataValidationError
from omniforge.data.number_parsing import unresolved_comma_numbers, unresolved_number_columns

type ClockValue = Decimal | pd.Timestamp
type ClockLabel = int | str


@dataclass(frozen=True)
class TemporalAxis:
    """Chronologically ordered values and the adjacent transitions matching their cadence."""

    order: np.ndarray
    values: tuple[ClockValue, ...]
    regular_edges: np.ndarray
    kind: Literal["row_order", "numeric", "datetime"]
    cadence: str | None
    _step: Decimal | pd.DateOffset | pd.Timedelta | None

    @property
    def display(self) -> tuple[ClockLabel, ...]:
        return tuple(_display_clock(value) for value in self.values)

    def future(self, horizon: int) -> tuple[ClockLabel, ...]:
        if not self.values or self._step is None or self.kind == "row_order" or not self.regular_edges.all():
            return ()
        current = self.values[-1]
        future: list[ClockLabel] = []
        for _ in range(horizon):
            if isinstance(current, Decimal) and isinstance(self._step, Decimal):
                current += self._step
            elif isinstance(current, pd.Timestamp) and not isinstance(self._step, Decimal):
                current += self._step
            else:
                break
            future.append(_display_clock(current))
        return tuple(future)


def _display_clock(value: ClockValue) -> ClockLabel:
    if isinstance(value, pd.Timestamp):
        return str(value.isoformat())
    return int(value) if abs(value) <= 2**53 - 1 and value == value.to_integral_value() else str(value)


def _decimal(value: object) -> Decimal | None:
    try:
        result = Decimal(str(value).strip())
    except InvalidOperation:
        return None
    return result if result.is_finite() and (not result or -100 <= result.adjusted() <= 100) else None


def _typical_step[T](differences: list[T]) -> T:
    counts = Counter(differences)
    return min(counts, key=lambda value: (-counts[value], value))


def _parse_timestamps(clock: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(clock.dtype):
        return pd.to_datetime(clock, errors="coerce", utc=True)

    tokens = clock.astype("string").str.strip()
    calendar = tokens.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(\D.*)?$")
    matched = calendar[0].notna()
    if matched.any():
        left, right = (calendar[col].astype("Int64") for col in (0, 1))
        day_first, month_first = bool((left > 12).any()), bool((right > 12).any())
        if day_first and month_first or (
            not (day_first or month_first) and ((left != right) & matched).any()
        ):
            raise DataValidationError("The calendar clock has ambiguous day and month order. Use ISO dates.")
        day, month = (calendar[0], calendar[1]) if day_first else (calendar[1], calendar[0])
        normalized = calendar[2] + "-" + month.str.zfill(2) + "-" + day.str.zfill(2) + calendar[3].fillna("")
        tokens = tokens.where(~matched, normalized)
    if not tokens.str.contains(r"(?:^|[ /])\d{4}(?!\d)", regex=True, na=False).all():
        raise DataValidationError("The time column contains unrecognized timestamps or dates without explicit years.")
    return pd.to_datetime(tokens, errors="coerce", format="mixed", utc=True)


def resolve_temporal_axis(frame: pd.DataFrame, time_col: str | None) -> TemporalAxis:
    """Resolve an explicit single-series clock or retain deliberately selected row order."""
    if time_col is None:
        return TemporalAxis(
            np.arange(len(frame)), tuple(Decimal(i + 1) for i in range(len(frame))),
            np.ones(max(0, len(frame) - 1), dtype=bool), "row_order", "one row", Decimal(1),
        )
    if time_col not in frame.columns:
        raise DataValidationError("The selected time column is unavailable in the active study.")
    clock = frame[time_col]
    if clock.isna().any() or pd.api.types.is_bool_dtype(clock.dtype):
        raise DataValidationError("The time column must contain a numeric clock or a valid timestamp for every row.")
    if time_col in unresolved_number_columns(frame) or (
        not pd.api.types.is_numeric_dtype(clock.dtype) and unresolved_comma_numbers(clock).any()
    ):
        raise DataValidationError("Confirm the time column's number format at intake before analysis.")
    numeric = [] if pd.api.types.is_datetime64_any_dtype(clock.dtype) else [_decimal(value) for value in clock]
    if numeric and all(value is not None for value in numeric):
        values = [value for value in numeric if value is not None]
        positions = sorted(range(len(values)), key=values.__getitem__)
        ordered = tuple(values[position] for position in positions)
        if len(set(ordered)) != len(ordered):
            raise DataValidationError("The time column contains duplicate clock values.")
        differences = [b - a for a, b in zip(ordered, ordered[1:], strict=False)]
        step = _typical_step(differences) if differences else None
        return TemporalAxis(
            np.asarray(positions, dtype=np.intp), ordered, np.array([delta == step for delta in differences], dtype=bool),
            "numeric", str(step) if step is not None else None, step,
        )
    if any(value is not None for value in numeric) or pd.api.types.is_numeric_dtype(clock.dtype):
        raise DataValidationError("The time column contains mixed, unrecognized, or nonfinite numeric clock values.")

    parsed = _parse_timestamps(clock)
    if parsed.isna().any():
        raise DataValidationError("The time column contains unrecognized or nonfinite timestamps.")
    date_positions = np.argsort(parsed.to_numpy(), kind="stable")
    ordered_dates = pd.DatetimeIndex(parsed.iloc[date_positions])
    if not ordered_dates.is_unique:
        raise DataValidationError("The time column contains duplicate timestamps.")
    dates = tuple(ordered_dates)
    differences_dt = [b - a for a, b in zip(dates, dates[1:], strict=False)]
    offset = None
    if len(dates) >= 3:
        with pd.option_context("future.infer_freq_returns_offset", True):
            inferred = pd.infer_freq(ordered_dates)
        if inferred is not None:
            offset = to_offset(inferred) if isinstance(inferred, str) else inferred
    if offset is not None:
        return TemporalAxis(date_positions, dates, np.ones(len(differences_dt), dtype=bool), "datetime", offset.freqstr, offset)
    step_dt = _typical_step(differences_dt) if differences_dt else None
    return TemporalAxis(
        date_positions, dates, np.array([delta == step_dt for delta in differences_dt], dtype=bool),
        "datetime", str(step_dt) if step_dt is not None else None, step_dt,
    )
