"""DataFrame contracts at the strategy-to-simulator boundary.

Prices remain vectorized columns. Raw layouts describe storage; normalized
trades use signed entry_cost/exit_proceeds (negative entry cost is a credit).
Returns may be NaN where a strategy deliberately guards an undefined basis.
"""

from dataclasses import dataclass
from enum import Enum

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)


class TradeLayout(str, Enum):
    SINGLE = "single"
    MULTI = "multi"
    CALENDAR = "calendar"

    @property
    def entry_column(self) -> str:
        return "entry" if self == TradeLayout.SINGLE else "total_entry_cost"

    @property
    def unsigned_prices(self) -> bool:
        """Single-leg option premiums are unsigned; combined costs are signed."""
        return self == TradeLayout.SINGLE


@dataclass(frozen=True)
class TradeSchema:
    """Required columns and dtype families; extra feature columns are allowed."""

    name: str
    required_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...] = ()
    date_columns: tuple[str, ...] = ()
    entry_date_alternatives: tuple[tuple[str, ...], ...] = ()
    date_order: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for name in ("required_columns", "numeric_columns", "date_columns"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ("entry_date_alternatives", "date_order"):
            object.__setattr__(self, name, tuple(tuple(v) for v in getattr(self, name)))
        if not set(self.numeric_columns + self.date_columns) <= set(
            self.required_columns
        ):
            raise ValueError("Typed schema columns must also be required columns")
        if any(
            len(pair) != 2 or not set(pair) <= set(self.date_columns)
            for pair in self.date_order
        ):
            raise ValueError("Date ordering requires pairs of declared date columns")

    def validate(self, frame: pd.DataFrame) -> None:
        if not frame.columns.is_unique:
            raise ValueError(f"{self.name}: duplicate column names")
        missing = [c for c in self.required_columns if c not in frame.columns]
        if missing:
            raise ValueError(
                f"{self.name}: missing required columns: {', '.join(missing)}"
            )
        if self.entry_date_alternatives and not any(
            all(c in frame.columns for c in alternative)
            for alternative in self.entry_date_alternatives
        ):
            raise ValueError(
                f"{self.name}: supply an entry date or expiration/DTE columns"
            )
        if frame.empty:
            return
        for column in self.numeric_columns:
            dtype = frame[column].dtype
            if (
                not is_numeric_dtype(dtype)
                or is_bool_dtype(dtype)
                or is_complex_dtype(dtype)
            ):
                raise ValueError(
                    f"{self.name}: {column} must have a real numeric dtype, got {dtype}"
                )
        for column in self.date_columns:
            if not is_datetime64_any_dtype(frame[column].dtype):
                raise ValueError(f"{self.name}: {column} must have a datetime dtype")
            if frame[column].isna().any():
                raise ValueError(f"{self.name}: {column} cannot contain missing dates")

        for start, end in self.date_order:
            if (frame[start] > frame[end]).any():
                raise ValueError(f"{self.name}: {start} must not be after {end}")


_ENTRY_DATES = (
    ("quote_date_entry",),
    ("quote_date_entry_leg1",),
    ("quote_date",),
    ("expiration", "dte_entry"),
    ("expiration_leg1", "dte_entry_leg1"),
)
_RAW_COMMON = ("underlying_symbol", "pct_change")
RAW_TRADE_SCHEMAS = {
    TradeLayout.SINGLE: TradeSchema(
        "single-leg raw trades",
        _RAW_COMMON + ("entry", "exit", "expiration"),
        ("entry", "exit", "pct_change"),
        entry_date_alternatives=_ENTRY_DATES,
    ),
    TradeLayout.MULTI: TradeSchema(
        "multi-leg raw trades",
        _RAW_COMMON + ("total_entry_cost", "total_exit_proceeds", "expiration"),
        ("total_entry_cost", "total_exit_proceeds", "pct_change"),
        entry_date_alternatives=_ENTRY_DATES,
    ),
    TradeLayout.CALENDAR: TradeSchema(
        "calendar raw trades",
        _RAW_COMMON + ("total_entry_cost", "total_exit_proceeds", "expiration_leg1"),
        ("total_entry_cost", "total_exit_proceeds", "pct_change"),
        entry_date_alternatives=_ENTRY_DATES,
    ),
}

SIMULATION_TRADES = TradeSchema(
    "normalized simulation trades",
    (
        "underlying_symbol",
        "entry_date",
        "exit_date",
        "expiration",
        "entry_cost",
        "exit_proceeds",
        "pct_change",
        "description",
        "commission",
        "exit_type",
    ),
    ("entry_cost", "exit_proceeds", "pct_change", "commission"),
    ("entry_date", "exit_date", "expiration"),
    date_order=(("entry_date", "exit_date"),),
)
