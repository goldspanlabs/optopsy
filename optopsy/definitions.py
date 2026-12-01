"""Explicit strategy output projections and aggregation groups.

Legacy *_internal_cols and *_external_cols lists remain compatibility copies.
The engine consumes immutable OutputSpec definitions instead.
"""

from dataclasses import dataclass
from typing import List

import pandas as pd


@dataclass(frozen=True)
class OutputSpec:
    """Public raw projection and grouping keys, separate from engine state.

    Required raw fields must exist for nonempty results. Optional fields are
    appended only when present. Empty results still expose the declared shape.
    """

    raw_columns: tuple[str, ...]
    group_by: tuple[str, ...]
    optional_raw_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Freeze sequences supplied by callers as well as built-in definitions.
        for name in ("raw_columns", "group_by", "optional_raw_columns"):
            values = tuple(getattr(self, name))
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate columns in {name}")
            object.__setattr__(self, name, values)

    def project_raw(self, data: pd.DataFrame) -> pd.DataFrame:
        if not data.empty:
            require_columns(data, self.raw_columns, "raw trade output")
        columns = list(self.raw_columns)
        columns.extend(
            c
            for c in self.optional_raw_columns
            if c in data.columns and c not in columns
        )
        return data.reindex(columns=columns).reset_index(drop=True)


def require_columns(data: pd.DataFrame, columns: tuple[str, ...], context: str) -> None:
    missing = [c for c in columns if c not in data.columns]
    if missing:
        raise ValueError(f"{context} is missing required columns: {', '.join(missing)}")


_RAW_EXTRAS = (
    "implied_volatility_entry",
    "delta_entry",
    "total_commission",
    "exit_type",
    "_early_exit_date",
) + tuple(f"delta_entry_leg{i}" for i in range(1, 5))
_CALENDAR_EXTRAS = ("total_commission", "exit_type", "_early_exit_date")


def _regular_output(legs: int, *, shared_strike: bool = False) -> OutputSpec:
    group_by = ("dte_range",) + tuple(f"delta_range_leg{i}" for i in range(1, legs + 1))
    columns = ("underlying_symbol", "expiration", "quote_date_exit", "dte_entry")
    if legs >= 3:
        columns += ("dte_range",)
    if shared_strike:
        columns += tuple(f"option_type_leg{i}" for i in range(1, legs + 1)) + (
            "strike",
        )
    else:
        columns += tuple(
            c
            for i in range(1, legs + 1)
            for c in (f"option_type_leg{i}", f"strike_leg{i}")
        )
    columns += ("total_entry_cost", "total_exit_proceeds", "pct_change")
    columns += tuple(f"delta_entry_leg{i}" for i in range(1, legs + 1))
    return OutputSpec(columns, group_by, _RAW_EXTRAS)


SINGLE_OUTPUT = OutputSpec(
    (
        "underlying_symbol",
        "quote_date_entry",
        "quote_date_exit",
        "option_type",
        "expiration",
        "dte_entry",
        "strike",
        "entry",
        "exit",
        "pct_change",
        "delta_entry",
    ),
    ("dte_range", "delta_range"),
    _RAW_EXTRAS,
)
STRADDLE_OUTPUT = _regular_output(2, shared_strike=True)
DOUBLE_OUTPUT = _regular_output(2)
TRIPLE_OUTPUT = _regular_output(3)
QUADRUPLE_OUTPUT = _regular_output(4)


def _calendar_output(*, same_strike: bool) -> OutputSpec:
    strikes = ("strike",) if same_strike else ("strike_leg1", "strike_leg2")
    deltas = (
        ("delta_range",) if same_strike else ("delta_range_leg1", "delta_range_leg2")
    )
    return OutputSpec(
        ("underlying_symbol", "option_type")
        + strikes
        + (
            "expiration_leg1",
            "expiration_leg2",
            "exit_date",
            "dte_entry_leg1",
            "dte_entry_leg2",
            "entry_leg1",
            "exit_leg1",
            "entry_leg2",
            "exit_leg2",
            "total_entry_cost",
            "total_exit_proceeds",
            "pct_change",
        ),
        ("dte_range_leg1", "dte_range_leg2") + deltas,
        _CALENDAR_EXTRAS,
    )


CALENDAR_OUTPUT = _calendar_output(same_strike=True)
DIAGONAL_OUTPUT = _calendar_output(same_strike=False)


evaluated_cols: List[str] = [
    "underlying_symbol",
    "option_type",
    "expiration",
    "quote_date_entry",
    "quote_date_exit",
    "dte_entry",
    "strike",
    "bid_entry",
    "ask_entry",
    "bid_exit",
    "ask_exit",
    "entry",
    "exit",
]


describe_cols: List[str] = [
    "count",
    "mean",
    "std",
    "min",
    "25%",
    "50%",
    "75%",
    "max",
    "win_rate",
    "profit_factor",
]


# Compatibility copies: mutating these cannot change engine contracts.
single_strike_internal_cols: List[str] = list(SINGLE_OUTPUT.raw_columns)
single_strike_external_cols: List[str] = list(SINGLE_OUTPUT.group_by)
straddle_internal_cols: List[str] = list(STRADDLE_OUTPUT.raw_columns)
double_strike_internal_cols: List[str] = list(DOUBLE_OUTPUT.raw_columns)
double_strike_external_cols: List[str] = list(DOUBLE_OUTPUT.group_by)
triple_strike_internal_cols: List[str] = list(TRIPLE_OUTPUT.raw_columns)
triple_strike_external_cols: List[str] = list(TRIPLE_OUTPUT.group_by)
quadruple_strike_internal_cols: List[str] = list(QUADRUPLE_OUTPUT.raw_columns)
quadruple_strike_external_cols: List[str] = list(QUADRUPLE_OUTPUT.group_by)
calendar_spread_internal_cols: List[str] = list(CALENDAR_OUTPUT.raw_columns)
calendar_spread_external_cols: List[str] = list(CALENDAR_OUTPUT.group_by)
diagonal_spread_internal_cols: List[str] = list(DIAGONAL_OUTPUT.raw_columns)
diagonal_spread_external_cols: List[str] = list(DIAGONAL_OUTPUT.group_by)
