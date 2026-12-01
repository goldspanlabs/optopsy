"""Tests for the lightweight backtest simulation layer."""

import datetime
from collections import namedtuple

import pandas as pd
import pytest

import optopsy as op
from optopsy.simulator import (
    SimulationResult,
    _build_trade_log,
    _compute_summary,
    _derive_entry_date,
    _filter_trades,
    _find_cost_col,
    _is_calendar,
    _is_single_leg,
    _normalise_trades,
    _resolve_entry_date,
    _resolve_expiration,
    _select_highest_premium,
    _select_nearest,
    simulate,
)
from optopsy.types import Commission, TargetRange

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

_CHAIN_COLS = [
    "underlying_symbol",
    "option_type",
    "expiration",
    "quote_date",
    "strike",
    "bid",
    "ask",
    "delta",
]

# ---------------------------------------------------------------------------
# Fixture factories — each takes a direction and returns a DataFrame.
# Entry rows are constant across directions; only exit rows vary.
# ---------------------------------------------------------------------------


def _make_standard_data(direction):
    """3 strikes, calls+puts — entry identical, exit varies by direction."""
    exp_date = datetime.datetime(2018, 1, 31)
    entry = datetime.datetime(2018, 1, 1)
    exit_day = datetime.datetime(2018, 1, 31)
    rows = [
        # Entry — Calls (delta: 210→0.65, 212.5→0.50, 215→0.30)
        ["SPX", "call", exp_date, entry, 210.0, 8.50, 8.60, 0.65],
        ["SPX", "call", exp_date, entry, 212.5, 7.35, 7.45, 0.50],
        ["SPX", "call", exp_date, entry, 215.0, 6.00, 6.05, 0.30],
        # Entry — Puts (delta: 210→-0.30, 212.5→-0.50, 215→-0.65)
        ["SPX", "put", exp_date, entry, 210.0, 4.50, 4.60, -0.30],
        ["SPX", "put", exp_date, entry, 212.5, 5.70, 5.80, -0.50],
        ["SPX", "put", exp_date, entry, 215.0, 7.10, 7.20, -0.65],
    ]
    if direction == "up":
        rows += [
            ["SPX", "call", exp_date, exit_day, 210.0, 9.90, 10.0, 0.99],
            ["SPX", "call", exp_date, exit_day, 212.5, 7.45, 7.55, 0.95],
            ["SPX", "call", exp_date, exit_day, 215.0, 4.96, 5.05, 0.85],
            ["SPX", "put", exp_date, exit_day, 210.0, 0.0, 0.0, -0.01],
            ["SPX", "put", exp_date, exit_day, 212.5, 0.0, 0.0, -0.05],
            ["SPX", "put", exp_date, exit_day, 215.0, 0.0, 0.0, -0.15],
        ]
    elif direction == "down":
        rows += [
            ["SPX", "call", exp_date, exit_day, 210.0, 0.50, 0.60, 0.15],
            ["SPX", "call", exp_date, exit_day, 212.5, 0.10, 0.20, 0.05],
            ["SPX", "call", exp_date, exit_day, 215.0, 0.02, 0.08, 0.01],
            ["SPX", "put", exp_date, exit_day, 210.0, 2.80, 3.00, -0.85],
            ["SPX", "put", exp_date, exit_day, 212.5, 5.30, 5.50, -0.95],
            ["SPX", "put", exp_date, exit_day, 215.0, 7.80, 8.00, -0.99],
        ]
    else:  # sideways
        rows += [
            ["SPX", "call", exp_date, exit_day, 210.0, 4.40, 4.60, 0.70],
            ["SPX", "call", exp_date, exit_day, 212.5, 2.00, 2.20, 0.50],
            ["SPX", "call", exp_date, exit_day, 215.0, 0.50, 0.70, 0.25],
            ["SPX", "put", exp_date, exit_day, 210.0, 0.40, 0.60, -0.25],
            ["SPX", "put", exp_date, exit_day, 212.5, 1.00, 1.20, -0.50],
            ["SPX", "put", exp_date, exit_day, 215.0, 2.40, 2.60, -0.70],
        ]
    return pd.DataFrame(data=rows, columns=_CHAIN_COLS)


def _make_multi_strike_data(direction):
    """5 strikes, calls+puts — entry identical, exit varies by direction."""
    exp_date = datetime.datetime(2018, 1, 31)
    entry = datetime.datetime(2018, 1, 1)
    exit_day = datetime.datetime(2018, 1, 31)
    rows = [
        # Entry — Calls (delta: 207.5→0.80, 210→0.65, 212.5→0.50, 215→0.35, 217.5→0.20)
        ["SPX", "call", exp_date, entry, 207.5, 6.90, 7.00, 0.80],
        ["SPX", "call", exp_date, entry, 210.0, 4.90, 5.00, 0.65],
        ["SPX", "call", exp_date, entry, 212.5, 3.00, 3.10, 0.50],
        ["SPX", "call", exp_date, entry, 215.0, 1.50, 1.60, 0.35],
        ["SPX", "call", exp_date, entry, 217.5, 0.60, 0.70, 0.20],
        # Entry — Puts (delta: 207.5→-0.20, 210→-0.35, 212.5→-0.50, 215→-0.65, 217.5→-0.80)
        ["SPX", "put", exp_date, entry, 207.5, 0.40, 0.50, -0.20],
        ["SPX", "put", exp_date, entry, 210.0, 1.40, 1.50, -0.35],
        ["SPX", "put", exp_date, entry, 212.5, 3.00, 3.10, -0.50],
        ["SPX", "put", exp_date, entry, 215.0, 5.00, 5.10, -0.65],
        ["SPX", "put", exp_date, entry, 217.5, 7.00, 7.10, -0.80],
    ]
    if direction == "up":
        rows += [
            ["SPX", "call", exp_date, exit_day, 207.5, 7.45, 7.55, 0.99],
            ["SPX", "call", exp_date, exit_day, 210.0, 4.95, 5.05, 0.95],
            ["SPX", "call", exp_date, exit_day, 212.5, 2.45, 2.55, 0.85],
            ["SPX", "call", exp_date, exit_day, 215.0, 0.0, 0.10, 0.50],
            ["SPX", "call", exp_date, exit_day, 217.5, 0.0, 0.05, 0.10],
            ["SPX", "put", exp_date, exit_day, 207.5, 0.0, 0.05, -0.01],
            ["SPX", "put", exp_date, exit_day, 210.0, 0.0, 0.05, -0.05],
            ["SPX", "put", exp_date, exit_day, 212.5, 0.0, 0.05, -0.15],
            ["SPX", "put", exp_date, exit_day, 215.0, 0.0, 0.05, -0.50],
            ["SPX", "put", exp_date, exit_day, 217.5, 2.45, 2.55, -0.90],
        ]
    elif direction == "down":
        rows += [
            ["SPX", "call", exp_date, exit_day, 207.5, 0.80, 0.90, 0.55],
            ["SPX", "call", exp_date, exit_day, 210.0, 0.10, 0.20, 0.15],
            ["SPX", "call", exp_date, exit_day, 212.5, 0.02, 0.08, 0.05],
            ["SPX", "call", exp_date, exit_day, 215.0, 0.01, 0.05, 0.01],
            ["SPX", "call", exp_date, exit_day, 217.5, 0.0, 0.04, 0.005],
            ["SPX", "put", exp_date, exit_day, 207.5, 0.30, 0.40, -0.45],
            ["SPX", "put", exp_date, exit_day, 210.0, 1.90, 2.10, -0.85],
            ["SPX", "put", exp_date, exit_day, 212.5, 4.40, 4.60, -0.95],
            ["SPX", "put", exp_date, exit_day, 215.0, 6.90, 7.10, -0.99],
            ["SPX", "put", exp_date, exit_day, 217.5, 9.40, 9.60, -1.0],
        ]
    else:  # sideways
        rows += [
            ["SPX", "call", exp_date, exit_day, 207.5, 5.40, 5.60, 0.80],
            ["SPX", "call", exp_date, exit_day, 210.0, 3.00, 3.20, 0.65],
            ["SPX", "call", exp_date, exit_day, 212.5, 1.00, 1.20, 0.50],
            ["SPX", "call", exp_date, exit_day, 215.0, 0.20, 0.40, 0.35],
            ["SPX", "call", exp_date, exit_day, 217.5, 0.05, 0.15, 0.20],
            ["SPX", "put", exp_date, exit_day, 207.5, 0.20, 0.30, -0.20],
            ["SPX", "put", exp_date, exit_day, 210.0, 0.80, 1.00, -0.35],
            ["SPX", "put", exp_date, exit_day, 212.5, 2.40, 2.60, -0.50],
            ["SPX", "put", exp_date, exit_day, 215.0, 4.80, 5.00, -0.65],
            ["SPX", "put", exp_date, exit_day, 217.5, 7.20, 7.40, -0.80],
        ]
    return pd.DataFrame(data=rows, columns=_CHAIN_COLS)


def _make_calendar_data(direction):
    """Call calendar data — entry identical, exit varies by direction."""
    front_exp = datetime.datetime(2018, 1, 31)
    back_exp = datetime.datetime(2018, 3, 2)
    entry_date = datetime.datetime(2018, 1, 1)
    exit_date = datetime.datetime(2018, 1, 24)
    rows = [
        # Entry — Front month calls
        ["SPX", "call", front_exp, entry_date, 210.0, 4.40, 4.50, 0.65],
        ["SPX", "call", front_exp, entry_date, 212.5, 2.90, 3.00, 0.50],
        ["SPX", "call", front_exp, entry_date, 215.0, 1.70, 1.80, 0.35],
        # Entry — Back month calls
        ["SPX", "call", back_exp, entry_date, 210.0, 6.40, 6.50, 0.60],
        ["SPX", "call", back_exp, entry_date, 212.5, 4.90, 5.00, 0.48],
        ["SPX", "call", back_exp, entry_date, 215.0, 3.60, 3.70, 0.35],
    ]
    if direction == "up":
        rows += [
            # Exit — Front month
            ["SPX", "call", front_exp, exit_date, 210.0, 5.40, 5.50, 0.85],
            ["SPX", "call", front_exp, exit_date, 212.5, 3.00, 3.10, 0.65],
            ["SPX", "call", front_exp, exit_date, 215.0, 0.80, 0.90, 0.35],
            # Exit — Back month
            ["SPX", "call", back_exp, exit_date, 210.0, 6.90, 7.00, 0.75],
            ["SPX", "call", back_exp, exit_date, 212.5, 5.00, 5.10, 0.60],
            ["SPX", "call", back_exp, exit_date, 215.0, 3.30, 3.40, 0.45],
        ]
    elif direction == "down":
        rows += [
            # Exit — Front month
            ["SPX", "call", front_exp, exit_date, 210.0, 1.00, 1.20, 0.30],
            ["SPX", "call", front_exp, exit_date, 212.5, 0.20, 0.40, 0.10],
            ["SPX", "call", front_exp, exit_date, 215.0, 0.05, 0.15, 0.03],
            # Exit — Back month (retains more time value)
            ["SPX", "call", back_exp, exit_date, 210.0, 3.00, 3.20, 0.40],
            ["SPX", "call", back_exp, exit_date, 212.5, 1.80, 2.00, 0.28],
            ["SPX", "call", back_exp, exit_date, 215.0, 0.90, 1.10, 0.15],
        ]
    else:  # sideways
        rows += [
            # Exit — Front month
            ["SPX", "call", front_exp, exit_date, 210.0, 3.20, 3.40, 0.65],
            ["SPX", "call", front_exp, exit_date, 212.5, 1.20, 1.40, 0.45],
            ["SPX", "call", front_exp, exit_date, 215.0, 0.30, 0.50, 0.20],
            # Exit — Back month (retains more time value)
            ["SPX", "call", back_exp, exit_date, 210.0, 5.20, 5.40, 0.60],
            ["SPX", "call", back_exp, exit_date, 212.5, 3.40, 3.60, 0.48],
            ["SPX", "call", back_exp, exit_date, 215.0, 2.00, 2.20, 0.35],
        ]
    return pd.DataFrame(data=rows, columns=_CHAIN_COLS)


def _make_calendar_put_data(direction):
    """Put calendar data — entry identical, exit varies by direction."""
    front_exp = datetime.datetime(2018, 1, 31)
    back_exp = datetime.datetime(2018, 3, 2)
    entry_date = datetime.datetime(2018, 1, 1)
    exit_date = datetime.datetime(2018, 1, 24)
    rows = [
        # Entry — Front month puts
        ["SPX", "put", front_exp, entry_date, 210.0, 1.40, 1.50, -0.35],
        ["SPX", "put", front_exp, entry_date, 212.5, 3.00, 3.10, -0.50],
        ["SPX", "put", front_exp, entry_date, 215.0, 4.40, 4.50, -0.65],
        # Entry — Back month puts
        ["SPX", "put", back_exp, entry_date, 210.0, 3.40, 3.50, -0.40],
        ["SPX", "put", back_exp, entry_date, 212.5, 4.90, 5.00, -0.48],
        ["SPX", "put", back_exp, entry_date, 215.0, 6.40, 6.50, -0.60],
    ]
    if direction == "up":
        rows += [
            # Exit — Front month
            ["SPX", "put", front_exp, exit_date, 210.0, 0.20, 0.30, -0.10],
            ["SPX", "put", front_exp, exit_date, 212.5, 0.40, 0.50, -0.25],
            ["SPX", "put", front_exp, exit_date, 215.0, 1.40, 1.50, -0.55],
            # Exit — Back month
            ["SPX", "put", back_exp, exit_date, 210.0, 2.40, 2.50, -0.25],
            ["SPX", "put", back_exp, exit_date, 212.5, 3.90, 4.00, -0.40],
            ["SPX", "put", back_exp, exit_date, 215.0, 5.40, 5.50, -0.55],
        ]
    elif direction == "down":
        rows += [
            # Exit — Front month
            ["SPX", "put", front_exp, exit_date, 210.0, 2.80, 3.00, -0.65],
            ["SPX", "put", front_exp, exit_date, 212.5, 4.80, 5.00, -0.85],
            ["SPX", "put", front_exp, exit_date, 215.0, 7.00, 7.20, -0.95],
            # Exit — Back month (retains more time value)
            ["SPX", "put", back_exp, exit_date, 210.0, 4.40, 4.60, -0.55],
            ["SPX", "put", back_exp, exit_date, 212.5, 6.20, 6.40, -0.72],
            ["SPX", "put", back_exp, exit_date, 215.0, 8.20, 8.40, -0.85],
        ]
    else:  # sideways
        rows += [
            # Exit — Front month
            ["SPX", "put", front_exp, exit_date, 210.0, 0.80, 1.00, -0.35],
            ["SPX", "put", front_exp, exit_date, 212.5, 2.00, 2.20, -0.50],
            ["SPX", "put", front_exp, exit_date, 215.0, 3.80, 4.00, -0.65],
            # Exit — Back month (retains more time value)
            ["SPX", "put", back_exp, exit_date, 210.0, 3.00, 3.20, -0.40],
            ["SPX", "put", back_exp, exit_date, 212.5, 4.60, 4.80, -0.48],
            ["SPX", "put", back_exp, exit_date, 215.0, 6.20, 6.40, -0.60],
        ]
    return pd.DataFrame(data=rows, columns=_CHAIN_COLS)


# ---------------------------------------------------------------------------
# Fixtures — static (up-market) datasets derived from factories
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def data():
    """Basic option chain data with one entry date and one exit date (up market)."""
    return _make_standard_data("up")


@pytest.fixture(scope="module")
def multi_strike_data():
    """Data with 5 strikes for testing multi-leg strategies (up market)."""
    return _make_multi_strike_data("up")


@pytest.fixture(scope="module")
def multi_entry_data():
    """Data with TWO entry dates and TWO expirations for position limit testing."""
    exp1 = datetime.datetime(2018, 1, 31)
    exp2 = datetime.datetime(2018, 2, 28)
    entry1 = datetime.datetime(2018, 1, 1)
    entry2 = datetime.datetime(2018, 1, 15)
    exit1 = datetime.datetime(2018, 1, 31)
    exit2 = datetime.datetime(2018, 2, 28)
    d = [
        # Entry 1 — exp1
        ["SPX", "call", exp1, entry1, 212.5, 7.35, 7.45, 0.50],
        ["SPX", "call", exp1, entry1, 215.0, 6.00, 6.05, 0.30],
        # Entry 2 — exp2
        ["SPX", "call", exp2, entry2, 212.5, 8.00, 8.10, 0.50],
        ["SPX", "call", exp2, entry2, 215.0, 5.50, 5.60, 0.30],
        # Exit 1
        ["SPX", "call", exp1, exit1, 212.5, 7.45, 7.55, 0.95],
        ["SPX", "call", exp1, exit1, 215.0, 4.96, 5.05, 0.85],
        # Exit 2
        ["SPX", "call", exp2, exit2, 212.5, 9.50, 9.60, 0.95],
        ["SPX", "call", exp2, exit2, 215.0, 7.00, 7.10, 0.85],
    ]
    return pd.DataFrame(data=d, columns=_CHAIN_COLS)


@pytest.fixture(scope="module")
def calendar_data():
    """Calendar spread test data with calls (up market)."""
    return _make_calendar_data("up")


@pytest.fixture(scope="module")
def calendar_put_data():
    """Calendar spread test data with puts (up market)."""
    return _make_calendar_put_data("up")


# ---------------------------------------------------------------------------
# Strategy specs and shared assertion helper
# ---------------------------------------------------------------------------

_Spec = namedtuple("_Spec", ["fn", "entry_sign", "kwargs"], defaults=[{}])

# Delta overrides for strategies that need distinct deltas per leg.
# With only 3 strikes (210, 212.5, 215) in standard data, spreads and
# protective puts need explicit deltas to select different strikes per leg.
_CALL_SPREAD_DELTAS = dict(
    leg1_delta=TargetRange(target=0.50, min=0.40, max=0.60),
    leg2_delta=TargetRange(target=0.30, min=0.20, max=0.40),
)
_PUT_SPREAD_DELTAS = dict(
    leg1_delta=TargetRange(target=0.30, min=0.20, max=0.40),
    leg2_delta=TargetRange(target=0.50, min=0.40, max=0.60),
)
_PROT_PUT_DELTAS = dict(
    leg1_delta=TargetRange(target=0.65, min=0.55, max=0.75),
    leg2_delta=TargetRange(target=0.65, min=0.55, max=0.75),
)
# Butterfly deltas: need 3 distinct strikes in ascending order
_BF_CALL_DELTAS = dict(
    leg1_delta=TargetRange(target=0.65, min=0.55, max=0.75),
    leg2_delta=TargetRange(target=0.50, min=0.40, max=0.60),
    leg3_delta=TargetRange(target=0.35, min=0.25, max=0.45),
)
_BF_PUT_DELTAS = dict(
    leg1_delta=TargetRange(target=0.35, min=0.25, max=0.45),
    leg2_delta=TargetRange(target=0.50, min=0.40, max=0.60),
    leg3_delta=TargetRange(target=0.65, min=0.55, max=0.75),
)
# Collar deltas: deep ITM call (stock proxy) + short OTM call + long OTM put
_COLLAR_DELTAS = dict(
    leg1_delta=TargetRange(target=0.80, min=0.60, max=0.90),
    leg2_delta=TargetRange(target=0.35, min=0.25, max=0.45),
    leg3_delta=TargetRange(target=0.35, min=0.25, max=0.45),
)
# Condor deltas: need 4 distinct strikes in ascending order
_CALL_CONDOR_DELTAS = dict(
    leg1_delta=TargetRange(target=0.80, min=0.60, max=0.90),
    leg2_delta=TargetRange(target=0.65, min=0.55, max=0.75),
    leg3_delta=TargetRange(target=0.35, min=0.25, max=0.45),
    leg4_delta=TargetRange(target=0.20, min=0.10, max=0.30),
)
_PUT_CONDOR_DELTAS = dict(
    leg1_delta=TargetRange(target=0.20, min=0.10, max=0.30),
    leg2_delta=TargetRange(target=0.35, min=0.25, max=0.45),
    leg3_delta=TargetRange(target=0.65, min=0.55, max=0.75),
    leg4_delta=TargetRange(target=0.80, min=0.60, max=0.90),
)

_STANDARD_SPECS = [
    _Spec(op.long_calls, "debit"),
    _Spec(op.long_puts, "debit"),
    _Spec(op.short_calls, "credit"),
    _Spec(op.short_puts, "credit"),
    _Spec(op.cash_secured_put, "credit"),
    _Spec(op.long_straddles, "debit"),
    _Spec(op.short_straddles, "credit"),
    _Spec(op.long_strangles, "debit"),
    _Spec(op.short_strangles, "credit"),
    _Spec(op.covered_call, "debit"),
    _Spec(op.protective_put, "debit", _PROT_PUT_DELTAS),
    _Spec(op.long_call_spread, "debit", _CALL_SPREAD_DELTAS),
    _Spec(op.short_call_spread, "credit", _CALL_SPREAD_DELTAS),
    _Spec(op.long_put_spread, "debit", _PUT_SPREAD_DELTAS),
    _Spec(op.short_put_spread, "credit", _PUT_SPREAD_DELTAS),
    _Spec(op.call_back_spread, "debit", _CALL_SPREAD_DELTAS),
    _Spec(op.put_back_spread, "debit", _PUT_SPREAD_DELTAS),
    _Spec(op.call_front_spread, "credit", _CALL_SPREAD_DELTAS),
    _Spec(op.put_front_spread, "credit", _PUT_SPREAD_DELTAS),
]

_MULTI_STRIKE_SPECS = [
    _Spec(op.long_call_butterfly, "debit", _BF_CALL_DELTAS),
    _Spec(op.short_call_butterfly, "credit", _BF_CALL_DELTAS),
    _Spec(op.long_put_butterfly, "debit", _BF_PUT_DELTAS),
    _Spec(op.short_put_butterfly, "credit", _BF_PUT_DELTAS),
    _Spec(op.iron_condor, "credit"),
    _Spec(op.iron_butterfly, "credit"),
    _Spec(op.reverse_iron_condor, "debit"),
    _Spec(op.reverse_iron_butterfly, "debit"),
    _Spec(op.collar, "debit", _COLLAR_DELTAS),
    _Spec(op.long_call_condor, "debit", _CALL_CONDOR_DELTAS),
    _Spec(op.short_call_condor, "credit", _CALL_CONDOR_DELTAS),
    _Spec(op.long_put_condor, "debit", _PUT_CONDOR_DELTAS),
    _Spec(op.short_put_condor, "credit", _PUT_CONDOR_DELTAS),
]

_CALL_CALENDAR_SPECS = [
    _Spec(op.long_call_calendar, "debit"),
    _Spec(op.short_call_calendar, "credit"),
    _Spec(op.long_call_diagonal, "debit"),
    _Spec(op.short_call_diagonal, "credit"),
]

_PUT_CALENDAR_SPECS = [
    _Spec(op.long_put_calendar, "debit"),
    _Spec(op.short_put_calendar, "credit"),
    _Spec(op.long_put_diagonal, "debit"),
    _Spec(op.short_put_diagonal, "credit"),
]

_CALENDAR_KWARGS = dict(
    front_dte_min=20,
    front_dte_max=40,
    back_dte_min=50,
    back_dte_max=90,
    exit_dte=7,
)


def _spec_id(spec):
    """Generate a readable test ID from a _Spec."""
    return spec.fn.__name__


def _assert_strategy_traits(result, entry_sign):
    """Validate behavioral traits common to all strategies."""
    assert isinstance(result, SimulationResult)
    assert result.summary["total_trades"] >= 1
    for _, t in result.trade_log.iterrows():
        # Entry sign
        if entry_sign == "debit":
            assert t["entry_cost"] > 0, (
                f"expected debit (entry_cost > 0), got {t['entry_cost']}"
            )
        else:
            assert t["entry_cost"] < 0, (
                f"expected credit (entry_cost < 0), got {t['entry_cost']}"
            )
        # P&L formula
        expected = (
            (t["exit_proceeds"] - t["entry_cost"]) * t["quantity"] * t["multiplier"]
        )
        assert t["realized_pnl"] == pytest.approx(expected)
        # Description
        assert isinstance(t["description"], str) and len(t["description"]) > 0


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


class TestSimulateSmoke:
    def test_returns_simulation_result(self, data):
        result = simulate(data, op.long_calls)
        assert isinstance(result, SimulationResult)
        assert isinstance(result.trade_log, pd.DataFrame)
        assert isinstance(result.equity_curve, pd.Series)
        assert isinstance(result.summary, dict)

    def test_trade_log_columns(self, data):
        result = simulate(data, op.long_calls)
        expected = {
            "trade_id",
            "underlying_symbol",
            "entry_date",
            "exit_date",
            "days_held",
            "expiration",
            "entry_cost",
            "exit_proceeds",
            "quantity",
            "multiplier",
            "dollar_cost",
            "dollar_proceeds",
            "commission",
            "realized_pnl",
            "pct_change",
            "cumulative_pnl",
            "equity",
            "description",
            "exit_type",
        }
        assert expected == set(result.trade_log.columns)

    def test_commission_is_deducted_from_realized_pnl_and_equity(self, data):
        result = simulate(
            data,
            op.long_calls,
            selector="first",
            slippage="mid",
            commission=0.65,
        )

        trade = result.trade_log.iloc[0]
        expected_pnl = (trade["exit_proceeds"] - trade["entry_cost"]) * trade[
            "quantity"
        ] * trade["multiplier"] - 1.30
        assert trade["commission"] == pytest.approx(1.30)
        assert trade["realized_pnl"] == pytest.approx(expected_pnl)
        assert trade["equity"] == pytest.approx(100_000 + expected_pnl)

    @pytest.mark.parametrize(
        ("commission", "expected_fee"),
        [
            (Commission(per_contract=0.65, base_fee=9.99), 23.88),
            (Commission(per_contract=0.10, min_fee=4.95), 9.90),
        ],
    )
    def test_quantity_scales_variable_fees_not_base_or_minimum(
        self, data, commission, expected_fee
    ):
        result = simulate(
            data,
            op.long_calls,
            selector="first",
            quantity=3,
            slippage="mid",
            commission=commission,
        )

        trade = result.trade_log.iloc[0]
        gross_pnl = (trade["exit_proceeds"] - trade["entry_cost"]) * 3 * 100
        assert trade["commission"] == pytest.approx(expected_fee)
        assert trade["realized_pnl"] == pytest.approx(gross_pnl - expected_fee)
        assert trade["equity"] == pytest.approx(100_000 + gross_pnl - expected_fee)
        assert result.summary["total_pnl"] == pytest.approx(gross_pnl - expected_fee)

    @pytest.mark.parametrize(("quantity", "multiplier"), [(1, 100), (3, 10)])
    def test_numeric_string_commission_matches_validated_fees(
        self, multi_strike_data, stock_data_multi_strike, quantity, multiplier
    ):
        commission = {
            "per_contract": "0.65",
            "per_share": "0.005",
            "base_fee": "1.00",
            "min_fee": "2.00",
        }
        original = commission.copy()
        kwargs = dict(
            stock_data=stock_data_multi_strike,
            quantity=quantity,
            multiplier=multiplier,
            selector="first",
            slippage="mid",
        )
        actual = simulate(
            multi_strike_data, op.covered_call, commission=commission, **kwargs
        )
        expected = simulate(
            multi_strike_data,
            op.covered_call,
            commission=Commission.model_validate(commission),
            **kwargs,
        )
        pd.testing.assert_frame_equal(actual.trade_log, expected.trade_log)
        pd.testing.assert_series_equal(actual.equity_curve, expected.equity_curve)
        fee = 2 * (max(1.0 + 0.65 * quantity, 2.0) + 0.005 * quantity * multiplier)
        assert actual.trade_log["commission"].iloc[0] == pytest.approx(fee)
        assert commission == original

    @pytest.mark.parametrize("value", ["invalid", "-0.65"])
    def test_invalid_string_commission_is_rejected(self, data, value):
        with pytest.raises(ValueError):
            simulate(data, op.long_calls, commission={"per_contract": value})

    def test_custom_selector_receives_lot_adjusted_candidate_returns(self, data):
        seen = {}

        def select_best_net_return(candidates):
            seen["candidates"] = candidates.copy()
            return candidates.loc[candidates["pct_change"].idxmax()]

        simulate(
            data,
            op.long_calls,
            selector=select_best_net_return,
            quantity=3,
            multiplier=100,
            slippage="mid",
            commission=Commission(per_contract=0.65, base_fee=9.99),
        )

        candidates = seen["candidates"]
        lot_size = 300
        expected = (
            (candidates["exit"] - candidates["entry"]) * lot_size
            - candidates["total_commission"]
        ) / (candidates["entry"].abs() * lot_size)
        assert candidates["pct_change"].to_numpy() == pytest.approx(expected.to_numpy())

    def test_stock_commission_scales_to_nonstandard_multiplier(
        self, multi_strike_data, stock_data_multi_strike
    ):
        result = simulate(
            multi_strike_data,
            op.covered_call,
            selector="first",
            multiplier=10,
            stock_data=stock_data_multi_strike,
            slippage="mid",
            commission=Commission(per_share=0.005),
        )

        trade = result.trade_log.iloc[0]
        assert trade["commission"] == pytest.approx(0.10)
        assert trade["realized_pnl"] == pytest.approx(
            (trade["exit_proceeds"] - trade["entry_cost"]) * 10 - 0.10
        )

    def test_missing_or_nan_commission_defaults_to_zero_and_fees_can_flip_win(self):
        trades = pd.DataFrame(
            {
                "underlying_symbol": ["SPX"],
                "entry_date": [pd.Timestamp("2018-01-01")],
                "exit_date": [pd.Timestamp("2018-02-01")],
                "expiration": [pd.Timestamp("2018-02-01")],
                "entry_cost": [1.0],
                "exit_proceeds": [1.005],
                "pct_change": [0.005],
                "description": ["call"],
                "exit_type": ["expiration"],
                "commission": [1.30],
            }
        )
        charged = _build_trade_log(trades, capital=100.0, quantity=1, multiplier=100)
        summary = _compute_summary(charged, capital=100.0)
        assert charged["commission"].iloc[0] == pytest.approx(1.30)
        assert charged["realized_pnl"].iloc[0] == pytest.approx(-0.80)
        assert charged["cumulative_pnl"].iloc[0] == pytest.approx(-0.80)
        assert charged["equity"].iloc[0] == pytest.approx(99.20)
        assert summary["total_pnl"] == pytest.approx(-0.80)
        assert summary["losing_trades"] == 1

        for commission_values in (None, [float("nan")]):
            normalized = trades.drop(columns="commission").copy()
            if commission_values is not None:
                normalized["commission"] = commission_values
            free = _build_trade_log(
                normalized, capital=100.0, quantity=1, multiplier=100
            )
            assert free["commission"].iloc[0] == pytest.approx(0.0)
            assert free["realized_pnl"].iloc[0] == pytest.approx(0.50)

    def test_summary_keys(self, data):
        result = simulate(data, op.long_calls)
        expected_keys = {
            "total_trades",
            "winning_trades",
            "losing_trades",
            "win_rate",
            "total_pnl",
            "total_return",
            "avg_pnl",
            "avg_win",
            "avg_loss",
            "max_win",
            "max_loss",
            "profit_factor",
            "max_drawdown",
            "avg_days_in_trade",
            "sharpe_ratio",
            "sortino_ratio",
            "var_95",
            "cvar_95",
            "calmar_ratio",
            "omega_ratio",
            "tail_ratio",
        }
        assert expected_keys == set(result.summary.keys())


# ---------------------------------------------------------------------------
# Single trade
# ---------------------------------------------------------------------------


class TestSingleTrade:
    def test_one_entry_produces_one_trade(self, data):
        result = simulate(data, op.long_calls, selector="first")
        assert len(result.trade_log) == 1

    def test_entry_and_exit_dates(self, data):
        result = simulate(data, op.long_calls, selector="first")
        trade = result.trade_log.iloc[0]
        assert pd.Timestamp(trade["entry_date"]) == pd.Timestamp("2018-01-01")
        assert pd.Timestamp(trade["exit_date"]) == pd.Timestamp("2018-01-31")

    def test_days_held(self, data):
        result = simulate(data, op.long_calls, selector="first")
        trade = result.trade_log.iloc[0]
        assert trade["days_held"] == 30


# ---------------------------------------------------------------------------
# Position limits
# ---------------------------------------------------------------------------


class TestPositionLimits:
    def test_max_positions_one_prevents_overlap(self, multi_entry_data):
        result = simulate(
            multi_entry_data, op.long_calls, max_positions=1, selector="first"
        )
        # With max_positions=1, the second trade overlaps the first and is skipped
        assert result.summary["total_trades"] == 1

    def test_max_positions_greater_allows_concurrent(self, multi_entry_data):
        result = simulate(
            multi_entry_data, op.long_calls, max_positions=5, selector="first"
        )
        # With high max_positions, both trades should execute
        assert result.summary["total_trades"] == 2


# ---------------------------------------------------------------------------
# Selectors
# ---------------------------------------------------------------------------


class TestSelectors:
    @pytest.mark.parametrize(
        "selector", ["nearest", "highest_premium", "lowest_premium", "first"]
    )
    @pytest.mark.parametrize("portfolio", [False, True])
    def test_categorical_symbols_match_strings(self, data, selector, portfolio):
        """Unused symbol categories must never be passed to a selector."""
        candidates = op.long_calls(data, raw=True)

        def string_strategy(data, **kwargs):
            return candidates.copy()

        def categorical_strategy(data, **kwargs):
            result = candidates.copy()
            result["underlying_symbol"] = pd.Categorical(
                result["underlying_symbol"], categories=["SPX", "UNUSED"]
            )
            return result

        def run(strategy):
            if portfolio:
                return op.simulate_portfolio(
                    [
                        {
                            "data": data,
                            "strategy": strategy,
                            "weight": 1.0,
                            "name": "test",
                            "selector": selector,
                        }
                    ]
                )
            return simulate(data, strategy, selector=selector)

        expected = run(string_strategy)
        actual = run(categorical_strategy)
        assert actual.summary["total_trades"] == 1
        # Vectorized selection preserves the input symbol dtype.
        comparable_log = actual.trade_log.assign(
            underlying_symbol=actual.trade_log["underlying_symbol"].astype(
                expected.trade_log["underlying_symbol"].dtype
            )
        )
        pd.testing.assert_frame_equal(comparable_log, expected.trade_log)
        pd.testing.assert_series_equal(actual.equity_curve, expected.equity_curve)
        assert actual.summary == expected.summary

    def test_nearest_selector(self, data):
        result = simulate(data, op.long_calls, selector="nearest")
        assert result.summary["total_trades"] == 1

    def test_first_selector(self, data):
        result = simulate(data, op.long_calls, selector="first")
        assert result.summary["total_trades"] == 1

    def test_highest_premium_selector(self, data):
        result = simulate(data, op.long_calls, selector="highest_premium")
        assert result.summary["total_trades"] == 1

    def test_lowest_premium_selector(self, data):
        result = simulate(data, op.long_calls, selector="lowest_premium")
        assert result.summary["total_trades"] == 1

    def test_invalid_selector_raises(self, data):
        with pytest.raises(ValueError, match="Unknown selector"):
            simulate(data, op.long_calls, selector="nonexistent")

    def test_custom_callable_selector(self, data):
        def my_selector(candidates):
            return candidates.iloc[-1]

        result = simulate(data, op.long_calls, selector=my_selector)
        assert result.summary["total_trades"] == 1


# ---------------------------------------------------------------------------
# Credit strategy P&L
# ---------------------------------------------------------------------------


class TestCreditStrategy:
    def test_short_call_entry_cost_negative(self, data):
        """Short single-leg strategies should have negative entry_cost (credit)."""
        result = simulate(data, op.short_calls, selector="first")
        assert result.summary["total_trades"] == 1
        trade = result.trade_log.iloc[0]
        # After normalisation, short single-leg entry_cost is negative
        assert trade["entry_cost"] < 0

    def test_short_call_pnl_formula(self, data):
        """P&L = (exit_proceeds - entry_cost) * qty * mult for all strategies."""
        result = simulate(data, op.short_calls, selector="first")
        assert result.summary["total_trades"] == 1
        trade = result.trade_log.iloc[0]
        expected_pnl = (
            (trade["exit_proceeds"] - trade["entry_cost"])
            * trade["quantity"]
            * trade["multiplier"]
        )
        assert trade["realized_pnl"] == pytest.approx(expected_pnl)

    def test_short_call_losing_trade_negative_pnl(self, data):
        """Short call where underlying goes up should lose money."""
        # Data has underlying going from 213.93 to 220 — ATM calls go up
        # Target ATM delta to select the 212.5 call which gains value
        result = simulate(
            data,
            op.short_calls,
            selector="first",
            leg1_delta=TargetRange(target=0.50, min=0.40, max=0.60),
        )
        assert result.summary["total_trades"] == 1
        trade = result.trade_log.iloc[0]
        # Option went up: bad for short seller → negative P&L
        assert trade["realized_pnl"] < 0

    def test_short_put_spread_pnl(self, data):
        """Short put spread (credit spread) P&L = (exit - entry) * qty * mult."""
        result = simulate(
            data, op.short_put_spread, selector="first", **_PUT_SPREAD_DELTAS
        )
        assert result.summary["total_trades"] == 1
        trade = result.trade_log.iloc[0]
        expected_pnl = (
            (trade["exit_proceeds"] - trade["entry_cost"])
            * trade["quantity"]
            * trade["multiplier"]
        )
        assert trade["realized_pnl"] == pytest.approx(expected_pnl)


# ---------------------------------------------------------------------------
# Capital tracking
# ---------------------------------------------------------------------------


class TestCapitalTracking:
    def test_equity_equals_capital_plus_pnl(self, data):
        capital = 50_000.0
        result = simulate(data, op.long_calls, capital=capital, selector="first")
        assert result.summary["total_trades"] == 1
        last_trade = result.trade_log.iloc[-1]
        assert last_trade["equity"] == pytest.approx(
            capital + last_trade["cumulative_pnl"]
        )

    def test_low_capital_trade_still_executes(self, data):
        """Trades execute regardless of capital; no pre-trade capital gate."""
        result = simulate(data, op.long_calls, capital=1.0, selector="first")
        # The trade executes even with $1 capital
        assert result.summary["total_trades"] == 1

    def test_quantity_multiplier_affect_cost(self, data):
        result1 = simulate(
            data, op.long_calls, quantity=1, multiplier=100, selector="first"
        )
        result2 = simulate(
            data, op.long_calls, quantity=2, multiplier=100, selector="first"
        )
        assert result1.summary["total_trades"] == 1
        assert result2.summary["total_trades"] == 1
        cost1 = result1.trade_log.iloc[0]["dollar_cost"]
        cost2 = result2.trade_log.iloc[0]["dollar_cost"]
        assert cost2 == pytest.approx(cost1 * 2)


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------


class TestSummaryStats:
    def test_win_rate_calculation(self, data):
        result = simulate(data, op.long_calls, selector="first")
        s = result.summary
        assert s["total_trades"] > 0
        expected_wr = s["winning_trades"] / s["total_trades"]
        assert s["win_rate"] == pytest.approx(expected_wr)

    def test_total_return_calculation(self, data):
        capital = 100_000.0
        result = simulate(data, op.long_calls, capital=capital, selector="first")
        s = result.summary
        assert s["total_return"] == pytest.approx(s["total_pnl"] / capital)

    def test_profit_factor_no_losses(self, data):
        # Target ITM call (210 strike, delta=0.65) that gains value in up market
        result = simulate(
            data,
            op.long_calls,
            selector="first",
            leg1_delta=TargetRange(target=0.65, min=0.55, max=0.75),
        )
        s = result.summary
        assert s["total_trades"] > 0
        assert s["losing_trades"] == 0
        assert s["winning_trades"] > 0
        assert s["profit_factor"] == float("inf")

    def test_breakeven_not_counted_as_loss(self):
        """A trade with $0 P&L should not count as a loss."""
        from optopsy.simulator import _compute_summary

        trade_log = pd.DataFrame(
            {
                "realized_pnl": [100.0, 0.0, -50.0],
                "equity": [100_100.0, 100_100.0, 100_050.0],
                "pct_change": [0.10, 0.0, -0.05],
                "days_held": [30, 30, 30],
            }
        )
        s = _compute_summary(trade_log, 100_000.0)
        assert s["winning_trades"] == 1
        assert s["losing_trades"] == 1
        assert s["total_trades"] == 3

    def test_profit_factor_zero_when_all_breakeven(self):
        """All breakeven trades → profit_factor should be 0, not inf."""
        from optopsy.simulator import _compute_summary

        trade_log = pd.DataFrame(
            {
                "realized_pnl": [0.0, 0.0],
                "equity": [100_000.0, 100_000.0],
                "pct_change": [0.0, 0.0],
                "days_held": [30, 30],
            }
        )
        s = _compute_summary(trade_log, 100_000.0)
        assert s["profit_factor"] == 0.0

    def test_profit_factor_zero_when_all_losers(self):
        """All losing trades → profit_factor should be 0.0."""
        from optopsy.simulator import _compute_summary

        trade_log = pd.DataFrame(
            {
                "realized_pnl": [-100.0, -200.0, -50.0],
                "equity": [99_900.0, 99_700.0, 99_650.0],
                "pct_change": [-0.001, -0.002, -0.0005],
                "days_held": [30, 30, 30],
            }
        )
        s = _compute_summary(trade_log, 100_000.0)
        assert s["profit_factor"] == 0.0
        assert s["winning_trades"] == 0
        assert s["losing_trades"] == 3

    def test_duplicate_exit_dates_handled(self):
        """Multiple trades exiting on the same date should not cause resample errors."""
        from optopsy.simulator import _compute_summary

        trade_log = pd.DataFrame(
            {
                "entry_date": pd.to_datetime(
                    ["2018-01-10", "2018-01-10", "2018-01-11", "2018-01-12"]
                ),
                "exit_date": pd.to_datetime(
                    ["2018-01-15", "2018-01-15", "2018-01-16", "2018-01-20"]
                ),
                "realized_pnl": [100.0, 100.0, -50.0, 200.0],
                "equity": [100_100.0, 100_200.0, 100_150.0, 100_350.0],
                "pct_change": [0.001, 0.001, -0.0005, 0.002],
                "days_held": [5, 5, 5, 8],
            }
        )
        s = _compute_summary(trade_log, 100_000.0)
        assert s["total_trades"] == 4
        assert s["winning_trades"] == 3
        assert s["losing_trades"] == 1
        assert "sharpe_ratio" in s
        assert "sortino_ratio" in s


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


class TestArgumentValidation:
    def test_zero_capital_raises(self, data):
        with pytest.raises(ValueError, match="capital"):
            simulate(data, op.long_calls, capital=0)

    def test_negative_capital_raises(self, data):
        with pytest.raises(ValueError, match="capital"):
            simulate(data, op.long_calls, capital=-1000)

    def test_zero_quantity_raises(self, data):
        with pytest.raises(ValueError, match="quantity"):
            simulate(data, op.long_calls, quantity=0)

    def test_zero_max_positions_raises(self, data):
        with pytest.raises(ValueError, match="max_positions"):
            simulate(data, op.long_calls, max_positions=0)

    def test_zero_multiplier_raises(self, data):
        with pytest.raises(ValueError, match="multiplier"):
            simulate(data, op.long_calls, multiplier=0)


# ---------------------------------------------------------------------------
# Empty result
# ---------------------------------------------------------------------------


class TestEmptyResult:
    def test_empty_data_returns_empty_result(self):
        empty = pd.DataFrame(columns=_CHAIN_COLS)
        result = simulate(empty, op.long_calls, selector="first")
        assert isinstance(result, SimulationResult)
        assert result.summary["total_trades"] == 0
        assert result.trade_log.empty
        assert result.equity_curve.empty


# ---------------------------------------------------------------------------
# Calendar strategies
# ---------------------------------------------------------------------------


class TestExitDte:
    def test_nonzero_exit_dte(self):
        """When exit_dte > 0, exit_date = expiration - exit_dte and days_held adjusts."""
        exp_date = datetime.datetime(2018, 1, 31)
        entry = datetime.datetime(2018, 1, 1)
        # exit_dte=7 means exit 7 days before expiration → Jan 24
        exit_day = datetime.datetime(2018, 1, 24)
        d = [
            ["SPX", "call", exp_date, entry, 212.5, 7.35, 7.45, 0.50],
            ["SPX", "call", exp_date, entry, 215.0, 6.00, 6.05, 0.30],
            ["SPX", "call", exp_date, exit_day, 212.5, 7.45, 7.55, 0.85],
            ["SPX", "call", exp_date, exit_day, 215.0, 4.96, 5.05, 0.65],
        ]
        df = pd.DataFrame(data=d, columns=_CHAIN_COLS)

        exit_dte = 7
        result = simulate(df, op.long_calls, selector="first", exit_dte=exit_dte)
        assert result.summary["total_trades"] == 1
        trade = result.trade_log.iloc[0]
        expected_exit = pd.Timestamp("2018-01-24")
        assert pd.Timestamp(trade["exit_date"]) == expected_exit
        expected_days = (expected_exit - pd.Timestamp("2018-01-01")).days
        assert trade["days_held"] == expected_days


# ---------------------------------------------------------------------------
# Column detection helpers
# ---------------------------------------------------------------------------


class TestColumnDetection:
    def test_is_single_leg(self):
        cols = pd.Index(
            ["entry", "exit", "quote_date_entry", "underlying_symbol", "strike"]
        )
        assert _is_single_leg(cols) is True

    def test_is_not_single_leg_with_total_cost(self):
        cols = pd.Index(
            [
                "entry",
                "exit",
                "quote_date_entry",
                "total_entry_cost",
                "total_exit_proceeds",
            ]
        )
        assert _is_single_leg(cols) is False

    def test_is_calendar(self):
        cols = pd.Index(["expiration_leg1", "expiration_leg2", "total_entry_cost"])
        assert _is_calendar(cols) is True

    def test_is_not_calendar(self):
        cols = pd.Index(["expiration", "total_entry_cost"])
        assert _is_calendar(cols) is False

    def test_resolve_entry_date_from_column(self):
        df = pd.DataFrame({"quote_date_entry": ["2020-01-01"], "strike": [100]})
        result = _resolve_entry_date(df)
        assert result.iloc[0] == pd.Timestamp("2020-01-01")

    def test_resolve_entry_date_derived(self):
        df = pd.DataFrame({"expiration": ["2020-02-01"], "dte_entry": [30]})
        result = _resolve_entry_date(df)
        assert result.iloc[0] == pd.Timestamp("2020-01-02")

    def test_find_cost_col_multi_leg(self):
        df = pd.DataFrame({"total_entry_cost": [1.0]})
        assert _find_cost_col(df) == "total_entry_cost"

    def test_find_cost_col_single_leg(self):
        df = pd.DataFrame({"entry": [1.0]})
        assert _find_cost_col(df) == "entry"


# ---------------------------------------------------------------------------
# Trade normalisation
# ---------------------------------------------------------------------------


class TestNormaliseTrades:
    def test_single_leg_normalisation(self):
        raw = pd.DataFrame(
            {
                "underlying_symbol": ["SPX"],
                "underlying_price_entry": [213.93],
                "quote_date_entry": [pd.Timestamp("2018-01-01")],
                "option_type": ["call"],
                "expiration": [pd.Timestamp("2018-01-31")],
                "dte_entry": [30],
                "strike": [212.5],
                "entry": [7.40],
                "exit": [7.50],
                "pct_change": [0.0135],
            }
        )
        result = _normalise_trades(raw)
        assert "entry_date" in result.columns
        assert "exit_date" in result.columns
        assert "entry_cost" in result.columns
        assert "exit_proceeds" in result.columns
        assert len(result) == 1

    def test_multi_leg_normalisation(self):
        raw = pd.DataFrame(
            {
                "underlying_symbol": ["SPX"],
                "underlying_price_entry_leg1": [213.93],
                "expiration": [pd.Timestamp("2018-01-31")],
                "dte_entry": [30],
                "option_type_leg1": ["call"],
                "strike_leg1": [212.5],
                "option_type_leg2": ["call"],
                "strike_leg2": [215.0],
                "total_entry_cost": [1.375],
                "total_exit_proceeds": [2.495],
                "pct_change": [0.8145],
            }
        )
        result = _normalise_trades(raw)
        assert "entry_date" in result.columns
        assert result.iloc[0]["entry_cost"] == 1.375


# ---------------------------------------------------------------------------
# Equity curve
# ---------------------------------------------------------------------------


class TestEquityCurve:
    def test_equity_curve_indexed_by_exit_date(self, data):
        result = simulate(data, op.long_calls, selector="first")
        if not result.equity_curve.empty:
            assert result.equity_curve.index.name == "exit_date"

    def test_equity_curve_monotonic_for_all_wins(self, data):
        result = simulate(data, op.long_calls, selector="first")
        if result.summary["losing_trades"] == 0 and not result.equity_curve.empty:
            assert result.equity_curve.is_monotonic_increasing


# ---------------------------------------------------------------------------
# Trade filtering (overlap and expiration dedup)
# ---------------------------------------------------------------------------


class TestFilterTrades:
    def test_overlap_filter(self):
        """Trade 2 overlaps trade 1; trade 3 does not. Only 2 trades execute."""
        trades = pd.DataFrame(
            {
                "entry_date": pd.to_datetime(
                    ["2018-01-01", "2018-01-15", "2018-02-01"]
                ),
                "exit_date": pd.to_datetime(["2018-01-31", "2018-02-15", "2018-02-28"]),
                "expiration": pd.to_datetime(
                    ["2018-01-31", "2018-02-15", "2018-02-28"]
                ),
                "underlying_symbol": ["SPX"] * 3,
                "entry_cost": [1.0, 1.0, 1.0],
                "exit_proceeds": [1.5, 1.5, 1.5],
                "pct_change": [0.5, 0.5, 0.5],
                "description": ["t1", "t2", "t3"],
            }
        )
        filtered = _filter_trades(trades, max_positions=1)
        assert len(filtered) == 2
        assert filtered.iloc[0]["description"] == "t1"
        assert filtered.iloc[1]["description"] == "t3"

    def test_multi_position_expiration_dedup(self):
        """With max_positions=3, trades with duplicate expirations are skipped."""
        trades = pd.DataFrame(
            {
                "entry_date": pd.to_datetime(
                    ["2018-01-01", "2018-01-05", "2018-01-10"]
                ),
                "exit_date": pd.to_datetime(["2018-01-31", "2018-01-31", "2018-02-28"]),
                "expiration": pd.to_datetime(
                    ["2018-01-31", "2018-01-31", "2018-02-28"]
                ),
                "underlying_symbol": ["SPX"] * 3,
                "entry_cost": [1.0, 1.0, 1.0],
                "exit_proceeds": [1.5, 1.5, 1.5],
                "pct_change": [0.5, 0.5, 0.5],
                "description": ["t1", "t2", "t3"],
            }
        )
        filtered = _filter_trades(trades, max_positions=3)
        # t1 and t3 kept; t2 skipped because same expiration as t1
        assert len(filtered) == 2
        assert filtered.iloc[0]["description"] == "t1"
        assert filtered.iloc[1]["description"] == "t3"

    def test_ruin_truncation(self):
        """Build trade log stops at first trade where equity <= 0."""
        trades = pd.DataFrame(
            {
                "entry_date": pd.to_datetime(
                    ["2018-01-01", "2018-02-01", "2018-03-01"]
                ),
                "exit_date": pd.to_datetime(["2018-01-31", "2018-02-28", "2018-03-31"]),
                "expiration": pd.to_datetime(
                    ["2018-01-31", "2018-02-28", "2018-03-31"]
                ),
                "underlying_symbol": ["SPX"] * 3,
                "entry_cost": [5.0, 5.0, 5.0],
                "exit_proceeds": [1.0, 1.0, 1.0],
                "pct_change": [-0.8, -0.8, -0.8],
                "description": ["t1", "t2", "t3"],
            }
        )
        # capital=500, each trade loses (1-5)*1*100 = -400
        # After trade 1: equity = 500 + (-400) = 100
        # After trade 2: equity = 500 + (-800) = -300 → ruin
        log = _build_trade_log(trades, capital=500.0, quantity=1, multiplier=100)
        assert len(log) == 2
        assert log.iloc[-1]["equity"] <= 0


# ---------------------------------------------------------------------------
# Spot-check P&L for representative shapes
# ---------------------------------------------------------------------------


class TestSpotCheckPnl:
    """Hand-calculated P&L for representative strategies not already covered."""

    def test_long_strangles_pnl(self, data):
        """Long strangle from ``data`` fixture (selector=first).

        Strangles combine OTM call + OTM put at different strikes.
        Delta targeting (DEFAULT 0.30) selects:
          leg1 (put 210.0, abs delta 0.30): entry mid = (4.50+4.60)/2 = 4.55
          leg2 (call 215.0, delta 0.30):    entry mid = (6.00+6.05)/2 = 6.025
          total_entry_cost = 4.55 + 6.025 = 10.575  (debit)

        Exit (underlying 220):
          leg1 (put 210.0):  exit mid = (0.0+0.0)/2 = 0.0
          leg2 (call 215.0): exit mid = (4.96+5.05)/2 = 5.005
          total_exit_proceeds = 0.0 + 5.005 = 5.005

        realized_pnl = (5.005 - 10.575) * 1 * 100 = -557.0
        """
        result = simulate(data, op.long_strangles, selector="first", slippage="mid")
        assert result.summary["total_trades"] >= 1
        trade = result.trade_log.iloc[0]
        assert trade["entry_cost"] == pytest.approx(10.575)
        assert trade["exit_proceeds"] == pytest.approx(5.005)
        assert trade["realized_pnl"] == pytest.approx(-557.0)

    def test_long_put_butterfly_pnl(self, multi_strike_data):
        """Long put butterfly from ``multi_strike_data`` (selector=first).

        Long put butterfly: buy lower put, sell 2x middle put, buy upper put.
        Explicit deltas select 210.0/212.5/215.0 (width=2.5 each):
          leg1 (long put 210.0, abs delta 0.35): entry mid = (1.40+1.50)/2 = 1.45
          leg2 (short 2x put 212.5, abs delta 0.50): entry mid = -(3.00+3.10)/2 * 2 = -6.10
          leg3 (long put 215.0, abs delta 0.65): entry mid = (5.00+5.10)/2 = 5.05
          total_entry_cost = 1.45 + (-6.10) + 5.05 = 0.40

        Exit (underlying 215.0):
          leg1 (long put 210.0):    exit mid = (0.0+0.05)/2 = 0.025
          leg2 (short 2x put 212.5): exit mid = -(0.0+0.05)/2 * 2 = -0.05
          leg3 (long put 215.0):    exit mid = (0.0+0.05)/2 = 0.025
          total_exit_proceeds = 0.025 + (-0.05) + 0.025 = 0.0

        realized_pnl = (0.0 - 0.40) * 1 * 100 = -40.0
        """
        result = simulate(
            multi_strike_data,
            op.long_put_butterfly,
            selector="first",
            slippage="mid",
            **_BF_PUT_DELTAS,
        )
        assert result.summary["total_trades"] >= 1
        trade = result.trade_log.iloc[0]
        assert trade["entry_cost"] == pytest.approx(0.40)
        assert trade["exit_proceeds"] == pytest.approx(0.0)
        assert trade["realized_pnl"] == pytest.approx(-40.0)

    def test_iron_condor_pnl(self, multi_strike_data):
        """Iron condor from ``multi_strike_data`` (selector=first).

        Iron condor: long OTM put / short put / short call / long OTM call.
        Delta targeting selects 207.5/210.0/215.0/217.5:

          leg1 (long put 207.5, OTM):    entry mid = (0.40+0.50)/2 = 0.45
          leg2 (short put 210.0, DEFAULT): entry mid = -(1.40+1.50)/2 = -1.45
          leg3 (short call 215.0, DEFAULT): entry mid = -(1.50+1.60)/2 = -1.55
          leg4 (long call 217.5, OTM):   entry mid = (0.60+0.70)/2 = 0.65
          total_entry_cost = 0.45 - 1.45 - 1.55 + 0.65 = -1.90 (credit)

        Exit (underlying 215.0):
          leg1 (long put 207.5):   exit mid = (0.0+0.05)/2 = 0.025
          leg2 (short put 210.0):  exit mid = -(0.0+0.05)/2 = -0.025
          leg3 (short call 215.0): exit mid = -(0.0+0.10)/2 = -0.05
          leg4 (long call 217.5):  exit mid = (0.0+0.05)/2 = 0.025
          total_exit_proceeds = 0.025 - 0.025 - 0.05 + 0.025 = -0.025

        realized_pnl = (-0.025 - (-1.90)) * 1 * 100 = 187.5
        """
        result = simulate(
            multi_strike_data, op.iron_condor, selector="first", slippage="mid"
        )
        assert result.summary["total_trades"] >= 1
        trade = result.trade_log.iloc[0]
        assert trade["entry_cost"] == pytest.approx(-1.90)
        assert trade["exit_proceeds"] == pytest.approx(-0.025)
        assert trade["realized_pnl"] == pytest.approx(187.5)


# ---------------------------------------------------------------------------
# Directional fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=["up", "down", "sideways"], scope="module")
def directional_data(request):
    return _make_standard_data(request.param), request.param


@pytest.fixture(params=["up", "down", "sideways"], scope="module")
def directional_multi_strike_data(request):
    return _make_multi_strike_data(request.param), request.param


@pytest.fixture(params=["up", "down", "sideways"], scope="module")
def directional_calendar_data(request):
    return _make_calendar_data(request.param), request.param


@pytest.fixture(params=["up", "down", "sideways"], scope="module")
def directional_calendar_put_data(request):
    return _make_calendar_put_data(request.param), request.param


# ---------------------------------------------------------------------------
# Parametrized smoke tests — all 40 strategies × 3 directions
# ---------------------------------------------------------------------------


class TestAllStrategiesDirectional:
    """Behavioural-trait assertions across up/down/sideways markets."""

    @pytest.mark.parametrize("spec", _STANDARD_SPECS, ids=_spec_id)
    def test_standard(self, directional_data, spec):
        df, _direction = directional_data
        result = simulate(df, spec.fn, selector="first", **spec.kwargs)
        _assert_strategy_traits(result, spec.entry_sign)

    @pytest.mark.parametrize("spec", _MULTI_STRIKE_SPECS, ids=_spec_id)
    def test_multi_strike(self, directional_multi_strike_data, spec):
        df, _direction = directional_multi_strike_data
        result = simulate(df, spec.fn, selector="first", **spec.kwargs)
        _assert_strategy_traits(result, spec.entry_sign)

    @pytest.mark.parametrize("spec", _CALL_CALENDAR_SPECS, ids=_spec_id)
    def test_call_calendar(self, directional_calendar_data, spec):
        df, _direction = directional_calendar_data
        result = simulate(df, spec.fn, selector="first", **_CALENDAR_KWARGS)
        _assert_strategy_traits(result, spec.entry_sign)

    @pytest.mark.parametrize("spec", _PUT_CALENDAR_SPECS, ids=_spec_id)
    def test_put_calendar(self, directional_calendar_put_data, spec):
        df, _direction = directional_calendar_put_data
        result = simulate(df, spec.fn, selector="first", **_CALENDAR_KWARGS)
        _assert_strategy_traits(result, spec.entry_sign)


# ---------------------------------------------------------------------------
# Spot-check: covered call and protective put
# ---------------------------------------------------------------------------


class TestSpotCheckCoveredProtective:
    """Hand-calculated P&L for covered call and protective put."""

    def test_covered_call_pnl(self, data):
        """Covered call from ``data`` fixture (UP market, selector=first).

        Covered call: long call (lower strike) + short call (upper strike).
        Default deep ITM leg1 (target delta 0.80) → 210.0 (delta 0.65, closest)
        Default leg2 (target delta 0.30) → 215.0 (delta 0.30)

        Strikes 210.0 / 215.0:
          leg1 (long call 210.0):  entry mid = (8.50+8.60)/2 = 8.55
          leg2 (short call 215.0): entry mid = -(6.00+6.05)/2 = -6.025
          total_entry_cost = 8.55 + (-6.025) = 2.525  (debit)

        Exit (underlying 220):
          leg1 (long call 210.0):  exit mid = (9.90+10.00)/2 = 9.95
          leg2 (short call 215.0): exit mid = -(4.96+5.05)/2 = -5.005
          total_exit_proceeds = 9.95 + (-5.005) = 4.945

        realized_pnl = (4.945 - 2.525) * 1 * 100 = 242.0
        """
        result = simulate(data, op.covered_call, selector="first", slippage="mid")
        assert result.summary["total_trades"] >= 1
        trade = result.trade_log.iloc[0]
        assert trade["entry_cost"] == pytest.approx(2.525)
        assert trade["exit_proceeds"] == pytest.approx(4.945)
        assert trade["realized_pnl"] == pytest.approx(242.0)

    def test_protective_put_pnl(self, data):
        """Protective put from ``data`` fixture (UP market, selector=first).

        Protective put: long call (lower strike) + long put (upper strike).
        Delta targeting: leg1 call delta 0.65 → 210.0, leg2 put abs 0.65 → 215.0.
          leg1 (long call 210.0): entry mid = (8.50+8.60)/2 = 8.55
          leg2 (long put 215.0):  entry mid = (7.10+7.20)/2 = 7.15
          total_entry_cost = 8.55 + 7.15 = 15.70  (debit)

        Exit (underlying 220):
          leg1 (long call 210.0): exit mid = (9.90+10.0)/2 = 9.95
          leg2 (long put 215.0):  exit mid = (0.0+0.0)/2 = 0.0
          total_exit_proceeds = 9.95 + 0.0 = 9.95

        realized_pnl = (9.95 - 15.70) * 1 * 100 = -575.0
        """
        result = simulate(
            data,
            op.protective_put,
            selector="first",
            slippage="mid",
            **_PROT_PUT_DELTAS,
        )
        assert result.summary["total_trades"] >= 1
        trade = result.trade_log.iloc[0]
        assert trade["entry_cost"] == pytest.approx(15.70)
        assert trade["exit_proceeds"] == pytest.approx(9.95)
        assert trade["realized_pnl"] == pytest.approx(-575.0)


# ---------------------------------------------------------------------------
# Spot-check: calendar strategies
# ---------------------------------------------------------------------------


class TestSpotCheckCalendar:
    """Hand-calculated P&L for calendar spreads."""

    @pytest.mark.parametrize(
        ("strategy", "back_strike", "back_delta"),
        [
            (op.long_call_calendar, 100, 0.3),
            (op.long_call_diagonal, 105, 0.5),
        ],
    )
    @pytest.mark.parametrize("entry", [0.0, 0.005, -0.005, 0.01, -0.01])
    @pytest.mark.parametrize("commission", [None, 0.65])
    @pytest.mark.parametrize(("quantity", "multiplier"), [(1, 100), (3, 10)])
    def test_near_zero_entry_return_guard(
        self,
        strategy,
        back_strike,
        back_delta,
        entry,
        commission,
        quantity,
        multiplier,
    ):
        data = pd.DataFrame(
            [
                ["TEST", "call", "2026-02-01", "2026-01-01", 100, 1, 1, 0.3],
                [
                    "TEST",
                    "call",
                    "2026-03-02",
                    "2026-01-01",
                    back_strike,
                    1 + entry,
                    1 + entry,
                    back_delta,
                ],
                ["TEST", "call", "2026-02-01", "2026-01-25", 100, 0.5, 0.5, 0.3],
                [
                    "TEST",
                    "call",
                    "2026-03-02",
                    "2026-01-25",
                    back_strike,
                    0.6,
                    0.6,
                    back_delta,
                ],
            ],
            columns=_CHAIN_COLS,
        )
        for col in ("expiration", "quote_date"):
            data[col] = pd.to_datetime(data[col])

        def selector(candidates):
            if abs(entry) < 0.01:
                assert candidates["pct_change"].isna().all()
            else:
                fee = 0 if commission is None else 4 * commission * quantity
                expected = ((0.1 - entry) * quantity * multiplier - fee) / (
                    abs(entry) * quantity * multiplier
                )
                assert candidates["pct_change"].iloc[0] == pytest.approx(expected)
            return candidates.iloc[0]

        result = simulate(
            data,
            strategy,
            selector=selector,
            slippage="mid",
            commission=commission,
            quantity=quantity,
            multiplier=multiplier,
        )
        assert len(result.trade_log) == 1
        trade = result.trade_log.iloc[0]
        fee = 0 if commission is None else 4 * commission * quantity
        pnl = (0.1 - entry) * quantity * multiplier - fee
        assert trade["commission"] == pytest.approx(fee)
        assert trade["realized_pnl"] == pytest.approx(pnl)
        assert trade["equity"] == pytest.approx(100_000 + pnl)
        assert result.summary["total_pnl"] == pytest.approx(pnl)
        if abs(entry) < 0.01:
            assert pd.isna(trade["pct_change"])
            assert result.summary["var_95"] == 0.0
            assert result.summary["cvar_95"] == 0.0
        else:
            expected = pnl / (abs(entry) * quantity * multiplier)
            assert trade["pct_change"] == pytest.approx(expected)
            assert result.summary["var_95"] == pytest.approx(expected)
            assert result.summary["cvar_95"] == pytest.approx(expected)

    def test_long_call_calendar_pnl(self, calendar_data):
        """Long call calendar from ``calendar_data`` (UP, selector=first → strike 215).

        Delta targeting (DEFAULT 0.30) selects strike 215.0 (delta 0.35).

        Front (short call 215): entry mid = -(1.70+1.80)/2 = -1.75
        Back (long call 215):   entry mid = (3.60+3.70)/2 = 3.65
        total_entry_cost = -1.75 + 3.65 = 1.90

        Exit:
        Front (short call 215): exit mid = -(0.80+0.90)/2 = -0.85
        Back (long call 215):   exit mid = (3.30+3.40)/2 = 3.35
        total_exit_proceeds = -0.85 + 3.35 = 2.50

        realized_pnl = (2.50 - 1.90) * 1 * 100 = 60.0
        """
        result = simulate(
            calendar_data,
            op.long_call_calendar,
            selector="first",
            slippage="mid",
            **_CALENDAR_KWARGS,
        )
        assert result.summary["total_trades"] >= 1
        trade = result.trade_log.iloc[0]
        assert trade["entry_cost"] == pytest.approx(1.90)
        assert trade["exit_proceeds"] == pytest.approx(2.50)
        assert trade["realized_pnl"] == pytest.approx(60.0)

    def test_long_put_calendar_pnl(self, calendar_put_data):
        """Long put calendar from ``calendar_put_data`` (UP, selector=first → strike 210).

        Front (short put 210): entry mid = -(1.40+1.50)/2 = -1.45
        Back (long put 210):   entry mid = (3.40+3.50)/2 = 3.45
        total_entry_cost = -1.45 + 3.45 = 2.00

        Exit:
        Front (short put 210): exit mid = -(0.20+0.30)/2 = -0.25
        Back (long put 210):   exit mid = (2.40+2.50)/2 = 2.45
        total_exit_proceeds = -0.25 + 2.45 = 2.20

        realized_pnl = (2.20 - 2.00) * 1 * 100 = 20.0
        """
        result = simulate(
            calendar_put_data,
            op.long_put_calendar,
            selector="first",
            slippage="mid",
            **_CALENDAR_KWARGS,
        )
        assert result.summary["total_trades"] >= 1
        trade = result.trade_log.iloc[0]
        assert trade["entry_cost"] == pytest.approx(2.00)
        assert trade["exit_proceeds"] == pytest.approx(2.20)
        assert trade["realized_pnl"] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# Multi-trade spread test
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def multi_entry_spread_data():
    """2 non-overlapping entry dates with puts at 2 strikes each."""
    exp1 = datetime.datetime(2018, 1, 31)
    exp2 = datetime.datetime(2018, 3, 2)
    entry1 = datetime.datetime(2018, 1, 1)
    entry2 = datetime.datetime(2018, 2, 1)
    exit1 = datetime.datetime(2018, 1, 31)
    exit2 = datetime.datetime(2018, 3, 2)
    d = [
        # Entry 1 — exp1
        ["SPX", "put", exp1, entry1, 212.5, 5.70, 5.80, -0.50],
        ["SPX", "put", exp1, entry1, 215.0, 7.10, 7.20, -0.65],
        # Exit 1
        ["SPX", "put", exp1, exit1, 212.5, 0.10, 0.20, -0.05],
        ["SPX", "put", exp1, exit1, 215.0, 0.05, 0.15, -0.10],
        # Entry 2 — exp2
        ["SPX", "put", exp2, entry2, 212.5, 4.80, 4.90, -0.50],
        ["SPX", "put", exp2, entry2, 215.0, 6.80, 6.90, -0.65],
        # Exit 2
        ["SPX", "put", exp2, exit2, 212.5, 0.20, 0.30, -0.10],
        ["SPX", "put", exp2, exit2, 215.0, 0.10, 0.20, -0.15],
    ]
    return pd.DataFrame(data=d, columns=_CHAIN_COLS)


@pytest.fixture(scope="module")
def multi_trade_spread_result(multi_entry_spread_data):
    """Shared simulation result for TestMultiTradeSpread."""
    return simulate(
        multi_entry_spread_data,
        op.short_put_spread,
        capital=100_000.0,
        max_positions=5,
        selector="first",
        leg1_delta=TargetRange(target=0.50, min=0.40, max=0.60),
        leg2_delta=TargetRange(target=0.65, min=0.55, max=0.75),
    )


class TestMultiTradeSpread:
    """Multi-trade tests for a spread strategy."""

    def test_two_trades_execute(self, multi_trade_spread_result):
        assert multi_trade_spread_result.summary["total_trades"] == 2

    def test_cumulative_pnl_is_cumsum(self, multi_trade_spread_result):
        log = multi_trade_spread_result.trade_log
        assert len(log) == 2
        assert log.iloc[0]["cumulative_pnl"] == pytest.approx(
            log.iloc[0]["realized_pnl"]
        )
        assert log.iloc[1]["cumulative_pnl"] == pytest.approx(
            log.iloc[0]["realized_pnl"] + log.iloc[1]["realized_pnl"]
        )

    def test_equity_equals_capital_plus_cumulative(self, multi_trade_spread_result):
        log = multi_trade_spread_result.trade_log
        for _, row in log.iterrows():
            assert row["equity"] == pytest.approx(100_000.0 + row["cumulative_pnl"])


# ---------------------------------------------------------------------------
# Selector edge cases
# ---------------------------------------------------------------------------


class TestSelectorEdgeCases:
    def test_select_nearest_with_delta_column(self):
        """When delta_entry is present, select row with abs(delta) closest to 0.50."""
        candidates = pd.DataFrame(
            {
                "delta_entry": [0.30, 0.52, 0.80],
                "strike": [100, 105, 110],
                "entry": [3.0, 4.0, 2.0],
            }
        )
        result = _select_nearest(candidates)
        # Row 1 has abs(delta - 0.50) = 0.02 (smallest)
        assert result["strike"] == 105

    def test_select_nearest_ultimate_fallback(self):
        """When no OTM, strike, or underlying_price columns exist, return first row."""
        candidates = pd.DataFrame(
            {
                "entry": [3.0, 4.0, 2.0],
                "some_other_col": ["a", "b", "c"],
            }
        )
        result = _select_nearest(candidates)
        assert result["entry"] == 3.0

    def test_select_highest_premium_multi_leg(self):
        """With total_entry_cost (signed), pick most negative (largest credit)."""
        candidates = pd.DataFrame(
            {
                "total_entry_cost": [-1.50, -3.00, -0.50],
                "strike_leg1": [100, 105, 110],
            }
        )
        result = _select_highest_premium(candidates)
        # Row 1 has total_entry_cost = -3.00 (most negative = largest credit)
        assert result["strike_leg1"] == 105


# ---------------------------------------------------------------------------
# Resolve helper errors
# ---------------------------------------------------------------------------


class TestResolveHelperErrors:
    def test_derive_entry_date_no_columns_raises(self):
        """_derive_entry_date raises ValueError when no expiration/dte columns exist."""
        df = pd.DataFrame({"strike": [100], "entry": [3.0]})
        with pytest.raises(ValueError, match="Cannot derive entry date"):
            _derive_entry_date(df)

    def test_resolve_expiration_no_columns_raises(self):
        """_resolve_expiration raises ValueError when no expiration column exists."""
        df = pd.DataFrame({"strike": [100], "entry": [3.0]})
        with pytest.raises(ValueError, match="Cannot determine expiration"):
            _resolve_expiration(df)


# ---------------------------------------------------------------------------
# Empty data paths
# ---------------------------------------------------------------------------


class TestEmptyDataPaths:
    def test_filter_trades_empty(self):
        """_filter_trades with empty DataFrame returns empty."""
        trades = pd.DataFrame(
            columns=["entry_date", "exit_date", "expiration", "underlying_symbol"]
        )
        result = _filter_trades(trades, max_positions=1)
        assert result.empty

    def test_build_trade_log_empty(self):
        """_build_trade_log with empty DataFrame returns empty with correct columns."""
        from optopsy.simulator import _TRADE_LOG_COLUMNS

        trades = pd.DataFrame(
            columns=[
                "entry_date",
                "exit_date",
                "expiration",
                "underlying_symbol",
                "entry_cost",
                "exit_proceeds",
                "pct_change",
                "description",
            ]
        )
        result = _build_trade_log(trades, capital=100_000.0, quantity=1, multiplier=100)
        assert result.empty
        assert list(result.columns) == _TRADE_LOG_COLUMNS


# ---------------------------------------------------------------------------
# Early exit (stop-loss / take-profit) in simulation
# ---------------------------------------------------------------------------


@pytest.fixture
def early_exit_sim_data():
    """Option chain with multiple quote dates to test early exits in simulations.

    Day 0  (entry, dte=30): call mid = 6.00
    Day 5  (dte=25):        call mid = 4.50 (down 25%)
    Day 10 (dte=20):        call mid = 3.00 (down 50%)
    Day 30 (dte=0):         call mid = 10.00 (expiration)
    """
    import datetime

    entry_date = datetime.datetime(2018, 1, 1)
    exp_date = datetime.datetime(2018, 1, 31)
    day5 = datetime.datetime(2018, 1, 6)
    day10 = datetime.datetime(2018, 1, 11)

    cols = [
        "underlying_symbol",
        "option_type",
        "expiration",
        "quote_date",
        "strike",
        "bid",
        "ask",
        "delta",
    ]
    d = [
        ["SPX", "call", exp_date, entry_date, 200.0, 5.90, 6.10, 0.30],
        ["SPX", "call", exp_date, day5, 200.0, 4.40, 4.60, 0.25],
        ["SPX", "call", exp_date, day10, 200.0, 2.90, 3.10, 0.18],
        ["SPX", "call", exp_date, exp_date, 200.0, 9.90, 10.10, 0.90],
    ]
    return pd.DataFrame(data=d, columns=cols)


class TestSimulateEarlyExits:
    """Tests that stop_loss/take_profit P&L logic applies correctly in simulate()."""

    def test_stop_loss_triggers_early_exit_date(self, early_exit_sim_data):
        """Stop-loss should cause the trade to exit before expiration."""
        result = simulate(
            early_exit_sim_data,
            op.long_calls,
            selector="first",
            stop_loss=-0.40,
            slippage="mid",
        )
        assert result.summary["total_trades"] == 1
        trade = result.trade_log.iloc[0]
        # Exit should be before expiration (stop triggered at day 10)
        exp_date = pd.Timestamp("2018-01-31")
        assert pd.Timestamp(trade["exit_date"]) < exp_date

    def test_stop_loss_exit_type_in_trade_log(self, early_exit_sim_data):
        """Trade log should record exit_type='stop_loss' when stop-loss triggers."""
        result = simulate(
            early_exit_sim_data,
            op.long_calls,
            selector="first",
            stop_loss=-0.40,
        )
        assert result.summary["total_trades"] == 1
        trade = result.trade_log.iloc[0]
        assert trade["exit_type"] == "stop_loss"

    def test_no_early_exit_uses_expiration_exit_type(self, early_exit_sim_data):
        """Without early exit, trade log should record exit_type='expiration'."""
        result = simulate(
            early_exit_sim_data,
            op.long_calls,
            selector="first",
        )
        assert result.summary["total_trades"] == 1
        trade = result.trade_log.iloc[0]
        assert trade["exit_type"] == "expiration"

    def test_stop_loss_pnl_is_correct(self, early_exit_sim_data):
        """P&L should reflect stop-loss exit price, not expiration price."""
        result = simulate(
            early_exit_sim_data,
            op.long_calls,
            selector="first",
            stop_loss=-0.40,
            slippage="mid",
        )
        trade = result.trade_log.iloc[0]
        # pct_change should be near -50% (day 10 price = 3.00, entry = 6.00)
        assert trade["pct_change"] == pytest.approx(-0.50, abs=0.02)

    def test_days_held_shorter_with_stop_loss(self, early_exit_sim_data):
        """Days held should be 10 days (stop triggered at day 10, not 30 for expiration)."""
        result_sl = simulate(
            early_exit_sim_data,
            op.long_calls,
            selector="first",
            stop_loss=-0.40,
            slippage="mid",
        )
        result_normal = simulate(
            early_exit_sim_data,
            op.long_calls,
            selector="first",
        )
        # Stop-loss triggers at day 10 (Jan 11 − Jan 1 = 10 days)
        assert result_sl.trade_log.iloc[0]["days_held"] == 10
        # Normal exit at expiration (Jan 31 − Jan 1 = 30 days)
        assert (
            result_sl.trade_log.iloc[0]["days_held"]
            < result_normal.trade_log.iloc[0]["days_held"]
        )

    def test_equity_curve_date_reflects_early_exit(self, early_exit_sim_data):
        """Equity curve should be indexed at the early exit date, not expiration."""
        result = simulate(
            early_exit_sim_data,
            op.long_calls,
            selector="first",
            stop_loss=-0.40,
        )
        exp_date = pd.Timestamp("2018-01-31")
        assert result.equity_curve.index[0] < exp_date


def test_explicit_short_strategy_contract():
    from functools import partial

    from optopsy.strategy_specs import StrategySpec

    def renamed_short(data, **kwargs):
        return op.short_puts(data, **kwargs)

    data = _make_standard_data("up")
    expected = simulate(data, op.short_puts)
    actual = simulate(
        data, partial(StrategySpec("custom", renamed_short, unsigned_short=True))
    )
    pd.testing.assert_frame_equal(actual.trade_log, expected.trade_log)
    assert (actual.trade_log.entry_cost < 0).all()


def test_builtin_contracts_use_identity():
    from optopsy.strategy_specs import resolve_strategy_spec

    def short_puts(data, **kwargs):
        return op.long_puts(data, **kwargs)

    assert resolve_strategy_spec(short_puts) is None
    assert resolve_strategy_spec(op.short_puts).unsigned_short
