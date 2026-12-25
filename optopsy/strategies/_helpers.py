"""Internal helpers for options strategy processing.

Contains the ``Side`` enum and private helper functions that assemble leg
definitions and call the core strategy engine.  These are not part of the
public API.

Parameter defaults and validation are handled by the Pydantic models in
``types.py`` (``StrategyParams``, ``CalendarStrategyParams``).  Helpers
pass raw user ``kwargs`` through to ``_process_strategy()`` /
``_process_calendar_strategy()``, which validate and apply defaults.
"""

import inspect
import warnings
from dataclasses import replace
from enum import Enum
from typing import List, Optional, Tuple, Unpack

import numpy as np
import pandas as pd

from ..checks import _run_checks
from ..core import (
    _normalize_input_data,
    _process_calendar_strategy,
    _process_strategy,
)
from ..definitions import (
    CALENDAR_OUTPUT,
    DIAGONAL_OUTPUT,
    DOUBLE_OUTPUT,
    QUADRUPLE_OUTPUT,
    SINGLE_OUTPUT,
    STRADDLE_OUTPUT,
    TRIPLE_OUTPUT,
    describe_cols,
)
from ..evaluation import _calls, _evaluate_all_options, _puts
from ..output import _format_output
from ..pricing import (
    _calculate_commission,
    _calculate_fill_price,
    _compute_net_pct_change,
)
from ..rules import (
    _rule_butterfly_strikes,
    _rule_collar_strikes,
    _rule_diagonal_spread,
    _rule_expiration_ordering,
    _rule_iron_butterfly_strikes,
    _rule_iron_condor_strikes,
    _rule_non_overlapping_strike,
)
from ..timestamps import normalize_dates
from ..types import CalendarStrategyParamsDict, StrategyParamsDict


class Side(Enum):
    """Enum representing long or short position side with multiplier values."""

    long = 1
    short = -1


# ---------------------------------------------------------------------------
# Default delta TargetRange dicts for each role
# ---------------------------------------------------------------------------
_DEFAULT_DELTA = {"target": 0.30, "min": 0.20, "max": 0.40}
_DEFAULT_ATM_DELTA = {"target": 0.50, "min": 0.40, "max": 0.60}
_DEFAULT_OTM_DELTA = {"target": 0.10, "min": 0.05, "max": 0.20}
_DEFAULT_WING_DELTA = {"target": 0.20, "min": 0.10, "max": 0.30}
_DEFAULT_DEEP_ITM_DELTA = {"target": 0.80, "min": 0.60, "max": 0.95}
_DEFAULT_ITM_WING_DELTA = {"target": 0.70, "min": 0.55, "max": 0.85}
_DEFAULT_OTM_WING_DELTA = {"target": 0.30, "min": 0.15, "max": 0.45}
_DEFAULT_CONDOR_INNER_ITM = {"target": 0.65, "min": 0.55, "max": 0.75}
_DEFAULT_CONDOR_INNER_OTM = {"target": 0.35, "min": 0.25, "max": 0.45}

_DEFAULT_JOIN_ON = [
    "underlying_symbol",
    "expiration",
    "dte_entry",
    "dte_range",
    "quote_date_exit",
]


def _singles(
    data: pd.DataFrame, leg_def: List[Tuple], **kwargs: Unpack[StrategyParamsDict]
) -> pd.DataFrame:
    """Process single-leg option strategies (calls or puts)."""
    kwargs.setdefault("leg1_delta", _DEFAULT_DELTA)
    return _process_strategy(
        data,
        output=SINGLE_OUTPUT,
        leg_def=leg_def,
        params=kwargs,
    )


def _straddles(
    data: pd.DataFrame, leg_def: List[Tuple], **kwargs: Unpack[StrategyParamsDict]
) -> pd.DataFrame:
    """Process straddle strategies (call and put at same strike)."""
    kwargs.setdefault("leg1_delta", _DEFAULT_ATM_DELTA)
    kwargs.setdefault("leg2_delta", _DEFAULT_ATM_DELTA)
    return _process_strategy(
        data,
        output=STRADDLE_OUTPUT,
        leg_def=leg_def,
        join_on=[
            "underlying_symbol",
            "expiration",
            "strike",
            "dte_entry",
            "dte_range",
            "quote_date_exit",
        ],
        params=kwargs,
    )


def _strangles(
    data: pd.DataFrame, leg_def: List[Tuple], **kwargs: Unpack[StrategyParamsDict]
) -> pd.DataFrame:
    """Process strangle strategies (call and put at different strikes)."""
    kwargs.setdefault("leg1_delta", _DEFAULT_DELTA)
    kwargs.setdefault("leg2_delta", _DEFAULT_DELTA)
    return _process_strategy(
        data,
        output=DOUBLE_OUTPUT,
        leg_def=leg_def,
        rules=_rule_non_overlapping_strike,
        join_on=_DEFAULT_JOIN_ON,
        params=kwargs,
    )


def _spread(
    data: pd.DataFrame, leg_def: List[Tuple], **kwargs: Unpack[StrategyParamsDict]
) -> pd.DataFrame:
    """Process vertical spread strategies (call or put spreads at different strikes)."""
    # Strike-ordering rule enforces strike_leg1 < strike_leg2:
    # - Calls: lower strike has higher |delta| (leg1 ATM 0.50, leg2 OTM 0.10)
    # - Puts:  lower strike has lower  |delta| (leg1 OTM 0.10, leg2 ATM 0.50)
    if leg_def[0][1] is _puts:
        kwargs.setdefault("leg1_delta", _DEFAULT_OTM_DELTA)
        kwargs.setdefault("leg2_delta", _DEFAULT_ATM_DELTA)
    else:
        kwargs.setdefault("leg1_delta", _DEFAULT_ATM_DELTA)
        kwargs.setdefault("leg2_delta", _DEFAULT_OTM_DELTA)
    return _process_strategy(
        data,
        output=DOUBLE_OUTPUT,
        leg_def=leg_def,
        rules=_rule_non_overlapping_strike,
        join_on=_DEFAULT_JOIN_ON,
        params=kwargs,
    )


def _butterfly(
    data: pd.DataFrame, leg_def: List[Tuple], **kwargs: Unpack[StrategyParamsDict]
) -> pd.DataFrame:
    """Process butterfly strategies (3 legs at different strikes)."""
    # Ascending strikes: strike_leg1 < strike_leg2 < strike_leg3
    if leg_def[0][1] is _puts:
        kwargs.setdefault("leg1_delta", _DEFAULT_OTM_WING_DELTA)
        kwargs.setdefault("leg2_delta", _DEFAULT_ATM_DELTA)
        kwargs.setdefault("leg3_delta", _DEFAULT_ITM_WING_DELTA)
    else:
        kwargs.setdefault("leg1_delta", _DEFAULT_ITM_WING_DELTA)
        kwargs.setdefault("leg2_delta", _DEFAULT_ATM_DELTA)
        kwargs.setdefault("leg3_delta", _DEFAULT_OTM_WING_DELTA)
    return _process_strategy(
        data,
        output=TRIPLE_OUTPUT,
        leg_def=leg_def,
        rules=_rule_butterfly_strikes,
        join_on=_DEFAULT_JOIN_ON,
        params=kwargs,
    )


def _iron_condor(
    data: pd.DataFrame, leg_def: List[Tuple], **kwargs: Unpack[StrategyParamsDict]
) -> pd.DataFrame:
    """Process iron condor strategies (4 legs at different strikes)."""
    kwargs.setdefault("leg1_delta", _DEFAULT_OTM_DELTA)
    kwargs.setdefault("leg2_delta", _DEFAULT_DELTA)
    kwargs.setdefault("leg3_delta", _DEFAULT_DELTA)
    kwargs.setdefault("leg4_delta", _DEFAULT_OTM_DELTA)
    return _process_strategy(
        data,
        output=QUADRUPLE_OUTPUT,
        leg_def=leg_def,
        rules=_rule_iron_condor_strikes,
        join_on=_DEFAULT_JOIN_ON,
        params=kwargs,
    )


def _iron_butterfly(
    data: pd.DataFrame, leg_def: List[Tuple], **kwargs: Unpack[StrategyParamsDict]
) -> pd.DataFrame:
    """Process iron butterfly strategies (4 legs, middle legs share strike)."""
    kwargs.setdefault("leg1_delta", _DEFAULT_OTM_DELTA)
    kwargs.setdefault("leg2_delta", _DEFAULT_ATM_DELTA)
    kwargs.setdefault("leg3_delta", _DEFAULT_ATM_DELTA)
    kwargs.setdefault("leg4_delta", _DEFAULT_OTM_DELTA)
    return _process_strategy(
        data,
        output=QUADRUPLE_OUTPUT,
        leg_def=leg_def,
        rules=_rule_iron_butterfly_strikes,
        join_on=_DEFAULT_JOIN_ON,
        params=kwargs,
    )


def _covered_call(
    data: pd.DataFrame,
    leg_def: List[Tuple],
    stock_data: Optional[pd.DataFrame] = None,
    apply_strike_rule: bool = True,
    **kwargs: Unpack[StrategyParamsDict],
) -> pd.DataFrame:
    """
    Process covered call or protective put strategy.

    When *stock_data* is ``None`` (default), the underlying position is
    approximated via a deep ITM call.  When a DataFrame of stock prices
    is provided, actual stock close prices are used for the underlying
    leg instead.

    Args:
        data: DataFrame containing option chain data.
        leg_def: Leg definitions – ``[(Side, filter), ...]``.
        stock_data: Optional DataFrame of stock prices.  Accepts
            ``yf.download()`` output directly; normalized internally
            via ``_normalize_stock_data()``.
        apply_strike_rule: Whether to enforce ``strike_leg1 < strike_leg2``
            in synthetic mode (True for covered call, False for protective put).
        **kwargs: Strategy parameters forwarded to the processing pipeline.
    """
    if stock_data is not None:
        return _covered_with_stock(data, leg_def, stock_data, **kwargs)

    kwargs.setdefault("leg1_delta", _DEFAULT_DEEP_ITM_DELTA)
    kwargs.setdefault("leg2_delta", _DEFAULT_DELTA)
    return _process_strategy(
        data,
        output=DOUBLE_OUTPUT,
        leg_def=leg_def,
        rules=_rule_non_overlapping_strike if apply_strike_rule else None,
        join_on=_DEFAULT_JOIN_ON,
        params=kwargs,
    )


def _normalize_stock_data(
    stock_data: pd.DataFrame, options_data: pd.DataFrame
) -> pd.DataFrame:
    """Normalize stock data to the internal format expected by the pipeline.

    Accepts stock data from various sources (yfinance, CSV, user-provided
    DataFrames) and returns a deduplicated DataFrame with columns:
    ``[underlying_symbol, quote_date, close]``.

    Normalization steps:

    1. Flatten or reshape ``MultiIndex`` columns (yfinance single- or
       multi-ticker downloads).
    2. If the index is a ``DatetimeIndex``, reset it to a column (handles
       yfinance output where dates are the index).
    3. Lowercase all column names (``Close`` → ``close``).
    4. Map ``date`` → ``quote_date`` if ``quote_date`` is missing.
    5. If ``underlying_symbol`` is absent, infer it from *options_data*
       (works for single-symbol datasets, raises for multi-symbol).
    """
    df = stock_data.copy()

    # Handle MultiIndex columns (yfinance downloads: level 0 = field, level 1 = ticker)
    if isinstance(df.columns, pd.MultiIndex):
        tickers = df.columns.get_level_values(-1).unique()
        non_empty_tickers = [t for t in tickers if t != ""]
        if len(non_empty_tickers) > 1:
            ticker_level_name = df.columns.names[-1]
            if isinstance(df.index, pd.DatetimeIndex) and df.index.name is None:
                df.index = df.index.rename("date")
            # Multi-ticker yfinance DataFrame: stack ticker level into rows.
            # future_stack was added in pandas 2.1; fall back for pandas 2.0.
            if "future_stack" in inspect.signature(df.stack).parameters:
                df = df.stack(level=-1, future_stack=True).reset_index()
            else:
                df = df.stack(level=-1).reset_index()
            # Rename stacked ticker column to underlying_symbol
            ticker_col = (
                ticker_level_name if ticker_level_name is not None else "level_1"
            )
            if ticker_col in df.columns:
                df = df.rename(columns={ticker_col: "underlying_symbol"})
            elif "Ticker" in df.columns:
                df = df.rename(columns={"Ticker": "underlying_symbol"})
            elif "level_1" in df.columns:
                df = df.rename(columns={"level_1": "underlying_symbol"})
        else:
            df.columns = [c[0] for c in df.columns]
            if len(non_empty_tickers) == 1 and "underlying_symbol" not in [
                str(c).lower() for c in df.columns
            ]:
                df["underlying_symbol"] = non_empty_tickers[0]

    # Reset DatetimeIndex to a column (yfinance uses date as index)
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()

    # Lowercase all column names
    df.columns = [str(c).lower() for c in df.columns]

    # Map common date column names to quote_date
    if "quote_date" not in df.columns:
        if "date" in df.columns:
            df = df.rename(columns={"date": "quote_date"})
        elif "index" in df.columns:
            df = df.rename(columns={"index": "quote_date"})

    # Infer underlying_symbol from options data if missing
    if "underlying_symbol" not in df.columns:
        symbols = options_data["underlying_symbol"].unique()
        if len(symbols) == 1:
            df["underlying_symbol"] = symbols[0]
        else:
            raise KeyError(
                "stock_data has no 'underlying_symbol' column and the options "
                "data contains multiple symbols. Please add an "
                "'underlying_symbol' column to your stock data."
            )

    # Validate required columns are present after normalization
    required = {"underlying_symbol", "quote_date", "close"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(
            f"stock_data is missing required columns after normalization: "
            f"{', '.join(sorted(missing))}. "
            f"Expected columns: underlying_symbol (or inferred), "
            f"quote_date (or date/DatetimeIndex), close."
        )

    df["quote_date"] = normalize_dates(pd.to_datetime(df["quote_date"]))
    df["close"] = pd.to_numeric(df["close"], errors="coerce").astype("float64")
    return (
        df[["underlying_symbol", "quote_date", "close"]]
        .dropna(subset=["close"])
        .drop_duplicates(subset=["underlying_symbol", "quote_date"], keep="last")
    )


# Put-call parity without rates and dividends is off by a few percent at most
# within half a year.
_PARITY_MAX_DTE = 180
# That error grows with the strike, so strikes far above the price are not used.
_PARITY_MAX_STRIKE_RATIO = 4


def _chain_spot_prices(options_data: pd.DataFrame, dates: pd.DataFrame) -> pd.Series:
    """Return the underlying price per symbol and date, read from the option chain.

    Uses ``underlying_price`` where the chain has it.  Other dates take
    ``strike + call - put`` (put-call parity) in the nearest expiration, as the
    median over the strikes that have both a call and a put quote.  A zero quote
    counts on the expiration date, where out-of-the-money options are worthless.
    Dates with neither, or with only expirations beyond ``_PARITY_MAX_DTE`` or
    strikes above ``_PARITY_MAX_STRIKE_RATIO`` times the result, are left out.
    """
    keys = ["underlying_symbol", "quote_date"]
    chain = options_data.merge(dates[keys].drop_duplicates(), on=keys)

    pair_keys = [*keys, "expiration", "strike"]
    chain["_mid"] = (chain["bid"] + chain["ask"]) / 2
    near = chain[
        chain["expiration"] - chain["quote_date"] <= pd.Timedelta(days=_PARITY_MAX_DTE)
    ]
    pairs = _calls(near)[[*pair_keys, "_mid"]].merge(
        _puts(near)[[*pair_keys, "_mid"]], on=pair_keys, suffixes=("_call", "_put")
    )
    mids = pairs[["_mid_call", "_mid_put"]]
    at_expiration = pairs["expiration"] == pairs["quote_date"]
    pairs = pairs[
        (mids.min(axis=1, skipna=False) > 0)
        | (at_expiration & (mids.max(axis=1, skipna=False) > 0))
    ]
    pairs = pairs.assign(_spot=pairs["strike"] + pairs["_mid_call"] - pairs["_mid_put"])
    pairs = pairs[pairs["strike"] <= _PARITY_MAX_STRIKE_RATIO * pairs["_spot"]]
    nearest = pairs.groupby(keys, observed=True)["expiration"].transform("min")
    pairs = pairs[pairs["expiration"] == nearest]
    spot = pairs.groupby(keys, observed=True)["_spot"].median()

    if "underlying_price" in chain.columns:
        given = chain[chain["underlying_price"] > 0]
        spot = (
            given.groupby(keys, observed=True)["underlying_price"]
            .median()
            .combine_first(spot)
        )
    return spot.rename("_spot")


def _check_price_basis(
    result: pd.DataFrame, options_data: pd.DataFrame, tolerance: float
) -> None:
    """Raise when matched stock closes are not on the price basis of the chain.

    Yahoo adjusts past closes for every later split, while strikes and premiums
    stay as traded.  Every entry and exit date is compared on its own, because a
    backtest that spans a split has wrong closes only before it.

    A close passes when ``close / underlying`` is between ``1 - tolerance`` and
    ``1 / (1 - tolerance)``, so a split and the matching reverse split are
    treated alike.
    """
    keys = ["underlying_symbol", "quote_date"]
    closes = pd.concat(
        [
            result[["underlying_symbol", f"quote_date_{side}", f"_stock_{side}"]]
            .drop_duplicates()
            .set_axis([*keys, "close"], axis=1)
            for side in ("entry", "exit")
        ]
    ).drop_duplicates(keys)
    closes = closes.merge(
        _chain_spot_prices(options_data, closes).reset_index(), on=keys, how="left"
    ).sort_values(keys)

    ratio = closes["close"] / closes["_spot"]
    wrong = closes[(ratio < 1 - tolerance) | (ratio > 1 / (1 - tolerance))]
    if not wrong.empty:
        first = wrong.iloc[0]
        raise ValueError(
            f"stock_data doesn't match the option chain on {len(wrong)} of "
            f"{len(closes)} dates, first {first['underlying_symbol']} on "
            f"{first['quote_date']:%Y-%m-%d}: close {first['close']:.2f}, "
            f"underlying {first['_spot']:.2f} (stock_price_tolerance={tolerance}). "
            "Split-adjusted closes (yfinance) can't be combined with as-traded "
            "strikes, pass closes as they traded."
        )

    unchecked = int(closes["_spot"].isna().sum())
    if unchecked:
        warnings.warn(
            f"stock_data closes on {unchecked} of {len(closes)} dates could not be "
            "compared with the option chain: it has no underlying_price and no "
            "strike with both a call and a put quote within "
            f"{_PARITY_MAX_DTE} days to expiration, not far above the price, on "
            "those dates.",
            UserWarning,
            stacklevel=2,
        )


def _match_stock_prices(
    result: pd.DataFrame,
    stock_data: pd.DataFrame,
    options_data: pd.DataFrame,
    tolerance: float,
) -> pd.DataFrame:
    """Merge stock close prices by entry and exit date onto a result DataFrame.

    Normalizes *stock_data* via ``_normalize_stock_data()`` and inner-joins
    on ``(underlying_symbol, quote_date_entry)`` and
    ``(underlying_symbol, quote_date_exit)``, adding ``_stock_entry`` and
    ``_stock_exit`` columns.  The closes are then compared with the chain, see
    ``_check_price_basis()``.
    """
    stock_prices = _normalize_stock_data(stock_data, options_data)

    entry_map = stock_prices.rename(
        columns={"quote_date": "quote_date_entry", "close": "_stock_entry"}
    )
    result = result.merge(
        entry_map, on=["underlying_symbol", "quote_date_entry"], how="inner"
    )

    exit_map = stock_prices.rename(
        columns={"quote_date": "quote_date_exit", "close": "_stock_exit"}
    )
    result = result.merge(
        exit_map, on=["underlying_symbol", "quote_date_exit"], how="inner"
    )
    _check_price_basis(result, options_data, tolerance)
    return result


def _apply_option_slippage(
    result: pd.DataFrame,
    side_value: int,
    params: dict,
    suffix: str = "",
    num_legs: int = 1,
) -> pd.DataFrame:
    """Apply slippage to entry/exit prices on a single option leg.

    *suffix* distinguishes legs when multiple option legs are present
    (e.g. ``"_opt1"``, ``"_opt2"``).  When the required bid/ask columns
    are missing or slippage is ``"mid"``, the DataFrame is returned
    unchanged.
    """
    slippage = params["slippage"]
    bid_entry_col = f"bid_entry{suffix}"
    ask_entry_col = f"ask_entry{suffix}"
    bid_exit_col = f"bid_exit{suffix}"
    ask_exit_col = f"ask_exit{suffix}"
    if not all(
        c in result.columns
        for c in (bid_entry_col, ask_entry_col, bid_exit_col, ask_exit_col)
    ):
        return result
    if slippage == "mid":
        return result

    result = result.copy()
    volume_entry = (
        result[f"volume_entry{suffix}"]
        if f"volume_entry{suffix}" in result.columns
        else None
    )
    result[f"entry{suffix}"] = _calculate_fill_price(
        result[bid_entry_col],
        result[ask_entry_col],
        side_value,
        slippage,
        params["fill_ratio"],
        volume_entry,
        params["reference_volume"],
        params["per_leg_slippage"],
        num_legs=num_legs,
    )
    volume_exit = (
        result[f"volume_exit{suffix}"]
        if f"volume_exit{suffix}" in result.columns
        else None
    )
    result[f"exit{suffix}"] = _calculate_fill_price(
        result[bid_exit_col],
        result[ask_exit_col],
        -side_value,
        slippage,
        params["fill_ratio"],
        volume_exit,
        params["reference_volume"],
        params["per_leg_slippage"],
        num_legs=num_legs,
    )
    return result


def _reject_unsupported_stock_early_exits(params: dict) -> None:
    """Raise NotImplementedError if early exits are requested alongside stock_data."""
    if (
        params.get("stop_loss") is not None
        or params.get("take_profit") is not None
        or params.get("max_hold_days") is not None
    ):
        raise NotImplementedError(
            "Early exits (stop_loss, take_profit, max_hold_days) are not yet "
            "supported when using stock_data."
        )


def _covered_with_stock(
    data: pd.DataFrame,
    leg_def: List[Tuple],
    stock_data: pd.DataFrame,
    **kwargs: Unpack[StrategyParamsDict],
) -> pd.DataFrame:
    """Process a covered strategy using actual stock data for the underlying.

    The option leg (``leg_def[1]``) is evaluated through the normal
    single-leg pipeline.  Stock close prices are then matched by date to
    compute a combined entry cost, exit proceeds, and percentage change.
    """
    # The option is always the second leg definition
    option_leg = leg_def[1]
    option_side = option_leg[0]
    option_filter = option_leg[1]

    # Prefer leg2_delta (which controls the option leg in the 2-leg public API)
    # when provided, falling back to leg1_delta or _DEFAULT_DELTA.
    opt_delta = kwargs.pop("leg2_delta", None)
    if opt_delta is not None:
        kwargs["leg1_delta"] = opt_delta
    else:
        kwargs.setdefault("leg1_delta", _DEFAULT_DELTA)
    params = _run_checks(dict(kwargs), data)
    _reject_unsupported_stock_early_exits(params)

    # --- evaluate the option leg ---
    data = _normalize_input_data(data)

    delta_target = params["leg1_delta"]
    leg_data = option_filter(data)

    evaluated = _evaluate_all_options(
        leg_data,
        dte_interval=params["dte_interval"],
        max_entry_dte=params["max_entry_dte"],
        exit_dte=params["exit_dte"],
        exit_dte_tolerance=params["exit_dte_tolerance"],
        min_bid_ask=params["min_bid_ask"],
        delta_target=delta_target["target"],
        delta_range_min=delta_target["min"],
        delta_range_max=delta_target["max"],
        delta_interval=params["delta_interval"],
        entry_dates=params["entry_dates"],
        exit_dates=params["exit_dates"],
    )

    # Stock delta is always 1.0, so delta_range_leg1 is constant and not
    # useful for grouping.  Only the option leg's delta range is included.
    output_spec = replace(DOUBLE_OUTPUT, group_by=("dte_range", "delta_range_leg2"))

    def _empty_result() -> pd.DataFrame:
        """Return a correctly shaped empty DataFrame for both raw and aggregated."""
        if params["raw"]:
            return pd.DataFrame(columns=list(output_spec.raw_columns))
        return pd.DataFrame(columns=list(output_spec.group_by) + describe_cols)

    if evaluated.empty:
        return _empty_result()

    # --- match stock prices ---
    result = _match_stock_prices(
        evaluated, stock_data, data, params["stock_price_tolerance"]
    )

    if result.empty:
        return _empty_result()

    # --- apply slippage to option leg ---
    result = _apply_option_slippage(result, option_side.value, params)

    # --- compute combined P&L ---
    stock_entry = result["_stock_entry"]
    stock_exit = result["_stock_exit"]
    option_entry = result["entry"] * option_side.value
    option_exit = result["exit"] * option_side.value

    total_entry = stock_entry + option_entry
    total_exit = stock_exit + option_exit
    net_pnl = total_exit - total_entry

    # Apply commission if configured.
    # commission is already a plain dict after _run_checks() -> model_dump()
    commission_obj = params.get("commission")
    total_commission = 0.0
    if commission_obj is not None:
        # Option leg only — use leg_def[1:] (the option leg)
        option_leg_def = [leg_def[1]]
        comm_per_side = _calculate_commission(
            option_leg_def, commission_obj, has_stock_leg=True, num_shares=100
        )
        total_commission = comm_per_side * 2

    output = pd.DataFrame(
        {
            "underlying_symbol": result["underlying_symbol"].values,
            "underlying_price_entry_leg1": result["_stock_entry"].values,
            "expiration": result["expiration"].values,
            "quote_date_exit": result["quote_date_exit"].values,
            "dte_entry": result["dte_entry"].values,
            "option_type_leg1": "stock",
            "strike_leg1": result["_stock_entry"].values,
            "option_type_leg2": result["option_type"].values,
            "strike_leg2": result["strike"].values,
            "total_entry_cost": total_entry.values,
            "total_exit_proceeds": total_exit.values,
            "pct_change": _compute_net_pct_change(
                net_pnl, total_entry, total_commission
            ),
            "delta_entry_leg1": 1.0,
            "delta_entry_leg2": (
                result["delta_entry"].values
                if "delta_entry" in result.columns
                else np.nan
            ),
        }
    )

    if commission_obj is not None:
        output["total_commission"] = total_commission

    # Carry over grouping columns produced by the evaluation pipeline
    if "dte_range" in result.columns:
        output["dte_range"] = result["dte_range"].values
    if "delta_range" in result.columns:
        output["delta_range_leg2"] = result["delta_range"].values

    return _format_output(output, params, output_spec)


def _collar(
    data: pd.DataFrame,
    leg_def: List[Tuple],
    stock_data: Optional[pd.DataFrame] = None,
    **kwargs: Unpack[StrategyParamsDict],
) -> pd.DataFrame:
    """
    Process collar strategy.

    A collar consists of long underlying + short OTM call + long OTM put.

    When *stock_data* is ``None`` (default), the underlying position is
    approximated via a deep ITM call (3-leg synthetic).  When a DataFrame
    of stock prices is provided, actual stock close prices are used for
    the underlying leg instead (2 option legs merged with stock).

    Args:
        data: DataFrame containing option chain data.
        leg_def: Leg definitions – ``[(Side, filter), ...]``.
        stock_data: Optional DataFrame of stock prices.
        **kwargs: Strategy parameters forwarded to the processing pipeline.
    """
    if stock_data is not None:
        return _collar_with_stock(data, leg_def, stock_data, **kwargs)

    # Synthetic collar: deep ITM call (stock proxy) + short OTM call + long OTM put
    kwargs.setdefault("leg1_delta", _DEFAULT_DEEP_ITM_DELTA)
    kwargs.setdefault("leg2_delta", _DEFAULT_DELTA)
    kwargs.setdefault("leg3_delta", _DEFAULT_DELTA)
    return _process_strategy(
        data,
        output=TRIPLE_OUTPUT,
        leg_def=leg_def,
        rules=_rule_collar_strikes,
        join_on=_DEFAULT_JOIN_ON,
        params=kwargs,
    )


def _collar_with_stock(
    data: pd.DataFrame,
    leg_def: List[Tuple],
    stock_data: pd.DataFrame,
    **kwargs: Unpack[StrategyParamsDict],
) -> pd.DataFrame:
    """Process a collar strategy using actual stock data for the underlying.

    The two option legs (short call + long put) are evaluated through the
    normal two-leg pipeline.  Stock close prices are then matched by date
    to compute combined entry cost, exit proceeds, and percentage change.
    """
    # Option legs are leg_def[1] (short call) and leg_def[2] (long put)
    option_leg_defs = leg_def[1:]  # skip the stock/synthetic leg

    # Map collar-style 3-leg deltas to the 2-leg pipeline.
    # Public API: leg2_delta = short call, leg3_delta = long put.
    # Internal pipeline uses leg1_delta (opt leg 1) and leg2_delta (opt leg 2).
    opt1_delta = kwargs.pop("leg2_delta", None)
    opt2_delta = kwargs.pop("leg3_delta", None)
    kwargs.pop("leg1_delta", None)  # stock leg delta — not used here
    kwargs["leg1_delta"] = opt1_delta if opt1_delta is not None else _DEFAULT_DELTA
    kwargs["leg2_delta"] = opt2_delta if opt2_delta is not None else _DEFAULT_DELTA
    params = _run_checks(dict(kwargs), data)
    _reject_unsupported_stock_early_exits(params)

    # --- evaluate the option legs via 2-leg spread pipeline ---
    data = _normalize_input_data(data)

    select_closest_exit = params["exit_dte_tolerance"] == 0

    # Evaluate each option leg separately
    leg_results = []
    for i, option_leg in enumerate(option_leg_defs):
        option_filter = option_leg[1]
        delta_key = f"leg{i + 1}_delta"
        delta_target = params[delta_key]

        leg_data = option_filter(data)
        evaluated = _evaluate_all_options(
            leg_data,
            dte_interval=params["dte_interval"],
            max_entry_dte=params["max_entry_dte"],
            exit_dte=params["exit_dte"],
            exit_dte_tolerance=params["exit_dte_tolerance"],
            min_bid_ask=params["min_bid_ask"],
            delta_target=delta_target["target"],
            delta_range_min=delta_target["min"],
            delta_range_max=delta_target["max"],
            delta_interval=params["delta_interval"],
            entry_dates=params["entry_dates"],
            exit_dates=params["exit_dates"],
            select_closest_exit=select_closest_exit,
        )
        leg_results.append((option_leg, evaluated))

    output_spec = replace(
        TRIPLE_OUTPUT, group_by=("dte_range", "delta_range_leg2", "delta_range_leg3")
    )

    def _empty_result() -> pd.DataFrame:
        if params["raw"]:
            return pd.DataFrame(columns=list(output_spec.raw_columns))
        return pd.DataFrame(columns=list(output_spec.group_by) + describe_cols)

    if any(ev.empty for _, ev in leg_results):
        return _empty_result()

    # Merge the two option legs on common keys
    leg1_eval = leg_results[0][1]
    leg2_eval = leg_results[1][1]

    merge_keys = [
        "underlying_symbol",
        "expiration",
        "quote_date_entry",
        "quote_date_exit",
        "dte_entry",
    ]
    if "dte_range" in leg1_eval.columns and "dte_range" in leg2_eval.columns:
        merge_keys.append("dte_range")

    result = leg1_eval.merge(
        leg2_eval,
        on=merge_keys,
        suffixes=("_opt1", "_opt2"),
        how="inner",
    )

    # Enforce collar strike ordering: long put strike < short call strike
    result = result[result["strike_opt2"] < result["strike_opt1"]]

    if result.empty:
        return _empty_result()

    # --- match stock prices ---
    result = _match_stock_prices(
        result, stock_data, data, params["stock_price_tolerance"]
    )

    if result.empty:
        return _empty_result()

    if not select_closest_exit and "quote_date_exit" in result.columns:
        pos_cols = [
            "underlying_symbol",
            "expiration",
            "quote_date_entry",
            "dte_entry",
            "strike_opt1",
            "strike_opt2",
        ]
        actual_exit_dte = (result["expiration"] - result["quote_date_exit"]).dt.days
        result = (
            result.assign(
                _exit_dte_diff=(actual_exit_dte - params["exit_dte"]).abs(),
                _exit_dte_actual=actual_exit_dte,
            )
            .sort_values(
                ["_exit_dte_diff", "_exit_dte_actual", "quote_date_exit"],
                kind="mergesort",
            )
            .drop_duplicates(subset=pos_cols, keep="first")
            .drop(columns=["_exit_dte_diff", "_exit_dte_actual"])
            .reset_index(drop=True)
        )

    # --- apply slippage to option legs ---
    for suffix, opt_leg in [
        ("_opt1", option_leg_defs[0]),
        ("_opt2", option_leg_defs[1]),
    ]:
        result = _apply_option_slippage(
            result, opt_leg[0].value, params, suffix, num_legs=2
        )

    # --- compute combined P&L ---
    opt1_side = option_leg_defs[0][0]
    opt2_side = option_leg_defs[1][0]

    stock_entry = result["_stock_entry"]
    stock_exit = result["_stock_exit"]
    opt1_entry = result["entry_opt1"] * opt1_side.value
    opt1_exit = result["exit_opt1"] * opt1_side.value
    opt2_entry = result["entry_opt2"] * opt2_side.value
    opt2_exit = result["exit_opt2"] * opt2_side.value

    total_entry = stock_entry + opt1_entry + opt2_entry
    total_exit = stock_exit + opt1_exit + opt2_exit
    net_pnl = total_exit - total_entry

    commission_obj = params.get("commission")
    total_commission = 0.0
    if commission_obj is not None:
        option_leg_def = leg_def[1:]
        comm_per_side = _calculate_commission(
            option_leg_def, commission_obj, has_stock_leg=True, num_shares=100
        )
        total_commission = comm_per_side * 2

    output = pd.DataFrame(
        {
            "underlying_symbol": result["underlying_symbol"].values,
            "underlying_price_entry_leg1": result["_stock_entry"].values,
            "expiration": result["expiration"].values,
            "quote_date_exit": result["quote_date_exit"].values,
            "dte_entry": result["dte_entry"].values,
            "dte_range": (
                result["dte_range"].values if "dte_range" in result.columns else np.nan
            ),
            "option_type_leg1": "stock",
            "strike_leg1": result["_stock_entry"].values,
            "option_type_leg2": result["option_type_opt1"].values,
            "strike_leg2": result["strike_opt1"].values,
            "option_type_leg3": result["option_type_opt2"].values,
            "strike_leg3": result["strike_opt2"].values,
            "total_entry_cost": total_entry.values,
            "total_exit_proceeds": total_exit.values,
            "pct_change": _compute_net_pct_change(
                net_pnl, total_entry, total_commission
            ),
            "delta_entry_leg1": 1.0,
            "delta_entry_leg2": (
                result["delta_entry_opt1"].values
                if "delta_entry_opt1" in result.columns
                else np.nan
            ),
            "delta_entry_leg3": (
                result["delta_entry_opt2"].values
                if "delta_entry_opt2" in result.columns
                else np.nan
            ),
        }
    )

    if commission_obj is not None:
        output["total_commission"] = total_commission

    if "delta_range_opt1" in result.columns:
        output["delta_range_leg2"] = result["delta_range_opt1"].values
    if "delta_range_opt2" in result.columns:
        output["delta_range_leg3"] = result["delta_range_opt2"].values

    return _format_output(output, params, output_spec)


def _condor(
    data: pd.DataFrame, leg_def: List[Tuple], **kwargs: Unpack[StrategyParamsDict]
) -> pd.DataFrame:
    """Process condor strategies (4 legs at different strikes, same option type)."""
    # Ascending strikes: strike_leg1 < strike_leg2 < strike_leg3 < strike_leg4
    if leg_def[0][1] is _puts:
        kwargs.setdefault("leg1_delta", _DEFAULT_WING_DELTA)
        kwargs.setdefault("leg2_delta", _DEFAULT_CONDOR_INNER_OTM)
        kwargs.setdefault("leg3_delta", _DEFAULT_CONDOR_INNER_ITM)
        kwargs.setdefault("leg4_delta", _DEFAULT_DEEP_ITM_DELTA)
    else:
        kwargs.setdefault("leg1_delta", _DEFAULT_DEEP_ITM_DELTA)
        kwargs.setdefault("leg2_delta", _DEFAULT_CONDOR_INNER_ITM)
        kwargs.setdefault("leg3_delta", _DEFAULT_CONDOR_INNER_OTM)
        kwargs.setdefault("leg4_delta", _DEFAULT_WING_DELTA)
    return _process_strategy(
        data,
        output=QUADRUPLE_OUTPUT,
        leg_def=leg_def,
        rules=_rule_iron_condor_strikes,
        join_on=_DEFAULT_JOIN_ON,
        params=kwargs,
    )


def _calendar_spread(
    data: pd.DataFrame,
    leg_def: List[Tuple],
    same_strike: bool = True,
    **kwargs: Unpack[CalendarStrategyParamsDict],
) -> pd.DataFrame:
    """
    Process calendar or diagonal spread strategies.

    Calendar spreads have the same strike but different expirations.
    Diagonal spreads have different strikes and different expirations.

    Args:
        data: DataFrame containing option chain data
        leg_def: List of tuples defining strategy legs [(side, option_filter), ...]
        same_strike: True for calendar spreads, False for diagonal spreads
        **kwargs: Optional strategy parameters

    Returns:
        DataFrame with calendar/diagonal spread strategy results
    """
    kwargs.setdefault("leg1_delta", _DEFAULT_DELTA)
    if not same_strike:
        kwargs.setdefault("leg2_delta", _DEFAULT_ATM_DELTA)

    output_spec = CALENDAR_OUTPUT if same_strike else DIAGONAL_OUTPUT

    return _process_calendar_strategy(
        data,
        output=output_spec,
        leg_def=leg_def,
        rules=_rule_expiration_ordering if same_strike else _rule_diagonal_spread,
        same_strike=same_strike,
        params=kwargs,
    )
