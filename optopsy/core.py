"""Strategy execution engine for options backtesting.

This module implements the core pipeline that transforms raw option chain data
into strategy performance results. The pipeline flows through several stages:

1. **Validation** -- ``_run_checks()`` verifies parameter types and DataFrame schemas.
2. **Evaluation** -- ``_evaluate_all_options()`` filters by DTE, delta targeting,
   and bid/ask thresholds; then merges entry and exit rows for each contract.
3. **Strategy construction** -- ``_strategy_engine()`` joins legs (single or multi-leg),
   applies strike-ordering rules, and calculates P&L with optional slippage.
4. **Output formatting** -- ``_format_output()`` returns raw trades or grouped
   descriptive statistics (with win_rate and profit_factor).

Calendar and diagonal spreads follow a parallel path via
``_process_calendar_strategy()``, which handles different expirations per leg
and a dedicated exit-price matching step.

Implementation details are split across focused submodules:

- ``filters`` -- row-level filtering primitives
- ``pricing`` -- fill price / slippage / P&L calculation
- ``evaluation`` -- entry/exit matching pipeline
- ``calendar`` -- calendar/diagonal-specific logic
- ``output`` -- result formatting and grouping
"""

from typing import Any, Callable, List, Optional, Tuple

import pandas as pd

from .calendar import (
    _calculate_calendar_pnl,
    _evaluate_calendar_options,
    _find_calendar_exit_prices,
    _merge_calendar_legs,
    _prepare_calendar_leg,
)
from .checks import _run_calendar_checks, _run_checks
from .evaluation import (
    _calls,
    _evaluate_all_options,
    _evaluate_prepared_leg,
    _normalize_option_type,
    _prepare_leg_pool,
    _puts,
)
from .exits import _apply_early_exits
from .filters import _apply_signal_filter, _cut_options_by_delta, _cut_options_by_dte
from .output import _format_calendar_output, _format_output
from .pricing import (
    _assign_profit,
    _calculate_commission,
    _calculate_fill_price,
    _compute_net_pct_change,
)
from .timestamps import normalize_dates


def _rename_leg_columns(
    data: pd.DataFrame, leg_idx: int, join_on: List[str]
) -> pd.DataFrame:
    """Rename columns with leg suffix, excluding join columns."""
    rename_map = {
        col: f"{col}_leg{leg_idx}" for col in data.columns if col not in join_on
    }
    return data.rename(columns=rename_map)


def _merge_legs(
    partials: List[pd.DataFrame],
    leg_def: List[Tuple],
    join_on: List[str],
    rules: Optional[Callable] = None,
    slippage: str = "spread",
    fill_ratio: float = 0.5,
    reference_volume: int = 1000,
    commission: Optional[dict] = None,
    per_leg_slippage: float = 0.0,
) -> pd.DataFrame:
    """Merge pre-renamed leg DataFrames, apply rules, and calculate P&L."""
    suffixes = [f"_leg{idx}" for idx in range(1, len(leg_def) + 1)]

    result = partials[0]
    for partial in partials[1:]:
        result = pd.merge(result, partial, on=join_on, how="inner")

    if rules is not None:
        result = rules(result, leg_def)

    return _assign_profit(
        result,
        leg_def,
        suffixes,
        slippage,
        fill_ratio,
        reference_volume,
        commission,
        per_leg_slippage,
    )


def _strategy_engine(
    data: pd.DataFrame,
    leg_def: List[Tuple],
    join_on: Optional[List[str]] = None,
    rules: Optional[Callable] = None,
    slippage: str = "spread",
    fill_ratio: float = 0.5,
    reference_volume: int = 1000,
    commission: Optional[dict] = None,
    per_leg_slippage: float = 0.0,
) -> pd.DataFrame:
    """
    Core strategy execution engine that constructs single or multi-leg option strategies.

    Args:
        data: DataFrame containing evaluated option data
        leg_def: List of tuples defining strategy legs (side, filter_function)
        join_on: Columns to join on for multi-leg strategies
        rules: Optional filtering rules to apply after joining legs
        slippage: Slippage mode - "mid", "spread", "liquidity", or "per_leg"
        fill_ratio: Base fill ratio (0.0-1.0)
        reference_volume: Volume threshold for liquid options
        per_leg_slippage: Additive penalty per additional leg (per_leg mode)

    Returns:
        DataFrame with constructed strategy and calculated profit/loss
    """
    if len(leg_def) == 1:
        side = leg_def[0][0]
        data = data.copy()  # Avoid modifying caller's DataFrame
        has_bid_ask = all(
            c in data.columns
            for c in ("bid_entry", "ask_entry", "bid_exit", "ask_exit")
        )

        if has_bid_ask and slippage != "mid":
            # Calculate fill prices with slippage
            volume_entry = (
                data["volume_entry"] if "volume_entry" in data.columns else None
            )

            data["entry"] = _calculate_fill_price(
                data["bid_entry"],
                data["ask_entry"],
                side.value,
                slippage,
                fill_ratio,
                volume_entry,
                reference_volume,
                per_leg_slippage,
                num_legs=1,
            )
            # Exit: reverse the side (closing the position)
            volume_exit = data["volume_exit"] if "volume_exit" in data.columns else None
            data["exit"] = _calculate_fill_price(
                data["bid_exit"],
                data["ask_exit"],
                -side.value,
                slippage,
                fill_ratio,
                volume_exit,
                reference_volume,
                per_leg_slippage,
                num_legs=1,
            )

        net_pnl = side.value * (data["exit"] - data["entry"])

        comm_dollars: pd.Series | float = 0.0
        if commission is not None:
            comm_per_side = _calculate_commission(leg_def, commission)
            data["total_commission"] = comm_per_side * 2
            comm_dollars = data["total_commission"]

        data["pct_change"] = _compute_net_pct_change(
            net_pnl, data["entry"], comm_dollars
        )
        return leg_def[0][1](data)

    # Filter data for each leg's option type (calls/puts) and pre-rename
    partials = [
        _rename_leg_columns(leg[1](data), idx, join_on or [])
        for idx, leg in enumerate(leg_def, start=1)
    ]

    return _merge_legs(
        partials,
        leg_def,
        join_on or [],
        rules,
        slippage,
        fill_ratio,
        reference_volume,
        commission,
        per_leg_slippage,
    )


def _widen_numeric_columns(data: pd.DataFrame) -> None:
    """Widen integer and nullable numeric columns to float64 in-place."""
    for num_col in (
        "strike",
        "bid",
        "ask",
        "delta",
        "implied_volatility",
        "underlying_price",
        "volume",
        "open_interest",
    ):
        if num_col in data.columns and data[num_col].dtype != "float64":
            data[num_col] = pd.to_numeric(data[num_col], errors="coerce").astype(
                "float64"
            )


def _normalize_input_data(data: pd.DataFrame) -> pd.DataFrame:
    """Return a shallow-copied DataFrame with normalized dates, option_type, and numeric dtypes.

    Avoids full-frame copies and redundant string/date transforms when the input
    is already normalized (e.g. from ``csv_data`` or ``options_data``).
    """
    data = data.copy(deep=False)
    norm_qd = normalize_dates(data["quote_date"])
    if norm_qd is not data["quote_date"]:
        data["quote_date"] = norm_qd
    norm_exp = normalize_dates(data["expiration"])
    if norm_exp is not data["expiration"]:
        data["expiration"] = norm_exp
    norm_ot = _normalize_option_type(data["option_type"])
    if norm_ot is not data["option_type"]:
        data["option_type"] = norm_ot
    _widen_numeric_columns(data)
    return data


def _process_strategy(
    data: pd.DataFrame,
    *,
    params: dict[str, Any],
    leg_def: List[Tuple],
    internal_cols: List[str],
    join_on: Optional[List[str]] = None,
    rules: Optional[Callable] = None,
) -> pd.DataFrame:
    """
    Main entry point for processing option strategies.

    Each leg is evaluated independently with its own delta TargetRange,
    then legs are joined via _strategy_engine().

    Args:
        data: DataFrame containing raw option chain data
        params: Strategy parameters validated at this boundary.
        leg_def: Leg definitions.
        internal_cols: Output columns.
        join_on: Columns used to match legs.
        rules: Optional strike constraints.

    Returns:
        DataFrame with processed strategy results
    """
    params = _run_checks(params, data)

    # Normalize date columns once at the root so all downstream merges
    # (signal filtering, entry/exit matching) work regardless of source.
    # Also widen integer/nullable numeric columns to float64 to prevent narrow
    # integer overflow (e.g. uint8 bid/ask) or pd.NA arithmetic failures.
    data = _normalize_input_data(data)

    leg_deltas = [params.get(f"leg{i}_delta") for i in range(1, 5)]

    # Validate that each leg has a delta target
    active_deltas = [d for d in leg_deltas[: len(leg_def)] if d is not None]
    if len(active_deltas) != len(leg_def):
        raise ValueError(
            f"Expected {len(leg_def)} leg*_delta parameters for "
            f"{len(leg_def)}-leg strategy, got {len(active_deltas)}"
        )

    # For multi-leg strategies with exit_dte_tolerance > 0, retain all eligible
    # exit candidates across legs so _merge_legs can match on a common exit date
    # before selecting the closest exit per completed position.
    select_closest_exit = len(leg_def) == 1 or params["exit_dte_tolerance"] == 0

    # Compute DTE once on the root frame, then precompute entry pools and exits
    # once per needed option type (_calls/_puts) instead of once per leg.
    data_with_dte = data.copy(deep=False)
    data_with_dte["dte"] = (data["expiration"] - data["quote_date"]).dt.days

    needed_filters = {leg[1] for leg in leg_def}
    _prepared_pools = {
        f: _prepare_leg_pool(
            f(data_with_dte),
            max_entry_dte=params["max_entry_dte"],
            exit_dte=params["exit_dte"],
            exit_dte_tolerance=params["exit_dte_tolerance"],
            min_bid_ask=params["min_bid_ask"],
            entry_dates=params["entry_dates"],
            exit_dates=params["exit_dates"],
            select_closest_exit=select_closest_exit,
        )
        for f in needed_filters
        if f in (_calls, _puts)
    }

    # Evaluate each leg independently using shared precomputed pools
    leg_results = []
    for leg, delta_target in zip(leg_def, leg_deltas[: len(leg_def)]):
        option_filter = leg[1]  # _calls or _puts
        prepared = _prepared_pools.get(option_filter)
        if prepared is not None:
            entry_pool, exits = prepared
            evaluated = _evaluate_prepared_leg(
                entry_pool,
                exits,
                delta_target=delta_target["target"],
                delta_range_min=delta_target["min"],
                delta_range_max=delta_target["max"],
                dte_interval=params["dte_interval"],
                max_entry_dte=params["max_entry_dte"],
                exit_dte=params["exit_dte"],
                exit_dte_tolerance=params["exit_dte_tolerance"],
                delta_interval=params["delta_interval"],
                select_closest_exit=select_closest_exit,
                cut_intervals=False,
            )
        else:
            leg_data = option_filter(data_with_dte)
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
        leg_results.append(evaluated)

    # Build external_cols with delta_range_legN
    if len(leg_def) == 1:
        external_cols = ["dte_range", "delta_range"]
    else:
        external_cols = ["dte_range"]
        for idx in range(1, len(leg_def) + 1):
            external_cols.append(f"delta_range_leg{idx}")

    # Commission is already a plain dict after _run_checks() -> model_dump()
    commission = params.get("commission")

    # For single-leg, use _strategy_engine directly
    if len(leg_def) == 1:
        result = _strategy_engine(
            leg_results[0],
            leg_def,
            slippage=params["slippage"],
            fill_ratio=params["fill_ratio"],
            reference_volume=params["reference_volume"],
            commission=commission,
            per_leg_slippage=params["per_leg_slippage"],
        )
    else:
        if not join_on:
            join_on = ["underlying_symbol", "expiration", "dte_entry"]
        else:
            # dte_entry uniquely determines dte_range; dropping dte_range from
            # join_on avoids expensive Categorical/IntervalIndex merges across legs.
            join_on = [c for c in join_on if c != "dte_range"]
        # Ensure all legs close on the same quote_date_exit (prevents merging
        # mismatched exit dates when exit_dte_tolerance > 0).
        if "quote_date_exit" not in join_on and all(
            "quote_date_exit" in lr.columns for lr in leg_results
        ):
            join_on.append("quote_date_exit")

        partials = [
            _rename_leg_columns(lr, idx, join_on)
            for idx, lr in enumerate(leg_results, start=1)
        ]

        result = _merge_legs(
            partials,
            leg_def,
            join_on,
            rules,
            params["slippage"],
            params["fill_ratio"],
            params["reference_volume"],
            commission,
            params["per_leg_slippage"],
        )

        if (
            not select_closest_exit
            and not result.empty
            and "quote_date_exit" in result.columns
        ):
            pos_cols = [
                c
                for c in (
                    "underlying_symbol",
                    "expiration",
                    "dte_entry",
                    "strike",
                    *(f"option_type_leg{i}" for i in range(1, len(leg_def) + 1)),
                    *(f"strike_leg{i}" for i in range(1, len(leg_def) + 1)),
                )
                if c in result.columns
            ]
            actual_exit_dte = (result["expiration"] - result["quote_date_exit"]).dt.days
            result = result.assign(
                _exit_dte_diff=(actual_exit_dte - params["exit_dte"]).abs(),
                _exit_dte_actual=actual_exit_dte,
            )
            result = (
                result.sort_values(
                    ["_exit_dte_diff", "_exit_dte_actual", "quote_date_exit"],
                    kind="mergesort",
                )
                .drop_duplicates(subset=pos_cols, keep="first")
                .drop(columns=["_exit_dte_diff", "_exit_dte_actual"])
                .reset_index(drop=True)
            )

    # Apply early exits (stop-loss / take-profit / max-hold-days) if configured
    if (
        params.get("stop_loss") is not None
        or params.get("take_profit") is not None
        or params.get("max_hold_days") is not None
    ):
        result = _apply_early_exits(result, data, leg_def, params)

    # Compute interval bin columns once on the final result only when required
    # (skips pd.cut() overhead completely for raw=True / simulate() when unused).
    need_dte_range = (not params["raw"]) or ("dte_range" in internal_cols)
    if need_dte_range and "dte_range" not in result.columns:
        result = _cut_options_by_dte(
            result, params["dte_interval"], params["max_entry_dte"]
        )
    if not params["raw"]:
        delta_interval = params["delta_interval"]
        if len(leg_def) == 1:
            if "delta_range" not in result.columns:
                result = _cut_options_by_delta(result, delta_interval)
        else:
            for idx in range(1, len(leg_def) + 1):
                out_col = f"delta_range_leg{idx}"
                if out_col not in result.columns:
                    result = _cut_options_by_delta(
                        result,
                        delta_interval,
                        col=f"delta_entry_leg{idx}",
                        out_col=out_col,
                    )

    return _format_output(
        result,
        params,
        internal_cols,
        external_cols,
    )


def _process_calendar_strategy(
    data: pd.DataFrame,
    *,
    params: dict[str, Any],
    leg_def: List[Tuple],
    internal_cols: List[str],
    external_cols: List[str],
    same_strike: bool = True,
    rules: Optional[Callable] = None,
) -> pd.DataFrame:
    """
    Process calendar/diagonal spread strategies with different expirations.

    Calendar spreads have the same strike but different expirations.
    Diagonal spreads have different strikes and different expirations.

    Args:
        data: DataFrame containing raw option chain data
        params: Calendar strategy parameters.
        leg_def: Leg definitions.
        internal_cols: Raw output columns.
        external_cols: Grouping columns.
        same_strike: Whether legs share a strike.
        rules: Optional constraints.

    Returns:
        DataFrame with processed calendar/diagonal strategy results
    """
    params = _run_calendar_checks(params, data)

    # Extract per-leg delta targets
    leg1_delta = params.get("leg1_delta")
    leg2_delta = params.get("leg2_delta")

    # For calendar spreads (same strike), both legs target the same delta
    # For diagonal spreads, each leg can target a different delta
    if leg1_delta is None:
        raise ValueError("leg1_delta is required for calendar/diagonal strategies")
    if not same_strike and leg2_delta is None:
        raise ValueError("leg2_delta is required for diagonal strategies")

    def _fmt(df: pd.DataFrame) -> pd.DataFrame:
        return _format_calendar_output(
            df, params, internal_cols, external_cols, same_strike
        )

    # Normalize dates/option_type once at the root without deep-copying unchanged columns.
    data = _normalize_input_data(data)
    data["dte"] = (data["expiration"] - data["quote_date"]).dt.days

    # Filter by each leg's option type BEFORE delta selection (avoids evaluating
    # unneeded option types and respects leg_def[1][1] if legs differ).
    front_filter = leg_def[0][1]
    back_filter = leg_def[1][1]
    front_pool = front_filter(data)
    back_pool = front_pool if back_filter is front_filter else back_filter(data)

    # Get front and back leg options with delta targeting
    front_delta = leg1_delta
    back_delta = leg2_delta if leg2_delta is not None else leg1_delta

    front_options = _evaluate_calendar_options(
        front_pool,
        params["front_dte_min"],
        params["front_dte_max"],
        min_bid_ask=params["min_bid_ask"],
        delta_target=front_delta,
    )

    back_options = _evaluate_calendar_options(
        back_pool,
        params["back_dte_min"],
        params["back_dte_max"],
        min_bid_ask=params["min_bid_ask"],
        delta_target=back_delta,
    )

    # Prepare and merge legs
    front_renamed = _prepare_calendar_leg(front_options, 1, same_strike)
    back_renamed = _prepare_calendar_leg(back_options, 2, same_strike)
    merged = _merge_calendar_legs(front_renamed, back_renamed, same_strike)

    # Apply expiration ordering rule
    if rules is not None:
        merged = rules(merged, leg_def)

    # Apply entry date filtering to calendar/diagonal spreads
    entry_dates = params["entry_dates"]
    if entry_dates is not None and not merged.empty:
        merged = _apply_signal_filter(merged, entry_dates)

    if merged.empty:
        return _fmt(merged)

    # Find exit prices (applying exit_dates before tolerance snapping)
    merged = _find_calendar_exit_prices(
        merged,
        data,
        params["exit_dte"],
        same_strike,
        params["exit_dte_tolerance"],
        exit_dates=params["exit_dates"],
    )

    if merged.empty:
        return _fmt(merged)

    # Commission is already a plain dict after _run_calendar_checks() -> model_dump()
    cal_commission = params.get("commission")

    # Calculate P&L
    merged = _calculate_calendar_pnl(
        merged,
        leg_def,
        params["slippage"],
        params["fill_ratio"],
        params["reference_volume"],
        cal_commission,
        params["per_leg_slippage"],
    )

    # Apply early exits (stop-loss / take-profit / max-hold-days) if configured
    if (
        params.get("stop_loss") is not None
        or params.get("take_profit") is not None
        or params.get("max_hold_days") is not None
    ):
        merged = _apply_early_exits(merged, data, leg_def, params)

    return _fmt(merged)
