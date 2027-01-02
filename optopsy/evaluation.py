"""Option evaluation pipeline — entry/exit matching and option-type filters.

This module evaluates raw option chain data by filtering candidates,
matching entry rows with corresponding exit rows, and producing a
DataFrame ready for strategy construction.  It also provides the
``_calls`` and ``_puts`` convenience filters used by ``strategies.py``.
"""

from typing import Any

import numpy as np
import pandas as pd

from .definitions import evaluated_cols
from .filters import (
    _apply_signal_filter,
    _assign_dte,
    _cut_options_by_delta,
    _cut_options_by_dte,
    _get,
    _has_valid_quotes,
    _ltrim,
    _remove_invalid_evaluated_options,
    _remove_min_bid_ask,
    _select_closest_delta,
    _trim,
)


def _get_exits(
    data: pd.DataFrame,
    exit_dte: int,
    exit_dte_tolerance: int = 0,
    *,
    select_closest: bool = True,
) -> pd.DataFrame:
    """
    Get exit rows from option data, optionally using tolerance-based DTE matching.

    When tolerance is 0 (default), only rows with exactly the target exit_dte are
    returned. When tolerance > 0, rows within [max(0, exit_dte - tolerance),
    exit_dte + tolerance] are considered. If *select_closest* is True (default),
    for each contract the row with DTE closest to exit_dte is selected; when False,
    all eligible exit rows (deduplicated per contract and quote_date) are returned
    so multi-leg strategies can match on a common exit date before selecting the
    closest exit.
    """
    contract_cols = ["underlying_symbol", "option_type", "expiration", "strike"]
    if data.empty:
        return data
    if "bid" in data.columns and "ask" in data.columns:
        data = data.loc[_has_valid_quotes(data)]
        if data.empty:
            return data

    if exit_dte_tolerance == 0:
        exits = _get(data, "dte", exit_dte)
        if exits.empty:
            return exits
        return exits.drop_duplicates(subset=contract_cols, keep="first")

    lower = max(0, exit_dte - exit_dte_tolerance)
    upper = exit_dte + exit_dte_tolerance
    candidates = _trim(data, "dte", lower, upper)

    if candidates.empty:
        return candidates

    if not select_closest:
        dedup_cols = contract_cols + (
            ["quote_date"] if "quote_date" in candidates.columns else []
        )
        return candidates.drop_duplicates(subset=dedup_cols, keep="first")

    # For each contract, pick the row with DTE closest to exit_dte.
    # Reset index so duplicate input index labels cannot cause .loc[idx] to
    # return multiple rows, and sort deterministically by (dte, quote_date) so
    # equidistant ties always break the same way regardless of input row order.
    candidates = candidates.reset_index(drop=True)
    candidates["_dte_diff"] = (candidates["dte"] - exit_dte).abs()
    sort_cols = ["dte"] + (["quote_date"] if "quote_date" in candidates.columns else [])
    candidates = candidates.sort_values(sort_cols, kind="mergesort")
    idx = candidates.groupby(contract_cols, observed=True)["_dte_diff"].idxmin()
    exits = candidates.loc[idx].drop(columns=["_dte_diff"])
    return exits


def _merge_entries_with_exits(
    entries: pd.DataFrame,
    exits: pd.DataFrame,
    *,
    exit_dte: int,
    exit_dte_tolerance: int = 0,
    select_closest_exit: bool = True,
) -> pd.DataFrame:
    """Merge filtered entries with precomputed exit rows and select output columns."""
    merge_cols = ["underlying_symbol", "option_type", "expiration", "strike"]

    result = (
        entries.merge(right=exits, on=merge_cols, suffixes=("_entry", "_exit"))
        .assign(
            entry=lambda r: (
                (r["bid_entry"].astype("float64") + r["ask_entry"].astype("float64"))
                / 2
            ),
            exit=lambda r: (
                (r["bid_exit"].astype("float64") + r["ask_exit"].astype("float64")) / 2
            ),
        )
        .pipe(_remove_invalid_evaluated_options)
    )

    if select_closest_exit and exit_dte_tolerance > 0 and not result.empty:
        entry_key_cols = merge_cols + ["dte_entry"]
        sort_cols = ["_dte_diff", "dte_exit"] + (
            ["quote_date_exit"] if "quote_date_exit" in result.columns else []
        )
        result = (
            result.assign(_dte_diff=(result["dte_exit"] - exit_dte).abs())
            .sort_values(sort_cols, kind="mergesort")
            .drop_duplicates(subset=entry_key_cols, keep="first")
            .drop(columns=["_dte_diff"])
        )

    # Columns present only on entries (omitted from narrowed exits) won't receive
    # the "_entry" suffix from merge(); normalize their names in O(1).
    entry_only_renames = {
        c: f"{c}_entry"
        for c in ("delta", "implied_volatility", "underlying_price")
        if c in result.columns and f"{c}_entry" not in result.columns
    }
    if entry_only_renames:
        result = result.rename(columns=entry_only_renames)

    # Build output columns, including only those present in the result
    output_cols = [c for c in evaluated_cols if c in result.columns]
    for opt_col in (
        "delta_entry",
        "implied_volatility_entry",
        "underlying_price_entry",
        "volume_entry",
        "volume_exit",
    ):
        if opt_col in result.columns and opt_col not in output_cols:
            output_cols.append(opt_col)

    return result[output_cols]


def _match_entries_exits(
    entries: pd.DataFrame, data: pd.DataFrame, **kwargs: Any
) -> pd.DataFrame:
    """Match filtered entries with exit rows, compute midpoint prices, and select output columns."""
    entry_dates = kwargs.get("entry_dates")
    exit_dates = kwargs.get("exit_dates")
    exit_dte = kwargs["exit_dte"]
    exit_dte_tolerance = kwargs.get("exit_dte_tolerance", 0)
    select_closest_exit = kwargs.get("select_closest_exit", True)

    if entry_dates is not None:
        entries = _apply_signal_filter(entries, entry_dates)

    # Filter exit candidates by exit_dates BEFORE tolerance selection so that
    # a valid signal date within exit_dte_tolerance is not shadowed by a closer
    # non-signal date.
    exit_candidates = data
    if exit_dates is not None:
        exit_candidates = _apply_signal_filter(exit_candidates, exit_dates)

    # When exit_dte_tolerance > 0, retain all eligible exit candidates during
    # the merge so _remove_invalid_evaluated_options (dte_exit < dte_entry)
    # runs BEFORE selecting the closest exit per entry. Otherwise a globally
    # closer exit at dte_exit >= dte_entry would shadow a valid post-entry exit.
    exits = _get_exits(
        exit_candidates,
        exit_dte,
        exit_dte_tolerance,
        select_closest=False if exit_dte_tolerance > 0 else select_closest_exit,
    )

    return _merge_entries_with_exits(
        entries,
        exits,
        exit_dte=exit_dte,
        exit_dte_tolerance=exit_dte_tolerance,
        select_closest_exit=select_closest_exit,
    )


_ENTRY_POOL_COLS = (
    "underlying_symbol",
    "option_type",
    "expiration",
    "quote_date",
    "dte",
    "strike",
    "bid",
    "ask",
    "delta",
    "implied_volatility",
    "underlying_price",
    "volume",
)

_EXIT_POOL_COLS = (
    "underlying_symbol",
    "option_type",
    "expiration",
    "quote_date",
    "dte",
    "strike",
    "bid",
    "ask",
    "volume",
)


def _prepare_leg_pool(
    data: pd.DataFrame,
    *,
    max_entry_dte: int,
    exit_dte: int,
    exit_dte_tolerance: int = 0,
    min_bid_ask: float,
    entry_dates: pd.DataFrame | None = None,
    exit_dates: pd.DataFrame | None = None,
    select_closest_exit: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Precompute entry candidate pool and exit rows once per option-type pool.

    Avoids recomputing DTE, DTE trimming, min_bid_ask filtering, signal date
    filtering, and exit deduplication for every leg in multi-leg strategies.
    """
    lower_dte = max(0, exit_dte - exit_dte_tolerance)
    with_dte = data if "dte" in data.columns else _assign_dte(data)

    dte_arr = with_dte["dte"].to_numpy(dtype=np.float64, na_value=np.nan)
    bid_arr = with_dte["bid"].to_numpy(dtype=np.float64, na_value=np.nan)
    ask_arr = with_dte["ask"].to_numpy(dtype=np.float64, na_value=np.nan)
    valid_quotes = np.isfinite(bid_arr) & np.isfinite(ask_arr)

    # Single fused mask for entry_pool avoids intermediate full-frame copies.
    # Entries must still be at or above exit_dte even when exit_dte_tolerance > 0.
    entry_mask = (
        valid_quotes
        & (dte_arr >= exit_dte)
        & (dte_arr <= max_entry_dte)
        & (bid_arr > min_bid_ask)
        & (ask_arr > min_bid_ask)
    )
    entry_cols = [c for c in _ENTRY_POOL_COLS if c in with_dte.columns]
    entry_pool = with_dte.loc[entry_mask, entry_cols]
    if entry_dates is not None and not entry_pool.empty:
        entry_pool = _apply_signal_filter(entry_pool, entry_dates)

    # Slice exit candidates directly to target DTE window and only exit columns
    # so unused columns (delta, IV, greeks) aren't copied through dedup & merge.
    upper_exit_dte = min(max_entry_dte, exit_dte + exit_dte_tolerance)
    if exit_dte_tolerance == 0:
        exit_mask = valid_quotes & (dte_arr == exit_dte) & (dte_arr <= max_entry_dte)
    else:
        exit_mask = valid_quotes & (dte_arr >= lower_dte) & (dte_arr <= upper_exit_dte)
    exit_cols = [c for c in _EXIT_POOL_COLS if c in with_dte.columns]
    exit_candidates = with_dte.loc[exit_mask, exit_cols]
    if exit_dates is not None and not exit_candidates.empty:
        exit_candidates = _apply_signal_filter(exit_candidates, exit_dates)

    exits = _get_exits(
        exit_candidates,
        exit_dte,
        exit_dte_tolerance,
        select_closest=False if exit_dte_tolerance > 0 else select_closest_exit,
    )
    return entry_pool, exits


def _evaluate_prepared_leg(
    entry_pool: pd.DataFrame,
    exits: pd.DataFrame,
    *,
    delta_target: float,
    delta_range_min: float,
    delta_range_max: float,
    dte_interval: int,
    max_entry_dte: int,
    exit_dte: int,
    exit_dte_tolerance: int = 0,
    delta_interval: float = 0.05,
    select_closest_exit: bool = True,
    cut_intervals: bool = True,
) -> pd.DataFrame:
    """Evaluate a single leg from precomputed entry pool and exit rows."""
    entries = _select_closest_delta(
        entry_pool,
        delta_target,
        delta_range_min,
        delta_range_max,
    )
    evaluated = _merge_entries_with_exits(
        entries,
        exits,
        exit_dte=exit_dte,
        exit_dte_tolerance=exit_dte_tolerance,
        select_closest_exit=select_closest_exit,
    )
    if cut_intervals:
        evaluated = evaluated.pipe(
            _cut_options_by_dte, dte_interval, max_entry_dte
        ).pipe(_cut_options_by_delta, delta_interval)
    return evaluated


def _evaluate_options(data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """
    Evaluate options by filtering and selecting entries via delta targeting.

    Selects the closest-delta option per group within [min, max] range,
    then matches with exit rows.
    """
    # Entries must still be at or above exit_dte even when data retains lower
    # DTE rows for exit_dte_tolerance matching.
    entries = _ltrim(data, "dte", kwargs["exit_dte"])
    entries = _remove_min_bid_ask(entries, kwargs["min_bid_ask"])
    entries = _select_closest_delta(
        entries,
        kwargs["delta_target"],
        kwargs["delta_range_min"],
        kwargs["delta_range_max"],
    )
    return _match_entries_exits(entries, data, **kwargs)


def _evaluate_all_options(data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """
    Complete pipeline to evaluate all options with DTE and delta categorization.

    Filters by DTE, selects entries via delta targeting, then groups by
    DTE intervals and delta intervals.
    """
    exit_dte = kwargs["exit_dte"]
    exit_dte_tolerance = kwargs.get("exit_dte_tolerance", 0)
    select_closest_exit = kwargs.get("select_closest_exit", True)
    entry_pool, exits = _prepare_leg_pool(
        data,
        max_entry_dte=kwargs["max_entry_dte"],
        exit_dte=exit_dte,
        exit_dte_tolerance=exit_dte_tolerance,
        min_bid_ask=kwargs["min_bid_ask"],
        entry_dates=kwargs.get("entry_dates"),
        exit_dates=kwargs.get("exit_dates"),
        select_closest_exit=select_closest_exit,
    )
    return _evaluate_prepared_leg(
        entry_pool,
        exits,
        delta_target=kwargs["delta_target"],
        delta_range_min=kwargs["delta_range_min"],
        delta_range_max=kwargs["delta_range_max"],
        dte_interval=kwargs["dte_interval"],
        max_entry_dte=kwargs["max_entry_dte"],
        exit_dte=exit_dte,
        exit_dte_tolerance=exit_dte_tolerance,
        delta_interval=kwargs.get("delta_interval", 0.05),
        select_closest_exit=select_closest_exit,
    )


def _normalize_option_type(series: pd.Series) -> pd.Series:
    """Lowercase option_type values without per-row Python string ops when already lowercase."""
    if series.empty:
        return series
    uniques = series.unique()
    mapping: dict[Any, Any] = {}
    needs_change = False
    for v in uniques:
        if isinstance(v, str):
            low = v.lower()
            if low != v:
                needs_change = True
            mapping[v] = low
    if not needs_change:
        return series
    return series.map(mapping)


def _filter_option_type(data: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Filter dataframe by option_type leading character without per-row Python slicing."""
    col = data["option_type"]
    if col.empty:
        return data.iloc[:0]
    matching = [
        v for v in col.unique() if isinstance(v, str) and len(v) > 0 and v[0] == prefix
    ]
    if not matching:
        return data.iloc[:0]
    if len(matching) == 1:
        return data[col == matching[0]]
    return data[col.isin(matching)]


def _calls(data: pd.DataFrame) -> pd.DataFrame:
    """Filter dataframe for call options only."""
    return _filter_option_type(data, "c")


def _puts(data: pd.DataFrame) -> pd.DataFrame:
    """Filter dataframe for put options only."""
    return _filter_option_type(data, "p")
