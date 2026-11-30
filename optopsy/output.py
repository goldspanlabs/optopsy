"""Output formatting for strategy results.

Provides two formatting paths — one for regular (non-calendar) strategies
and one for calendar/diagonal spreads — that either return raw trade rows
or grouped descriptive statistics with win_rate and profit_factor.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .definitions import describe_cols
from .filters import _cut_options_by_delta


def _group_by_intervals(
    data: pd.DataFrame, cols: List[str], drop_na: bool
) -> pd.DataFrame:
    """Group options by intervals and calculate descriptive statistics.

    In addition to the standard ``describe()`` output (count, mean, std, min,
    25%, 50%, 75%, max), this also computes **win_rate** and **profit_factor**
    per group from the raw ``pct_change`` values.
    """
    # Use observed=True to only return groups with actual data (avoids pandas 3.0
    # issue where observed=False returns all category combinations as empty rows).
    # Compute all descriptive stats + win_rate + profit_factor in a single C-level
    # groupby pass instead of groupby().describe() (which runs a Python apply loop)
    # plus a second groupby.
    if data.empty:
        empty_idx = (
            pd.MultiIndex.from_arrays([pd.Index([], name=c) for c in cols], names=cols)
            if len(cols) > 1
            else pd.Index([], name=cols[0])
        )
        return pd.DataFrame(columns=describe_cols, index=empty_idx, dtype=float)

    pct = data["pct_change"]
    _metrics = pd.DataFrame(
        {
            "pct_change": pct,
            "_valid": pct.notna().astype(np.int64),
            "_win": (pct > 0).astype(np.int64),
            "_win_amt": pct.where(pct > 0, 0.0).fillna(0.0),
            "_loss_amt": pct.where(pct < 0, 0.0).fillna(0.0),
        },
        index=data.index,
    )
    for c in cols:
        _metrics[c] = data[c]

    _g = _metrics.groupby(cols, observed=True)
    agg = _g.agg(
        count=("pct_change", "count"),
        mean=("pct_change", "mean"),
        std=("pct_change", "std"),
        min=("pct_change", "min"),
        max=("pct_change", "max"),
        _valid=("_valid", "sum"),
        _win=("_win", "sum"),
        _win_amt=("_win_amt", "sum"),
        _loss_amt=("_loss_amt", "sum"),
    )

    if agg.empty:
        return pd.DataFrame(columns=describe_cols, index=agg.index, dtype=float)

    quantiles = _g["pct_change"].quantile(np.array([0.25, 0.5, 0.75])).unstack(level=-1)

    valid_counts = agg["_valid"]
    win_counts = agg["_win"]
    gross_wins = agg["_win_amt"]
    gross_losses = agg["_loss_amt"]

    safe_valid = np.where(valid_counts > 0, valid_counts, 1)
    win_rate = np.where(valid_counts > 0, win_counts / safe_valid, np.nan)
    safe_losses = np.where(gross_losses != 0, gross_losses, 1.0)
    profit_factor = np.where(
        valid_counts == 0,
        np.nan,
        np.where(
            gross_losses != 0,
            np.abs(gross_wins / safe_losses),
            np.where(gross_wins > 0, np.inf, 0.0),
        ),
    )

    grouped_dataset = pd.DataFrame(
        {
            "count": agg["count"].astype(float),
            "mean": agg["mean"],
            "std": agg["std"],
            "min": agg["min"],
            "25%": quantiles[0.25],
            "50%": quantiles[0.5],
            "75%": quantiles[0.75],
            "max": agg["max"],
            "win_rate": win_rate,
            "profit_factor": profit_factor,
        },
        index=agg.index,
    )

    # If all non-count statistical columns are NaN (e.g. groups where every
    # trade had NaN pct_change), drop the row when drop_na is enabled.
    if drop_na:
        subset = [col for col in grouped_dataset.columns if col != "count"]
        grouped_dataset = grouped_dataset.dropna(subset=subset, how="all")

    return grouped_dataset


def _format_output(
    data: pd.DataFrame,
    params: Dict[str, Any],
    internal_cols: List[str],
    external_cols: List[str],
) -> pd.DataFrame:
    """
    Format strategy output as either raw data or grouped statistics.

    Args:
        data: DataFrame with strategy results
        params: Parameters including 'raw' and 'drop_nan' flags
        internal_cols: Columns to include in raw output
        external_cols: Columns to group by for statistics output

    Returns:
        Formatted DataFrame with either raw data or descriptive statistics
    """
    if params["raw"]:
        cols = internal_cols.copy()
        # Conditionally include optional columns when present in data
        for opt_col in (
            "implied_volatility_entry",
            "delta_entry",
            "total_commission",
            "exit_type",
            "_early_exit_date",
        ):
            if opt_col in data.columns and opt_col not in cols:
                cols.append(opt_col)
        # Include per-leg delta columns from delta-targeted path
        for leg_idx in range(1, 5):
            col = f"delta_entry_leg{leg_idx}"
            if col in data.columns and col not in cols:
                cols.append(col)
        return data[cols].reset_index(drop=True)

    return data.pipe(
        _group_by_intervals, external_cols, params["drop_nan"]
    ).reset_index()


def _format_calendar_output(
    data: pd.DataFrame,
    params: Dict[str, Any],
    internal_cols: List[str],
    external_cols: List[str],
    same_strike: bool,
) -> pd.DataFrame:
    """
    Format calendar/diagonal strategy output as either raw data or grouped statistics.

    Args:
        data: DataFrame with strategy results
        params: Parameters including 'raw' and 'drop_nan' flags
        internal_cols: Columns to include in raw output
        external_cols: Columns to group by for statistics output
        same_strike: Whether this is a calendar spread (True) or diagonal spread (False)

    Returns:
        Formatted DataFrame with either raw data or descriptive statistics
    """
    if data.empty:
        if params["raw"]:
            return pd.DataFrame(columns=internal_cols)
        return pd.DataFrame(columns=external_cols + describe_cols)

    if params["raw"]:
        # Return only the columns that exist in the data
        available_cols = [c for c in internal_cols if c in data.columns]
        # Conditionally include commission and early exit columns when present
        for opt_col in ("total_commission", "exit_type", "_early_exit_date"):
            if opt_col in data.columns and opt_col not in available_cols:
                available_cols.append(opt_col)
        return data[available_cols].reset_index(drop=True)

    # Work with a copy to avoid modifying input
    data = data.copy()

    # For aggregated output, create DTE ranges and delta ranges
    dte_interval = params["dte_interval"]

    # Create DTE ranges for both legs
    front_dte_intervals = list(
        range(0, params["front_dte_max"] + dte_interval, dte_interval)
    )
    back_dte_intervals = list(
        range(0, params["back_dte_max"] + dte_interval, dte_interval)
    )

    data["dte_range_leg1"] = pd.cut(data["dte_entry_leg1"], front_dte_intervals)
    data["dte_range_leg2"] = pd.cut(data["dte_entry_leg2"], back_dte_intervals)

    # Create delta ranges (reuse shared helper for consistent edge precision
    # and include_lowest=True handling)
    delta_interval = params["delta_interval"]
    if same_strike:
        data = _cut_options_by_delta(
            data, delta_interval, col="delta_leg1", out_col="delta_range"
        )
    else:
        data = _cut_options_by_delta(
            data, delta_interval, col="delta_leg1", out_col="delta_range_leg1"
        )
        data = _cut_options_by_delta(
            data, delta_interval, col="delta_leg2", out_col="delta_range_leg2"
        )

    return data.pipe(
        _group_by_intervals, external_cols, params["drop_nan"]
    ).reset_index()
