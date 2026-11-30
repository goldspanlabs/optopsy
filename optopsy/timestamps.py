"""Timestamp normalization for cross-source date matching.

When option chain data (from EODHD, CSV, etc.) and signal data (from yfinance,
custom sources, etc.) need to be joined by date, small representation
differences — timezone-aware vs naive, midnight vs market-close timestamps —
cause silent inner-join failures.

This module provides a single normalization function applied at **match
boundaries** (merges / ``.isin()`` lookups) that strips timezones and
truncates to date-level so both sides always agree.
"""

import numpy as np
import pandas as pd

_UNITS_PER_DAY = {
    "s": 86_400,
    "ms": 86_400_000,
    "us": 86_400_000_000,
    "ns": 86_400_000_000_000,
}


def normalize_dates(series: pd.Series) -> pd.Series:
    """Normalize a datetime Series to timezone-naive, date-only values.

    1. Strip timezone information (if present).
    2. Floor to day so that e.g. ``16:30:00`` and ``00:00:00`` both become
       midnight of the same date.

    Args:
        series: A ``datetime64`` Series (may be tz-aware or tz-naive).

    Returns:
        Timezone-naive Series with time component removed.
    """
    if not pd.api.types.is_datetime64_any_dtype(series):
        series = pd.to_datetime(series)

    tz = getattr(series.dt, "tz", None)
    if tz is None:
        if len(series) == 0:
            return series
        arr = series.to_numpy()
        if np.issubdtype(arr.dtype, np.datetime64):
            unit = np.datetime_data(arr.dtype)[0]
            if unit == "D":
                return series
            step = _UNITS_PER_DAY.get(unit)
            if step is not None:
                i64 = arr.view("int64")
                nat = np.iinfo(np.int64).min
                if bool(np.all((i64 == nat) | (i64 % step == 0))):
                    return series

    s = series.copy()

    # Strip timezone if present
    if tz is not None:
        s = s.dt.tz_localize(None)

    # Floor to day
    return s.dt.normalize()
