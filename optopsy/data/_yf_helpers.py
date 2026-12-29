"""Yahoo Finance fetch-and-cache helpers.

Provides ``_yf_fetch_and_cache`` and ``_normalise_yf_df`` for downloading
stock/index OHLCV data via yfinance and caching it in the parquet cache.
"""

import logging
from datetime import date, timedelta

import pandas as pd

from optopsy.data.providers.cache import get_store

_log = logging.getLogger(__name__)

# Cache for yfinance OHLCV data (category="yf_stocks", one file per symbol).
# Deliberately distinct from EODHD's "stocks" category to avoid schema collisions.
_yf_cache = get_store()
_YF_CACHE_CATEGORY = "yf_stocks"
_YF_DEDUP_COLS = ["date"]

# Oldest cached rows compared with Yahoo before anything is appended.
_YF_CHECK_ROWS = 5

# Relative difference above which a close counts as readjusted.  The same close
# varies by up to 7e-7 between two downloads; NVDA's $0.01 dividend of March 2026
# moved the older closes by 5e-5.
_YF_PRICE_TOLERANCE = 1e-5


def _same_price_basis(cached: pd.DataFrame, fresh: pd.DataFrame) -> bool:
    """Return True when *fresh* confirms the closes that are in the cache."""
    both = cached[["date", "close"]].merge(
        fresh[["date", "close"]], on="date", suffixes=("_old", "_new")
    )
    both = both.dropna()
    if both.empty:
        return False
    diff = (both["close_new"] - both["close_old"]).abs()
    return bool((diff <= _YF_PRICE_TOLERANCE * both["close_old"].abs()).all())


def _forget_yf_responses() -> None:
    """Drop the responses that yfinance keeps in memory for past date ranges.

    yfinance answers a repeated request for a range that has already ended from
    a cache that lasts as long as the process.  Without this, a long-running
    process would keep getting the closes from before a split.
    """
    import yfinance.data as yf_data

    # The class is YfData in current yfinance and TickerData in early 0.2.x.
    for name in ("YfData", "TickerData"):
        cache_get = getattr(getattr(yf_data, name, None), "cache_get", None)
        if hasattr(cache_get, "cache_clear"):
            cache_get.cache_clear()


def _snap_to_weekday(dt: date, *, forward: bool = False) -> date:
    """Snap a date to the nearest weekday (Mon–Fri).

    By default snaps backward (Sat→Fri, Sun→Fri).  With *forward=True*,
    snaps forward instead (Sat→Mon, Sun→Mon).
    """
    wd = dt.weekday()  # Mon=0 … Sun=6
    if wd == 5:  # Saturday
        return dt + timedelta(days=2) if forward else dt - timedelta(days=1)
    if wd == 6:  # Sunday
        return dt + timedelta(days=1) if forward else dt - timedelta(days=2)
    return dt


def _yf_fetch_and_cache(
    symbol: str,
    cached: pd.DataFrame | None,
    end_dt: date,
) -> pd.DataFrame | None:
    """Fetch missing yfinance data and update the cache.

    On cold cache, fetches everything with ``period="max"``.  On warm cache,
    fetches only the tail up to *end_dt* (the only gap worth considering —
    yfinance returns all available data on first fetch, so interior gaps are
    just non-trading days).  The tail starts at the last cached row, which may
    have been saved during the session.

    Yahoo readjusts all earlier prices after a split or dividend, so the tail
    is appended only when the oldest cached closes are still the same.
    Otherwise the full history is fetched again and replaces the cache.  This
    also repairs caches that already contain more than one price scale.  The
    closes for that comparison are requested from Yahoo again every time, not
    taken from the responses yfinance keeps in memory.

    Returns the updated cached DataFrame, or None when yfinance returns no
    data on a cold cache, or when that full refetch fails or returns no data.
    Exceptions from yfinance (``OSError``, ``ValueError``) are caught only for
    the full refetch, because callers may fall back to the cached prices.
    Everywhere else callers are responsible for handling them.
    """
    import yfinance as yf

    # Snap end_dt back to the last weekday — markets are closed on weekends,
    # so fetching Sat/Sun windows is pointless and returns empty results.
    end_dt = _snap_to_weekday(end_dt)

    if cached is None or cached.empty:
        _log.info("Cold cache for %s, fetching full history from yfinance", symbol)
        raw = yf.download(symbol, period="max", progress=False)
    else:
        cache_max = pd.to_datetime(cached["date"]).dt.date.max()
        if _snap_to_weekday(cache_max + timedelta(days=1), forward=True) > end_dt:
            _log.info("Cache for %s is up to date, skipping yfinance", symbol)
            return cached
        _log.info("Fetching %s stock data from %s to %s", symbol, cache_max, end_dt)
        raw = yf.download(
            symbol,
            start=str(cache_max),
            end=str(end_dt + timedelta(days=1)),
            progress=False,
        )
        if raw.empty:
            return cached

        oldest = cached.sort_values("date").head(_YF_CHECK_ROWS)
        oldest_dates = pd.to_datetime(oldest["date"]).dt.date
        _forget_yf_responses()
        check = yf.download(
            symbol,
            start=str(oldest_dates.min()),
            end=str(oldest_dates.max() + timedelta(days=1)),
            progress=False,
        )
        if check.empty or not _same_price_basis(
            oldest, _normalise_yf_df(check, symbol)
        ):
            _log.info("Cached %s prices were readjusted, refetching", symbol)
            try:
                raw = yf.download(symbol, period="max", progress=False)
            except (OSError, ValueError) as exc:
                _log.warning("Full refetch of %s failed: %s", symbol, exc)
                return None
            if raw.empty:
                return None
            # Replace, not merge: a date missing from the new history would
            # keep its row on the old price scale.
            full = _normalise_yf_df(raw, symbol)
            _yf_cache.write(_YF_CACHE_CATEGORY, symbol, full)
            return full

    if not raw.empty:
        new_data = _normalise_yf_df(raw, symbol)
        cached = _yf_cache.merge_and_save(
            _YF_CACHE_CATEGORY, symbol, new_data, dedup_cols=_YF_DEDUP_COLS
        )
    return cached


def _normalise_yf_df(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalise a raw yfinance download DataFrame for cache storage.

    Flattens MultiIndex columns, lowercases names, strips timezone info, adds
    ``underlying_symbol``, and keeps ``date`` (not ``quote_date``) as the date
    column so rows are compatible with the ``stocks/`` cache schema.
    """
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    # yfinance uses "date" as the index name; ensure it's present
    if "date" not in df.columns and "index" in df.columns:
        df = df.rename(columns={"index": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["underlying_symbol"] = symbol
    keep = ["underlying_symbol", "date", "open", "high", "low", "close", "volume"]
    return df[[c for c in keep if c in df.columns]]
