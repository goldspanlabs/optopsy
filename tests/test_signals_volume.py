"""Tests for volume-based signal functions."""

import pandas as pd

from optopsy.signals import (
    ad_cross_above_sma,
    ad_cross_below_sma,
    cmf_above,
    cmf_below,
    mfi_above,
    mfi_below,
    obv_cross_above_sma,
    obv_cross_below_sma,
)
from optopsy.signals.volume import _compute_mfi

# ============================================================================
# MFI
# ============================================================================


class TestMFISignals:
    def test_mfi_no_volume_returns_all_false(self, ohlcv_60bars):
        assert not mfi_above()(ohlcv_60bars).any()
        assert not mfi_below()(ohlcv_60bars).any()

    @staticmethod
    def _ohlcv_with_volume(n: int = 20) -> pd.DataFrame:
        dates = pd.date_range("2024-01-02", periods=n, freq="B")
        close = [100.0 + i * 0.5 for i in range(n)]
        return pd.DataFrame(
            {
                "underlying_symbol": "SPX",
                "quote_date": dates,
                "high": [c + 1.0 for c in close],
                "low": [c - 1.0 for c in close],
                "close": close,
                "volume": [1000 + i * 100 for i in range(n)],
            }
        )

    def test_mfi_preserves_nan_when_high_is_missing(self):
        """A missing OHLC bar must yield NaN MFI across affected windows, not fabricated 100.0."""
        df = self._ohlcv_with_volume(20)
        df.loc[8, "high"] = float("nan")

        mfi = _compute_mfi(df["high"], df["low"], df["close"], df["volume"], period=5)
        assert mfi is not None
        # Bar 8 has NaN tp/rmf and bar 9 has NaN tp_diff, so windows ending at 8..13 are NaN
        assert mfi.iloc[8:14].isna().all()
        assert mfi.iloc[14:].notna().all()
        # mfi_above must not fire fabricated overbought readings on affected bars
        sig = mfi_above(period=5, threshold=80)(df)
        assert not sig.iloc[8:14].any()
        assert bool(sig.iloc[14])

    def test_mfi_preserves_nan_when_volume_is_missing_on_down_bar(self):
        """Missing volume on a down bar must not drop negative flow and inflate MFI to 100."""
        df = self._ohlcv_with_volume(20)
        # Create an uptrend followed by a sharp down bar with missing volume at bar 10
        df.loc[10, "high"] = 98.0
        df.loc[10, "low"] = 96.0
        df.loc[10, "close"] = 97.0
        df.loc[10, "volume"] = float("nan")
        # Bars 11..19 trend back up so naive zero-fill turns MFI into 100.0 at bars 10..14
        for i in range(11, 20):
            df.loc[i, "close"] = 100.0 + (i - 10) * 1.0
            df.loc[i, "high"] = df.loc[i, "close"] + 1.0
            df.loc[i, "low"] = df.loc[i, "close"] - 1.0

        mfi = _compute_mfi(df["high"], df["low"], df["close"], df["volume"], period=5)
        assert mfi is not None
        # Bar 10 has NaN rmf (tp_diff[10] is valid because high/low/close at bar 10 are valid),
        # so exactly windows ending at 10..14 (containing bar 10) must be NaN, and bar 15 recovers.
        assert mfi.iloc[10:15].isna().all()
        assert pd.notna(mfi.iloc[15])
        sig = mfi_above(period=5, threshold=80)(df)
        assert not sig.iloc[10:15].any()
        assert bool(sig.iloc[15])

    def test_mfi_handles_nullable_pd_na_dtypes(self):
        """Nullable Float64/Int64 OHLCV with pd.NA must match float64 NaN behavior."""
        df_nan = self._ohlcv_with_volume(20)
        df_nan.loc[8, "low"] = float("nan")
        df_nan["volume"] = df_nan["volume"].astype("float64")
        df_nan.loc[8, "volume"] = float("nan")

        df_na = df_nan.copy()
        for col in ("high", "low", "close", "volume"):
            df_na[col] = df_na[col].astype("Float64")
        df_na.loc[8, "low"] = pd.NA
        df_na.loc[8, "volume"] = pd.NA

        mfi_nan = _compute_mfi(
            df_nan["high"], df_nan["low"], df_nan["close"], df_nan["volume"], period=5
        )
        mfi_na = _compute_mfi(
            df_na["high"], df_na["low"], df_na["close"], df_na["volume"], period=5
        )
        assert mfi_nan is not None and mfi_na is not None
        assert mfi_na.iloc[8:14].isna().all()
        pd.testing.assert_series_equal(mfi_na, mfi_nan)
        pd.testing.assert_series_equal(
            mfi_above(period=5, threshold=80)(df_na),
            mfi_above(period=5, threshold=80)(df_nan),
        )

    def test_mfi_valid_ohlcv_matches_expected_values(self):
        """Guard against regressions: clean OHLCV produces exact MFI and triggers signals."""
        df = self._ohlcv_with_volume(20)
        mfi = _compute_mfi(df["high"], df["low"], df["close"], df["volume"], period=5)
        assert mfi is not None
        assert mfi.iloc[:5].isna().all()
        assert mfi.iloc[5:].eq(100.0).all()
        sig_above = mfi_above(period=5, threshold=80)(df)
        sig_below = mfi_below(period=5, threshold=20)(df)
        assert not sig_above.iloc[:5].any()
        assert sig_above.iloc[5:].all()
        assert not sig_below.any()


# ============================================================================
# OBV
# ============================================================================


class TestOBVSignals:
    def test_obv_no_volume_returns_all_false(self, ohlcv_60bars):
        assert not obv_cross_above_sma()(ohlcv_60bars).any()
        assert not obv_cross_below_sma()(ohlcv_60bars).any()


# ============================================================================
# CMF
# ============================================================================


class TestCMFSignals:
    def test_cmf_no_volume_returns_all_false(self, ohlcv_60bars):
        assert not cmf_above()(ohlcv_60bars).any()
        assert not cmf_below()(ohlcv_60bars).any()


# ============================================================================
# AD
# ============================================================================


class TestADSignals:
    def test_ad_no_volume_returns_all_false(self, ohlcv_60bars):
        assert not ad_cross_above_sma()(ohlcv_60bars).any()
        assert not ad_cross_below_sma()(ohlcv_60bars).any()
