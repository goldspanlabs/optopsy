"""Regression tests for skipping missing or non-finite quotes in planned exit matching."""

import numpy as np
import pandas as pd
import pytest

import optopsy as op
from optopsy.evaluation import _get_exits, _prepare_leg_pool


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["expiration"] = pd.to_datetime(df["expiration"])
    df["quote_date"] = pd.to_datetime(df["quote_date"])
    return df


def _row(
    quote_date: str,
    expiration: str,
    strike: float,
    bid: float,
    ask: float,
    delta: float,
    option_type: str = "call",
    symbol: str = "SPY",
) -> dict:
    return {
        "underlying_symbol": symbol,
        "option_type": option_type,
        "expiration": expiration,
        "quote_date": quote_date,
        "strike": strike,
        "bid": bid,
        "ask": ask,
        "delta": delta,
    }


DELTA_50 = {"target": 0.50, "min": 0.20, "max": 0.80}
DELTA_30 = {"target": 0.30, "min": 0.20, "max": 0.80}


class TestRegularPlannedExitQuoteFiltering:
    @pytest.mark.parametrize(
        "bad_bid,bad_ask",
        [
            (np.nan, 2.0),
            (2.0, np.nan),
            (np.inf, 2.0),
            (2.0, -np.inf),
        ],
    )
    def test_single_leg_tolerance_skips_invalid_target_dte_quote(
        self, bad_bid, bad_ask
    ):
        """A missing/non-finite quote at exact exit_dte must not shadow a valid tolerance exit."""
        df = _make_chain(
            [
                _row("2024-01-02", "2024-02-01", 100.0, 5.0, 5.2, 0.50),
                _row("2024-01-25", "2024-02-01", 100.0, bad_bid, bad_ask, 0.60),
                _row("2024-01-26", "2024-02-01", 100.0, 1.5, 1.7, 0.55),
            ]
        )
        res = op.long_calls(
            df,
            max_entry_dte=45,
            exit_dte=7,
            exit_dte_tolerance=2,
            leg1_delta=DELTA_50,
            raw=True,
        )
        assert len(res) == 1
        assert res["quote_date_exit"].iloc[0] == pd.Timestamp("2024-01-26")
        assert np.isfinite(res["exit"].iloc[0])
        assert np.isfinite(res["pct_change"].iloc[0])

    def test_single_leg_exact_exit_nan_duplicate_does_not_shadow_valid_quote(self):
        """A missing-quote row before a valid same-day quote must not win keep='first'."""
        df = _make_chain(
            [
                _row("2024-01-02", "2024-02-01", 100.0, 5.0, 5.2, 0.50),
                _row("2024-01-25", "2024-02-01", 100.0, np.nan, np.nan, 0.60),
                _row("2024-01-25", "2024-02-01", 100.0, 2.0, 2.2, 0.60),
            ]
        )
        res = op.long_calls(
            df,
            max_entry_dte=45,
            exit_dte=7,
            exit_dte_tolerance=0,
            leg1_delta=DELTA_50,
            raw=True,
        )
        assert len(res) == 1
        assert res["exit"].iloc[0] == pytest.approx(2.0)
        assert np.isfinite(res["pct_change"].iloc[0])

    def test_single_leg_only_invalid_exit_quote_excludes_trade(self):
        """A contract with only non-finite exit quotes must not emit a NaN/inf trade."""
        df = _make_chain(
            [
                _row("2024-01-02", "2024-02-01", 100.0, 5.0, 5.2, 0.50),
                _row("2024-01-25", "2024-02-01", 100.0, np.inf, 2.2, 0.60),
            ]
        )
        res = op.long_calls(
            df,
            max_entry_dte=45,
            exit_dte=7,
            exit_dte_tolerance=0,
            leg1_delta=DELTA_50,
            raw=True,
        )
        assert res.empty

    def test_multi_leg_tolerance_skips_date_where_one_leg_has_missing_quote(self):
        """Multi-leg tolerance matching must not exit on a date where one leg has NaN quotes."""
        df = _make_chain(
            [
                _row("2024-01-02", "2024-02-01", 100.0, 5.0, 5.2, 0.50),
                _row("2024-01-02", "2024-02-01", 105.0, 3.0, 3.2, 0.30),
                # Target DTE=7: leg1 valid, leg2 missing bid
                _row("2024-01-25", "2024-02-01", 100.0, 2.0, 2.2, 0.60),
                _row("2024-01-25", "2024-02-01", 105.0, np.nan, 0.8, 0.35),
                # Fallback DTE=6: both legs valid
                _row("2024-01-26", "2024-02-01", 100.0, 1.8, 2.0, 0.55),
                _row("2024-01-26", "2024-02-01", 105.0, 0.6, 0.8, 0.30),
            ]
        )
        res = op.long_call_spread(
            df,
            max_entry_dte=45,
            exit_dte=7,
            exit_dte_tolerance=2,
            leg1_delta=DELTA_50,
            leg2_delta=DELTA_30,
            raw=True,
        )
        assert len(res) == 1
        assert res["quote_date_exit"].iloc[0] == pd.Timestamp("2024-01-26")
        assert res["total_exit_proceeds"].iloc[0] == pytest.approx(1.8 - 0.8)

    def test_get_exits_filters_nullable_pd_na_and_non_finite_quotes(self):
        """Direct _get_exits calls handle nullable Float64 pd.NA and non-finite values."""
        df = _make_chain(
            [
                _row("2024-01-25", "2024-02-01", 100.0, np.nan, 2.0, 0.60),
                _row("2024-01-26", "2024-02-01", 100.0, 1.5, 1.7, 0.55),
            ]
        )
        df["bid"] = pd.array([pd.NA, 1.5], dtype="Float64")
        df["dte"] = [7, 6]

        out_closest = _get_exits(df, exit_dte=7, exit_dte_tolerance=2)
        assert len(out_closest) == 1
        assert int(out_closest["dte"].iloc[0]) == 6

        out_all = _get_exits(df, exit_dte=7, exit_dte_tolerance=2, select_closest=False)
        assert len(out_all) == 1
        assert int(out_all["dte"].iloc[0]) == 6

    def test_prepare_leg_pool_handles_nullable_float64_and_inf(self):
        """_prepare_leg_pool filters invalid quotes in both entry and exit pools."""
        df = _make_chain(
            [
                _row("2024-01-02", "2024-02-01", 100.0, np.inf, 5.2, 0.50),
                _row("2024-01-02", "2024-02-01", 105.0, 3.0, 3.2, 0.30),
                _row("2024-01-25", "2024-02-01", 105.0, np.nan, 0.8, 0.35),
                _row("2024-01-26", "2024-02-01", 105.0, 0.6, 0.8, 0.30),
            ]
        )
        df["bid"] = pd.array([np.inf, 3.0, pd.NA, 0.6], dtype="Float64")
        entry_pool, exits = _prepare_leg_pool(
            df, max_entry_dte=45, exit_dte=7, exit_dte_tolerance=2, min_bid_ask=0.05
        )
        assert list(entry_pool["strike"]) == [105.0]
        assert len(exits) == 1
        assert float(exits["bid"].iloc[0]) == pytest.approx(0.6)

    def test_simulate_stays_finite_when_target_exit_has_nan_quote(self):
        """End-to-end simulation falls back to the valid tolerance exit without NaN metrics."""
        df = _make_chain(
            [
                _row("2024-01-02", "2024-02-01", 100.0, 5.0, 5.2, 0.50),
                _row("2024-01-25", "2024-02-01", 100.0, np.nan, 2.0, 0.60),
                _row("2024-01-26", "2024-02-01", 100.0, 2.0, 2.2, 0.55),
            ]
        )
        sim = op.simulate(
            df,
            op.long_calls,
            max_entry_dte=45,
            exit_dte=7,
            exit_dte_tolerance=2,
            leg1_delta=DELTA_50,
            capital=10_000.0,
            selector="nearest",
        )
        assert sim.summary["total_trades"] == 1
        assert np.isfinite(sim.summary["total_return"])
        assert np.isfinite(sim.summary["max_drawdown"])
        assert np.isfinite(sim.equity_curve).all()


class TestCalendarPlannedExitQuoteFiltering:
    def _base_calendar_entries(self) -> list[dict]:
        return [
            _row("2024-01-02", "2024-02-01", 100.0, 4.0, 4.2, 0.50),
            _row("2024-01-02", "2024-03-01", 100.0, 6.0, 6.2, 0.50),
        ]

    def test_calendar_exact_exit_nan_duplicate_does_not_shadow_valid_quote(self):
        """Exact calendar exit must ignore missing-quote duplicates preceding valid rows."""
        df = _make_chain(
            self._base_calendar_entries()
            + [
                _row("2024-01-25", "2024-02-01", 100.0, np.nan, np.nan, 0.60),
                _row("2024-01-25", "2024-02-01", 100.0, 2.0, 2.2, 0.60),
                _row("2024-01-25", "2024-03-01", 100.0, 4.5, 4.7, 0.55),
            ]
        )
        res = op.long_call_calendar(
            df,
            front_dte_min=20,
            front_dte_max=40,
            back_dte_min=45,
            back_dte_max=70,
            exit_dte=7,
            exit_dte_tolerance=0,
            leg1_delta=DELTA_50,
            raw=True,
        )
        assert len(res) == 1
        assert res["exit_leg1"].iloc[0] == pytest.approx(-2.2)
        assert res["exit_leg2"].iloc[0] == pytest.approx(4.5)
        assert np.isfinite(res["pct_change"].iloc[0])

    def test_calendar_tolerance_skips_missing_quote_on_target_exit_date(self):
        """Calendar tolerance exit must skip target date if either leg has missing/non-finite quotes."""
        df = _make_chain(
            self._base_calendar_entries()
            + [
                # Exact target exit date (front DTE=7): leg1 valid, leg2 missing bid
                _row("2024-01-25", "2024-02-01", 100.0, 2.0, 2.2, 0.60),
                _row("2024-01-25", "2024-03-01", 100.0, np.nan, 4.5, 0.55),
                # Fallback date (front DTE=6): both legs valid
                _row("2024-01-26", "2024-02-01", 100.0, 1.8, 2.0, 0.58),
                _row("2024-01-26", "2024-03-01", 100.0, 4.4, 4.6, 0.54),
            ]
        )
        res = op.long_call_calendar(
            df,
            front_dte_min=20,
            front_dte_max=40,
            back_dte_min=45,
            back_dte_max=70,
            exit_dte=7,
            exit_dte_tolerance=2,
            leg1_delta=DELTA_50,
            raw=True,
        )
        assert len(res) == 1
        assert res["exit_date"].iloc[0] == pd.Timestamp("2024-01-26")
        assert np.isfinite(res["pct_change"].iloc[0])

    def test_diagonal_tolerance_skips_non_finite_front_leg_quote(self):
        """Diagonal spread tolerance exit skips non-finite leg1 quote and uses fallback date."""
        df = _make_chain(
            [
                _row("2024-01-02", "2024-02-01", 100.0, 4.0, 4.2, 0.50),
                _row("2024-01-02", "2024-03-01", 105.0, 3.0, 3.2, 0.30),
                # Target date: front leg has inf bid
                _row("2024-01-25", "2024-02-01", 100.0, np.inf, 2.2, 0.60),
                _row("2024-01-25", "2024-03-01", 105.0, 2.0, 2.2, 0.35),
                # Fallback date: both legs valid
                _row("2024-01-26", "2024-02-01", 100.0, 1.8, 2.0, 0.58),
                _row("2024-01-26", "2024-03-01", 105.0, 1.9, 2.1, 0.32),
            ]
        )
        res = op.long_call_diagonal(
            df,
            front_dte_min=20,
            front_dte_max=40,
            back_dte_min=45,
            back_dte_max=70,
            exit_dte=7,
            exit_dte_tolerance=2,
            leg1_delta=DELTA_50,
            leg2_delta=DELTA_30,
            raw=True,
        )
        assert len(res) == 1
        assert res["exit_date"].iloc[0] == pd.Timestamp("2024-01-26")
        assert np.isfinite(res["pct_change"].iloc[0])

    def test_calendar_with_only_invalid_exit_quotes_returns_empty(self):
        """When all candidate exit rows have missing quotes, result is empty."""
        df = _make_chain(
            self._base_calendar_entries()
            + [
                _row("2024-01-25", "2024-02-01", 100.0, np.nan, np.nan, 0.60),
                _row("2024-01-25", "2024-03-01", 100.0, 4.5, 4.7, 0.55),
            ]
        )
        res = op.long_call_calendar(
            df,
            front_dte_min=20,
            front_dte_max=40,
            back_dte_min=45,
            back_dte_max=70,
            exit_dte=7,
            exit_dte_tolerance=0,
            leg1_delta=DELTA_50,
            raw=True,
        )
        assert res.empty
