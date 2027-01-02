"""Unit and regression tests for EODHDProvider windowing and error propagation."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

pytest.importorskip("requests", reason="data extras not installed")
pytest.importorskip("pyarrow", reason="data extras not installed")

from optopsy.data.providers.cache import ParquetCache
from optopsy.data.providers.eodhd import EODHDProvider


def _make_provider(tmp_path) -> EODHDProvider:
    provider = EODHDProvider.__new__(EODHDProvider)
    provider._cache = ParquetCache(cache_dir=tmp_path)
    provider._last_request_time = 0.0
    provider._request_count = 0
    provider._session = MagicMock()
    return provider


def _mock_response(status_code: int, json_data: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = {}
    resp.json.return_value = json_data or {"meta": {"fields": []}, "data": []}
    return resp


class TestQuarterWindows:
    def test_same_day_equal_timestamps_returns_single_window(self):
        dt = datetime(2024, 1, 2)
        assert EODHDProvider._quarter_windows(dt, dt) == [("2024-01-02", "2024-01-02")]

    def test_same_day_start_after_end_timeOfDay_returns_single_window(self):
        start = datetime(2024, 1, 2, 15, 30)
        end = datetime(2024, 1, 2, 9, 0)
        assert EODHDProvider._quarter_windows(start, end) == [
            ("2024-01-02", "2024-01-02")
        ]

    def test_multi_month_range_is_contiguous_and_newest_first(self):
        start = datetime(2024, 1, 1)
        end = datetime(2024, 3, 5)
        windows = EODHDProvider._quarter_windows(start, end)
        assert windows == [
            ("2024-02-04", "2024-03-05"),
            ("2024-01-04", "2024-02-03"),
            ("2024-01-01", "2024-01-03"),
        ]

    def test_start_date_after_end_date_returns_empty(self):
        assert (
            EODHDProvider._quarter_windows(datetime(2024, 1, 5), datetime(2024, 1, 2))
            == []
        )


class TestEODHDErrorPropagation:
    @pytest.mark.parametrize(
        "status_code,expected_fragment,expected_calls",
        [
            (401, "EODHD API key is invalid or expired", 1),
            (403, "EODHD API access denied", 1),
            (429, "EODHD rate limit exceeded", 2),
            (500, "EODHD server error (500)", 2),
        ],
    )
    def test_download_aborts_immediately_and_reports_api_error(
        self, tmp_path, monkeypatch, status_code, expected_fragment, expected_calls
    ):
        monkeypatch.setenv("EODHD_API_KEY", "test-key")
        provider = _make_provider(tmp_path)
        provider._throttled_get = MagicMock(return_value=_mock_response(status_code))

        summary, df = provider._download_all_options("SPY")

        assert df is None
        assert "Download failed for SPY:" in summary
        assert expected_fragment in summary
        assert "No options data found" not in summary
        # Auth errors abort before trying put options; rate/server errors stop after
        # one attempt per option type instead of looping through all remaining windows.
        assert provider._throttled_get.call_count == expected_calls

    def test_partial_download_error_preserves_cache_and_emits_warning(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("EODHD_API_KEY", "test-key")
        provider = _make_provider(tmp_path)

        ok_payload = {
            "meta": {
                "fields": [
                    "underlying_symbol",
                    "type",
                    "exp_date",
                    "expiration_type",
                    "tradetime",
                    "strike",
                    "bid",
                    "ask",
                    "delta",
                ]
            },
            "data": [
                [
                    "SPY",
                    "call",
                    "2024-03-15",
                    "monthly",
                    "2024-01-10",
                    100.0,
                    4.9,
                    5.1,
                    0.5,
                ]
            ],
        }
        responses = [
            _mock_response(200, ok_payload),  # call window 1 succeeds
            _mock_response(429),  # call window 2 hits rate limit
            _mock_response(200, ok_payload),  # put window 1 succeeds
            _mock_response(429),  # put window 2 hits rate limit
        ]
        provider._throttled_get = MagicMock(side_effect=responses)

        with patch(
            "optopsy.data.providers.eodhd.EODHDProvider._quarter_windows",
            return_value=[
                ("2024-02-01", "2024-03-01"),
                ("2024-01-01", "2024-01-31"),
            ],
        ):
            summary, df = provider._download_all_options("SPY")

        assert df is None
        assert "WARNING: partial errors occurred" in summary
        assert "EODHD rate limit exceeded" in summary
        cached = provider._cache.read("options", "SPY")
        assert cached is not None
        assert len(cached) == 1

    def test_fetch_all_for_type_does_not_report_100_percent_on_error(self, tmp_path):
        provider = _make_provider(tmp_path)
        provider._throttled_get = MagicMock(return_value=_mock_response(429))
        progress_calls: list[tuple] = []

        with (
            patch(
                "optopsy.data.providers.eodhd.datetime",
                wraps=datetime,
            ) as mock_dt,
            patch(
                "optopsy.data.providers.eodhd.EODHDProvider._quarter_windows",
                return_value=[
                    ("2024-02-01", "2024-03-01"),
                    ("2024-01-01", "2024-01-31"),
                ],
            ),
        ):
            mock_dt.now.return_value = datetime(2024, 3, 1, 12, 0)
            rows, error = provider._fetch_all_for_type(
                "test-key",
                "SPY",
                "call",
                on_progress=lambda *args: progress_calls.append(args),
            )

        assert rows == 0
        assert error == "EODHD rate limit exceeded. Try again later."
        assert provider._throttled_get.call_count == 1
        assert progress_calls == []

    def test_fetch_all_for_type_fetches_single_day_resume_at_midnight(self, tmp_path):
        """Resuming on the same calendar day as mocked midnight now() must still fetch."""
        provider = _make_provider(tmp_path)
        provider._throttled_get = MagicMock(return_value=_mock_response(200))

        with patch("optopsy.data.providers.eodhd.datetime", wraps=datetime) as mock_dt:
            mock_dt.now.return_value = datetime(2024, 3, 1, 0, 0)
            rows, error = provider._fetch_all_for_type(
                "test-key", "SPY", "call", resume_from="2024-03-01"
            )

        assert rows == 0
        assert error is None
        assert provider._throttled_get.call_count == 1

    def test_recursive_subdivision_propagates_subwindow_error(self, tmp_path):
        """An API error during recursive window subdivision aborts remaining sub-windows."""
        provider = _make_provider(tmp_path)
        responses = [
            # Initial 10-day window hits 422 offset cap
            _mock_response(422),
            # First subdivided half fails with 429
            _mock_response(429),
            # Second half must never be requested
            _mock_response(200),
        ]
        provider._throttled_get = MagicMock(side_effect=responses)

        rows, error = provider._fetch_window_recursive(
            "test-key", "SPY", "call", "2024-01-01", "2024-01-11", 0
        )

        assert rows == 0
        assert error == "EODHD rate limit exceeded. Try again later."
        assert provider._throttled_get.call_count == 2


class TestEODHDPaginationSuccess:
    def test_paginate_window_compact_mode_saves_rows(self, tmp_path):
        provider = _make_provider(tmp_path)
        payload = {
            "meta": {
                "fields": [
                    "underlying_symbol",
                    "type",
                    "exp_date",
                    "tradetime",
                    "strike",
                    "bid",
                    "ask",
                ]
            },
            "data": [["SPY", "call", "2024-03-15", "2024-01-10", 100.0, 4.9, 5.1]],
            "links": {},
        }
        provider._throttled_get = MagicMock(return_value=_mock_response(200, payload))

        rows, error = provider._fetch_all_for_type(
            "test-key",
            "SPY",
            "call",
            resume_from="2024-01-10",
        )

        assert error is None
        assert rows >= 1
        cached = provider._cache.read("options", "SPY")
        assert isinstance(cached, pd.DataFrame)
        assert len(cached) >= 1
