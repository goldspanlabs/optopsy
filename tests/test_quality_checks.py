"""Regression tests for check_data_quality dtype and option_type consistency."""

import datetime

import pandas as pd

import optopsy as op
from optopsy.ui.tools import execute_tool


def _sample_chain() -> pd.DataFrame:
    exp = datetime.datetime(2024, 3, 15)
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-03-15"])
    rows = []
    for qd in dates:
        rows.extend(
            [
                ["SPY", "call", exp, qd, 480.0, 5.0, 5.10, 0.50],
                ["SPY", "put", exp, qd, 480.0, 4.8, 4.90, -0.50],
            ]
        )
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
    return pd.DataFrame(rows, columns=cols)


class TestCheckDataQualityOptionTypeNormalization:
    def test_short_c_p_option_types_pass_for_both_leg_strategy(self):
        """Cached/EODHD 'c'/'p' option_type values must pass check_data_quality."""
        df = _sample_chain()
        df["option_type"] = df["option_type"].map({"call": "c", "put": "p"})

        # Confirm strategies themselves accept this exact DataFrame
        trades = op.long_straddles(df, max_entry_dte=90, exit_dte=0, raw=True)
        assert len(trades) >= 1

        result = execute_tool(
            "check_data_quality",
            {"strategy_name": "long_straddles"},
            df,
        )
        assert "FAIL" not in result.llm_summary
        assert "PASS: both calls (3) and puts (3) present for long_straddles" in (
            result.llm_summary
        )

    def test_mixed_case_and_padded_option_types_pass(self):
        """Mixed-case or whitespace-padded Call/Put values must pass."""
        df = _sample_chain()
        df["option_type"] = ["Call", " Put ", "CALL", "put", " call ", "P"]

        result = execute_tool(
            "check_data_quality",
            {"strategy_name": "long_calls"},
            df,
        )
        assert "FAIL" not in result.llm_summary
        assert "PASS: required option type 'call' present (3)" in result.llm_summary

    def test_short_c_only_still_fails_strategy_requiring_puts(self):
        """Normalization must not mask genuinely missing option types."""
        df = _sample_chain()
        df = df[df["option_type"] == "call"].copy()
        df["option_type"] = "c"

        result = execute_tool(
            "check_data_quality",
            {"strategy_name": "iron_condor"},
            df,
        )
        assert "FAIL" in result.llm_summary
        assert "put" in result.llm_summary.lower()

    def test_unknown_option_type_still_fails(self):
        """Unrecognized option_type labels must still fail strategy balance checks."""
        df = _sample_chain()
        df["option_type"] = "other"

        result = execute_tool(
            "check_data_quality",
            {"strategy_name": "long_calls"},
            df,
        )
        assert "FAIL" in result.llm_summary
        assert "other" in result.llm_summary.lower()


class TestCheckDataQualityDtypeConsistency:
    def test_valid_core_dtypes_accepted_without_false_warnings(self):
        """Dtypes accepted by optopsy.checks._dtype_matches must not trigger dtype warnings."""
        df = _sample_chain()
        df["underlying_symbol"] = df["underlying_symbol"].astype("string")
        df["option_type"] = df["option_type"].astype("string")
        df["expiration"] = pd.to_datetime(df["expiration"]).astype("datetime64[s]")
        df["quote_date"] = pd.to_datetime(df["quote_date"]).astype("datetime64[ms]")
        df["strike"] = df["strike"].astype("float32")
        df["bid"] = pd.Series(df["bid"].to_numpy(), dtype="Float64")
        df["ask"] = pd.Series(df["ask"].to_numpy(), dtype="Float64")
        df["delta"] = pd.Series(df["delta"].to_numpy(), dtype="Float64")

        # Confirm strategies themselves accept this exact DataFrame
        trades = op.long_calls(
            df,
            max_entry_dte=90,
            exit_dte=0,
            leg1_delta={"target": 0.50, "min": 0.10, "max": 0.90},
            raw=True,
        )
        assert len(trades) == 2

        result = execute_tool("check_data_quality", {}, df)
        assert "PASS: all 8 required columns present with correct dtypes" in (
            result.llm_summary
        )
        assert "dtype mismatches" not in result.llm_summary

    def test_invalid_dtypes_still_report_warning(self):
        """Genuinely incompatible dtypes (e.g. string strike) must still warn."""
        df = _sample_chain()
        df["strike"] = df["strike"].astype("string")

        result = execute_tool("check_data_quality", {}, df)
        assert "WARN: dtype mismatches" in result.llm_summary
        assert "strike" in result.llm_summary
