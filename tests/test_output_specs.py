"""Output projection contracts and compatibility guarantees."""

from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from optopsy.definitions import (
    CALENDAR_OUTPUT,
    SINGLE_OUTPUT,
    OutputSpec,
    single_strike_internal_cols,
)
from optopsy.output import _format_calendar_output


def test_output_spec_freezes_caller_sequences_and_projects_optional_fields():
    raw = ["entry", "exit"]
    spec = OutputSpec(raw, ["bucket"], ["commission"])
    raw.append("unexpected")
    frame = pd.DataFrame(
        {"entry": [1.0], "exit": [2.0], "commission": [0.1], "scratch": [4]}
    )
    assert spec.raw_columns == ("entry", "exit")
    assert list(spec.project_raw(frame)) == ["entry", "exit", "commission"]
    assert "scratch" in frame
    with pytest.raises(FrozenInstanceError):
        spec.raw_columns = ()


def test_optional_absence_and_empty_shape_are_declared():
    spec = OutputSpec(("entry", "exit"), ("bucket",), ("commission",))
    assert list(spec.project_raw(pd.DataFrame())) == ["entry", "exit"]
    assert list(spec.project_raw(pd.DataFrame({"entry": [1], "exit": [2]}))) == [
        "entry",
        "exit",
    ]


def test_legacy_lists_cannot_mutate_engine_contracts():
    previous = single_strike_internal_cols.copy()
    try:
        single_strike_internal_cols.append("scratch")
        assert "scratch" not in SINGLE_OUTPUT.raw_columns
    finally:
        single_strike_internal_cols[:] = previous


def test_calendar_missing_required_columns_is_a_contract_error():
    raw = pd.DataFrame({"underlying_symbol": ["SPY"]})
    with pytest.raises(
        ValueError,
        match="raw trade output is missing required columns.*expiration_leg1",
    ):
        _format_calendar_output(raw, {"raw": True}, CALENDAR_OUTPUT, same_strike=True)


def test_duplicate_output_columns_are_rejected():
    with pytest.raises(ValueError, match="Duplicate columns"):
        OutputSpec(("entry", "entry"), ())
