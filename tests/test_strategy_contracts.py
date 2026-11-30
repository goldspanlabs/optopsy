"""Regression coverage for strategy wrappers and shared strike requirements."""

from functools import partial

import pandas as pd
import pytest

import optopsy as op
from optopsy.types import Commission


def _options():
    expiration = pd.Timestamp("2024-02-01")
    return pd.DataFrame(
        [
            [
                "SPY",
                "put",
                expiration,
                pd.Timestamp("2024-01-02"),
                480.0,
                5.0,
                5.1,
                -0.3,
            ],
            ["SPY", "put", expiration, expiration, 480.0, 1.0, 1.1, -0.3],
        ],
        columns=[
            "underlying_symbol",
            "option_type",
            "expiration",
            "quote_date",
            "strike",
            "bid",
            "ask",
            "delta",
        ],
    )


@pytest.mark.parametrize("spec_outside", [True, False])
@pytest.mark.parametrize(
    "override", ["bound", "partial", "partial_none", "explicit", "none"]
)
def test_wrapped_partial_commission_scales_with_quantity(spec_outside, override):
    commission = Commission(per_contract=0.65, base_fee=1.0)
    if spec_outside:
        strategy = op.StrategySpec(
            "custom_short",
            partial(op.short_puts, commission=commission),
            unsigned_short=True,
        )
    else:
        strategy = partial(
            op.StrategySpec("custom_short", op.short_puts, unsigned_short=True),
            commission=commission,
        )
    kwargs = {}
    expected_commission = commission
    expected_fee = 5.90
    if override == "partial":
        strategy = partial(strategy, commission=0.40)
        expected_commission, expected_fee = 0.40, 2.40
    elif override == "partial_none":
        strategy = partial(strategy, commission=None)
        expected_commission, expected_fee = None, 0.0
    elif override == "explicit":
        kwargs["commission"] = 0.20
        expected_commission, expected_fee = 0.20, 1.20
    elif override == "none":
        kwargs["commission"] = None
        expected_commission, expected_fee = None, 0.0

    data = _options()
    actual = op.simulate(data, strategy, quantity=3, **kwargs)
    expected = op.simulate(
        data, op.short_puts, quantity=3, commission=expected_commission
    )
    assert len(actual.trade_log) == 1
    assert actual.trade_log.commission.iloc[0] == pytest.approx(expected_fee)
    pd.testing.assert_frame_equal(actual.trade_log, expected.trade_log)


@pytest.mark.parametrize(
    ("strategy_name", "strikes"),
    [("protective_put", [480.0]), ("collar", [480.0, 485.0])],
)
def test_valid_strike_counts_do_not_trigger_quality_warnings(strategy_name, strikes):
    pytest.importorskip("pyarrow", reason="UI extras not installed")
    from optopsy.ui.tools import execute_tool

    frames = []
    for strike in strikes:
        puts = _options().assign(strike=strike)
        frames.extend([puts, puts.assign(option_type="call", delta=0.3)])
    result = execute_tool(
        "check_data_quality",
        {"strategy_name": strategy_name},
        pd.concat(frames, ignore_index=True),
    )
    assert not any(
        "WARN" in line and "distinct strikes" in line
        for line in result.llm_summary.splitlines()
    )
