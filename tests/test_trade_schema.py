"""Explicit normalization contracts without changing legacy custom strategies."""

import pandas as pd
import pytest

import optopsy as op
from optopsy.trade_schema import RAW_TRADE_SCHEMAS, SIMULATION_TRADES, TradeLayout


def test_builtins_all_declare_their_layout():
    specs = op.get_strategy_specs()
    assert specs
    assert all(spec.trade_layout is not None for spec in specs)
    assert all(
        spec.trade_layout == TradeLayout.CALENDAR for spec in specs if spec.is_calendar
    )


def test_builtin_simulation_does_not_infer_layout(monkeypatch, data):
    import optopsy.simulator as simulator

    def unexpected(*args):
        raise AssertionError("declared strategies must not infer layout")

    monkeypatch.setattr(simulator, "_is_single_leg", unexpected)
    monkeypatch.setattr(simulator, "_is_calendar", unexpected)
    assert not op.simulate(data, op.long_calls).trade_log.empty


def test_explicit_layout_ignores_conflicting_extra_columns(data):
    raw = op.long_calls(data, raw=True)

    def custom(data, **kwargs):
        return raw.assign(
            total_entry_cost=-999.0,
            total_exit_proceeds=-555.0,
            expiration_leg1=raw.expiration,
        )

    result = op.simulate(
        data,
        op.StrategySpec("custom", custom, trade_layout=TradeLayout.SINGLE),
        selector="first",
    )
    expected = op.simulate(data, op.long_calls, selector="first")
    pd.testing.assert_frame_equal(result.trade_log, expected.trade_log)


def test_declared_custom_strategy_fails_at_boundary(data):
    raw = op.long_calls(data, raw=True).drop(columns="entry")
    strategy = op.StrategySpec(
        "broken", lambda data, **kwargs: raw, trade_layout=TradeLayout.SINGLE
    )
    with pytest.raises(
        ValueError, match="single-leg raw trades: missing required columns: entry"
    ):
        op.simulate(data, strategy)


def test_legacy_custom_callable_keeps_compatibility_adapter(data):
    def custom(data, **kwargs):
        return op.long_calls(data, **kwargs)

    pd.testing.assert_frame_equal(
        op.simulate(data, custom).trade_log, op.simulate(data, op.long_calls).trade_log
    )


@pytest.mark.parametrize("values", [["1.0"], [True], [1 + 2j]])
def test_raw_contract_rejects_nonnumeric_price_dtype(values):
    raw = pd.DataFrame(
        {
            "underlying_symbol": ["SPY"],
            "entry": values,
            "exit": [1.0],
            "pct_change": [0.1],
            "expiration": [pd.Timestamp("2024-02-01")],
            "dte_entry": [30],
        }
    )
    with pytest.raises(ValueError, match="entry must have a real numeric dtype"):
        RAW_TRADE_SCHEMAS[TradeLayout.SINGLE].validate(raw)


def test_raw_schema_accepts_nullable_numeric_and_extra_columns():
    raw = pd.DataFrame(
        {
            "underlying_symbol": ["SPY"],
            "entry": pd.Series([1.0], dtype="Float64"),
            "exit": [1],
            "pct_change": [float("nan")],
            "expiration": [pd.Timestamp("2024-02-01")],
            "dte_entry": [30],
            "feature": [5],
        }
    )
    RAW_TRADE_SCHEMAS[TradeLayout.SINGLE].validate(raw)


def test_schema_rejects_duplicate_column_names():
    with pytest.raises(ValueError, match="duplicate column names"):
        RAW_TRADE_SCHEMAS[TradeLayout.SINGLE].validate(
            pd.DataFrame([[1, 2]], columns=["entry", "entry"])
        )


@pytest.mark.parametrize("invalid", ["missing", "string", "reversed"])
def test_normalized_dates_have_explicit_contracts(data, invalid):
    from optopsy.simulator import _normalise_trades

    normalized = _normalise_trades(
        op.long_calls(data, raw=True), layout=TradeLayout.SINGLE
    )
    if invalid == "missing":
        normalized["entry_date"] = pd.NaT
    elif invalid == "string":
        normalized["entry_date"] = "2024-01-01"
    else:
        normalized["entry_date"] = normalized.exit_date + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="normalized simulation trades: entry_date"):
        SIMULATION_TRADES.validate(normalized)


def test_inconsistent_short_layout_is_rejected():
    with pytest.raises(ValueError, match="unsigned_short requires a single-leg"):
        op.StrategySpec(
            "invalid",
            lambda data, **kwargs: data,
            unsigned_short=True,
            trade_layout=TradeLayout.MULTI,
        )


def test_calendar_metadata_follows_declared_layout():
    spec = op.StrategySpec(
        "custom_calendar",
        lambda data, **kwargs: data,
        trade_layout=TradeLayout.CALENDAR,
    )
    assert spec.is_calendar
    with pytest.raises(ValueError, match="Calendar strategies require a calendar"):
        op.StrategySpec(
            "inconsistent",
            lambda data, **kwargs: data,
            is_calendar=True,
            trade_layout=TradeLayout.MULTI,
        )


def test_date_ordering_requires_declared_dates():
    with pytest.raises(ValueError, match="Date ordering requires pairs"):
        op.TradeSchema(
            "invalid", ("entry_date",), date_order=(("entry_date", "exit_date"),)
        )


@pytest.fixture
def candidate_trades():
    entry = pd.Timestamp("2024-01-02")
    expiration = pd.Timestamp("2024-02-01")
    return pd.DataFrame(
        {
            "underlying_symbol": ["SPY", "SPY"],
            "quote_date_entry": [entry, entry],
            "expiration": [expiration, expiration],
            "dte_entry": [30, 30],
            "option_type": ["call", "call"],
            "strike": [400.0, 405.0],
            "entry": [1.0, 4.0],
            "exit": [2.0, 5.0],
            "pct_change": [(1.0 - 0.015) / 1.0, (1.0 - 0.015) / 4.0],
            "total_commission": [1.5, 1.5],
        }
    )


@pytest.mark.parametrize("all_missing", [False, True])
@pytest.mark.parametrize("date_source", ["explicit", "derived"])
def test_missing_candidate_entry_dates_are_rejected_before_selection(
    candidate_trades, all_missing, date_source
):
    raw = candidate_trades.copy()
    rows = raw.index if all_missing else raw.index[:1]
    if date_source == "explicit":
        # Valid expiration/DTE must not hide a missing higher-priority date.
        raw.loc[rows, "quote_date_entry"] = pd.NaT
    else:
        raw = raw.drop(columns="quote_date_entry")
        raw.loc[rows, "dte_entry"] = float("nan")
    strategy = op.StrategySpec(
        "missing_dates",
        lambda data, **kwargs: raw.copy(),
        trade_layout=TradeLayout.SINGLE,
    )
    with pytest.raises(ValueError, match="resolved entry dates cannot be missing"):
        op.simulate(pd.DataFrame({"input": [1]}), strategy)


@pytest.mark.parametrize("selector", ["highest_premium", "lowest_premium"])
@pytest.mark.parametrize("layout", [TradeLayout.SINGLE, TradeLayout.MULTI])
def test_premium_selection_respects_declared_price_semantics(
    candidate_trades, selector, layout
):
    raw = candidate_trades.copy()
    if layout == TradeLayout.MULTI:
        raw = raw.rename(
            columns={"entry": "total_entry_cost", "exit": "total_exit_proceeds"}
        )
        raw["total_entry_cost"] *= -1
        raw["total_exit_proceeds"] *= -1
        raw["pct_change"] = (-1.0 - 0.015) / raw["total_entry_cost"].abs()
    extra = (
        {"total_entry_cost": [-1000.0, -0.1], "total_exit_proceeds": [5.0, 6.0]}
        if layout == TradeLayout.SINGLE
        else {"entry": [999.0, 0.01], "exit": [555.0, 0.01]}
    )

    def strategy(frame):
        return op.StrategySpec(
            "prices", lambda data, **kwargs: frame.copy(), trade_layout=layout
        )

    data = pd.DataFrame({"input": [1]})
    expected = op.simulate(data, strategy(raw), selector=selector, quantity=2)
    actual = op.simulate(
        data, strategy(raw.assign(**extra)), selector=selector, quantity=2
    )
    pd.testing.assert_frame_equal(actual.trade_log, expected.trade_log)
    expected_price = 4.0 if selector == "highest_premium" else 1.0
    assert abs(actual.trade_log.entry_cost.iloc[0]) == expected_price


def test_custom_selector_receives_correct_returns_despite_extra_prices(
    candidate_trades,
):
    def run(raw):
        def selector(candidates):
            assert candidates["pct_change"].tolist() == pytest.approx(
                [(200 - 1.5) / 200, (200 - 1.5) / 800]
            )
            return candidates.loc[candidates["pct_change"].idxmax()]

        strategy = op.StrategySpec(
            "prices", lambda data, **kwargs: raw.copy(), trade_layout=TradeLayout.SINGLE
        )
        return op.simulate(
            pd.DataFrame({"input": [1]}), strategy, selector=selector, quantity=2
        )

    expected = run(candidate_trades)
    actual = run(candidate_trades.assign(total_entry_cost=[-1000.0, -0.1]))
    pd.testing.assert_frame_equal(actual.trade_log, expected.trade_log)


@pytest.mark.parametrize("selected", [0, 1])
def test_nullable_prices_and_guarded_returns_simulate_end_to_end(
    candidate_trades, selected
):
    numeric = ("entry", "exit", "pct_change", "total_commission")
    nullable = candidate_trades.astype({column: "Float64" for column in numeric})
    nullable.loc[1, "pct_change"] = pd.NA
    ordinary = nullable.astype({column: "float64" for column in numeric})

    def run(raw):
        def selector(candidates):
            assert pd.api.types.is_numeric_dtype(candidates["pct_change"].dtype)
            assert pd.isna(candidates["pct_change"].iloc[1])
            return candidates.iloc[selected]

        strategy = op.StrategySpec(
            "nullable",
            lambda data, **kwargs: raw.copy(),
            trade_layout=TradeLayout.SINGLE,
        )
        return op.simulate(
            pd.DataFrame({"input": [1]}), strategy, quantity=2, selector=selector
        )

    expected = run(ordinary)
    actual = run(nullable)
    pd.testing.assert_frame_equal(
        actual.trade_log, expected.trade_log, check_dtype=False
    )
    assert actual.trade_log.commission.iloc[0] == pytest.approx(1.5)
    assert actual.trade_log.realized_pnl.iloc[0] == pytest.approx(198.5)
    if selected == 1:
        assert pd.isna(actual.trade_log["pct_change"].iloc[0])
    else:
        assert actual.trade_log["pct_change"].iloc[0] == pytest.approx(198.5 / 200)


@pytest.mark.parametrize("missing_fee", [False, True])
def test_nullable_guarded_return_survives_builtin_selection(
    candidate_trades, missing_fee
):
    numeric = ("entry", "exit", "pct_change", "total_commission")
    raw = candidate_trades.astype({column: "Float64" for column in numeric})
    raw.loc[0, "pct_change"] = pd.NA
    if missing_fee:
        raw.loc[0, "total_commission"] = pd.NA
    strategy = op.StrategySpec(
        "nullable", lambda data, **kwargs: raw.copy(), trade_layout=TradeLayout.SINGLE
    )
    result = op.simulate(
        pd.DataFrame({"input": [1]}), strategy, quantity=2, selector="first"
    )
    assert len(result.trade_log) == 1
    assert pd.isna(result.trade_log["pct_change"].iloc[0])
    fee = 0 if missing_fee else 1.5
    assert result.trade_log.commission.iloc[0] == pytest.approx(fee)
    assert result.trade_log.realized_pnl.iloc[0] == pytest.approx(200 - fee)


@pytest.mark.parametrize("declared", [False, True])
def test_no_commission_custom_selector_preserves_guarded_nullable_return(
    candidate_trades, declared
):
    raw = candidate_trades.drop(columns="total_commission").astype(
        {"entry": "Float64", "exit": "Float64", "pct_change": "Float64"}
    )
    raw.loc[0, "pct_change"] = pd.NA

    def strategy(data, **kwargs):
        return raw.copy()

    if declared:
        strategy = op.StrategySpec(
            "nullable_no_fee", strategy, trade_layout=TradeLayout.SINGLE
        )
    result = op.simulate(
        pd.DataFrame({"input": [1]}),
        strategy,
        quantity=2,
        selector=lambda candidates: candidates.iloc[0],
    )
    assert len(result.trade_log) == 1
    assert pd.isna(result.trade_log["pct_change"].iloc[0])
    assert result.trade_log.commission.iloc[0] == 0
    assert result.trade_log.realized_pnl.iloc[0] == pytest.approx(200)
