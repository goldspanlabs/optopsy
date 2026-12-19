import pandas as pd
import pytest

import optopsy as op


def test_strategy_premium_pnl_uses_signed_strategy_legs():
    legs = (op.TradeLeg("BUY", quantity=1, entry_premium=50, exit_premium=75),)
    net_entry, net_exit, pnl = op.calculate_strategy_premium_pnl(legs)
    assert net_entry == 50
    assert net_exit == 75
    assert pnl == 25

    spread = (
        op.TradeLeg("BUY", quantity=1, entry_premium=70, exit_premium=90),
        op.TradeLeg("SELL", quantity=1, entry_premium=20, exit_premium=15),
    )
    net_entry, net_exit, pnl = op.calculate_strategy_premium_pnl(spread)
    assert net_entry == 50
    assert net_exit == 75
    assert pnl == 25


def test_build_strategy_plan_keeps_target_at_basket_level():
    legs = (op.TradeLeg("BUY", quantity=1, entry_premium=50, exit_premium=75),)
    plan = op.build_strategy_trade_plan(
        strategy_name="long_call",
        legs=legs,
        basket_lots=2,
        exchange_quantity=100,
        point_value=1.0,
    )
    assert plan.target_premium_points == 25
    assert plan.net_premium_pnl == 25
    assert plan.rupee_pnl == 2500
    assert plan.target_feasible


def test_build_strategy_plan_rejects_impossible_target():
    legs = (
        op.TradeLeg("SELL", quantity=1, entry_premium=30, exit_premium=20),
        op.TradeLeg("BUY", quantity=1, entry_premium=10, exit_premium=15),
    )
    plan = op.build_strategy_trade_plan(
        strategy_name="credit_spread",
        legs=legs,
        maximum_profit_points=10,
    )
    assert not plan.target_feasible
    assert "TARGET_PREMIUM_POINTS_NOT_FEASIBLE" in plan.failed_gates


def test_instrument_spec_rejects_invalid_metadata():
    with pytest.raises(ValueError, match="lot_size"):
        op.InstrumentSpec(
            exchange="NFO",
            tradingsymbol="NIFTY25DEC25000CE",
            instrument_token=123,
            lot_size=0,
        )


def test_local_option_chain_provider_returns_structured_status(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "underlying_symbol": "NIFTY",
                "option_type": "CE",
                "expiration": "2026-12-24",
                "quote_date": "2026-12-01",
                "strike": 25000,
                "bid": 100,
                "ask": 101,
                "delta": 0.5,
            }
        ]
    )
    frame.to_csv(tmp_path / "NIFTY.csv", index=False)
    provider = op.CSVHistoricalOptionChainProvider(tmp_path)
    result = provider.get_option_chain(
        "NFO",
        "NIFTY",
        start="2026-12-01",
        end="2026-12-02",
    )
    assert result.status == op.ProviderStatus.VALID
    assert result.data is not None
    assert len(result.data) == 1
    assert result.data.iloc[0]["option_type"] == "call"


def test_parse_option_chain_frame_rejects_bad_quotes():
    frame = pd.DataFrame(
        [
            {
                "underlying_symbol": "NIFTY",
                "option_type": "call",
                "expiration": "2026-12-24",
                "quote_date": "2026-12-01",
                "strike": 25000,
                "bid": 102,
                "ask": 101,
                "delta": 0.5,
            }
        ]
    )
    with pytest.raises(ValueError, match="ask < bid"):
        op.parse_option_chain_frame(frame)
