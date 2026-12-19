from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Event

import pandas as pd
import pytest
from fastapi import HTTPException

from optopsy.broker.kite import KiteOrderError
from optopsy.live_repository import LiveExecutionRepository
from optopsy.live_server import (
    KiteBasketMarginRequest,
    KiteExchangeRequest,
    KiteGTTRequest,
    KiteMarginOrder,
    LiveExecuteRequest,
    LiveExecutionControlRequest,
    LiveKillSwitchRequest,
    LiveLegRequest,
    LivePreviewRequest,
    OptopsySimulationRequest,
    _option_metrics,
    create_app,
)


class FakeBroker:
    def is_token_expired(self):
        return False

    def login_url(self):
        return "https://kite.trade/connect/login?api_key=test"

    def exchange_request_token(self, request_token):
        return "access-token"

    def profile(self):
        return {"user_id": "TEST"}

    def require_session(self):
        return True

    def instruments(self, exchange):
        return [
            {
                "exchange": exchange,
                "name": "NIFTY",
                "tradingsymbol": "NIFTY25DEC25000CE",
                "instrument_token": 123,
                "expiry": "2026-12-24",
                "strike": 25000,
                "instrument_type": "CE",
                "freeze_qty": 1200,
                "lot_size": 75,
                "tick_size": 0.05,
            }
        ]

    def quote(self, exchange, tradingsymbol):
        return type(
            "Quote",
            (),
            {
                "exchange": exchange,
                "tradingsymbol": tradingsymbol,
                "last_price": 75.0,
                "bid": 74.5,
                "ask": 75.5,
                "timestamp": None,
            },
        )()

    def quote_many(self, exchange_symbols):
        return {
            symbol: {
                "last_price": 75.0,
                "volume": 120,
                "oi": 450,
                "depth": {"buy": [{"price": 74.5}], "sell": [{"price": 75.5}]},
            }
            for symbol in exchange_symbols
        }

    def refresh_instruments(self, exchange):
        return self.instruments(exchange)

    def instrument_snapshot(self, exchange):
        rows = self.instruments(exchange)
        return {
            "status": "valid",
            "exchange": exchange,
            "count": len(rows),
            "snapshot_hash": "test-snapshot",
            "captured_at": "2026-12-19T00:00:00+00:00",
        }

    def resolve_instrument(
        self,
        exchange,
        *,
        tradingsymbol=None,
        instrument_token=None,
        expiry=None,
        strike=None,
        option_type=None,
    ):
        matches = self.instruments(exchange)
        if tradingsymbol:
            matches = [
                row
                for row in matches
                if str(row["tradingsymbol"]).upper() == tradingsymbol.upper()
            ]
        if len(matches) != 1:
            raise ValueError("instrument resolution did not match exactly one contract")
        return matches[0]

    def ltp(self, exchange_symbols):
        return {symbol: {"last_price": 75.0} for symbol in exchange_symbols}

    def ohlc(self, exchange_symbols):
        return {symbol: {"close": 75.0} for symbol in exchange_symbols}

    def trigger_range(self, transaction_type, exchange_symbols):
        return {symbol: {"lower": 74.0, "upper": 76.0} for symbol in exchange_symbols}

    def historical(
        self,
        instrument_token,
        *,
        start,
        end,
        interval="day",
        continuous=False,
        oi=False,
    ):
        return [{"date": start, "close": 75.0, "volume": 100}]

    def order_history(self, order_id):
        return [{"order_id": order_id, "status": "COMPLETE"}]

    def order_trades(self, order_id):
        return [{"order_id": order_id, "trade_id": "TRADE-1"}]

    def auction_instruments(self):
        return [{"tradingsymbol": "AUCTION-1"}]

    def convert_position(self, **kwargs):
        return {"status": "ok"}

    def invalidate_access_token(self):
        return {"status": "ok"}

    def gtts(self):
        return [{"id": 123, "status": "active"}]

    def gtt(self, trigger_id):
        return {"id": trigger_id, "status": "active"}

    def place_gtt(self, **kwargs):
        return {"trigger_id": 123}

    def modify_gtt(self, **kwargs):
        return {"trigger_id": kwargs["trigger_id"]}

    def delete_gtt(self, trigger_id):
        return {"trigger_id": trigger_id}

    def virtual_contract_note(self, orders):
        return {"charges": 10.0, "orders": orders}

    def order_margins(self, orders, basket=False, consider_positions=True, mode=None):
        return {"required": 1000.0, "basket": basket}

    def ticker_status(self):
        return {
            "connected": False,
            "subscribed_tokens": [],
            "tick_count": 0,
            "last_error": "test disconnected",
        }

    def ticker_ticks(self):
        return {}

    def place_order(self, request):
        return "ORDER-1"

    def cancel_order(self, order_id):
        return order_id

    def orders(self):
        return []

    def positions(self):
        return {"day": [], "net": []}

    def holdings(self):
        return []

    def margins(self):
        return {"equity": {"available": {"cash": 100000}}}

    def trades(self):
        return []


def test_option_metrics_calculate_iv_and_greeks_for_both_sides():
    now = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
    common = {
        "spot": 25950.0,
        "strike": 26000.0,
        "expiry": "2026-12-24",
        "premium": 125.0,
        "now": now,
    }

    call = _option_metrics(**common, option_type="CE")
    put = _option_metrics(**common, option_type="PE")

    assert set(call) == {"implied_volatility", "delta", "gamma", "theta", "vega"}
    assert 0.0 < call["implied_volatility"] < 2.0
    assert 0.0 < call["delta"] < 1.0
    assert -1.0 < put["delta"] < 0.0
    assert call["gamma"] > 0.0
    assert put["gamma"] > 0.0
    assert call["vega"] > 0.0
    assert call["theta"] < 0.0


def test_option_metrics_uses_call_put_parity_for_deep_itm_put():
    now = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)

    put = _option_metrics(
        spot=25728.0,
        strike=27100.0,
        expiry="2026-12-22",
        option_type="PE",
        premium=1300.0,
        counterpart_premium=0.85,
        now=now,
    )

    assert 0.0 < put["implied_volatility"] < 2.0
    assert -1.0 < put["delta"] < 0.0
    assert put["gamma"] > 0.0
    assert put["vega"] > 0.0


def test_live_server_health_and_preview():
    app = create_app(FakeBroker())
    health = next(route.endpoint for route in app.routes if route.path == "/health")
    assert health()["paper_trading"] is False

    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    intent = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_call",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                )
            ],
            idempotency_key="preview-1",
        )
    )
    assert intent["status"] == "VALIDATED"
    assert intent["broker"]["submitted"] == 0
    assert len(intent["preview_hash"]) == 64
    assert intent["risk"]["greeks_status"] == "unavailable"
    assert "STALE_QUOTE" in intent["risk"]["failed_gates"]
    assert "BASKET_GREEKS_UNAVAILABLE" not in intent["risk"]["failed_gates"]


def test_live_preview_requires_sl_trigger_and_limit_prices():
    app = create_app(FakeBroker())
    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )

    with pytest.raises(HTTPException) as exc_info:
        preview_endpoint(
            LivePreviewRequest(
                exchange="NFO",
                underlying="NIFTY",
                strategy="TAFM_OPTION_STRATEGY",
                legs=[
                    LiveLegRequest(
                        exchange="NFO",
                        tradingsymbol="NIFTY25DEC25000CE",
                        side="SELL",
                        lots=1,
                        order_type="SL",
                        limit_price=70.0,
                    )
                ],
                idempotency_key="preview-sl-missing-trigger",
            )
        )

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail["code"] == "TRIGGER_PRICE_REQUIRED"

    with pytest.raises(HTTPException) as exc_info:
        preview_endpoint(
            LivePreviewRequest(
                exchange="NFO",
                underlying="NIFTY",
                strategy="TAFM_OPTION_STRATEGY",
                legs=[
                    LiveLegRequest(
                        exchange="NFO",
                        tradingsymbol="NIFTY25DEC25000CE",
                        side="SELL",
                        lots=1,
                        order_type="SL",
                        trigger_price=72.0,
                    )
                ],
                idempotency_key="preview-sl-missing-limit",
            )
        )

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail["code"] == "LIMIT_PRICE_REQUIRED"


@pytest.mark.parametrize(
    ("side", "exit_values"),
    [
        ("BUY", {"stop_loss": -80.0}),
        ("SELL", {"take_profit": 80.0}),
    ],
)
def test_live_preview_rejects_non_positive_exit_prices(side, exit_values):
    app = create_app(FakeBroker())
    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )

    with pytest.raises(HTTPException) as exc_info:
        preview_endpoint(
            LivePreviewRequest(
                exchange="NFO",
                underlying="NIFTY",
                strategy="TAFM_OPTION_STRATEGY",
                legs=[
                    LiveLegRequest(
                        exchange="NFO",
                        tradingsymbol="NIFTY25DEC25000CE",
                        side=side,
                        lots=1,
                        **exit_values,
                    )
                ],
                idempotency_key=f"invalid-exit-{side}",
            )
        )

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail["code"] == "LIVE_EXIT_PRICE_INVALID"


def test_kite_exchange_request_accepts_callback_url():
    payload = KiteExchangeRequest(
        callback_url="http://127.0.0.1:5173/login?status=success&request_token=abc123",
    )
    assert payload.request_token is None
    assert payload.callback_url.endswith("request_token=abc123")


def test_auth_status_reports_credentials_and_login_url(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(FakeBroker())
    endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/auth/status"
    )

    status = endpoint()

    assert status["authenticated"] is True
    assert status["has_credentials"] is True
    assert status["requires_credentials"] is False
    assert status["requires_login"] is False


def test_auth_status_requires_credentials_when_missing(monkeypatch):
    monkeypatch.delenv("KITE_API_KEY", raising=False)
    monkeypatch.delenv("KITE_API_SECRET", raising=False)
    app = create_app(FakeBroker())
    endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/auth/status"
    )

    status = endpoint()

    assert status["authenticated"] is False
    assert status["has_credentials"] is False
    assert status["requires_credentials"] is True
    assert status["login_url"] is None


def test_kite_exchange_accepts_callback_url(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(FakeBroker())
    endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/auth/exchange"
    )

    result = endpoint(
        KiteExchangeRequest(
            callback_url="https://127.0.0.1:7049/?status=success&request_token=abc123",
        )
    )

    assert result["authenticated"] is True


def test_symbol_and_portfolio_routes(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(FakeBroker())

    symbols_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/symbols"
    )
    result = symbols_endpoint(search="", exchange="NFO", instrument="OPTIONS")
    assert result["symbols"][0]["symbol"] == "NIFTY"

    portfolio_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/portfolio"
    )
    portfolio = portfolio_endpoint()
    assert portfolio["paper_trading"] is False
    assert portfolio["positions"] == {"day": [], "net": []}


def test_options_chain_merges_live_quote_fields(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(FakeBroker())
    endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/options-chain"
    )

    chain = endpoint(
        exchange="NFO",
        underlying="NIFTY",
        expiry="2026-12-24",
        limit=100,
    )

    contract = chain["contracts"][0]
    assert contract["last_price"] == 75.0
    assert contract["volume"] == 120
    assert contract["oi"] == 450


def test_options_chain_calculates_previous_session_oi_change(monkeypatch):
    class OiBroker(FakeBroker):
        def historical(
            self,
            instrument_token,
            *,
            start,
            end,
            interval="day",
            continuous=False,
            oi=False,
        ):
            return [
                {
                    "date": datetime(2026, 12, 18, tzinfo=timezone.utc),
                    "oi": 400,
                }
            ]

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(OiBroker())
    endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/options-chain"
    )

    chain = endpoint(
        exchange="NFO",
        underlying="NIFTY",
        expiry="2026-12-24",
        limit=100,
        strike_range=10,
    )

    contract = chain["contracts"][0]
    assert contract["oi_baseline"] == 400
    assert contract["oi_change"] == 50
    assert contract["oi_change_percentage"] == 12.5
    assert contract["oi_change_status"] == "available"


def test_options_chain_strike_range_limits_contracts_before_quotes(monkeypatch):
    class RangeBroker(FakeBroker):
        quoted_symbols = []

        def instruments(self, exchange):
            return [
                {
                    "exchange": exchange,
                    "name": "NIFTY",
                    "tradingsymbol": f"NIFTY25DEC{strike}{option_type}",
                    "instrument_token": index,
                    "expiry": "2026-12-24",
                    "strike": strike,
                    "instrument_type": option_type,
                }
                for index, (strike, option_type) in enumerate(
                    [
                        (24700, "CE"),
                        (24700, "PE"),
                        (24750, "CE"),
                        (24750, "PE"),
                        (24800, "CE"),
                        (24800, "PE"),
                        (24850, "CE"),
                        (24850, "PE"),
                        (24900, "CE"),
                        (24900, "PE"),
                        (24950, "CE"),
                        (24950, "PE"),
                        (25000, "CE"),
                        (25000, "PE"),
                        (25050, "CE"),
                        (25050, "PE"),
                        (25100, "CE"),
                        (25100, "PE"),
                        (25150, "CE"),
                        (25150, "PE"),
                        (25200, "CE"),
                        (25200, "PE"),
                        (25250, "CE"),
                        (25250, "PE"),
                        (25300, "CE"),
                        (25300, "PE"),
                    ],
                    start=1,
                )
            ]

        def ltp(self, exchange_symbols):
            return {
                symbol: {"last_price": 25000.0 if symbol.endswith("NIFTY 50") else 75.0}
                for symbol in exchange_symbols
            }

        def quote_many(self, exchange_symbols):
            type(self).quoted_symbols = list(exchange_symbols)
            return super().quote_many(exchange_symbols)

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(RangeBroker())
    endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/options-chain"
    )

    chain = endpoint(
        exchange="NFO",
        underlying="NIFTY",
        expiry="2026-12-24",
        limit=100,
        strike_range=5,
    )

    assert {item["strike"] for item in chain["contracts"]} == {
        24750,
        24800,
        24850,
        24900,
        24950,
        25000,
        25050,
        25100,
        25150,
        25200,
        25250,
    }
    assert len(chain["contracts"]) == 22
    assert all(
        "24700" not in symbol and "25300" not in symbol
        for symbol in RangeBroker.quoted_symbols
    )


def test_options_chain_rejects_invalid_strike_range(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(FakeBroker())
    endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/options-chain"
    )

    with pytest.raises(HTTPException) as exc_info:
        endpoint(
            exchange="NFO",
            underlying="NIFTY",
            expiry="2026-12-24",
            limit=100,
            strike_range=7,
        )

    assert exc_info.value.status_code == 422


def test_options_chain_resets_expiry_for_selected_underlying(monkeypatch):
    class MultiUnderlyingBroker(FakeBroker):
        def instruments(self, exchange):
            return [
                {
                    "exchange": exchange,
                    "name": "NIFTY",
                    "tradingsymbol": "NIFTY25DEC25000CE",
                    "instrument_token": 123,
                    "expiry": "2026-12-24",
                    "strike": 25000,
                    "instrument_type": "CE",
                },
                {
                    "exchange": exchange,
                    "name": "BANKNIFTY",
                    "tradingsymbol": "BANKNIFTY26JAN52000CE",
                    "instrument_token": 456,
                    "expiry": "2027-01-28",
                    "strike": 52000,
                    "instrument_type": "CE",
                },
            ]

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(MultiUnderlyingBroker())
    endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/options-chain"
    )

    chain = endpoint(
        exchange="NFO",
        underlying="banknifty",
        expiry="2026-12-24",
        limit=100,
    )

    assert chain["underlying"] == "BANKNIFTY"
    assert chain["expiry"] == "2027-01-28"
    assert chain["expiries"] == ["2027-01-28"]
    assert [item["tradingsymbol"] for item in chain["contracts"]] == [
        "BANKNIFTY26JAN52000CE"
    ]


def test_g0_gates_and_kill_switch(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "true")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    app = create_app(FakeBroker())

    gates = next(
        route.endpoint for route in app.routes if route.path == "/api/live/gates"
    )
    result = gates()
    assert result["gate"] == "G0"
    assert result["release_blocked"] is True
    assert result["kill_switch_enabled"] is True

    kill_switch = next(
        route.endpoint for route in app.routes if route.path == "/api/live/kill-switch"
    )
    changed = kill_switch(LiveKillSwitchRequest(enabled=True, reason="Operator test"))
    assert changed["enabled"] is True
    assert changed["reason"] == "Operator test"


def test_g0_execution_control_requires_kill_switch_release(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "true")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    app = create_app(FakeBroker())

    execution_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/execution-control"
    )
    try:
        execution_endpoint(
            LiveExecutionControlRequest(
                enabled=True,
                reason="Operator release",
            )
        )
    except HTTPException as exc:
        assert exc.status_code == 423
        assert exc.detail["code"] == "LIVE_KILL_SWITCH_ACTIVE"
    else:
        raise AssertionError(
            "Execution should remain blocked while the kill switch is active"
        )


def test_g0_release_then_execution_control(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "true")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    app = create_app(FakeBroker())

    kill_switch_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/kill-switch"
    )
    release = kill_switch_endpoint(
        LiveKillSwitchRequest(
            enabled=False,
            reason="Operator released the live kill switch.",
        )
    )
    assert release["enabled"] is False

    execution_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/execution-control"
    )
    enabled = execution_endpoint(
        LiveExecutionControlRequest(
            enabled=True,
            reason="Operator enabled live execution.",
        )
    )
    assert enabled["execution_enabled"] is True
    assert enabled["kill_switch_enabled"] is False
    assert enabled["release_blocked"] is False


def test_kite_logout_route(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(FakeBroker())
    endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/auth/logout"
    )
    result = endpoint()
    assert result["authenticated"] is False


def test_g1_resolution_historical_and_market_routes(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(FakeBroker())

    resolve_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/instruments/{exchange}/resolve"
    )
    resolved = resolve_endpoint(
        exchange="NFO",
        tradingsymbol="NIFTY25DEC25000CE",
        instrument_token=123,
        expiry="2026-12-24",
        strike=25000,
        option_type="CE",
    )
    assert resolved["instrument"]["lot_size"] == 75

    ltp_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/quote-ltp"
    )
    assert ltp_endpoint("NFO:NIFTY25DEC25000CE")["ltp"]

    history_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/orders/{order_id}/history"
    )
    assert history_endpoint("ORDER-1")["history"][0]["status"] == "COMPLETE"

    historical_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/historical/{instrument_token}"
    )
    candles = historical_endpoint(
        instrument_token=123,
        start=datetime(2026, 12, 1, tzinfo=timezone.utc),
        end=datetime(2026, 12, 2, tzinfo=timezone.utc),
        interval="day",
        continuous=False,
        oi=True,
    )
    assert candles["candles"][0]["close"] == 75.0


def test_g1_status_and_master_snapshot(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(FakeBroker())

    status_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/g1/status"
    )
    status = status_endpoint()
    assert status["gate"] == "G1"
    assert set(status["segments"]) == {"NSE", "BSE", "NFO", "BFO", "MCX", "CDS"}
    assert status["segments"]["NFO"]["status"] == "valid"

    master_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/g1/instrument-master/{exchange}"
    )
    master = master_endpoint(exchange="NFO", refresh=False)
    assert master["options"] is True
    assert master["snapshot_hash"] == "test-snapshot"


def test_g0_gtt_and_margin_routes(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "true")
    app = create_app(FakeBroker())

    gtt_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/gtt" and "POST" in route.methods
    )
    gtt_request = KiteGTTRequest(
        trigger_type="single",
        tradingsymbol="NIFTY25DEC25000CE",
        exchange="NFO",
        trigger_values=[70.0],
        last_price=75.0,
        orders=[
            {
                "transaction_type": "SELL",
                "quantity": 75,
                "order_type": "LIMIT",
                "product": "NRML",
                "price": 70.0,
            }
        ],
    )
    try:
        gtt_endpoint(gtt_request)
    except HTTPException as exc:
        assert exc.status_code == 423
    else:
        raise AssertionError("GTT mutation should be blocked by the kill switch")

    basket_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/margins/basket"
    )
    basket = basket_endpoint(
        KiteBasketMarginRequest(
            orders=[
                KiteMarginOrder(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    transaction_type="BUY",
                    quantity=75,
                    product="NRML",
                    order_type="MARKET",
                )
            ]
        )
    )
    assert basket["margins"]["basket"] is True


def test_live_execute_is_blocked_by_g0(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "true")
    app = create_app(FakeBroker())

    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )

    try:
        execute_endpoint(
            LiveExecuteRequest(
                preview_id="preview-test-intent",
                idempotency_key="execute-test",
                preview_hash="0" * 64,
            )
        )
    except HTTPException as exc:
        assert exc.status_code == 423
        assert exc.detail["code"] == "LIVE_KILL_SWITCH_ACTIVE"
    else:
        raise AssertionError("Live execution should be blocked by G0")


def test_live_execute_requires_preview_idempotency_key(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    app = create_app(FakeBroker())

    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_call",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                )
            ],
            idempotency_key="preview-idempotency-test",
        )
    )

    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )
    try:
        execute_endpoint(
            LiveExecuteRequest(
                preview_id=preview["preview_id"],
                idempotency_key="different-execute-key",
                preview_hash=preview["preview_hash"],
            )
        )
    except HTTPException as exc:
        assert exc.status_code == 409
        assert exc.detail["code"] == "LIVE_IDEMPOTENCY_KEY_MISMATCH"
    else:
        raise AssertionError("A mismatched preview idempotency key must be rejected")


def test_live_execute_requires_preview_hash(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    app = create_app(FakeBroker())

    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_call",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                )
            ],
            idempotency_key="preview-hash-test",
        )
    )

    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )
    try:
        execute_endpoint(
            LiveExecuteRequest(
                preview_id=preview["preview_id"],
                idempotency_key=preview["idempotency_key"],
                preview_hash="0" * 64,
            )
        )
    except HTTPException as exc:
        assert exc.status_code == 409
        assert exc.detail["code"] == "LIVE_PREVIEW_HASH_MISMATCH"
    else:
        raise AssertionError("A mismatched preview hash must be rejected")


def test_live_execute_rejects_exit_price_invalidated_by_fresh_quote(monkeypatch):
    class MovingQuoteBroker(FakeBroker):
        def __init__(self):
            self.quote_calls = 0
            self.place_calls = 0

        def quote(self, exchange, tradingsymbol):
            self.quote_calls += 1
            price = 75.0 if self.quote_calls == 1 else 40.0
            quote = super().quote(exchange, tradingsymbol)
            quote.last_price = price
            quote.bid = price
            quote.ask = price
            quote.timestamp = datetime.now(timezone.utc)
            return quote

        def place_order(self, request):
            self.place_calls += 1
            return "ORDER-SHOULD-NOT-BE-PLACED"

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    monkeypatch.setenv("LIVE_REQUIRE_MARKET_HOURS", "false")
    broker = MovingQuoteBroker()
    repository = LiveExecutionRepository(":memory:")
    app = create_app(broker, repository)
    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_call",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                    stop_loss=-50.0,
                )
            ],
            idempotency_key="invalid-fresh-exit-price",
        )
    )
    preview["preview_hash"] = "1" * 64
    repository.save_intent(preview)
    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )

    with pytest.raises(HTTPException) as exc_info:
        execute_endpoint(
            LiveExecuteRequest(
                preview_id=preview["preview_id"],
                idempotency_key=preview["idempotency_key"],
                preview_hash=preview["preview_hash"],
            )
        )

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail["code"] == "LIVE_EXIT_PRICE_INVALID"
    assert broker.place_calls == 0
    assert repository.get_intent(preview["intent_id"])["status"] == "VALIDATED"


def test_live_execute_preflight_rejection_preserves_validated_state(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    app = create_app(FakeBroker())

    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_call",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                )
            ],
            idempotency_key="preflight-state-test",
        )
    )
    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )

    with pytest.raises(HTTPException) as exc_info:
        execute_endpoint(
            LiveExecuteRequest(
                preview_id=preview["preview_id"],
                idempotency_key=preview["idempotency_key"],
                preview_hash=preview["preview_hash"],
            )
        )

    assert exc_info.value.status_code == 423
    intent_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/intents/{intent_id}"
    )
    persisted = intent_endpoint(preview["intent_id"])
    assert persisted["status"] == "VALIDATED"
    assert all(leg["status"] == "VALIDATED" for leg in persisted["legs"])


def test_duplicate_concurrent_execution_submits_once(monkeypatch):
    class SlowBroker(FakeBroker):
        def __init__(self):
            self.place_calls = 0
            self.release_order = Event()

        def quote(self, exchange, tradingsymbol):
            quote = super().quote(exchange, tradingsymbol)
            quote.timestamp = datetime.now(timezone.utc)
            return quote

        def place_order(self, request):
            self.place_calls += 1
            self.release_order.wait(timeout=2)
            return "ORDER-ONCE"

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    monkeypatch.setenv("LIVE_REQUIRE_MARKET_HOURS", "false")
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PCT", "20")
    broker = SlowBroker()
    repository = LiveExecutionRepository(":memory:")
    app = create_app(broker, repository)
    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_call",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                )
            ],
            idempotency_key="concurrent-execute-key",
        )
    )
    preview["risk"]["greeks_status"] = "available"
    preview["preview_hash"] = "a" * 64
    repository.save_intent(preview)
    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )
    request = LiveExecuteRequest(
        preview_id=preview["preview_id"],
        idempotency_key=preview["idempotency_key"],
        preview_hash=preview["preview_hash"],
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(execute_endpoint, request)
        broker.release_order.wait(timeout=1)
        second = executor.submit(execute_endpoint, request)
        broker.release_order.set()
        first_result = first.result(timeout=2)
        second_result = second.result(timeout=2)

    assert broker.place_calls == 1
    assert first_result["broker"]["order_ids"] == ["ORDER-ONCE"]
    assert second_result["broker"]["order_ids"] == ["ORDER-ONCE"]


def test_duplicate_concurrent_execution_across_app_instances_submits_once(
    monkeypatch,
    tmp_path,
):
    class SlowBroker(FakeBroker):
        def __init__(self):
            self.place_calls = 0
            self.release_order = Event()

        def quote(self, exchange, tradingsymbol):
            quote = super().quote(exchange, tradingsymbol)
            quote.timestamp = datetime.now(timezone.utc)
            return quote

        def place_order(self, request):
            self.place_calls += 1
            self.release_order.wait(timeout=2)
            return "ORDER-SHARED"

        def orders(self):
            if self.place_calls == 0:
                return []
            return [
                {
                    "order_id": "ORDER-SHARED",
                    "status": "COMPLETE",
                    "filled_quantity": 75,
                    "average_price": 75.0,
                }
            ]

        def trades(self):
            return [
                {
                    "order_id": "ORDER-SHARED",
                    "trade_id": "TRADE-SHARED",
                    "quantity": 75,
                    "average_price": 75.0,
                }
            ]

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    monkeypatch.setenv("LIVE_REQUIRE_MARKET_HOURS", "false")
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PCT", "10")
    broker = SlowBroker()
    repository = LiveExecutionRepository(tmp_path / "shared.sqlite3")
    first_app = create_app(broker, repository)
    second_app = create_app(broker, repository)
    preview_endpoint = next(
        route.endpoint
        for route in first_app.routes
        if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_call",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                )
            ],
            idempotency_key="cross-app-execute-key",
        )
    )
    preview["risk"]["greeks_status"] = "available"
    preview["preview_hash"] = "b" * 64
    repository.save_intent(preview)
    first_execute = next(
        route.endpoint
        for route in first_app.routes
        if route.path == "/api/live/execute"
    )
    second_execute = next(
        route.endpoint
        for route in second_app.routes
        if route.path == "/api/live/execute"
    )
    request = LiveExecuteRequest(
        preview_id=preview["preview_id"],
        idempotency_key=preview["idempotency_key"],
        preview_hash=preview["preview_hash"],
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_execute, request)
        broker.release_order.wait(timeout=1)
        second = executor.submit(second_execute, request)
        broker.release_order.set()
        first_result = first.result(timeout=2)
        second_result = second.result(timeout=2)

    assert broker.place_calls == 1
    assert first_result["broker"]["order_ids"] == ["ORDER-SHARED"]
    assert second_result["broker"]["order_ids"] == ["ORDER-SHARED"]


def test_submission_failure_persists_leg_and_compensates_filled_entry(
    monkeypatch,
    tmp_path,
):
    class PartiallyFilledBroker(FakeBroker):
        def __init__(self):
            self.submissions = []
            self.cancelled = []

        def quote(self, exchange, tradingsymbol):
            quote = super().quote(exchange, tradingsymbol)
            quote.timestamp = datetime.now(timezone.utc)
            return quote

        def place_order(self, request):
            self.submissions.append(request)
            if len(self.submissions) == 2:
                raise KiteOrderError("ambiguous second-leg response")
            if request.tag and request.tag.startswith("ox"):
                return "ORDER-EXIT"
            return "ORDER-ENTRY"

        def orders(self):
            if not self.submissions:
                return []
            return [
                {
                    "order_id": "ORDER-ENTRY",
                    "tag": self.submissions[0].tag,
                    "status": "COMPLETE",
                    "filled_quantity": 75,
                }
            ]

        def cancel_order(self, order_id):
            self.cancelled.append(order_id)
            return order_id

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    monkeypatch.setenv("LIVE_REQUIRE_MARKET_HOURS", "false")
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PCT", "20")
    broker = PartiallyFilledBroker()
    repository = LiveExecutionRepository(tmp_path / "partial-entry.sqlite3")
    app = create_app(broker, repository)
    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="straddle",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                ),
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="SELL",
                    lots=1,
                ),
            ],
            idempotency_key="partial-entry-key",
        )
    )
    preview["risk"]["greeks_status"] = "available"
    preview["preview_hash"] = "d" * 64
    repository.save_intent(preview)
    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )

    with pytest.raises(HTTPException) as exc_info:
        execute_endpoint(
            LiveExecuteRequest(
                preview_id=preview["preview_id"],
                idempotency_key=preview["idempotency_key"],
                preview_hash=preview["preview_hash"],
            )
        )

    assert exc_info.value.status_code == 502
    persisted = repository.get_intent(preview["intent_id"])
    assert persisted["status"] == "RECONCILIATION_REQUIRED"
    assert persisted["broker"]["order_ids"] == ["ORDER-ENTRY"]
    assert persisted["broker"]["submitted"] == 1
    assert persisted["legs"][0]["order_id"] == "ORDER-ENTRY"
    assert persisted["legs"][0]["compensation_order_id"] == "ORDER-EXIT"
    assert persisted["legs"][0]["status"] == "COMPENSATING_EXIT_SUBMITTED"
    assert broker.cancelled == ["ORDER-ENTRY"]
    assert broker.submissions[-1].transaction_type == "SELL"
    assert broker.submissions[-1].quantity == 75


def test_ambiguous_submission_is_correlated_before_compensation(
    monkeypatch,
    tmp_path,
):
    class AmbiguousBroker(FakeBroker):
        def __init__(self):
            self.request = None
            self.cancelled = []

        def quote(self, exchange, tradingsymbol):
            quote = super().quote(exchange, tradingsymbol)
            quote.timestamp = datetime.now(timezone.utc)
            return quote

        def place_order(self, request):
            self.request = request
            raise KiteOrderError("response lost after Kite accepted the request")

        def orders(self):
            if self.request is None:
                return []
            return [
                {
                    "order_id": "ORDER-CORRELATED",
                    "tag": self.request.tag,
                    "status": "OPEN",
                    "filled_quantity": 0,
                }
            ]

        def cancel_order(self, order_id):
            self.cancelled.append(order_id)
            return order_id

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    monkeypatch.setenv("LIVE_REQUIRE_MARKET_HOURS", "false")
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PCT", "10")
    broker = AmbiguousBroker()
    repository = LiveExecutionRepository(tmp_path / "ambiguous-order.sqlite3")
    app = create_app(broker, repository)
    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_call",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                )
            ],
            idempotency_key="ambiguous-order-key",
        )
    )
    preview["risk"]["greeks_status"] = "available"
    preview["preview_hash"] = "e" * 64
    repository.save_intent(preview)
    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )

    with pytest.raises(HTTPException):
        execute_endpoint(
            LiveExecuteRequest(
                preview_id=preview["preview_id"],
                idempotency_key=preview["idempotency_key"],
                preview_hash=preview["preview_hash"],
            )
        )

    persisted = repository.get_intent(preview["intent_id"])
    assert persisted["status"] == "RECONCILIATION_REQUIRED"
    assert persisted["broker"]["order_ids"] == ["ORDER-CORRELATED"]
    assert persisted["legs"][0]["order_id"] == "ORDER-CORRELATED"
    assert broker.cancelled == ["ORDER-CORRELATED"]


def test_ambiguous_compensating_exit_is_correlated_by_tag(
    monkeypatch,
    tmp_path,
):
    class AmbiguousCompensationBroker(FakeBroker):
        def __init__(self):
            self.submissions = []
            self.compensation_request = None

        def quote(self, exchange, tradingsymbol):
            quote = super().quote(exchange, tradingsymbol)
            quote.timestamp = datetime.now(timezone.utc)
            return quote

        def place_order(self, request):
            self.submissions.append(request)
            if len(self.submissions) == 2:
                raise KiteOrderError("ambiguous second-leg response")
            if request.tag and request.tag.startswith("ox"):
                self.compensation_request = request
                raise KiteOrderError("compensating exit response was lost")
            return "ORDER-ENTRY"

        def orders(self):
            orders = []
            if self.submissions:
                orders.append(
                    {
                        "order_id": "ORDER-ENTRY",
                        "tag": self.submissions[0].tag,
                        "status": "COMPLETE",
                        "filled_quantity": 75,
                    }
                )
            if self.compensation_request is not None:
                orders.append(
                    {
                        "order_id": "ORDER-CORRELATED-EXIT",
                        "tag": self.compensation_request.tag,
                        "status": "OPEN",
                        "filled_quantity": 0,
                    }
                )
            return orders

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    monkeypatch.setenv("LIVE_REQUIRE_MARKET_HOURS", "false")
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PCT", "20")
    broker = AmbiguousCompensationBroker()
    repository = LiveExecutionRepository(tmp_path / "ambiguous-exit.sqlite3")
    app = create_app(broker, repository)
    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="straddle",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                ),
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="SELL",
                    lots=1,
                ),
            ],
            idempotency_key="ambiguous-exit-key",
        )
    )
    preview["risk"]["greeks_status"] = "available"
    preview["preview_hash"] = "f" * 64
    repository.save_intent(preview)
    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )

    with pytest.raises(HTTPException):
        execute_endpoint(
            LiveExecuteRequest(
                preview_id=preview["preview_id"],
                idempotency_key=preview["idempotency_key"],
                preview_hash=preview["preview_hash"],
            )
        )

    persisted = repository.get_intent(preview["intent_id"])
    assert persisted["status"] == "RECONCILIATION_REQUIRED"
    assert persisted["legs"][0]["compensation_order_id"] == "ORDER-CORRELATED-EXIT"
    assert persisted["legs"][0]["status"] == "COMPENSATING_EXIT_SUBMITTED"


def test_cancellation_acknowledgement_is_persisted_per_leg(monkeypatch, tmp_path):
    class DurableCancellationBroker(FakeBroker):
        def __init__(self):
            self.repository = None
            self.intent_id = None
            self.persisted_before_second_cancel = None
            self.place_calls = 0

        def quote(self, exchange, tradingsymbol):
            quote = super().quote(exchange, tradingsymbol)
            quote.timestamp = datetime.now(timezone.utc)
            return quote

        def place_order(self, request):
            self.place_calls += 1
            return f"ORDER-{self.place_calls}"

        def cancel_order(self, order_id):
            if order_id == "ORDER-2":
                self.persisted_before_second_cancel = self.repository.get_intent(
                    self.intent_id
                )
            return order_id

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    monkeypatch.setenv("LIVE_REQUIRE_MARKET_HOURS", "false")
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PCT", "20")
    broker = DurableCancellationBroker()
    repository = LiveExecutionRepository(tmp_path / "durable-cancel.sqlite3")
    broker.repository = repository
    app = create_app(broker, repository)
    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="straddle",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                ),
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="SELL",
                    lots=1,
                ),
            ],
            idempotency_key="durable-cancel-key",
        )
    )
    preview["risk"]["greeks_status"] = "available"
    preview["preview_hash"] = "a" * 64
    repository.save_intent(preview)
    broker.intent_id = preview["intent_id"]
    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )
    execute_endpoint(
        LiveExecuteRequest(
            preview_id=preview["preview_id"],
            idempotency_key=preview["idempotency_key"],
            preview_hash=preview["preview_hash"],
        )
    )
    cancel_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/intents/{intent_id}/cancel"
    )

    result = cancel_endpoint(preview["intent_id"])

    assert result["status"] == "CANCELLED"
    assert broker.persisted_before_second_cancel is not None
    assert broker.persisted_before_second_cancel["legs"][0]["status"] == "CANCELLED"
    assert broker.persisted_before_second_cancel["broker"]["cancelled"] == 1


def test_duplicate_concurrent_intent_cancellation_calls_broker_once(
    monkeypatch,
    tmp_path,
):
    class CountingBroker(FakeBroker):
        def __init__(self):
            self.cancel_calls = 0

        def quote(self, exchange, tradingsymbol):
            quote = super().quote(exchange, tradingsymbol)
            quote.timestamp = datetime.now(timezone.utc)
            return quote

        def cancel_order(self, order_id):
            self.cancel_calls += 1
            return order_id

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    monkeypatch.setenv("LIVE_REQUIRE_MARKET_HOURS", "false")
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PCT", "10")
    broker = CountingBroker()
    repository = LiveExecutionRepository(tmp_path / "shared-cancel.sqlite3")
    app = create_app(broker, repository)
    second_app = create_app(broker, repository)
    preview_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/preview"
    )
    preview = preview_endpoint(
        LivePreviewRequest(
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_call",
            legs=[
                LiveLegRequest(
                    exchange="NFO",
                    tradingsymbol="NIFTY25DEC25000CE",
                    side="BUY",
                    lots=1,
                )
            ],
            idempotency_key="concurrent-cancel-key",
        )
    )
    preview["risk"]["greeks_status"] = "available"
    preview["preview_hash"] = "c" * 64
    repository.save_intent(preview)
    execute_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/live/execute"
    )
    execute_endpoint(
        LiveExecuteRequest(
            preview_id=preview["preview_id"],
            idempotency_key=preview["idempotency_key"],
            preview_hash=preview["preview_hash"],
        )
    )
    cancel_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/intents/{intent_id}/cancel"
    )
    second_cancel_endpoint = next(
        route.endpoint
        for route in second_app.routes
        if route.path == "/api/live/intents/{intent_id}/cancel"
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(cancel_endpoint, preview["intent_id"])
        second = executor.submit(second_cancel_endpoint, preview["intent_id"])
        first_result = first.result(timeout=2)
        second_result = second.result(timeout=2)

    assert broker.cancel_calls == 1
    assert first_result["status"] == "CANCELLED"
    assert second_result["status"] == "CANCELLED"


def test_optopsy_simulation_job_route(monkeypatch, tmp_path):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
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
            },
            {
                "underlying_symbol": "NIFTY",
                "option_type": "CE",
                "expiration": "2026-12-24",
                "quote_date": "2026-12-02",
                "strike": 25000,
                "bid": 110,
                "ask": 111,
                "delta": 0.55,
            },
        ]
    )
    data_path = tmp_path / "NIFTY.csv"
    frame.to_csv(data_path, index=False)
    app = create_app(FakeBroker())

    simulate_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/optopsy/simulate"
    )
    job = simulate_endpoint(
        OptopsySimulationRequest(
            data_path=str(data_path),
            exchange="NFO",
            underlying="NIFTY",
            strategy="long_calls",
            start="2026-12-01",
            end="2026-12-02",
            idempotency_key="optopsy-job-test",
        )
    )
    assert job["status"] == "COMPLETED"
    assert len(job["snapshot_hash"]) == 64
    assert "summary" in job
    assert "trade_log" in job
    assert "equity_curve" in job

    job_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/optopsy/simulations/{job_id}"
    )
    loaded = job_endpoint(job["job_id"])
    assert loaded["job_id"] == job["job_id"]


def test_live_repository_persists_intent(tmp_path):
    repository = LiveExecutionRepository(tmp_path / "live.sqlite3")
    intent = {
        "intent_id": "intent-test",
        "preview_id": "preview-test-intent",
        "preview_hash": "a" * 64,
        "idempotency_key": "preview-key",
        "status": "VALIDATED",
        "strategy": "long_call",
        "legs": [
            {
                "tradingsymbol": "NIFTY25DEC25000CE",
                "exchange": "NFO",
                "status": "VALIDATED",
                "fill_quantity": 0,
            }
        ],
        "created_at": "2026-12-19T00:00:00+00:00",
        "updated_at": "2026-12-19T00:00:00+00:00",
    }
    repository.save_intent(intent)
    assert repository.get_intent("intent-test")["preview_id"] == "preview-test-intent"
    assert (
        repository.get_by_preview_id("preview-test-intent")["intent_id"]
        == "intent-test"
    )


def test_live_repository_persists_iv_observations(tmp_path):
    repository = LiveExecutionRepository(tmp_path / "live-iv.sqlite3")
    repository.save_iv_observation(
        123,
        "2026-12-18",
        0.15,
        252,
    )
    repository.save_iv_observation(
        123,
        "2026-12-19",
        0.17,
        252,
    )
    assert repository.iv_observations(123, 252) == [0.15, 0.17]


def test_authenticated_broker_access_recovers_persisted_submission(tmp_path):
    class FilledBroker(FakeBroker):
        def orders(self):
            return [
                {
                    "order_id": "ORDER-RECOVERED",
                    "status": "COMPLETE",
                    "filled_quantity": 75,
                    "average_price": 101.5,
                }
            ]

        def trades(self):
            return [
                {
                    "order_id": "ORDER-RECOVERED",
                    "trade_id": "TRADE-RECOVERED",
                    "quantity": 75,
                    "average_price": 101.5,
                }
            ]

    repository = LiveExecutionRepository(tmp_path / "restart.sqlite3")
    repository.save_intent(
        {
            "intent_id": "intent-restart",
            "preview_id": "preview-restart",
            "preview_hash": "a" * 64,
            "idempotency_key": "restart-key",
            "status": "SUBMITTED",
            "strategy": "long_call",
            "legs": [
                {
                    "tradingsymbol": "NIFTY25DEC25000CE",
                    "exchange": "NFO",
                    "quantity": 75,
                    "status": "SUBMITTED",
                    "order_id": "ORDER-RECOVERED",
                    "fill_quantity": 0,
                    "average_fill_price": None,
                    "reconciliation_status": "PENDING",
                }
            ],
            "broker": {
                "submitted": 1,
                "modified": 0,
                "cancelled": 0,
                "order_ids": ["ORDER-RECOVERED"],
                "reconciliation_status": "PENDING",
            },
            "created_at": "2026-12-19T00:00:00+00:00",
            "updated_at": "2026-12-19T00:00:00+00:00",
        }
    )
    app = create_app(FilledBroker(), repository)
    reconciliation_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/reconciliation"
    )

    result = reconciliation_endpoint()

    assert app.state.startup_reconciliation_status == "COMPLETED"
    assert result["intents"][0]["status"] == "MONITORING"
    assert result["intents"][0]["legs"][0]["fill_quantity"] == 75
    assert repository.get_intent("intent-restart")["status"] == "MONITORING"


def test_reconciliation_monitors_active_exit_bracket(tmp_path):
    class BracketBroker(FakeBroker):
        def orders(self):
            return [
                {
                    "order_id": "ORDER-ENTRY",
                    "status": "COMPLETE",
                    "filled_quantity": 75,
                }
            ]

        def gtts(self):
            return [
                {
                    "id": 456,
                    "status": "active",
                    "orders": [
                        {
                            "transaction_type": "SELL",
                            "quantity": 75,
                            "price": 70.0,
                        },
                        {
                            "transaction_type": "SELL",
                            "quantity": 75,
                            "price": 110.0,
                        },
                    ],
                }
            ]

    repository = LiveExecutionRepository(tmp_path / "bracket.sqlite3")
    repository.save_intent(
        {
            "intent_id": "intent-bracket",
            "preview_id": "preview-bracket",
            "preview_hash": "d" * 64,
            "idempotency_key": "bracket-key",
            "status": "SUBMITTED",
            "strategy": "long_call",
            "legs": [
                {
                    "tradingsymbol": "NIFTY25DEC25000CE",
                    "exchange": "NFO",
                    "side": "BUY",
                    "quantity": 75,
                    "status": "SUBMITTED",
                    "order_id": "ORDER-ENTRY",
                    "fill_quantity": 0,
                    "reconciliation_status": "PENDING",
                    "stop_loss": -5.0,
                    "take_profit": 35.0,
                    "exit_gtts": [
                        {
                            "trigger_id": "456",
                            "trigger_type": "BRACKET",
                        }
                    ],
                }
            ],
            "broker": {
                "submitted": 1,
                "modified": 0,
                "cancelled": 0,
                "order_ids": ["ORDER-ENTRY"],
                "reconciliation_status": "PENDING",
            },
            "created_at": "2026-12-19T00:00:00+00:00",
            "updated_at": "2026-12-19T00:00:00+00:00",
        }
    )
    app = create_app(BracketBroker(), repository)
    reconciliation_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/reconciliation"
    )

    result = reconciliation_endpoint()

    assert result["status"] == "RECONCILED"
    assert result["gtts"][0]["id"] == 456
    leg = result["intents"][0]["legs"][0]
    assert leg["exit_protection_status"] == "ACTIVE"
    assert leg["exit_gtts"][0]["reconciliation_status"] == "RECONCILED"
    assert result["intents"][0]["status"] == "MONITORING"


def test_reconciliation_fails_closed_when_exit_bracket_is_missing(tmp_path):
    class MissingBracketBroker(FakeBroker):
        def orders(self):
            return [
                {
                    "order_id": "ORDER-ENTRY",
                    "status": "COMPLETE",
                    "filled_quantity": 75,
                }
            ]

        def gtts(self):
            return []

    repository = LiveExecutionRepository(tmp_path / "missing-bracket.sqlite3")
    repository.save_intent(
        {
            "intent_id": "intent-missing-bracket",
            "preview_id": "preview-missing-bracket",
            "preview_hash": "e" * 64,
            "idempotency_key": "missing-bracket-key",
            "status": "MONITORING",
            "strategy": "long_call",
            "legs": [
                {
                    "tradingsymbol": "NIFTY25DEC25000CE",
                    "exchange": "NFO",
                    "side": "BUY",
                    "quantity": 75,
                    "status": "FILLED",
                    "order_id": "ORDER-ENTRY",
                    "fill_quantity": 75,
                    "reconciliation_status": "RECONCILED",
                    "stop_loss": -5.0,
                    "exit_gtts": [{"trigger_id": "456"}],
                }
            ],
            "broker": {
                "submitted": 1,
                "modified": 0,
                "cancelled": 0,
                "order_ids": ["ORDER-ENTRY"],
                "reconciliation_status": "RECONCILED",
            },
            "created_at": "2026-12-19T00:00:00+00:00",
            "updated_at": "2026-12-19T00:00:00+00:00",
        }
    )
    app = create_app(MissingBracketBroker(), repository)
    reconciliation_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/reconciliation"
    )

    result = reconciliation_endpoint()

    assert result["status"] == "RECONCILIATION_REQUIRED"
    assert result["intents"][0]["status"] == "RECONCILIATION_REQUIRED"
    leg = result["intents"][0]["legs"][0]
    assert leg["exit_protection_status"] == "RECONCILIATION_REQUIRED"
    assert leg["exit_gtts"][0]["broker_status"] == "MISSING"
    assert repository.get_intent("intent-missing-bracket")["status"] == (
        "RECONCILIATION_REQUIRED"
    )


def test_reconciliation_marks_triggered_bracket_exit_complete(tmp_path):
    class TriggeredBracketBroker(FakeBroker):
        def __init__(self):
            self.exit_pending = True

        def orders(self):
            return [
                {
                    "order_id": "ORDER-ENTRY",
                    "status": "COMPLETE",
                    "filled_quantity": 75,
                },
                {
                    "order_id": "ORDER-EXIT",
                    "status": "OPEN" if self.exit_pending else "COMPLETE",
                    "filled_quantity": 0 if self.exit_pending else 75,
                },
            ]

        def trades(self):
            return [
                {
                    "order_id": "ORDER-ENTRY",
                    "quantity": 75,
                    "average_price": 75.0,
                },
                {
                    "order_id": "ORDER-EXIT",
                    "quantity": 75,
                    "average_price": 70.0,
                },
            ]

        def gtts(self):
            return [
                {
                    "id": 789,
                    "status": "triggered",
                    "orders": [
                        {
                            "transaction_type": "SELL",
                            "quantity": 75,
                            "price": 70.0,
                            "result": {
                                "order_id": "ORDER-EXIT",
                                "status": "complete",
                            },
                        }
                    ],
                }
            ]

    repository = LiveExecutionRepository(tmp_path / "triggered-bracket.sqlite3")
    repository.save_intent(
        {
            "intent_id": "intent-triggered-bracket",
            "preview_id": "preview-triggered-bracket",
            "preview_hash": "f" * 64,
            "idempotency_key": "triggered-bracket-key",
            "status": "MONITORING",
            "strategy": "long_call",
            "legs": [
                {
                    "tradingsymbol": "NIFTY25DEC25000CE",
                    "exchange": "NFO",
                    "side": "BUY",
                    "quantity": 75,
                    "status": "FILLED",
                    "order_id": "ORDER-ENTRY",
                    "fill_quantity": 75,
                    "reconciliation_status": "RECONCILED",
                    "stop_loss": -5.0,
                    "exit_gtts": [{"trigger_id": "789"}],
                }
            ],
            "broker": {
                "submitted": 1,
                "modified": 0,
                "cancelled": 0,
                "order_ids": ["ORDER-ENTRY"],
                "reconciliation_status": "RECONCILED",
            },
            "created_at": "2026-12-19T00:00:00+00:00",
            "updated_at": "2026-12-19T00:00:00+00:00",
        }
    )
    broker = TriggeredBracketBroker()
    app = create_app(broker, repository)
    reconciliation_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/reconciliation"
    )

    pending_result = reconciliation_endpoint()

    assert pending_result["status"] == "RECONCILIATION_REQUIRED"
    assert pending_result["intents"][0]["status"] == "EXIT_SUBMITTING"
    assert (
        pending_result["intents"][0]["legs"][0]["exit_protection_status"] == "TRIGGERED"
    )

    broker.exit_pending = False
    result = reconciliation_endpoint()

    assert result["status"] == "RECONCILED"
    assert result["intents"][0]["status"] == "EXITED"
    leg = result["intents"][0]["legs"][0]
    assert leg["status"] == "EXITED"
    assert leg["exit_order_ids"] == ["ORDER-EXIT"]
    assert leg["exit_fill_quantity"] == 75


def test_reconciliation_does_not_monitor_compensated_intent(tmp_path):
    class CompensatedBroker(FakeBroker):
        def orders(self):
            return [
                {
                    "order_id": "ORDER-ENTRY",
                    "status": "COMPLETE",
                    "filled_quantity": 75,
                },
                {
                    "order_id": "ORDER-EXIT",
                    "status": "COMPLETE",
                    "filled_quantity": 75,
                },
            ]

    repository = LiveExecutionRepository(tmp_path / "compensated.sqlite3")
    repository.save_intent(
        {
            "intent_id": "intent-compensated",
            "preview_id": "preview-compensated",
            "preview_hash": "c" * 64,
            "idempotency_key": "compensated-key",
            "status": "RECONCILIATION_REQUIRED",
            "strategy": "long_call",
            "legs": [
                {
                    "tradingsymbol": "NIFTY25DEC25000CE",
                    "exchange": "NFO",
                    "quantity": 75,
                    "status": "COMPENSATING_EXIT_SUBMITTED",
                    "order_id": "ORDER-ENTRY",
                    "compensation_order_id": "ORDER-EXIT",
                    "fill_quantity": 75,
                    "average_fill_price": 100.0,
                    "reconciliation_status": "REQUIRED",
                }
            ],
            "broker": {
                "submitted": 1,
                "modified": 0,
                "cancelled": 1,
                "order_ids": ["ORDER-ENTRY"],
                "reconciliation_status": "REQUIRED",
            },
            "created_at": "2026-12-19T00:00:00+00:00",
            "updated_at": "2026-12-19T00:00:00+00:00",
        }
    )
    app = create_app(CompensatedBroker(), repository)
    reconciliation_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/reconciliation"
    )

    result = reconciliation_endpoint()

    assert result["status"] == "RECONCILIATION_REQUIRED"
    assert result["intents"][0]["status"] == "RECONCILIATION_REQUIRED"
    assert result["intents"][0]["legs"][0]["status"] == "COMPENSATED"
    assert result["intents"][0]["legs"][0]["compensation_fill_quantity"] == 75
    assert (
        repository.get_intent("intent-compensated")["status"]
        == "RECONCILIATION_REQUIRED"
    )


def test_restart_marks_submitting_without_order_as_ambiguous(tmp_path, monkeypatch):
    repository = LiveExecutionRepository(tmp_path / "ambiguous-restart.sqlite3")
    repository.save_intent(
        {
            "intent_id": "intent-ambiguous",
            "preview_id": "preview-ambiguous",
            "preview_hash": "b" * 64,
            "idempotency_key": "ambiguous-key",
            "status": "SUBMITTING",
            "strategy": "long_call",
            "legs": [
                {
                    "tradingsymbol": "NIFTY25DEC25000CE",
                    "exchange": "NFO",
                    "quantity": 75,
                    "status": "SUBMITTING",
                    "order_id": None,
                    "fill_quantity": 0,
                    "average_fill_price": None,
                    "reconciliation_status": "PENDING",
                }
            ],
            "broker": {
                "submitted": 0,
                "modified": 0,
                "cancelled": 0,
                "order_ids": [],
                "reconciliation_status": "PENDING",
            },
            "created_at": "2026-12-19T00:00:00+00:00",
            "updated_at": "2026-12-19T00:00:00+00:00",
        }
    )
    app = create_app(FakeBroker(), repository)
    reconciliation_endpoint = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/live/reconciliation"
    )

    result = reconciliation_endpoint()

    assert result["status"] == "RECONCILIATION_REQUIRED"
    assert result["intents"][0]["status"] == "RECONCILIATION_REQUIRED"
    assert result["intents"][0]["legs"][0]["reconciliation_status"] == "REQUIRED"

    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("LIVE_KILL_SWITCH", "false")
    released_app = create_app(FakeBroker(), repository)
    execute_endpoint = next(
        route.endpoint
        for route in released_app.routes
        if route.path == "/api/live/execute"
    )
    with pytest.raises(HTTPException) as exc_info:
        execute_endpoint(
            LiveExecuteRequest(
                preview_id="preview-ambiguous",
                idempotency_key="ambiguous-key",
                preview_hash="b" * 64,
            )
        )
    assert exc_info.value.status_code == 423
    assert exc_info.value.detail["code"] == "LIVE_STARTUP_RECONCILIATION_REQUIRED"


def test_ticker_status_route(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "test-key")
    monkeypatch.setenv("KITE_API_SECRET", "test-secret")
    app = create_app(FakeBroker())

    status_endpoint = next(
        route.endpoint for route in app.routes if route.path == "/api/ticker/status"
    )
    status = status_endpoint()
    assert status["connected"] is False
    assert status["tick_count"] == 0
