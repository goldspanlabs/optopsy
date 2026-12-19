import os
from datetime import datetime, timezone

import pytest

from optopsy.broker.kite import KiteBroker, KiteOrderRequest


class FakeKiteConnect:
    def __init__(self, api_key):
        self.api_key = api_key
        self.access_token = None

    def set_access_token(self, access_token):
        self.access_token = access_token

    def set_session_expiry_hook(self, callback):
        self.session_expiry_hook = callback

    def profile(self):
        return {"user_id": "TEST"}

    def quote(self, symbols):
        return {
            symbols[0]: {
                "last_price": 75.0,
                "exchange_timestamp": datetime.now(timezone.utc),
                "depth": {
                    "buy": [{"price": 74.5}],
                    "sell": [{"price": 75.5}],
                },
            }
        }

    def instruments(self, exchange):
        return [
            {
                "exchange": exchange,
                "tradingsymbol": "NIFTY25DEC25000CE",
                "instrument_token": 12345,
                "expiry": "2026-12-24",
                "strike": 25000,
                "instrument_type": "CE",
                "lot_size": 75,
                "tick_size": 0.05,
                "freeze_qty": 1200,
            }
        ]

    def place_order(self, **kwargs):
        assert kwargs["tradingsymbol"] == "NIFTY25DEC25000CE"
        return {"order_id": "ORDER-1"}

    def modify_order(self, **kwargs):
        return "ORDER-MODIFIED"

    def cancel_order(self, **kwargs):
        return "ORDER-CANCELLED"

    def ltp(self, symbols):
        return {symbol: {"last_price": 75.0} for symbol in symbols}

    def ohlc(self, symbols):
        return {
            symbol: {"open": 74.0, "high": 76.0, "low": 73.0, "close": 75.0}
            for symbol in symbols
        }

    def historical_data(
        self, instrument_token, start, end, interval, continuous=False, oi=False
    ):
        return [
            {
                "date": datetime.now(timezone.utc),
                "open": 74.0,
                "high": 76.0,
                "low": 73.0,
                "close": 75.0,
                "volume": 100,
            }
        ]

    def order_history(self, order_id):
        return [{"order_id": order_id, "status": "COMPLETE"}]

    def order_trades(self, order_id):
        return [{"order_id": order_id, "trade_id": "TRADE-1"}]

    def invalidate_access_token(self, access_token=None):
        return {"status": "ok"}


def test_kite_order_request_rejects_invalid_shape():
    with pytest.raises(ValueError, match="quantity"):
        KiteOrderRequest(
            tradingsymbol="NIFTY25DEC25000CE",
            exchange="NFO",
            transaction_type="BUY",
            quantity=0,
        )
    with pytest.raises(ValueError, match="trigger_price"):
        KiteOrderRequest(
            tradingsymbol="NIFTY25DEC25000CE",
            exchange="NFO",
            transaction_type="BUY",
            quantity=75,
            order_type="SL",
            price=75,
        )


def test_kite_broker_quotes_and_places(monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules,
        "kiteconnect",
        type(
            "KiteModule",
            (),
            {"KiteConnect": FakeKiteConnect},
        ),
    )
    broker = KiteBroker(api_key="key", access_token="token")
    broker.set_access_token("token")
    quote = broker.quote("NFO", "NIFTY25DEC25000CE")
    assert quote.last_price == 75
    assert quote.bid == 74.5
    assert quote.ask == 75.5

    order_id = broker.place_order(
        KiteOrderRequest(
            tradingsymbol="NIFTY25DEC25000CE",
            exchange="NFO",
            transaction_type="BUY",
            quantity=75,
            product="NRML",
            order_type="MARKET",
        )
    )
    assert order_id == "ORDER-1"


def test_kite_broker_detects_fresh_and_expired_tokens(monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules,
        "kiteconnect",
        type(
            "KiteModule",
            (),
            {"KiteConnect": FakeKiteConnect},
        ),
    )
    broker = KiteBroker(api_key="key", access_token="token")

    os.environ["KITE_TOKEN_TIMESTAMP"] = datetime.now(timezone.utc).isoformat()
    assert broker.is_token_expired() is False

    os.environ["KITE_TOKEN_TIMESTAMP"] = "2000-01-01T00:00:00+00:00"
    assert broker.is_token_expired() is True


def test_kite_broker_accepts_sdk_string_order_ids_and_resolves_contract(monkeypatch):
    class StringIdKiteConnect(FakeKiteConnect):
        def place_order(self, **kwargs):
            return "ORDER-STRING"

    monkeypatch.setitem(
        __import__("sys").modules,
        "kiteconnect",
        type(
            "KiteModule",
            (),
            {"KiteConnect": StringIdKiteConnect},
        ),
    )
    broker = KiteBroker(api_key="key", access_token="token")

    order_id = broker.place_order(
        KiteOrderRequest(
            tradingsymbol="NIFTY25DEC25000CE",
            exchange="NFO",
            transaction_type="BUY",
            quantity=75,
        )
    )
    assert order_id == "ORDER-STRING"
    assert broker.modify_order(order_id="ORDER-1", quantity=150) == "ORDER-MODIFIED"
    assert broker.cancel_order("ORDER-1") == "ORDER-CANCELLED"

    resolved = broker.resolve_instrument(
        "NFO",
        tradingsymbol="NIFTY25DEC25000CE",
        instrument_token=12345,
        expiry="2026-12-24",
        strike=25000,
        option_type="CE",
    )
    assert resolved["lot_size"] == 75
    assert broker.invalidate_access_token()["status"] == "ok"
    assert broker.access_token == ""


def test_kite_broker_market_and_history_methods(monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules,
        "kiteconnect",
        type(
            "KiteModule",
            (),
            {"KiteConnect": FakeKiteConnect},
        ),
    )
    broker = KiteBroker(api_key="key", access_token="token")

    ltp = broker.ltp(["NFO:NIFTY25DEC25000CE"])
    assert ltp["NFO:NIFTY25DEC25000CE"]["last_price"] == 75.0

    ohlc = broker.ohlc(["NFO:NIFTY25DEC25000CE"])
    assert ohlc["NFO:NIFTY25DEC25000CE"]["close"] == 75.0

    candles = broker.historical(
        12345,
        start=datetime(2026, 12, 1, tzinfo=timezone.utc),
        end=datetime(2026, 12, 2, tzinfo=timezone.utc),
        interval="day",
        oi=True,
    )
    assert candles[0]["close"] == 75.0

    assert broker.order_history("ORDER-1")[0]["status"] == "COMPLETE"
    assert broker.order_trades("ORDER-1")[0]["trade_id"] == "TRADE-1"
