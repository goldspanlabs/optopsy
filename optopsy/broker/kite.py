"""Zerodha Kite live broker integration.

This module contains no paper-trading fallback.  Every public order mutation
requires an initialized live Kite session and explicit caller authorization.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


class KiteConfigurationError(RuntimeError):
    pass


class KiteSessionError(RuntimeError):
    pass


class KiteOrderError(RuntimeError):
    pass


@dataclass(frozen=True)
class KiteQuote:
    tradingsymbol: str
    exchange: str
    last_price: float
    bid: float | None
    ask: float | None
    timestamp: datetime | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class KiteOrderRequest:
    tradingsymbol: str
    exchange: str
    transaction_type: Literal["BUY", "SELL"]
    quantity: int
    product: Literal["MIS", "NRML", "CNC", "MTF"] = "NRML"
    order_type: Literal["MARKET", "LIMIT", "SL", "SL-M"] = "MARKET"
    price: float | None = None
    trigger_price: float | None = None
    validity: Literal["DAY", "IOC", "TTL"] = "DAY"
    validity_ttl: int | None = None
    tag: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.quantity, bool) or self.quantity <= 0:
            raise ValueError("quantity must be a positive integer")
        if self.order_type in {"LIMIT", "SL"} and self.price is None:
            raise ValueError("LIMIT and SL orders require price")
        if self.order_type in {"SL", "SL-M"} and self.trigger_price is None:
            raise ValueError("SL and SL-M orders require trigger_price")


class KiteTickerManager:
    """Bounded KiteTicker wrapper with REST-failover state."""

    MODE_FULL = "full"
    MODE_QUOTE = "quote"
    MODE_LTP = "ltp"

    def __init__(self, api_key: str, access_token: str) -> None:
        if not api_key or not access_token:
            raise KiteSessionError(
                "Kite API key and access token are required for ticker startup."
            )
        try:
            from kiteconnect import KiteTicker
        except ImportError as exc:
            raise KiteConfigurationError(
                "kiteconnect is not installed; install optiontrading-amosave[live]"
            ) from exc
        self._ticker = KiteTicker(api_key, access_token)
        self._connected = False
        self._subscribed_tokens: set[int] = set()
        self._ticks: dict[int, dict[str, Any]] = {}
        self._last_error: str | None = None
        self._ticker.on_ticks = self._on_ticks
        self._ticker.on_connect = self._on_connect
        self._ticker.on_close = self._on_close
        self._ticker.on_error = self._on_error
        self._ticker.on_reconnect = self._on_reconnect
        self._ticker.on_noreconnect = self._on_noreconnect

    def _on_ticks(
        self,
        ticker: Any,
        ticks: list[dict[str, Any]],
    ) -> None:
        for tick in ticks:
            instrument_token = tick.get("instrument_token")
            if instrument_token is not None:
                self._ticks[int(instrument_token)] = dict(tick)

    def _on_connect(
        self,
        ticker: Any,
        response: dict[str, Any],
    ) -> None:
        self._connected = True
        self._last_error = None
        if self._subscribed_tokens:
            ticker.subscribe(sorted(self._subscribed_tokens))
            ticker.set_mode(
                ticker.MODE_FULL,
                sorted(self._subscribed_tokens),
            )

    def _on_close(
        self,
        ticker: Any,
        code: int,
        reason: str,
    ) -> None:
        self._connected = False
        self._last_error = f"KiteTicker closed ({code}): {reason}"

    def _on_error(
        self,
        ticker: Any,
        code: int,
        reason: str,
    ) -> None:
        self._connected = False
        self._last_error = f"KiteTicker error ({code}): {reason}"

    def _on_reconnect(
        self,
        ticker: Any,
        attempts_count: int,
    ) -> None:
        self._last_error = f"KiteTicker reconnect attempt {attempts_count}"

    def _on_noreconnect(
        self,
        ticker: Any,
    ) -> None:
        self._connected = False
        self._last_error = "KiteTicker reconnect exhausted"

    def start(self) -> None:
        self._ticker.connect(threaded=True)

    def stop(self) -> None:
        self._connected = False
        self._ticker.close()

    def subscribe(
        self,
        instrument_tokens: list[int],
        mode: str = MODE_FULL,
    ) -> None:
        tokens = {
            int(token)
            for token in instrument_tokens
            if not isinstance(token, bool) and int(token) > 0
        }
        self._subscribed_tokens.update(tokens)
        if not self._connected:
            return
        self._ticker.subscribe(sorted(tokens))
        mode_value = {
            self.MODE_FULL: self._ticker.MODE_FULL,
            self.MODE_QUOTE: self._ticker.MODE_QUOTE,
            self.MODE_LTP: self._ticker.MODE_LTP,
        }.get(mode, self._ticker.MODE_FULL)
        self._ticker.set_mode(mode_value, sorted(tokens))

    def unsubscribe(self, instrument_tokens: list[int]) -> None:
        tokens = {int(token) for token in instrument_tokens}
        self._subscribed_tokens.difference_update(tokens)
        if self._connected:
            self._ticker.unsubscribe(sorted(tokens))

    def status(self) -> dict[str, Any]:
        return {
            "connected": self._connected,
            "subscribed_tokens": sorted(self._subscribed_tokens),
            "tick_count": len(self._ticks),
            "last_error": self._last_error,
        }

    def ticks(self) -> dict[int, dict[str, Any]]:
        return {token: dict(tick) for token, tick in self._ticks.items()}


class KiteBroker:
    """Small read/write wrapper around the official Kite Connect SDK."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        api_secret: str | None = None,
    ) -> None:
        try:
            from dotenv import load_dotenv

            env_path = os.environ.get("KITE_ENV_FILE", ".env")
            load_dotenv(dotenv_path=env_path)
        except ImportError:
            pass
        self.api_key = api_key or os.environ.get("KITE_API_KEY", "")
        self.api_secret = api_secret or os.environ.get("KITE_API_SECRET", "")
        self.access_token = access_token or os.environ.get("KITE_ACCESS_TOKEN", "")
        self._kite: Any | None = None
        self._session_profile: dict[str, Any] | None = None
        self._session_profile_checked_at: datetime | None = None
        self._instrument_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._ticker_manager: KiteTickerManager | None = None

        try:
            from kiteconnect import KiteConnect
        except ImportError as exc:
            raise KiteConfigurationError(
                "kiteconnect is not installed; install optiontrading-amosave[live]"
            ) from exc
        self._KiteConnect = KiteConnect

        if not self.api_key:
            raise KiteConfigurationError("KITE_API_KEY is required")

    def is_token_expired(self, *, grace_seconds: int = 300) -> bool:
        timestamp = os.environ.get("KITE_TOKEN_TIMESTAMP", "").strip()
        if not timestamp:
            return True
        try:
            token_time = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if token_time.tzinfo is None:
                token_time = token_time.replace(tzinfo=timezone.utc)
            age = datetime.now(timezone.utc) - token_time.astimezone(timezone.utc)
            return age.total_seconds() > (24 * 60 * 60 - grace_seconds)
        except Exception:
            return True

    def persist_session(self, access_token: str) -> None:
        if not access_token:
            raise KiteSessionError("access_token is required")
        self.access_token = access_token
        self._session_profile = None
        self._session_profile_checked_at = None
        if hasattr(self, "_quote_cache_many"):
            self._quote_cache_many.clear()
        os.environ["KITE_ACCESS_TOKEN"] = access_token
        os.environ["KITE_TOKEN_TIMESTAMP"] = datetime.now(timezone.utc).isoformat()
        env_path = os.environ.get("KITE_ENV_FILE")
        if env_path:
            self._persist_env_file(
                Path(env_path),
                {
                    "KITE_ACCESS_TOKEN": access_token,
                    "KITE_TOKEN_TIMESTAMP": os.environ["KITE_TOKEN_TIMESTAMP"],
                },
            )

    def clear_session(self) -> None:
        self.access_token = ""
        self._session_profile = None
        self._session_profile_checked_at = None
        if hasattr(self, "_quote_cache_many"):
            self._quote_cache_many.clear()
        os.environ.pop("KITE_ACCESS_TOKEN", None)
        os.environ.pop("KITE_TOKEN_TIMESTAMP", None)
        env_path = os.environ.get("KITE_ENV_FILE")
        if env_path:
            self._persist_env_file(
                Path(env_path),
                {
                    "KITE_ACCESS_TOKEN": "",
                    "KITE_TOKEN_TIMESTAMP": "",
                },
            )

    @staticmethod
    def _persist_env_file(path: Path, values: dict[str, str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        lines = existing.splitlines()
        for key, value in values.items():
            prefix = f"{key}="
            replaced = False
            updated: list[str] = []
            for line in lines:
                if line.startswith(prefix):
                    updated.append(f"{prefix}{value}")
                    replaced = True
                else:
                    updated.append(line)
            lines = updated
            if not replaced:
                lines.append(f"{prefix}{value}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def login_url(self) -> str:
        kite = self._client()
        return kite.login_url()

    def exchange_request_token(self, request_token: str) -> str:
        if not self.api_secret:
            raise KiteConfigurationError("KITE_API_SECRET is required")
        if not request_token:
            raise KiteConfigurationError("request_token is required")
        kite = self._client()
        session = kite.generate_session(request_token, api_secret=self.api_secret)
        access_token = str(session.get("access_token") or "")
        if not access_token:
            raise KiteSessionError("Kite did not return an access token")
        self.access_token = access_token
        self.persist_session(access_token)
        kite.set_access_token(access_token)
        return access_token

    def set_access_token(self, access_token: str) -> None:
        if not access_token:
            raise KiteSessionError("access_token is required")
        self.access_token = access_token
        self._session_profile = None
        self._session_profile_checked_at = None
        if hasattr(self, "_quote_cache_many"):
            self._quote_cache_many.clear()
        self._client().set_access_token(access_token)

    def _client(self) -> Any:
        if self._kite is None:
            self._kite = self._KiteConnect(api_key=self.api_key)
            self._kite.set_session_expiry_hook(self.clear_session)
        if self.access_token:
            self._kite.set_access_token(self.access_token)
        return self._kite

    def require_session(self) -> Any:
        kite = self._client()
        if not self.access_token:
            raise KiteSessionError(
                "Kite access token is missing; complete the live login flow"
            )
        if (
            self._session_profile is not None
            and self._session_profile_checked_at is not None
            and (
                datetime.now(timezone.utc)
                - self._session_profile_checked_at.astimezone(timezone.utc)
            ).total_seconds()
            < 60
        ):
            return kite
        try:
            profile = kite.profile()
            if not isinstance(profile, dict):
                raise KiteSessionError("Kite profile response is invalid")
            self._session_profile = profile
            self._session_profile_checked_at = datetime.now(timezone.utc)
        except Exception as exc:
            raise KiteSessionError("Kite session is unavailable or expired") from exc
        return kite

    def profile(self) -> dict[str, Any]:
        self.require_session()
        result = self._session_profile
        if not isinstance(result, dict):
            raise KiteSessionError("Kite profile response is invalid")
        return result

    def instruments(self, exchange: str) -> list[dict[str, Any]]:
        kite = self.require_session()
        cache_key = exchange.upper()
        cached = self._instrument_cache.get(cache_key)
        if cached is not None:
            cached_at, cached_rows = cached
            if time.monotonic() - cached_at < 300:
                return [dict(row) for row in cached_rows]
        result = kite.instruments(exchange=exchange)
        if not isinstance(result, list):
            raise KiteSessionError("Kite instrument response is invalid")
        self._instrument_cache[cache_key] = (time.monotonic(), result)
        return result

    def refresh_instruments(self, exchange: str) -> list[dict[str, Any]]:
        self._instrument_cache.pop(exchange.upper(), None)
        return self.instruments(exchange)

    def instrument_snapshot(self, exchange: str) -> dict[str, Any]:
        rows = self.instruments(exchange)
        digest = hashlib.sha256(
            json.dumps(
                sorted(
                    (
                        str(row.get("exchange") or ""),
                        str(row.get("tradingsymbol") or ""),
                        str(row.get("instrument_token") or ""),
                        str(row.get("expiry") or ""),
                        str(row.get("strike") or ""),
                        str(row.get("instrument_type") or ""),
                        str(row.get("lot_size") or ""),
                        str(row.get("tick_size") or ""),
                        str(row.get("freeze_qty") or ""),
                    )
                    for row in rows
                ),
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return {
            "status": "valid",
            "exchange": exchange.upper(),
            "count": len(rows),
            "snapshot_hash": digest,
            "captured_at": datetime.now(timezone.utc).isoformat(),
        }

    def resolve_instrument(
        self,
        exchange: str,
        *,
        tradingsymbol: str | None = None,
        instrument_token: int | None = None,
        expiry: str | None = None,
        strike: float | None = None,
        option_type: str | None = None,
    ) -> dict[str, Any]:
        rows = self.instruments(exchange)
        matches: list[dict[str, Any]] = []
        for row in rows:
            row_symbol = str(row.get("tradingsymbol") or "").upper()
            if tradingsymbol is not None and row_symbol != tradingsymbol.upper():
                continue
            if (
                instrument_token is not None
                and int(row.get("instrument_token") or 0) != instrument_token
            ):
                continue
            if expiry is not None and str(row.get("expiry"))[:10] != expiry:
                continue
            if strike is not None and float(row.get("strike") or 0) != strike:
                continue
            if option_type is not None:
                row_type = str(row.get("instrument_type") or "").upper()
                if row_type != option_type.upper():
                    continue
            matches.append(row)
        if len(matches) != 1:
            raise KiteSessionError(
                f"Instrument resolution is {'ambiguous' if len(matches) > 1 else 'not found'} "
                f"for {exchange}; matched {len(matches)} instruments"
            )
        return dict(matches[0])

    def ltp(self, exchange_symbols: list[str]) -> dict[str, dict[str, Any]]:
        kite = self.require_session()
        qualified = [item if ":" in item else item for item in exchange_symbols]
        result = kite.ltp(qualified)
        if not isinstance(result, dict):
            raise KiteSessionError("Kite LTP response is invalid")
        return result

    def ohlc(self, exchange_symbols: list[str]) -> dict[str, dict[str, Any]]:
        kite = self.require_session()
        qualified = [item if ":" in item else item for item in exchange_symbols]
        result = kite.ohlc(qualified)
        if not isinstance(result, dict):
            raise KiteSessionError("Kite OHLC response is invalid")
        return result

    def quote(self, exchange: str, tradingsymbol: str) -> KiteQuote:
        kite = self.require_session()
        qualified = f"{exchange}:{tradingsymbol}"
        result = kite.quote([qualified])
        row = result.get(qualified) if isinstance(result, dict) else None
        if not isinstance(row, dict):
            raise KiteSessionError(f"Kite quote unavailable for {qualified}")

        last_price = float(row.get("last_price") or 0)
        if last_price <= 0:
            raise KiteSessionError(f"Kite quote has no positive price for {qualified}")

        depth = row.get("depth") or {}
        buy = depth.get("buy") or []
        sell = depth.get("sell") or []
        bid = float(buy[0].get("price")) if buy else None
        ask = float(sell[0].get("price")) if sell else None
        timestamp = row.get("exchange_timestamp") or row.get("timestamp")
        parsed_timestamp: datetime | None = None
        if isinstance(timestamp, datetime):
            parsed_timestamp = timestamp
        elif isinstance(timestamp, str):
            try:
                parsed_timestamp = datetime.fromisoformat(
                    timestamp.replace("Z", "+00:00")
                )
            except ValueError:
                parsed_timestamp = None

        return KiteQuote(
            tradingsymbol=tradingsymbol,
            exchange=exchange,
            last_price=last_price,
            bid=bid,
            ask=ask,
            timestamp=parsed_timestamp,
            raw=row,
        )

    def quote_many(self, exchange_symbols: list[str]) -> dict[str, dict[str, Any]]:
        kite = self.require_session()
        qualified = [item if ":" in item else f"{item}" for item in exchange_symbols]
        cache_key = tuple(sorted(set(qualified)))
        cached = getattr(self, "_quote_cache_many", {}).get(cache_key)
        if cached is not None:
            cached_at, cached_value = cached
            if time.monotonic() - cached_at < 5:
                return dict(cached_value)

        combined: dict[str, dict[str, Any]] = {}
        for start in range(0, len(qualified), 20):
            chunk = qualified[start : start + 20]
            try:
                result = kite.quote(chunk)
                if isinstance(result, dict):
                    combined.update(
                        {
                            key: value
                            for key, value in result.items()
                            if isinstance(key, str) and isinstance(value, dict)
                        }
                    )
                    continue
            except Exception:
                pass

            for item in chunk:
                try:
                    result = kite.quote([item])
                    if isinstance(result, dict):
                        row = result.get(item)
                        if isinstance(row, dict):
                            combined[item] = row
                except Exception:
                    continue

        if not hasattr(self, "_quote_cache_many"):
            self._quote_cache_many: dict[
                tuple[str, ...],
                tuple[float, dict[str, dict[str, Any]]],
            ] = {}
        self._quote_cache_many[cache_key] = (time.monotonic(), combined)
        return combined

    def historical(
        self,
        instrument_token: int,
        *,
        start: datetime,
        end: datetime,
        interval: str = "day",
        continuous: bool = False,
        oi: bool = False,
    ) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.historical_data(
            instrument_token,
            start,
            end,
            interval,
            continuous=continuous,
            oi=oi,
        )
        return result if isinstance(result, list) else []

    def trigger_range(
        self,
        transaction_type: Literal["BUY", "SELL"],
        exchange_symbols: list[str],
    ) -> dict[str, dict[str, Any]]:
        kite = self.require_session()
        result = kite.trigger_range(transaction_type, exchange_symbols)
        if not isinstance(result, dict):
            raise KiteSessionError("Kite trigger-range response is invalid")
        return result

    def margins(self, segment: str | None = None) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.margins(segment) if segment else kite.margins()
        if not isinstance(result, dict):
            raise KiteSessionError("Kite margin response is invalid")
        return result

    def order_margins(
        self,
        orders: list[dict[str, Any]],
        *,
        basket: bool = False,
        consider_positions: bool = True,
        mode: str | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        kite = self.require_session()
        if basket:
            result = kite.basket_order_margins(
                orders,
                consider_positions=consider_positions,
                mode=mode,
            )
        else:
            result = kite.order_margins(orders)
        return result

    def positions(self) -> dict[str, list[dict[str, Any]]]:
        kite = self.require_session()
        result = kite.positions()
        if not isinstance(result, dict):
            raise KiteSessionError("Kite position response is invalid")
        return result

    def holdings(self) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.holdings()
        return result if isinstance(result, list) else []

    def orders(self) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.orders()
        return result if isinstance(result, list) else []

    def order_history(self, order_id: str) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.order_history(order_id)
        return result if isinstance(result, list) else []

    def order_trades(self, order_id: str) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.order_trades(order_id)
        return result if isinstance(result, list) else []

    def trades(self) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.trades()
        return result if isinstance(result, list) else []

    def auction_instruments(self) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.get_auction_instruments()
        return result if isinstance(result, list) else []

    def convert_position(
        self,
        *,
        exchange: str,
        tradingsymbol: str,
        transaction_type: Literal["BUY", "SELL"],
        position_type: Literal["day", "overnight"],
        quantity: int,
        old_product: str,
        new_product: str,
    ) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.convert_position(
            exchange=exchange,
            tradingsymbol=tradingsymbol,
            transaction_type=transaction_type,
            position_type=position_type,
            quantity=quantity,
            old_product=old_product,
            new_product=new_product,
        )
        if not isinstance(result, dict):
            raise KiteSessionError("Kite position conversion response is invalid")
        return result

    def place_order(self, request: KiteOrderRequest) -> str:
        kite = self.require_session()
        kwargs: dict[str, Any] = {
            "variety": "regular",
            "exchange": request.exchange,
            "tradingsymbol": request.tradingsymbol,
            "transaction_type": request.transaction_type,
            "quantity": request.quantity,
            "product": request.product,
            "order_type": request.order_type,
            "validity": request.validity,
        }
        if request.price is not None:
            kwargs["price"] = request.price
        if request.trigger_price is not None:
            kwargs["trigger_price"] = request.trigger_price
        if request.validity_ttl is not None:
            kwargs["validity_ttl"] = request.validity_ttl
        if request.tag:
            kwargs["tag"] = request.tag[:20]

        try:
            response = kite.place_order(**kwargs)
        except Exception as exc:
            raise KiteOrderError("Kite order submission failed") from exc
        if isinstance(response, dict):
            order_id = str(response.get("order_id") or "")
        else:
            order_id = str(response or "")
        if not order_id:
            raise KiteOrderError("Kite did not return an order ID")
        return order_id

    def modify_order(
        self,
        *,
        order_id: str,
        quantity: int | None = None,
        price: float | None = None,
        trigger_price: float | None = None,
        order_type: str | None = None,
        validity: str | None = None,
    ) -> str:
        kite = self.require_session()
        kwargs: dict[str, Any] = {}
        if quantity is not None:
            kwargs["quantity"] = quantity
        if price is not None:
            kwargs["price"] = price
        if trigger_price is not None:
            kwargs["trigger_price"] = trigger_price
        if order_type is not None:
            kwargs["order_type"] = order_type
        if validity is not None:
            kwargs["validity"] = validity
        response = kite.modify_order(
            variety="regular",
            order_id=order_id,
            **kwargs,
        )
        if isinstance(response, dict):
            return str(response.get("order_id") or order_id)
        return str(response or order_id)

    def cancel_order(self, order_id: str) -> str:
        kite = self.require_session()
        response = kite.cancel_order(
            variety="regular",
            order_id=order_id,
        )
        if isinstance(response, dict):
            return str(response.get("order_id") or order_id)
        return str(response or order_id)

    def gtts(self) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.get_gtts()
        return result if isinstance(result, list) else []

    def gtt(self, trigger_id: int) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.get_gtt(trigger_id)
        if not isinstance(result, dict):
            raise KiteSessionError("Kite GTT response is invalid")
        return result

    def place_gtt(
        self,
        *,
        trigger_type: Literal["single", "two-leg"],
        tradingsymbol: str,
        exchange: str,
        trigger_values: list[float],
        last_price: float,
        orders: list[dict[str, Any]],
    ) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.place_gtt(
            trigger_type=trigger_type,
            tradingsymbol=tradingsymbol,
            exchange=exchange,
            trigger_values=trigger_values,
            last_price=last_price,
            orders=orders,
        )
        if not isinstance(result, dict):
            raise KiteSessionError("Kite GTT placement response is invalid")
        return result

    def modify_gtt(
        self,
        *,
        trigger_id: int,
        trigger_type: Literal["single", "two-leg"],
        tradingsymbol: str,
        exchange: str,
        trigger_values: list[float],
        last_price: float,
        orders: list[dict[str, Any]],
    ) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.modify_gtt(
            trigger_id=trigger_id,
            trigger_type=trigger_type,
            tradingsymbol=tradingsymbol,
            exchange=exchange,
            trigger_values=trigger_values,
            last_price=last_price,
            orders=orders,
        )
        if not isinstance(result, dict):
            raise KiteSessionError("Kite GTT modification response is invalid")
        return result

    def delete_gtt(self, trigger_id: int) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.delete_gtt(trigger_id)
        return result if isinstance(result, dict) else {}

    def virtual_contract_note(
        self,
        orders: list[dict[str, Any]],
    ) -> dict[str, Any] | list[dict[str, Any]]:
        kite = self.require_session()
        return kite.get_virtual_contract_note(orders)

    def place_autoslice_order(self, request: KiteOrderRequest) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.place_autoslice_order(
            variety="regular",
            exchange=request.exchange,
            tradingsymbol=request.tradingsymbol,
            transaction_type=request.transaction_type,
            quantity=request.quantity,
            product=request.product,
            order_type=request.order_type,
            price=request.price,
            trigger_price=request.trigger_price,
            validity=request.validity,
            validity_ttl=request.validity_ttl,
            tag=request.tag[:20] if request.tag else None,
        )
        if not isinstance(result, dict):
            raise KiteOrderError("Kite autoslice order returned an invalid response")
        return result

    def invalidate_access_token(self) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.invalidate_access_token(self.access_token)
        self.clear_session()
        return result if isinstance(result, dict) else {}

    def renew_access_token(
        self,
        refresh_token: str,
    ) -> dict[str, Any]:
        if not self.api_secret:
            raise KiteConfigurationError("KITE_API_SECRET is required")
        kite = self._client()
        result = kite.renew_access_token(
            refresh_token=refresh_token,
            api_secret=self.api_secret,
        )
        if not isinstance(result, dict):
            raise KiteSessionError(
                "Kite access-token renewal returned an invalid response"
            )
        access_token = str(result.get("access_token") or "")
        if access_token:
            self.persist_session(access_token)
        return result

    def invalidate_refresh_token(self, refresh_token: str) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.invalidate_refresh_token(refresh_token)
        return result if isinstance(result, dict) else {}

    def set_session_expiry_hook(self, callback: Any) -> None:
        kite = self._client()
        kite.set_session_expiry_hook(callback)

    def mf_orders(self, order_id: str | None = None) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.mf_orders(order_id)
        return result if isinstance(result, list) else []

    def place_mf_order(
        self,
        *,
        tradingsymbol: str,
        transaction_type: Literal["BUY", "SELL"],
        quantity: int | None = None,
        amount: float | None = None,
        tag: str | None = None,
    ) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.place_mf_order(
            tradingsymbol=tradingsymbol,
            transaction_type=transaction_type,
            quantity=quantity,
            amount=amount,
            tag=tag,
        )
        if not isinstance(result, dict):
            raise KiteSessionError("Kite mutual-fund order response is invalid")
        return result

    def cancel_mf_order(self, order_id: str) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.cancel_mf_order(order_id)
        return result if isinstance(result, dict) else {}

    def mf_sips(self, sip_id: str | None = None) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.mf_sips(sip_id)
        return result if isinstance(result, list) else []

    def place_mf_sip(
        self,
        *,
        tradingsymbol: str,
        amount: float,
        instalments: int,
        frequency: str,
        initial_amount: float | None = None,
        instalment_day: int | None = None,
        tag: str | None = None,
    ) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.place_mf_sip(
            tradingsymbol=tradingsymbol,
            amount=amount,
            instalments=instalments,
            frequency=frequency,
            initial_amount=initial_amount,
            instalment_day=instalment_day,
            tag=tag,
        )
        if not isinstance(result, dict):
            raise KiteSessionError("Kite mutual-fund SIP response is invalid")
        return result

    def modify_mf_sip(
        self,
        *,
        sip_id: str,
        amount: float | None = None,
        status: str | None = None,
        instalments: int | None = None,
        frequency: str | None = None,
    ) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.modify_mf_sip(
            sip_id=sip_id,
            amount=amount,
            status=status,
            instalments=instalments,
            frequency=frequency,
        )
        return result if isinstance(result, dict) else {}

    def cancel_mf_sip(self, sip_id: str) -> dict[str, Any]:
        kite = self.require_session()
        result = kite.cancel_mf_sip(sip_id)
        return result if isinstance(result, dict) else {}

    def mf_holdings(self) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.mf_holdings()
        return result if isinstance(result, list) else []

    def mf_instruments(self) -> list[dict[str, Any]]:
        kite = self.require_session()
        result = kite.mf_instruments()
        return result if isinstance(result, list) else []

    def start_ticker(self) -> dict[str, Any]:
        if not self.access_token:
            raise KiteSessionError("Kite access token is missing; ticker cannot start.")
        if self._ticker_manager is None:
            self._ticker_manager = KiteTickerManager(
                self.api_key,
                self.access_token,
            )
        self._ticker_manager.start()
        return self._ticker_manager.status()

    def stop_ticker(self) -> dict[str, Any]:
        if self._ticker_manager is None:
            return {
                "connected": False,
                "subscribed_tokens": [],
                "tick_count": 0,
                "last_error": None,
            }
        self._ticker_manager.stop()
        return self._ticker_manager.status()

    def subscribe_ticker(
        self,
        instrument_tokens: list[int],
        mode: str = "full",
    ) -> dict[str, Any]:
        if self._ticker_manager is None:
            raise KiteSessionError(
                "KiteTicker is not started; call ticker start before subscribe."
            )
        self._ticker_manager.subscribe(instrument_tokens, mode)
        return self._ticker_manager.status()

    def unsubscribe_ticker(
        self,
        instrument_tokens: list[int],
    ) -> dict[str, Any]:
        if self._ticker_manager is None:
            raise KiteSessionError("KiteTicker is not started.")
        self._ticker_manager.unsubscribe(instrument_tokens)
        return self._ticker_manager.status()

    def ticker_status(self) -> dict[str, Any]:
        if self._ticker_manager is None:
            return {
                "connected": False,
                "subscribed_tokens": [],
                "tick_count": 0,
                "last_error": None,
            }
        return self._ticker_manager.status()

    def ticker_ticks(self) -> dict[int, dict[str, Any]]:
        if self._ticker_manager is None:
            return {}
        return self._ticker_manager.ticks()
