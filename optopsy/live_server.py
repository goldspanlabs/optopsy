"""Live FastAPI server for OptionTrading.AmoSave."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import wraps
from math import erf, exp, log, pi, sqrt
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

import optopsy as op
from optopsy.broker.kite import (
    KiteBroker,
    KiteConfigurationError,
    KiteOrderRequest,
    KiteSessionError,
)
from optopsy.live import (
    CSVHistoricalOptionChainProvider,
    ProviderStatus,
    TradeLeg,
    build_strategy_trade_plan,
)
from optopsy.live_repository import LiveExecutionRepository

_LIVE_PROCESS_MUTATION_LOCK = threading.RLock()
_IST = timezone(timedelta(hours=5, minutes=30))
_INDEX_SPOT_SYMBOLS = {
    "NIFTY": "NSE:NIFTY 50",
    "BANKNIFTY": "NSE:NIFTY BANK",
    "FINNIFTY": "NSE:NIFTY FIN SERVICE",
    "MIDCPNIFTY": "NSE:NIFTY MID SELECT",
}


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _black_scholes_price(
    spot: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float,
    option_type: str,
) -> float:
    square_root_time = sqrt(time_to_expiry)
    d1 = (
        log(spot / strike)
        + (risk_free_rate + 0.5 * volatility * volatility) * time_to_expiry
    ) / (volatility * square_root_time)
    d2 = d1 - volatility * square_root_time
    discounted_strike = strike * exp(-risk_free_rate * time_to_expiry)
    if option_type == "PE":
        return discounted_strike * _normal_cdf(-d2) - spot * _normal_cdf(-d1)
    return spot * _normal_cdf(d1) - discounted_strike * _normal_cdf(d2)


def _option_metrics(
    *,
    spot: float,
    strike: float,
    expiry: str,
    option_type: str,
    premium: float,
    counterpart_premium: float | None = None,
    now: datetime | None = None,
    risk_free_rate: float = 0.065,
) -> dict[str, float]:
    if spot <= 0 or strike <= 0 or premium <= 0 or option_type not in {"CE", "PE"}:
        return {}
    try:
        expires_at = datetime.strptime(expiry[:10], "%Y-%m-%d").replace(
            hour=15, minute=30, tzinfo=_IST
        )
    except (TypeError, ValueError):
        return {}
    current = now or datetime.now(timezone.utc)
    time_to_expiry = (expires_at - current).total_seconds() / (365.0 * 86400.0)
    if time_to_expiry <= 0:
        return {}

    discounted_strike = strike * exp(-risk_free_rate * time_to_expiry)
    intrinsic = (
        max(spot - discounted_strike, 0.0)
        if option_type == "CE"
        else max(discounted_strike - spot, 0.0)
    )
    valuation_premium = premium
    if premium <= intrinsic and counterpart_premium is not None:
        valuation_premium = (
            counterpart_premium + discounted_strike - spot
            if option_type == "PE"
            else counterpart_premium + spot - discounted_strike
        )
    if valuation_premium <= intrinsic:
        return {}
    else:
        low, high = 0.0001, 5.0
        for _ in range(80):
            volatility = (low + high) / 2.0
            estimate = _black_scholes_price(
                spot,
                strike,
                time_to_expiry,
                volatility,
                risk_free_rate,
                option_type,
            )
            if estimate < valuation_premium:
                low = volatility
            else:
                high = volatility
        volatility = (low + high) / 2.0

    if volatility <= 0:
        return {}
    square_root_time = sqrt(time_to_expiry)
    d1 = (
        log(spot / strike)
        + (risk_free_rate + 0.5 * volatility * volatility) * time_to_expiry
    ) / (volatility * square_root_time)
    d2 = d1 - volatility * square_root_time
    normal_pdf = exp(-0.5 * d1 * d1) / sqrt(2.0 * pi)
    gamma = normal_pdf / (spot * volatility * square_root_time)
    vega = spot * normal_pdf * square_root_time / 100.0
    first_theta_term = -spot * normal_pdf * volatility / (2.0 * square_root_time)
    if option_type == "CE":
        delta = _normal_cdf(d1)
        theta = (
            first_theta_term
            - risk_free_rate
            * strike
            * exp(-risk_free_rate * time_to_expiry)
            * _normal_cdf(d2)
        ) / 365.0
    else:
        delta = _normal_cdf(d1) - 1.0
        theta = (
            first_theta_term
            + risk_free_rate
            * strike
            * exp(-risk_free_rate * time_to_expiry)
            * _normal_cdf(-d2)
        ) / 365.0
    return {
        "implied_volatility": volatility,
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
    }


def _underlying_quote_symbol(exchange: str, underlying: str) -> str:
    normalized = underlying.strip().upper()
    mapped = _INDEX_SPOT_SYMBOLS.get(normalized)
    if mapped:
        return mapped
    return f"{'NSE' if exchange == 'NFO' else 'BSE' if exchange == 'BFO' else exchange}:{normalized}"


def _previous_session_oi(current: Any, contracts: list[dict[str, Any]]) -> None:
    historical = getattr(current, "historical", None)
    if not callable(historical) or not contracts or len(contracts) > 100:
        for contract in contracts:
            contract["oi_change_status"] = "unavailable"
        return

    now = datetime.now(_IST)
    cache = getattr(current, "_option_oi_baseline_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        current._option_oi_baseline_cache = cache
    cache_lock = threading.Lock()

    def load_baseline(contract: dict[str, Any]) -> tuple[dict[str, Any], float | None]:
        token = int(contract.get("instrument_token") or 0)
        quote_timestamp = contract.get("exchange_timestamp") or contract.get(
            "timestamp"
        )
        if isinstance(quote_timestamp, datetime):
            quote_date = quote_timestamp.astimezone(_IST).date()
        else:
            try:
                quote_date = (
                    datetime.fromisoformat(str(quote_timestamp)).astimezone(_IST).date()
                )
            except (TypeError, ValueError):
                quote_date = now.date()
        cache_key = (token, quote_date.isoformat())
        with cache_lock:
            cached = cache.get(cache_key)
        if cached is not None:
            return contract, cached
        try:
            candles = historical(
                token,
                start=now - timedelta(days=10),
                end=now,
                interval="day",
                continuous=False,
                oi=True,
            )
        except Exception:
            return contract, None
        baseline: float | None = None
        for candle in reversed(candles):
            candle_date = candle.get("date")
            if isinstance(candle_date, datetime):
                trading_date = candle_date.date()
            else:
                try:
                    trading_date = datetime.fromisoformat(str(candle_date)).date()
                except ValueError:
                    continue
            if trading_date >= quote_date or candle.get("oi") is None:
                continue
            baseline = float(candle["oi"])
            break
        with cache_lock:
            cache[cache_key] = baseline
        return contract, baseline

    with ThreadPoolExecutor(max_workers=3) as executor:
        for contract, baseline in executor.map(load_baseline, contracts):
            if baseline is None:
                contract["oi_change_status"] = "unavailable"
                continue
            current_oi = float(contract.get("oi") or 0)
            absolute = current_oi - baseline
            contract["oi_baseline"] = baseline
            contract["oi_change"] = absolute
            contract["oi_change_percentage"] = (
                absolute / baseline * 100.0 if baseline > 0 else None
            )
            contract["oi_change_status"] = "available"


def _infer_strike_stride(strikes: list[float]) -> float:
    if len(strikes) < 2:
        return 0.0
    differences = sorted(
        {
            round(right - left, 8)
            for left, right in zip(strikes, strikes[1:])
            if right > left
        }
    )
    if not differences:
        return 0.0
    smallest = differences[0]
    positive = [value for value in differences if value >= smallest]
    return min(positive, key=lambda value: (abs(value - smallest), value))


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _market_hours_open(exchange: str, now: datetime | None = None) -> bool:
    current = now or _utc_now()
    ist = current.astimezone(timezone.utc).astimezone(
        timezone(timedelta(hours=5, minutes=30))
    )
    if ist.weekday() >= 5:
        return False
    minutes = ist.hour * 60 + ist.minute
    windows = {
        "NSE": (555, 930),
        "BSE": (555, 930),
        "NFO": (555, 930),
        "BFO": (555, 930),
        "CDS": (540, 1015),
        "MCX": (540, 1415),
    }
    start, end = windows.get(exchange.upper(), (555, 930))
    return start <= minutes <= end


def _find_float(value: Any, keys: set[str]) -> float | None:
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).strip().lower()
            if normalized in keys:
                try:
                    numeric = float(item)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(numeric):
                    return numeric
        for item in value.values():
            found = _find_float(item, keys)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_float(item, keys)
            if found is not None:
                return found
    return None


def _available_margin(margins: Any) -> float:
    if not isinstance(margins, dict):
        return 0.0
    equity = margins.get("equity")
    available = _find_float(
        equity if isinstance(equity, dict) else margins,
        {
            "available",
            "cash",
            "live_balance",
            "net",
            "available_margin",
        },
    )
    return max(0.0, float(available or 0.0))


def _required_margin(result: Any) -> float:
    if isinstance(result, dict):
        for key in (
            "total",
            "required",
            "total_required",
            "total_margin",
            "final_margin",
            "initial_margin",
        ):
            if key in result:
                try:
                    numeric = float(result[key])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(numeric):
                    return numeric
        found = _find_float(
            result,
            {
                "required_margin",
                "total_required",
                "total",
                "initial_margin",
                "final_margin",
            },
        )
        return max(0.0, float(found or 0.0))
    if isinstance(result, list):
        return sum(max(0.0, _required_margin(item)) for item in result)
    return 0.0


def _quote_fresh(timestamp: datetime | None, *, max_age_seconds: int) -> bool:
    if timestamp is None:
        return False
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    age = (_utc_now() - timestamp.astimezone(timezone.utc)).total_seconds()
    return 0 <= age <= max_age_seconds


def _exit_gtt_plan(
    *,
    entry_price: float,
    side: str,
    stop_loss: float | None,
    take_profit: float | None,
) -> list[dict[str, Any]]:
    if stop_loss is None and take_profit is None:
        return []
    if not math.isfinite(entry_price) or entry_price <= 0:
        raise ValueError("Exit protection requires a positive finite entry price.")

    stop_value = None
    target_value = None
    if stop_loss is not None:
        stop_value = (
            entry_price + float(stop_loss)
            if side == "BUY"
            else entry_price - float(stop_loss)
        )
        if not math.isfinite(stop_value) or stop_value <= 0:
            raise ValueError("Stop-loss produces a non-positive exit price.")
    if take_profit is not None:
        target_value = (
            entry_price + float(take_profit)
            if side == "BUY"
            else entry_price - float(take_profit)
        )
        if not math.isfinite(target_value) or target_value <= 0:
            raise ValueError("Take-profit produces a non-positive exit price.")

    if stop_value is not None and target_value is not None:
        return [
            {
                "trigger_type": "two-leg",
                "trigger_values": sorted([stop_value, target_value]),
                "exit_type": "BRACKET",
            }
        ]
    if stop_value is not None:
        return [
            {
                "trigger_type": "single",
                "trigger_values": [stop_value],
                "exit_type": "STOP",
            }
        ]
    if target_value is not None:
        return [
            {
                "trigger_type": "single",
                "trigger_values": [target_value],
                "exit_type": "TARGET",
            }
        ]
    return []


def _preview_hash(value: dict[str, Any]) -> str:
    canonical = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _broker_order_tag(
    intent_id: str, leg_index: int, *, compensating: bool = False
) -> str:
    source = f"{intent_id}:{leg_index}:{'exit' if compensating else 'entry'}"
    prefix = "ox" if compensating else "ot"
    return f"{prefix}{hashlib.sha256(source.encode('utf-8')).hexdigest()[:18]}"


G1_SEGMENT_CONFIG = {
    "NSE": {"market": "equity", "options": False, "cash": True},
    "BSE": {"market": "equity", "options": False, "cash": True},
    "NFO": {"market": "derivatives", "options": True, "cash": False},
    "BFO": {"market": "derivatives", "options": True, "cash": False},
    "MCX": {"market": "commodity", "options": True, "cash": False},
    "CDS": {"market": "currency", "options": True, "cash": False},
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class KiteExchangeRequest(StrictModel):
    request_token: str | None = Field(default=None, min_length=1, max_length=512)
    callback_url: str | None = Field(default=None, min_length=1, max_length=2048)


class KiteCredentialsRequest(StrictModel):
    api_key: str = Field(min_length=1, max_length=128)
    api_secret: str = Field(min_length=1, max_length=256)


class KiteRenewRequest(StrictModel):
    refresh_token: str = Field(min_length=1, max_length=512)


class LiveLegRequest(StrictModel):
    exchange: Literal["NSE", "BSE", "NFO", "BFO", "MCX", "CDS"]
    tradingsymbol: str = Field(min_length=1, max_length=80)
    instrument_token: int | None = Field(default=None, gt=0)
    expiry: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    strike: float | None = Field(default=None, gt=0)
    option_type: Literal["CE", "PE"] | None = None
    side: Literal["BUY", "SELL"]
    lots: int = Field(default=1, gt=0, le=10000)
    order_type: Literal["MARKET", "LIMIT", "SL", "SL-M"] = "MARKET"
    limit_price: float | None = Field(default=None, gt=0)
    trigger_price: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, lt=0)
    take_profit: float | None = Field(default=None, gt=0)
    product: Literal["MIS", "NRML"] = "NRML"
    validity: Literal["DAY", "IOC", "TTL"] = "DAY"
    validity_ttl: int | None = Field(default=None, ge=1, le=1440)


class LivePreviewRequest(StrictModel):
    exchange: Literal["NSE", "BSE", "NFO", "BFO", "MCX", "CDS"]
    underlying: str = Field(min_length=1, max_length=32)
    strategy: str = Field(default="MANUAL", min_length=1, max_length=64)
    legs: list[LiveLegRequest]
    idempotency_key: str = Field(min_length=1, max_length=64)


class LiveExecuteRequest(StrictModel):
    preview_id: str = Field(min_length=16, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=64)
    preview_hash: str = Field(min_length=64, max_length=64)


class LiveKillSwitchRequest(StrictModel):
    enabled: bool
    reason: str = Field(default="", max_length=512)


class LiveExecutionControlRequest(StrictModel):
    enabled: bool
    reason: str = Field(default="", max_length=512)


class OptopsySimulationRequest(StrictModel):
    data_path: str = Field(min_length=1, max_length=2048)
    exchange: Literal["NSE", "BSE", "NFO", "BFO", "MCX", "CDS"] = "NFO"
    underlying: str = Field(min_length=1, max_length=32)
    strategy: str = Field(min_length=1, max_length=64)
    start: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    end: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    expiry: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    capital: float = Field(default=100000.0, gt=0)
    quantity: int = Field(default=1, gt=0)
    max_positions: int = Field(default=1, gt=0)
    multiplier: int = Field(default=100, gt=0)
    selector: Literal[
        "nearest",
        "highest_premium",
        "lowest_premium",
        "first",
    ] = "nearest"
    max_entry_dte: int | None = Field(default=None, gt=0)
    exit_dte: int | None = Field(default=None, ge=0)
    stop_loss: float | None = Field(default=None, lt=0)
    take_profit: float | None = Field(default=None, gt=0)
    max_hold_days: int | None = Field(default=None, gt=0)
    idempotency_key: str = Field(min_length=1, max_length=64)


class KiteGTTOrder(StrictModel):
    transaction_type: Literal["BUY", "SELL"]
    quantity: int = Field(gt=0)
    order_type: Literal["MARKET", "LIMIT", "SL", "SL-M"]
    product: Literal["MIS", "NRML", "CNC", "MTF"]
    price: float = Field(gt=0)


class KiteGTTRequest(StrictModel):
    trigger_type: Literal["single", "two-leg"]
    tradingsymbol: str = Field(min_length=1, max_length=80)
    exchange: Literal["NSE", "BSE", "NFO", "BFO", "MCX", "CDS"]
    trigger_values: list[float] = Field(min_length=1, max_length=2)
    last_price: float = Field(gt=0)
    orders: list[KiteGTTOrder] = Field(min_length=1, max_length=2)


class KitePositionConvertRequest(StrictModel):
    exchange: Literal["NSE", "BSE", "NFO", "BFO", "MCX", "CDS"]
    tradingsymbol: str = Field(min_length=1, max_length=80)
    transaction_type: Literal["BUY", "SELL"]
    position_type: Literal["day", "overnight"]
    quantity: int = Field(gt=0)
    old_product: Literal["MIS", "NRML", "CNC", "MTF"]
    new_product: Literal["MIS", "NRML", "CNC", "MTF"]


class KiteMarginOrder(StrictModel):
    exchange: Literal["NSE", "BSE", "NFO", "BFO", "MCX", "CDS"]
    tradingsymbol: str = Field(min_length=1, max_length=80)
    transaction_type: Literal["BUY", "SELL"]
    quantity: int = Field(gt=0)
    product: Literal["MIS", "NRML", "CNC", "MTF"]
    order_type: Literal["MARKET", "LIMIT", "SL", "SL-M"]
    price: float | None = Field(default=None, gt=0)
    trigger_price: float | None = Field(default=None, gt=0)
    validity: Literal["DAY", "IOC", "TTL"] = "DAY"


class KiteBasketMarginRequest(StrictModel):
    orders: list[KiteMarginOrder] = Field(min_length=1, max_length=100)
    consider_positions: bool = True
    mode: Literal["compact"] | None = None


class KiteOrderModifyRequest(StrictModel):
    quantity: int | None = Field(default=None, gt=0)
    price: float | None = Field(default=None, gt=0)
    trigger_price: float | None = Field(default=None, gt=0)
    order_type: Literal["MARKET", "LIMIT", "SL", "SL-M"] | None = None
    validity: Literal["DAY", "IOC", "TTL"] | None = None


class KiteAutosliceOrderRequest(StrictModel):
    exchange: Literal["NSE", "BSE", "NFO", "BFO", "MCX", "CDS"]
    tradingsymbol: str = Field(min_length=1, max_length=80)
    transaction_type: Literal["BUY", "SELL"]
    quantity: int = Field(gt=0)
    product: Literal["MIS", "NRML", "CNC", "MTF"] = "NRML"
    order_type: Literal["MARKET", "LIMIT", "SL", "SL-M"] = "MARKET"
    price: float | None = Field(default=None, gt=0)
    trigger_price: float | None = Field(default=None, gt=0)
    validity: Literal["DAY", "IOC", "TTL"] = "DAY"
    validity_ttl: int | None = Field(default=None, gt=0)
    tag: str | None = Field(default=None, max_length=20)


class KiteTickerSubscribeRequest(StrictModel):
    instrument_tokens: list[int] = Field(min_length=1, max_length=3000)
    mode: Literal["full", "quote", "ltp"] = "full"


class LiveIntentStore:
    def __init__(self, repository: LiveExecutionRepository | None = None) -> None:
        self._lock = threading.RLock()
        self._intents: dict[str, dict[str, Any]] = {}
        self._preview_intents: dict[str, str] = {}
        self._idempotency: dict[str, str] = {}
        self.repository = repository

    def get(self, intent_id: str) -> dict[str, Any] | None:
        with self._lock:
            if self.repository is not None:
                repository_intent = self.repository.get_intent(intent_id)
                if repository_intent is not None:
                    intent = dict(repository_intent)
                    self._intents[intent_id] = intent
                    self._preview_intents[str(intent["preview_id"])] = intent_id
                    self._idempotency[str(intent["idempotency_key"])] = intent_id
                    return dict(intent)
            intent = self._intents.get(intent_id)
            return dict(intent) if intent is not None else None

    def get_by_preview_id(self, preview_id: str) -> dict[str, Any] | None:
        with self._lock:
            if self.repository is not None:
                repository_intent = self.repository.get_by_preview_id(preview_id)
                if repository_intent is not None:
                    intent = dict(repository_intent)
                    intent_id = str(intent["intent_id"])
                    self._intents[intent_id] = intent
                    self._preview_intents[preview_id] = intent_id
                    self._idempotency[str(intent["idempotency_key"])] = intent_id
                    return dict(intent)
            intent_id = self._preview_intents.get(preview_id)
            if intent_id is None:
                return None
            intent = self._intents.get(intent_id)
            return dict(intent) if intent is not None else None

    def list_intents(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.repository is not None:
                intents = self.repository.list_intents()
                for intent in intents:
                    intent_id = str(intent["intent_id"])
                    self._intents[intent_id] = dict(intent)
                    self._preview_intents[str(intent["preview_id"])] = intent_id
                    self._idempotency[str(intent["idempotency_key"])] = intent_id
                return [dict(intent) for intent in intents]
            return [dict(intent) for intent in self._intents.values()]

    def load_repository(self) -> None:
        if self.repository is None:
            return
        for intent in self.repository.list_intents():
            self._intents[str(intent["intent_id"])] = dict(intent)
            self._preview_intents[str(intent["preview_id"])] = str(intent["intent_id"])
            self._idempotency[str(intent["idempotency_key"])] = str(intent["intent_id"])

    def save(self, intent: dict[str, Any]) -> None:
        with self._lock:
            intent_id = str(intent["intent_id"])
            preview_id = str(intent["preview_id"])
            existing_preview_intent = self._preview_intents.get(preview_id)
            if (
                existing_preview_intent is not None
                and existing_preview_intent != intent_id
            ):
                raise ValueError("Preview ID belongs to another intent")
            for key in (intent["idempotency_key"],):
                existing = self._idempotency.get(key)
                if existing is not None and existing != intent_id:
                    raise ValueError("Idempotency key belongs to another intent")
                self._idempotency[key] = intent_id
            self._intents[intent_id] = intent
            self._preview_intents[preview_id] = intent_id
            if self.repository is not None:
                self.repository.save_intent(intent)


class OptopsyJobStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._idempotency: dict[str, str] = {}

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def save(self, job: dict[str, Any]) -> None:
        with self._lock:
            job_id = str(job["job_id"])
            idempotency_key = str(job["idempotency_key"])
            existing = self._idempotency.get(idempotency_key)
            if existing is not None and existing != job_id:
                raise ValueError("Idempotency key belongs to another Optopsy job")
            self._idempotency[idempotency_key] = job_id
            self._jobs[job_id] = job


def create_app(
    broker: KiteBroker | None = None,
    live_repository: LiveExecutionRepository | None = None,
) -> FastAPI:
    app = FastAPI(
        title="OptionTrading.AmoSave",
        description="Live Indian and international derivatives trading API",
        version="2.4.2",
    )
    app.add_middleware(
        CORSMiddleware,  # type: ignore[invalid-argument-type]
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
        ],
        allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if broker is None:
        try:
            broker = KiteBroker()
        except KiteConfigurationError:
            broker = None

    live_database_path = (
        os.environ.get(
            "LIVE_DATABASE_PATH",
            ":memory:",
        ).strip()
        or ":memory:"
    )
    if "PYTEST_CURRENT_TEST" in os.environ:
        live_database_path = ":memory:"
    live_repository = live_repository or LiveExecutionRepository(live_database_path)
    intents = LiveIntentStore(live_repository)
    intents.load_repository()
    startup_reconciliation_lock = threading.Lock()
    startup_reconciliation_status = "PENDING"
    live_mutation_lock = _LIVE_PROCESS_MUTATION_LOCK

    def serialize_mutation(endpoint):
        @wraps(endpoint)
        def serialized(*args, **kwargs):
            with live_mutation_lock:
                return endpoint(*args, **kwargs)

        return serialized

    app.state.startup_reconciliation_status = startup_reconciliation_status
    optopsy_jobs = OptopsyJobStore()
    kill_switch_enabled = os.environ.get(
        "LIVE_KILL_SWITCH", "true"
    ).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    kill_switch_reason = os.environ.get(
        "LIVE_KILL_SWITCH_REASON",
        "Live execution is blocked until G0 operator controls are enabled.",
    )
    execution_enabled = os.environ.get(
        "LIVE_EXECUTION_ENABLED",
        "false",
    ).strip().lower() in {"1", "true", "yes", "on"}
    try:
        quote_max_age_seconds = max(
            1,
            int(os.environ.get("LIVE_QUOTE_MAX_AGE_SECONDS", "60").strip() or "60"),
        )
    except ValueError:
        quote_max_age_seconds = 60
    require_market_hours = os.environ.get(
        "LIVE_REQUIRE_MARKET_HOURS",
        "true",
    ).strip().lower() in {"1", "true", "yes", "on"}
    require_ticker = os.environ.get(
        "LIVE_REQUIRE_TICKER",
        "false",
    ).strip().lower() in {"1", "true", "yes", "on"}
    try:
        max_notional_pct = float(
            os.environ.get("LIVE_MAX_NOTIONAL_PCT", "5").strip() or "5"
        )
    except ValueError:
        max_notional_pct = 5.0
    if not math.isfinite(max_notional_pct) or max_notional_pct <= 0:
        max_notional_pct = 5.0
    try:
        daily_loss_limit = float(
            os.environ.get("LIVE_DAILY_LOSS_LIMIT_RUPEES", "0").strip() or "0"
        )
    except ValueError:
        daily_loss_limit = 0.0
    if not math.isfinite(daily_loss_limit) or daily_loss_limit < 0:
        daily_loss_limit = 0.0

    def reconcile_live_intents(current: KiteBroker) -> dict[str, Any]:
        orders = current.orders()
        positions = current.positions()
        trades = current.trades()
        gtts = current.gtts()
        orders_by_id = {
            str(order.get("order_id") or ""): order
            for order in orders
            if order.get("order_id")
        }
        gtts_by_id = {
            str(gtt.get("id") or gtt.get("trigger_id") or ""): gtt
            for gtt in gtts
            if gtt.get("id") or gtt.get("trigger_id")
        }
        trades_by_order: dict[str, list[dict[str, Any]]] = {}
        for trade in trades:
            order_id = str(trade.get("order_id") or "")
            if order_id:
                trades_by_order.setdefault(order_id, []).append(trade)

        reconciled_intents: list[dict[str, Any]] = []
        overall_status = "RECONCILED"
        for intent in intents.list_intents():
            if intent["status"] not in {
                "SUBMITTING",
                "SUBMITTED",
                "PARTIAL_ENTRY",
                "MONITORING",
                "EXIT_SUBMITTING",
                "RECONCILIATION_REQUIRED",
            }:
                reconciled_intents.append(dict(intent))
                continue

            previous_status = intent["status"]
            leg_states: list[str] = []
            for leg_index, leg in enumerate(intent["legs"]):
                order_id = leg.get("order_id")
                if not order_id:
                    leg["status"] = "RECONCILIATION_REQUIRED"
                    leg["reconciliation_status"] = "REQUIRED"
                    leg_states.append("RECONCILIATION_REQUIRED")
                    continue

                broker_order = orders_by_id.get(str(order_id))
                if broker_order is None:
                    leg["status"] = "RECONCILIATION_REQUIRED"
                    leg["reconciliation_status"] = "REQUIRED"
                    leg_states.append("RECONCILIATION_REQUIRED")
                    continue

                quantity = int(leg.get("quantity") or 0)
                status = str(broker_order.get("status") or "").upper()
                filled_quantity = int(
                    broker_order.get("filled_quantity")
                    or broker_order.get("filled_qty")
                    or 0
                )
                average_price = broker_order.get("average_price")
                order_trades = trades_by_order.get(str(order_id), [])
                if order_trades and filled_quantity <= 0:
                    filled_quantity = sum(
                        int(trade.get("quantity") or 0) for trade in order_trades
                    )
                if order_trades:
                    weighted = sum(
                        float(trade.get("average_price") or trade.get("price") or 0)
                        * int(trade.get("quantity") or 0)
                        for trade in order_trades
                    )
                    traded_quantity = sum(
                        int(trade.get("quantity") or 0) for trade in order_trades
                    )
                    if traded_quantity > 0:
                        average_price = weighted / traded_quantity

                leg["fill_quantity"] = filled_quantity
                leg["average_fill_price"] = (
                    float(average_price) if average_price is not None else None
                )
                leg["broker_status"] = status
                if status == "REJECTED":
                    leg["status"] = "REJECTED"
                    leg["reconciliation_status"] = "REQUIRED"
                    leg_states.append("REJECTED")
                elif status == "CANCELLED":
                    leg["status"] = "CANCELLED"
                    leg["reconciliation_status"] = "REQUIRED"
                    leg_states.append("CANCELLED")
                elif filled_quantity >= quantity and quantity > 0:
                    leg["status"] = "FILLED"
                    leg["reconciliation_status"] = "RECONCILED"
                    leg_states.append("FILLED")
                elif filled_quantity > 0:
                    leg["status"] = "PARTIALLY_FILLED"
                    leg["reconciliation_status"] = "REQUIRED"
                    leg_states.append("PARTIALLY_FILLED")
                else:
                    leg["status"] = "SUBMITTED"
                    leg["reconciliation_status"] = "PENDING"
                    leg_states.append("SUBMITTED")

                live_repository.record_event(
                    event_id=f"event-{uuid.uuid4().hex}",
                    intent_id=intent["intent_id"],
                    leg_index=leg_index,
                    order_id=str(order_id),
                    event_type="BROKER_STATE_RECONCILED",
                    payload={
                        "broker_order": broker_order,
                        "trades": order_trades,
                        "fill_quantity": filled_quantity,
                        "average_fill_price": leg["average_fill_price"],
                    },
                    created_at=_utc_now().isoformat(),
                )

                compensation_id = str(leg.get("compensation_order_id") or "")
                if compensation_id:
                    compensation_order = orders_by_id.get(compensation_id)
                    if compensation_order is None:
                        leg["status"] = "COMPENSATING_EXIT_RECONCILIATION_REQUIRED"
                        leg["reconciliation_status"] = "REQUIRED"
                        leg_states[-1] = "COMPENSATION_RECONCILIATION_REQUIRED"
                        continue
                    compensation_quantity = int(
                        compensation_order.get("filled_quantity")
                        or compensation_order.get("filled_qty")
                        or 0
                    )
                    compensation_status = str(
                        compensation_order.get("status") or ""
                    ).upper()
                    if (
                        compensation_status == "COMPLETE"
                        and compensation_quantity >= filled_quantity > 0
                    ):
                        leg["status"] = "COMPENSATED"
                        leg["broker_compensation_status"] = compensation_status
                        leg["compensation_fill_quantity"] = compensation_quantity
                        leg["reconciliation_status"] = "REQUIRED"
                        leg_states[-1] = "COMPENSATED"
                    else:
                        leg["status"] = "COMPENSATING_EXIT_SUBMITTED"
                        leg["broker_compensation_status"] = compensation_status
                        leg["compensation_fill_quantity"] = compensation_quantity
                        leg["reconciliation_status"] = "REQUIRED"
                        leg_states[-1] = "COMPENSATION_PENDING"
                    continue

                exit_gtts = leg.get("exit_gtts") or []
                if (
                    leg.get("stop_loss") is not None
                    or leg.get("take_profit") is not None
                ) and not exit_gtts:
                    leg["exit_protection_status"] = "RECONCILIATION_REQUIRED"
                    leg["reconciliation_status"] = "REQUIRED"
                    leg_states[-1] = "PROTECTION_RECONCILIATION_REQUIRED"

                exit_states: list[str] = []
                exit_order_ids: set[str] = set()
                exit_fill_quantity = 0
                for exit_gtt in exit_gtts:
                    trigger_id = str(
                        exit_gtt.get("trigger_id") or exit_gtt.get("id") or ""
                    )
                    broker_gtt = gtts_by_id.get(trigger_id)
                    if not trigger_id or broker_gtt is None:
                        exit_gtt["broker_status"] = "MISSING"
                        exit_gtt["reconciliation_status"] = "REQUIRED"
                        exit_states.append("RECONCILIATION_REQUIRED")
                        continue

                    broker_gtt_status = str(broker_gtt.get("status") or "").lower()
                    exit_gtt["broker_status"] = broker_gtt_status.upper()
                    exit_gtt["broker_gtt"] = broker_gtt
                    broker_gtt_orders = broker_gtt.get("orders") or []
                    triggered_orders = [
                        order
                        for order in broker_gtt_orders
                        if isinstance(order, dict)
                        and (
                            isinstance(order.get("result"), dict)
                            or order.get("order_id")
                        )
                    ]
                    for broker_gtt_order in triggered_orders:
                        result = broker_gtt_order.get("result") or {}
                        exit_order_id = str(
                            result.get("order_id")
                            or broker_gtt_order.get("order_id")
                            or ""
                        )
                        if exit_order_id:
                            exit_order_ids.add(exit_order_id)
                            exit_order = orders_by_id.get(exit_order_id)
                            if exit_order is not None:
                                exit_fill_quantity += int(
                                    exit_order.get("filled_quantity")
                                    or exit_order.get("filled_qty")
                                    or 0
                                )

                    if broker_gtt_status == "active":
                        exit_gtt["reconciliation_status"] = "RECONCILED"
                        exit_states.append("ACTIVE")
                    elif broker_gtt_status == "triggered":
                        exit_gtt["reconciliation_status"] = "PENDING"
                        triggered_order_ids = {
                            str(
                                (order.get("result") or {}).get("order_id")
                                or order.get("order_id")
                                or ""
                            )
                            for order in triggered_orders
                            if isinstance(order, dict)
                        }
                        triggered_order_ids.discard("")
                        triggered_broker_orders = [
                            orders_by_id[order_id]
                            for order_id in triggered_order_ids
                            if order_id in orders_by_id
                        ]
                        if (
                            triggered_order_ids
                            and len(triggered_broker_orders) == len(triggered_order_ids)
                            and all(
                                str(order.get("status") or "").upper() == "COMPLETE"
                                and int(
                                    order.get("filled_quantity")
                                    or order.get("filled_qty")
                                    or 0
                                )
                                >= filled_quantity
                                > 0
                                for order in triggered_broker_orders
                            )
                        ):
                            exit_gtt["reconciliation_status"] = "RECONCILED"
                            exit_states.append("EXITED")
                        elif any(
                            str(order.get("status") or "").upper()
                            in {"REJECTED", "CANCELLED"}
                            for order in triggered_broker_orders
                        ):
                            exit_gtt["reconciliation_status"] = "REQUIRED"
                            exit_states.append("RECONCILIATION_REQUIRED")
                        else:
                            exit_states.append("EXIT_PENDING")
                    else:
                        exit_gtt["reconciliation_status"] = "REQUIRED"
                        exit_states.append("RECONCILIATION_REQUIRED")

                if exit_order_ids:
                    leg["exit_order_ids"] = sorted(exit_order_ids)
                if exit_fill_quantity > 0:
                    leg["exit_fill_quantity"] = exit_fill_quantity
                if exit_states:
                    if "RECONCILIATION_REQUIRED" in exit_states:
                        leg["exit_protection_status"] = "RECONCILIATION_REQUIRED"
                        leg["reconciliation_status"] = "REQUIRED"
                        leg_states[-1] = "PROTECTION_RECONCILIATION_REQUIRED"
                    elif all(state == "EXITED" for state in exit_states):
                        leg["status"] = "EXITED"
                        leg["exit_protection_status"] = "TRIGGERED"
                        leg["reconciliation_status"] = "RECONCILED"
                        leg_states[-1] = "EXITED"
                    elif "EXIT_PENDING" in exit_states:
                        leg["status"] = "EXIT_SUBMITTED"
                        leg["exit_protection_status"] = "TRIGGERED"
                        leg["reconciliation_status"] = "PENDING"
                        leg_states[-1] = "EXIT_PENDING"
                    else:
                        leg["exit_protection_status"] = "ACTIVE"

            if leg_states and all(state == "FILLED" for state in leg_states):
                intent["status"] = "MONITORING"
                intent["broker"]["reconciliation_status"] = "RECONCILED"
            elif leg_states and all(state == "EXITED" for state in leg_states):
                intent["status"] = "EXITED"
                intent["broker"]["reconciliation_status"] = "RECONCILED"
            elif "EXIT_PENDING" in leg_states:
                intent["status"] = "EXIT_SUBMITTING"
                intent["broker"]["reconciliation_status"] = "PENDING"
                overall_status = "RECONCILIATION_REQUIRED"
            elif "PARTIALLY_FILLED" in leg_states:
                intent["status"] = "PARTIAL_ENTRY"
                intent["broker"]["reconciliation_status"] = "REQUIRED"
                overall_status = "RECONCILIATION_REQUIRED"
            elif (
                "REJECTED" in leg_states
                or "CANCELLED" in leg_states
                or "RECONCILIATION_REQUIRED" in leg_states
            ):
                intent["status"] = "RECONCILIATION_REQUIRED"
                intent["broker"]["reconciliation_status"] = "REQUIRED"
                overall_status = "RECONCILIATION_REQUIRED"
            elif all(state == "SUBMITTED" for state in leg_states):
                intent["status"] = "SUBMITTED"
                intent["broker"]["reconciliation_status"] = "PENDING"
            else:
                intent["status"] = "RECONCILIATION_REQUIRED"
                intent["broker"]["reconciliation_status"] = "REQUIRED"
                overall_status = "RECONCILIATION_REQUIRED"

            intent["updated_at"] = _utc_now().isoformat()
            intents.save(intent)
            live_repository.record_transition(
                transition_id=f"transition-{uuid.uuid4().hex}",
                intent_id=intent["intent_id"],
                previous_status=previous_status,
                next_status=intent["status"],
                reason="Broker order, trade and position reconciliation.",
                payload={"leg_states": leg_states},
                created_at=intent["updated_at"],
            )
            live_repository.save_reconciliation(
                snapshot_id=f"reconciliation-{uuid.uuid4().hex}",
                intent_id=intent["intent_id"],
                status=intent["broker"]["reconciliation_status"],
                payload={
                    "orders": orders,
                    "trades": trades,
                    "positions": positions,
                    "gtts": gtts,
                    "intent": intent,
                },
                created_at=intent["updated_at"],
            )
            reconciled_intents.append(dict(intent))

        return {
            "status": overall_status,
            "orders": orders,
            "positions": positions,
            "trades": trades,
            "gtts": gtts,
            "intents": reconciled_intents,
        }

    def require_broker() -> KiteBroker:
        nonlocal startup_reconciliation_status
        if broker is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "KITE_NOT_CONFIGURED",
                    "message": "Configure KITE_API_KEY and complete Kite login.",
                },
            )
        try:
            broker.require_session()
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "KITE_SESSION_UNAVAILABLE",
                    "message": str(exc),
                },
            ) from exc
        with startup_reconciliation_lock:
            if startup_reconciliation_status != "COMPLETED":
                with live_mutation_lock:
                    try:
                        startup_result = reconcile_live_intents(broker)
                    except Exception as exc:
                        startup_reconciliation_status = "FAILED"
                        app.state.startup_reconciliation_status = (
                            startup_reconciliation_status
                        )
                        raise HTTPException(
                            status_code=503,
                            detail={
                                "code": "KITE_STARTUP_RECONCILIATION_FAILED",
                                "message": str(exc),
                            },
                        ) from exc
                    startup_reconciliation_status = "COMPLETED"
                    app.state.startup_reconciliation_status = (
                        startup_reconciliation_status
                    )
                    app.state.startup_reconciliation = startup_result
        return broker

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "broker": "kite",
            "paper_trading": False,
            "live_trading": True,
        }

    def run_optopsy_simulation(
        payload: OptopsySimulationRequest,
    ) -> dict[str, Any]:
        provider = CSVHistoricalOptionChainProvider(payload.data_path)
        provider_result = provider.get_option_chain(
            payload.exchange,
            payload.underlying,
            start=payload.start or "1900-01-01",
            end=payload.end or "2100-12-31",
            expiry=payload.expiry,
        )
        if provider_result.status != ProviderStatus.VALID:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "HISTORICAL_OPTION_CHAIN_UNAVAILABLE",
                    "message": provider_result.reason
                    or "Historical option-chain data is unavailable.",
                },
            )
        frame = provider_result.data
        if frame is None or getattr(frame, "empty", True):
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "HISTORICAL_OPTION_CHAIN_EMPTY",
                    "message": "Historical option-chain data returned no rows.",
                },
            )

        strategy_fn = getattr(op, payload.strategy, None)
        if not callable(strategy_fn):
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "OPTPSY_STRATEGY_UNKNOWN",
                    "message": f"Unknown Optopsy strategy: {payload.strategy}",
                },
            )

        strategy_kwargs: dict[str, Any] = {}
        if payload.max_entry_dte is not None:
            strategy_kwargs["max_entry_dte"] = payload.max_entry_dte
        if payload.exit_dte is not None:
            strategy_kwargs["exit_dte"] = payload.exit_dte
        if payload.stop_loss is not None:
            strategy_kwargs["stop_loss"] = payload.stop_loss
        if payload.take_profit is not None:
            strategy_kwargs["take_profit"] = payload.take_profit
        if payload.max_hold_days is not None:
            strategy_kwargs["max_hold_days"] = payload.max_hold_days

        try:
            result = op.simulate(
                frame,
                strategy=strategy_fn,
                capital=payload.capital,
                quantity=payload.quantity,
                max_positions=payload.max_positions,
                multiplier=payload.multiplier,
                selector=payload.selector,
                **strategy_kwargs,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "OPTPSY_SIMULATION_FAILED",
                    "message": str(exc),
                },
            ) from exc

        trade_log = _json_safe(result.trade_log.to_dict(orient="records"))
        equity_curve = _json_safe(result.equity_curve.to_dict())
        summary = _json_safe(result.summary)
        job_id = f"optopsy-{uuid.uuid4().hex}"
        job_source = {
            "exchange": payload.exchange,
            "underlying": payload.underlying,
            "strategy": payload.strategy,
            "parameters": {
                "capital": payload.capital,
                "quantity": payload.quantity,
                "max_positions": payload.max_positions,
                "multiplier": payload.multiplier,
                "selector": payload.selector,
                **strategy_kwargs,
            },
            "provider": provider_result.source,
            "provider_status": provider_result.status.value,
            "provider_as_of": (
                provider_result.as_of.isoformat()
                if provider_result.as_of is not None
                else None
            ),
        }
        job_hash = _preview_hash(job_source)
        job = {
            "job_id": job_id,
            "status": "COMPLETED",
            "idempotency_key": payload.idempotency_key,
            "source": job_source,
            "snapshot_hash": job_hash,
            "summary": summary,
            "trade_log": trade_log,
            "equity_curve": equity_curve,
            "created_at": _utc_now().isoformat(),
        }
        optopsy_jobs.save(job)
        return dict(job)

    @app.post("/api/optopsy/simulate")
    def optopsy_simulate(payload: OptopsySimulationRequest) -> dict[str, Any]:
        return run_optopsy_simulation(payload)

    @app.post("/api/optopsy/backtest")
    def optopsy_backtest(payload: OptopsySimulationRequest) -> dict[str, Any]:
        return run_optopsy_simulation(payload)

    @app.get("/api/optopsy/simulations/{job_id}")
    def optopsy_simulation_job(job_id: str) -> dict[str, Any]:
        job = optopsy_jobs.get(job_id)
        if job is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "OPTPSY_JOB_NOT_FOUND",
                    "message": "Optopsy simulation job was not found.",
                },
            )
        return job

    @app.get("/api/optopsy/backtests/{job_id}")
    def optopsy_backtest_job(job_id: str) -> dict[str, Any]:
        return optopsy_simulation_job(job_id)

    @app.get("/api/live/gates")
    def live_gates() -> dict[str, Any]:
        authenticated = False
        if broker is not None:
            try:
                broker.require_session()
                authenticated = True
            except Exception:
                authenticated = False
        return {
            "gate": "G0",
            "authenticated": authenticated,
            "execution_enabled": execution_enabled,
            "kill_switch_enabled": kill_switch_enabled,
            "kill_switch_reason": kill_switch_reason,
            "release_blocked": (
                not execution_enabled or kill_switch_enabled or not authenticated
            ),
        }

    @app.post("/api/live/kill-switch")
    @serialize_mutation
    def set_kill_switch(payload: LiveKillSwitchRequest) -> dict[str, Any]:
        nonlocal execution_enabled, kill_switch_enabled, kill_switch_reason
        kill_switch_enabled = payload.enabled
        kill_switch_reason = payload.reason or (
            "Operator enabled the live kill switch."
            if payload.enabled
            else "Operator released the live kill switch."
        )
        if payload.enabled:
            execution_enabled = False
            os.environ["LIVE_EXECUTION_ENABLED"] = "false"
            try:
                env_path = os.environ.get("KITE_ENV_FILE")
                if env_path:
                    KiteBroker._persist_env_file(
                        Path(env_path),
                        {"LIVE_EXECUTION_ENABLED": "false"},
                    )
            except Exception:
                pass
        os.environ["LIVE_KILL_SWITCH"] = "true" if payload.enabled else "false"
        os.environ["LIVE_KILL_SWITCH_REASON"] = kill_switch_reason
        env_path = os.environ.get("KITE_ENV_FILE")
        if env_path:
            KiteBroker._persist_env_file(
                Path(env_path),
                {
                    "LIVE_KILL_SWITCH": os.environ["LIVE_KILL_SWITCH"],
                    "LIVE_KILL_SWITCH_REASON": kill_switch_reason,
                },
            )
        return {
            "enabled": kill_switch_enabled,
            "reason": kill_switch_reason,
        }

    @app.post("/api/live/execution-control")
    @serialize_mutation
    def set_execution_control(payload: LiveExecutionControlRequest) -> dict[str, Any]:
        nonlocal execution_enabled
        if payload.enabled and kill_switch_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_KILL_SWITCH_ACTIVE",
                    "message": "Release the live kill switch before enabling execution.",
                },
            )
        if broker is not None:
            try:
                broker.require_session()
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "KITE_SESSION_UNAVAILABLE",
                        "message": str(exc),
                    },
                ) from exc
        else:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "KITE_NOT_CONFIGURED",
                    "message": "Kite must be authenticated before live execution is enabled.",
                },
            )
        execution_enabled = payload.enabled
        os.environ["LIVE_EXECUTION_ENABLED"] = "true" if payload.enabled else "false"
        env_path = os.environ.get("KITE_ENV_FILE")
        if env_path:
            KiteBroker._persist_env_file(
                Path(env_path),
                {
                    "LIVE_EXECUTION_ENABLED": os.environ["LIVE_EXECUTION_ENABLED"],
                },
            )
        return {
            "execution_enabled": execution_enabled,
            "kill_switch_enabled": kill_switch_enabled,
            "release_blocked": execution_enabled is False or kill_switch_enabled,
        }

    @app.get("/api/auth/status")
    def auth_status() -> dict[str, Any]:
        api_key = os.environ.get("KITE_API_KEY", "").strip()
        api_secret = os.environ.get("KITE_API_SECRET", "").strip()
        has_credentials = bool(api_key and api_secret)
        if broker is None:
            return {
                "authenticated": False,
                "requires_login": has_credentials,
                "requires_credentials": not has_credentials,
                "has_credentials": has_credentials,
                "login_url": None,
                "paper_trading": False,
                "token_expired": True,
            }
        if not has_credentials:
            return {
                "authenticated": False,
                "requires_login": False,
                "requires_credentials": True,
                "has_credentials": False,
                "login_url": None,
                "paper_trading": False,
                "token_expired": False,
            }
        try:
            token_expired = broker.is_token_expired()
            if token_expired:
                raise KiteSessionError("Kite access token is expired")
            broker.require_session()
            authenticated = True
            token_expired = False
        except Exception:
            authenticated = False
            token_expired = True
        login_url: str | None = None
        if not authenticated:
            try:
                login_url = broker.login_url()
            except Exception:
                login_url = None
        return {
            "authenticated": authenticated,
            "requires_login": not authenticated,
            "requires_credentials": not has_credentials,
            "has_credentials": has_credentials,
            "login_url": login_url,
            "paper_trading": False,
            "token_expired": token_expired,
        }

    @app.get("/api/auth/credentials-status")
    def credentials_status() -> dict[str, Any]:
        api_key = os.environ.get("KITE_API_KEY", "").strip()
        api_secret = os.environ.get("KITE_API_SECRET", "").strip()
        return {
            "has_credentials": bool(api_key and api_secret),
            "api_key_prefix": f"{api_key[:8]}..." if api_key else None,
        }

    @app.get("/api/auth/profile")
    def auth_profile() -> dict[str, Any]:
        current = require_broker()
        return current.profile()

    @app.get("/api/auth/login-url")
    def login_url() -> dict[str, str]:
        if broker is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "KITE_NOT_CONFIGURED",
                    "message": "Configure KITE_API_KEY and KITE_API_SECRET.",
                },
            )
        return {"login_url": broker.login_url()}

    @app.post("/api/auth/credentials")
    def save_credentials(payload: KiteCredentialsRequest) -> dict[str, Any]:
        nonlocal broker
        os.environ["KITE_API_KEY"] = payload.api_key
        os.environ["KITE_API_SECRET"] = payload.api_secret
        os.environ.pop("KITE_ACCESS_TOKEN", None)
        os.environ.pop("KITE_TOKEN_TIMESTAMP", None)
        env_path = os.environ.get("KITE_ENV_FILE")
        if env_path:
            KiteBroker._persist_env_file(
                Path(env_path),
                {
                    "KITE_API_KEY": payload.api_key,
                    "KITE_API_SECRET": payload.api_secret,
                    "KITE_ACCESS_TOKEN": "",
                    "KITE_TOKEN_TIMESTAMP": "",
                },
            )
        broker = KiteBroker(
            api_key=payload.api_key,
            api_secret=payload.api_secret,
        )
        return {
            "configured": True,
            "authenticated": False,
            "requires_login": True,
        }

    @app.post("/api/auth/save-credentials")
    def save_credentials_compatible(payload: KiteCredentialsRequest) -> dict[str, str]:
        save_credentials(payload)
        return {"status": "ok", "message": "Credentials saved successfully"}

    @app.post("/api/auth/test-connection")
    def test_connection() -> dict[str, Any]:
        current = require_broker()
        profile = current.profile()
        instruments = current.instruments("NFO")
        return {
            "status": "ok",
            "message": "Kite connection successful.",
            "tests_passed": ["profile", "instruments"],
            "user_id": profile.get("user_id"),
            "instrument_count": len(instruments),
        }

    @app.post("/api/auth/logout")
    def logout() -> dict[str, Any]:
        if broker is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "KITE_NOT_CONFIGURED",
                    "message": "Kite is not configured.",
                },
            )
        try:
            result = broker.invalidate_access_token()
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": "KITE_LOGOUT_FAILED",
                    "message": str(exc),
                },
            ) from exc
        return {
            "authenticated": False,
            "result": result,
        }

    @app.post("/api/auth/renew")
    def renew(payload: KiteRenewRequest) -> dict[str, Any]:
        if broker is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "KITE_NOT_CONFIGURED",
                    "message": "Kite is not configured.",
                },
            )
        try:
            result = broker.renew_access_token(payload.refresh_token)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "KITE_ACCESS_TOKEN_RENEW_FAILED",
                    "message": str(exc),
                },
            ) from exc
        return {
            "authenticated": True,
            "result": result,
        }

    @app.get("/api/symbols")
    def symbols(
        search: str = "",
        exchange: str = "",
        instrument: str = "",
    ) -> dict[str, Any]:
        current = require_broker()
        exchanges = (
            [exchange.upper()]
            if exchange.upper() in {"NSE", "BSE", "NFO", "BFO", "MCX", "CDS"}
            else ["NFO", "BFO", "MCX", "CDS"]
        )
        query = search.strip().upper()
        instrument_filter = instrument.strip().upper()
        matches: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for exchange_name in exchanges:
            try:
                rows = current.instruments(exchange_name)
            except Exception:
                continue
            for row in rows:
                tradingsymbol = str(row.get("tradingsymbol") or "").upper()
                name = str(row.get("name") or "").upper()
                instrument_type = str(row.get("instrument_type") or "").upper()
                if query and query not in tradingsymbol and query not in name:
                    continue
                if instrument_filter == "OPTIONS" and instrument_type not in {
                    "CE",
                    "PE",
                }:
                    continue
                if instrument_filter == "FUTURES" and instrument_type not in {
                    "FUT",
                    "FUTURE",
                }:
                    continue
                key = (exchange_name, name or tradingsymbol)
                if key in seen:
                    continue
                seen.add(key)
                matches.append(
                    {
                        "exchange": exchange_name,
                        "tradingsymbol": tradingsymbol,
                        "symbol": name or tradingsymbol,
                        "name": name or tradingsymbol,
                        "instrument_type": instrument_type or "EQUITY",
                        "has_options": instrument_type in {"CE", "PE"}
                        or exchange_name in {"NFO", "BFO"},
                        "instrument_token": row.get("instrument_token"),
                    }
                )
                if len(matches) >= 100:
                    break
            if len(matches) >= 100:
                break
        return {"symbols": matches}

    @app.get("/api/derivative-symbols")
    def derivative_symbols(
        exchange: Literal["NFO", "BFO", "MCX", "CDS"] = "NFO",
        instrument: str = "OPTIONS",
        search: str = "",
    ) -> dict[str, Any]:
        return symbols(search=search, exchange=exchange, instrument=instrument)

    @app.get("/api/profile")
    def profile() -> dict[str, Any]:
        current = require_broker()
        return current.profile()

    @app.get("/api/portfolio")
    def portfolio() -> dict[str, Any]:
        current = require_broker()
        try:
            positions = current.positions()
            holdings = current.holdings()
            margins = current.margins()
            trades = current.trades()
            profile = current.profile()
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "KITE_PORTFOLIO_UNAVAILABLE",
                    "message": "Kite portfolio state is temporarily unavailable; retry shortly.",
                },
            ) from exc
        try:
            day_pnl = sum(
                float(row.get("pnl") or row.get("m2m") or 0)
                for row in positions.get("day", [])
            )
            holdings_pnl = sum(float(row.get("pnl") or 0) for row in holdings)
        except (TypeError, ValueError, AttributeError) as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": "KITE_PORTFOLIO_MALFORMED",
                    "message": "Kite returned malformed portfolio state.",
                },
            ) from exc
        return {
            "profile": profile,
            "positions": positions,
            "holdings": holdings,
            "margins": margins,
            "trades": trades,
            "day_pnl": day_pnl,
            "holdings_pnl": holdings_pnl,
            "paper_trading": False,
        }

    @app.get("/api/orders")
    def orders() -> dict[str, Any]:
        current = require_broker()
        return {"orders": current.orders()}

    @app.get("/api/trades")
    def trades() -> dict[str, Any]:
        current = require_broker()
        return {"trades": current.trades()}

    @app.post("/api/orders/{order_id}/modify")
    @serialize_mutation
    def modify_order(order_id: str, payload: KiteOrderModifyRequest) -> dict[str, Any]:
        current = require_broker()
        if kill_switch_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_KILL_SWITCH_ACTIVE",
                    "message": kill_switch_reason,
                },
            )
        if not execution_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_EXECUTION_NOT_ENABLED",
                    "message": "Live order modification remains blocked until G0 release controls are enabled.",
                },
            )
        try:
            modified_id = current.modify_order(
                order_id=order_id,
                quantity=payload.quantity,
                price=payload.price,
                trigger_price=payload.trigger_price,
                order_type=payload.order_type,
                validity=payload.validity,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": "KITE_ORDER_MODIFY_FAILED",
                    "message": str(exc),
                },
            ) from exc
        return {
            "status": "SUBMITTED",
            "order_id": modified_id,
        }

    @app.post("/api/orders/{order_id}/cancel")
    @serialize_mutation
    def cancel_order(order_id: str) -> dict[str, Any]:
        current = require_broker()
        if kill_switch_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_KILL_SWITCH_ACTIVE",
                    "message": kill_switch_reason,
                },
            )
        if not execution_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_EXECUTION_NOT_ENABLED",
                    "message": "Live order cancellation remains blocked until G0 release controls are enabled.",
                },
            )
        try:
            cancelled_id = current.cancel_order(order_id)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": "KITE_ORDER_CANCEL_FAILED",
                    "message": str(exc),
                },
            ) from exc
        return {
            "status": "SUBMITTED",
            "order_id": cancelled_id,
        }

    @app.post("/api/orders/autoslice")
    @serialize_mutation
    def autoslice_order(payload: KiteAutosliceOrderRequest) -> dict[str, Any]:
        current = require_broker()
        if kill_switch_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_KILL_SWITCH_ACTIVE",
                    "message": kill_switch_reason,
                },
            )
        if not execution_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_EXECUTION_NOT_ENABLED",
                    "message": "Live autoslice submission remains blocked until G0 release controls are enabled.",
                },
            )
        request = KiteOrderRequest(
            tradingsymbol=payload.tradingsymbol,
            exchange=payload.exchange,
            transaction_type=payload.transaction_type,
            quantity=payload.quantity,
            product=payload.product,
            order_type=payload.order_type,
            price=payload.price,
            trigger_price=payload.trigger_price,
            validity=payload.validity,
            validity_ttl=payload.validity_ttl,
            tag=payload.tag,
        )
        try:
            result = current.place_autoslice_order(request)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": "KITE_AUTOSLICE_ORDER_FAILED",
                    "message": str(exc),
                },
            ) from exc
        return {
            "status": "SUBMITTED",
            "result": result,
        }

    @app.get("/api/gtt")
    def gtt_list() -> dict[str, Any]:
        current = require_broker()
        return {"gtt": current.gtts()}

    @app.get("/api/gtt/{trigger_id}")
    def gtt_get(trigger_id: int) -> dict[str, Any]:
        current = require_broker()
        return {"gtt": current.gtt(trigger_id)}

    @app.post("/api/gtt")
    @serialize_mutation
    def gtt_place(payload: KiteGTTRequest) -> dict[str, Any]:
        current = require_broker()
        if kill_switch_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_KILL_SWITCH_ACTIVE",
                    "message": kill_switch_reason,
                },
            )
        if not execution_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_EXECUTION_NOT_ENABLED",
                    "message": "Live GTT mutations remain blocked until G0 release controls are enabled.",
                },
            )
        result = current.place_gtt(
            trigger_type=payload.trigger_type,
            tradingsymbol=payload.tradingsymbol,
            exchange=payload.exchange,
            trigger_values=payload.trigger_values,
            last_price=payload.last_price,
            orders=[order.model_dump() for order in payload.orders],
        )
        return {"status": "SUBMITTED", "result": result}

    @app.put("/api/gtt/{trigger_id}")
    @serialize_mutation
    def gtt_modify(trigger_id: int, payload: KiteGTTRequest) -> dict[str, Any]:
        current = require_broker()
        if kill_switch_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_KILL_SWITCH_ACTIVE",
                    "message": kill_switch_reason,
                },
            )
        if not execution_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_EXECUTION_NOT_ENABLED",
                    "message": "Live GTT mutations remain blocked until G0 release controls are enabled.",
                },
            )
        result = current.modify_gtt(
            trigger_id=trigger_id,
            trigger_type=payload.trigger_type,
            tradingsymbol=payload.tradingsymbol,
            exchange=payload.exchange,
            trigger_values=payload.trigger_values,
            last_price=payload.last_price,
            orders=[order.model_dump() for order in payload.orders],
        )
        return {"status": "SUBMITTED", "result": result}

    @app.delete("/api/gtt/{trigger_id}")
    @serialize_mutation
    def gtt_delete(trigger_id: int) -> dict[str, Any]:
        current = require_broker()
        if kill_switch_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_KILL_SWITCH_ACTIVE",
                    "message": kill_switch_reason,
                },
            )
        if not execution_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_EXECUTION_NOT_ENABLED",
                    "message": "Live GTT mutations remain blocked until G0 release controls are enabled.",
                },
            )
        return {
            "status": "SUBMITTED",
            "result": current.delete_gtt(trigger_id),
        }

    @app.post("/api/ticker/start")
    @serialize_mutation
    def ticker_start() -> dict[str, Any]:
        current = require_broker()
        return current.start_ticker()

    @app.post("/api/ticker/subscribe")
    @serialize_mutation
    def ticker_subscribe(payload: KiteTickerSubscribeRequest) -> dict[str, Any]:
        current = require_broker()
        return current.subscribe_ticker(
            payload.instrument_tokens,
            payload.mode,
        )

    @app.post("/api/ticker/unsubscribe")
    @serialize_mutation
    def ticker_unsubscribe(payload: KiteTickerSubscribeRequest) -> dict[str, Any]:
        current = require_broker()
        return current.unsubscribe_ticker(payload.instrument_tokens)

    @app.post("/api/ticker/stop")
    @serialize_mutation
    def ticker_stop() -> dict[str, Any]:
        current = require_broker()
        return current.stop_ticker()

    @app.get("/api/ticker/status")
    def ticker_status() -> dict[str, Any]:
        current = require_broker()
        return current.ticker_status()

    @app.get("/api/ticker/ticks")
    def ticker_ticks() -> dict[str, Any]:
        current = require_broker()
        ticks = current.ticker_ticks()
        return {"ticks": {str(token): tick for token, tick in ticks.items()}}

    @app.get("/api/orders/{order_id}/history")
    def order_history(order_id: str) -> dict[str, Any]:
        current = require_broker()
        return {
            "order_id": order_id,
            "history": current.order_history(order_id),
        }

    @app.get("/api/orders/{order_id}/trades")
    def order_trades(order_id: str) -> dict[str, Any]:
        current = require_broker()
        return {
            "order_id": order_id,
            "trades": current.order_trades(order_id),
        }

    @app.get("/api/auctions")
    def auctions() -> dict[str, Any]:
        current = require_broker()
        return {"instruments": current.auction_instruments()}

    @app.post("/api/positions/convert")
    @serialize_mutation
    def convert_position(payload: KitePositionConvertRequest) -> dict[str, Any]:
        current = require_broker()
        if kill_switch_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_KILL_SWITCH_ACTIVE",
                    "message": kill_switch_reason,
                },
            )
        if not execution_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_EXECUTION_NOT_ENABLED",
                    "message": "Live broker mutations remain blocked until G0 release controls are enabled.",
                },
            )
        try:
            result = current.convert_position(
                exchange=payload.exchange,
                tradingsymbol=payload.tradingsymbol,
                transaction_type=payload.transaction_type,
                position_type=payload.position_type,
                quantity=payload.quantity,
                old_product=payload.old_product,
                new_product=payload.new_product,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": "KITE_POSITION_CONVERT_FAILED",
                    "message": str(exc),
                },
            ) from exc
        return {"status": "SUBMITTED", "result": result}

    @app.post("/api/auth/exchange")
    def exchange(payload: KiteExchangeRequest) -> dict[str, Any]:
        if broker is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "KITE_NOT_CONFIGURED",
                    "message": "Kite is not configured.",
                },
            )
        request_token = (payload.request_token or "").strip()
        callback_url = (payload.callback_url or "").strip()
        if not request_token and callback_url:
            parsed = urlparse(callback_url)
            params = parse_qs(parsed.query)
            request_token = params.get("request_token", [""])[0].strip()
            status = params.get("status", [""])[0].strip().lower()
            if status and status != "success":
                raise HTTPException(
                    status_code=400,
                    detail={
                        "code": "KITE_LOGIN_STATUS_NOT_SUCCESS",
                        "message": "Kite login status is not success.",
                    },
                )
        if not request_token:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "KITE_REQUEST_TOKEN_REQUIRED",
                    "message": "request_token or callback_url is required.",
                },
            )
        try:
            access_token = broker.exchange_request_token(request_token)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "KITE_TOKEN_EXCHANGE_FAILED", "message": str(exc)},
            ) from exc
        return {
            "authenticated": True,
            "access_token_present": bool(access_token),
        }

    @app.get("/api/instruments/{exchange}")
    def instruments(exchange: str, refresh: bool = False) -> dict[str, Any]:
        current = require_broker()
        exchange = exchange.upper()
        if exchange not in G1_SEGMENT_CONFIG:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "UNSUPPORTED_EXCHANGE",
                    "message": f"Exchange {exchange} is not in the G1 segment matrix.",
                },
            )
        rows = (
            current.refresh_instruments(exchange)
            if refresh
            else current.instruments(exchange)
        )
        return {
            "exchange": exchange,
            "instruments": rows,
        }

    @app.get("/api/g1/status")
    def g1_status() -> dict[str, Any]:
        current = require_broker()
        segments: dict[str, Any] = {}
        for exchange, config in G1_SEGMENT_CONFIG.items():
            try:
                snapshot = current.instrument_snapshot(exchange)
                segments[exchange] = {
                    **config,
                    **snapshot,
                }
            except Exception as exc:
                segments[exchange] = {
                    **config,
                    "status": "unavailable",
                    "exchange": exchange,
                    "count": 0,
                    "snapshot_hash": None,
                    "reason": str(exc),
                }
        return {
            "gate": "G1",
            "segments": segments,
            "enabled_segments": [
                exchange
                for exchange, segment in segments.items()
                if segment["status"] == "valid" and segment["count"] > 0
            ],
        }

    @app.get("/api/g1/instrument-master/{exchange}")
    def g1_instrument_master(exchange: str, refresh: bool = False) -> dict[str, Any]:
        current = require_broker()
        exchange = exchange.upper()
        if exchange not in G1_SEGMENT_CONFIG:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "UNSUPPORTED_EXCHANGE",
                    "message": f"Exchange {exchange} is not in the G1 segment matrix.",
                },
            )
        if refresh:
            current.refresh_instruments(exchange)
        snapshot = current.instrument_snapshot(exchange)
        return {
            **G1_SEGMENT_CONFIG[exchange],
            **snapshot,
        }

    @app.get("/api/instruments/{exchange}/resolve")
    def resolve_instrument(
        exchange: str,
        tradingsymbol: str | None = None,
        instrument_token: int | None = None,
        expiry: str | None = None,
        strike: float | None = None,
        option_type: str | None = None,
    ) -> dict[str, Any]:
        current = require_broker()
        resolver = getattr(current, "resolve_instrument", None)
        if not callable(resolver):
            raise HTTPException(
                status_code=501,
                detail={
                    "code": "INSTRUMENT_RESOLVER_UNAVAILABLE",
                    "message": "The broker does not implement instrument resolution.",
                },
            )
        try:
            resolved = resolver(
                exchange.upper(),
                tradingsymbol=tradingsymbol,
                instrument_token=instrument_token,
                expiry=expiry,
                strike=strike,
                option_type=option_type,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "INSTRUMENT_RESOLUTION_FAILED",
                    "message": str(exc),
                },
            ) from exc
        return {"exchange": exchange.upper(), "instrument": resolved}

    @app.get("/api/quote-ltp")
    def quote_ltp(symbols: str) -> dict[str, Any]:
        current = require_broker()
        items = [item.strip() for item in symbols.split(",") if item.strip()]
        if not items:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "KITE_SYMBOLS_REQUIRED",
                    "message": "symbols is required.",
                },
            )
        return {"ltp": current.ltp(items)}

    @app.get("/api/quote-ohlc")
    def quote_ohlc(symbols: str) -> dict[str, Any]:
        current = require_broker()
        items = [item.strip() for item in symbols.split(",") if item.strip()]
        if not items:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "KITE_SYMBOLS_REQUIRED",
                    "message": "symbols is required.",
                },
            )
        return {"ohlc": current.ohlc(items)}

    @app.get("/api/trigger-range")
    def trigger_range(
        transaction_type: Literal["BUY", "SELL"] = "BUY",
        symbols: str = "",
    ) -> dict[str, Any]:
        current = require_broker()
        items = [item.strip() for item in symbols.split(",") if item.strip()]
        if not items:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "KITE_SYMBOLS_REQUIRED",
                    "message": "symbols is required.",
                },
            )
        return {
            "trigger_range": current.trigger_range(transaction_type, items),
        }

    @app.post("/api/margins/orders")
    def order_margins(payload: list[KiteMarginOrder]) -> dict[str, Any]:
        current = require_broker()
        if not payload:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "KITE_MARGIN_ORDERS_REQUIRED",
                    "message": "At least one order is required.",
                },
            )
        return {
            "margins": current.order_margins(
                [order.model_dump(exclude_none=True) for order in payload],
                basket=False,
            )
        }

    @app.post("/api/margins/basket")
    def basket_margins(payload: KiteBasketMarginRequest) -> dict[str, Any]:
        current = require_broker()
        return {
            "margins": current.order_margins(
                [order.model_dump(exclude_none=True) for order in payload.orders],
                basket=True,
                consider_positions=payload.consider_positions,
                mode=payload.mode,
            )
        }

    @app.post("/api/contract-note")
    def contract_note(payload: list[KiteMarginOrder]) -> dict[str, Any]:
        current = require_broker()
        if not payload:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "KITE_CONTRACT_NOTE_ORDERS_REQUIRED",
                    "message": "At least one order is required.",
                },
            )
        return {
            "contract_note": current.virtual_contract_note(
                [order.model_dump(exclude_none=True) for order in payload]
            )
        }

    @app.get("/api/historical/{instrument_token}")
    def historical(
        instrument_token: int,
        start: datetime,
        end: datetime,
        interval: Literal[
            "minute",
            "3minute",
            "5minute",
            "10minute",
            "15minute",
            "30minute",
            "60minute",
            "day",
        ] = "day",
        continuous: bool = False,
        oi: bool = False,
    ) -> dict[str, Any]:
        current = require_broker()
        if end < start:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "HISTORICAL_RANGE_INVALID",
                    "message": "end must not be before start.",
                },
            )
        return {
            "instrument_token": instrument_token,
            "interval": interval,
            "continuous": continuous,
            "oi": oi,
            "candles": current.historical(
                instrument_token,
                start=start,
                end=end,
                interval=interval,
                continuous=continuous,
                oi=oi,
            ),
        }

    @app.get("/api/iv-percentile")
    def iv_percentile(
        instrument_token: int,
        exchange: Literal["NFO", "BFO", "MCX", "CDS"] = "NFO",
        underlying: str = "NIFTY",
        expiry: str = "",
        strike: float = 0,
        option_type: Literal["CE", "PE"] = "CE",
        current_iv: float = 0,
        window_days: int = 252,
    ) -> dict[str, Any]:
        current = require_broker()
        if strike <= 0 or not expiry:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "IV_PERCENTILE_INPUT_INVALID",
                    "message": "strike and expiry are required.",
                },
            )
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=window_days)
        option_candles = current.historical(
            instrument_token,
            start=start,
            end=end,
            interval="day",
            continuous=False,
            oi=False,
        )
        spot_exchange = "NSE" if exchange == "NFO" else "BSE"
        spot_rows = current.instruments(spot_exchange)
        normalized = underlying.strip().upper()
        spot_row = next(
            (
                row
                for row in spot_rows
                if str(row.get("name") or "").strip().upper()
                in {
                    normalized,
                    "NIFTY 50" if normalized == "NIFTY" else normalized,
                }
                and int(row.get("instrument_token") or 0) > 0
            ),
            None,
        )
        if spot_row is None:
            return {
                "iv_percentile": None,
                "observations": 0,
                "window_days": window_days,
            }
        spot_candles = current.historical(
            int(spot_row["instrument_token"]),
            start=start,
            end=end,
            interval="day",
            continuous=False,
            oi=False,
        )
        spot_by_date: dict[str, float] = {}
        for candle in spot_candles:
            candle_date = str(candle.get("date") or "")[:10]
            close = float(candle.get("close") or 0)
            if candle_date and close > 0:
                spot_by_date[candle_date] = close
        iv_values: list[float] = []
        for candle in option_candles:
            candle_date = str(candle.get("date") or "")[:10]
            premium = float(candle.get("close") or 0)
            spot = spot_by_date.get(candle_date)
            if not spot or premium <= 0:
                continue
            parsed = datetime.fromisoformat(candle_date).replace(tzinfo=timezone.utc)
            metrics = _option_metrics(
                spot=spot,
                strike=strike,
                expiry=expiry,
                option_type=option_type,
                premium=premium,
                now=parsed,
            )
            iv = metrics.get("implied_volatility")
            if iv is not None and iv > 0:
                iv_values.append(float(iv))
                live_repository.save_iv_observation(
                    instrument_token,
                    candle_date,
                    float(iv),
                    window_days,
                )
        if not iv_values:
            persisted = live_repository.iv_observations(
                instrument_token,
                window_days,
            )
            if persisted:
                iv_values = persisted
            else:
                return {
                    "iv_percentile": None,
                    "observations": 0,
                    "window_days": window_days,
                }
        observations = live_repository.iv_observations(
            instrument_token,
            window_days,
        )
        if observations:
            iv_values = observations
        if current_iv > 0:
            observations.append(current_iv)
        percentile = (
            sum(
                value <= (current_iv if current_iv > 0 else iv_values[-1])
                for value in iv_values
            )
            / len(iv_values)
            * 100.0
        )
        return {
            "iv_percentile": round(percentile, 2),
            "observations": len(iv_values),
            "window_days": window_days,
        }

    @app.get("/api/options-chain")
    def options_chain(
        exchange: Literal["NFO", "BFO", "MCX", "CDS"] = "NFO",
        underlying: str = "NIFTY",
        expiry: str | None = None,
        limit: int = 100,
        strike_range: int = 10,
    ) -> dict[str, Any]:
        allowed_strike_ranges = {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50}
        if strike_range not in allowed_strike_ranges:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "INVALID_STRIKE_RANGE",
                    "message": "Strike range must be 0 (All) or ±5 through ±50.",
                },
            )
        current = require_broker()
        normalized_underlying = underlying.strip().upper()
        rows = current.instruments(exchange)
        exchange_rows = [
            row
            for row in rows
            if str(row.get("name") or "").strip().upper() == normalized_underlying
            and str(row.get("instrument_type") or "").upper() in {"CE", "PE"}
        ]
        expiries = sorted(
            {str(row.get("expiry"))[:10] for row in exchange_rows if row.get("expiry")}
        )
        selected_expiry = (
            expiry if expiry in expiries else (expiries[0] if expiries else None)
        )
        contracts = [
            row
            for row in exchange_rows
            if selected_expiry is None or str(row.get("expiry"))[:10] == selected_expiry
        ]
        underlying_symbol = _underlying_quote_symbol(exchange, normalized_underlying)
        if strike_range > 0 and contracts:
            ltp_many = getattr(current, "ltp", None)
            if not callable(ltp_many):
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "KITE_UNDERLYING_UNAVAILABLE",
                        "message": "Underlying LTP is unavailable for strike-range selection.",
                    },
                )
            try:
                underlying_quote = ltp_many([underlying_symbol]).get(
                    underlying_symbol, {}
                )
                underlying_price = float(underlying_quote.get("last_price") or 0)
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "KITE_UNDERLYING_UNAVAILABLE",
                        "message": str(exc),
                    },
                ) from exc
            if underlying_price <= 0:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "KITE_UNDERLYING_UNAVAILABLE",
                        "message": "Underlying LTP is unavailable for strike-range selection.",
                    },
                )
            strikes_in_expiry = sorted(
                {float(row.get("strike") or 0) for row in contracts}
            )
            atm_index = min(
                range(len(strikes_in_expiry)),
                key=lambda index: abs(strikes_in_expiry[index] - underlying_price),
            )
            stride = _infer_strike_stride(strikes_in_expiry)
            if stride > 0:
                atm_strike = strikes_in_expiry[atm_index]
                selected_strikes: set[float] = set()
                for offset in range(-strike_range, strike_range + 1):
                    target = atm_strike + offset * stride
                    nearest = min(
                        strikes_in_expiry,
                        key=lambda strike: abs(strike - target),
                    )
                    if abs(nearest - target) <= stride * 0.51:
                        selected_strikes.add(nearest)
            else:
                selected_strikes = set(
                    strikes_in_expiry[
                        max(0, atm_index - strike_range) : atm_index + strike_range + 1
                    ]
                )
            contracts = [
                row
                for row in contracts
                if float(row.get("strike") or 0) in selected_strikes
            ]
        if limit > 0:
            contracts = contracts[:limit]

        spot_exchange = (
            "NSE" if exchange == "NFO" else "BSE" if exchange == "BFO" else exchange
        )
        spot_instrument_token = None
        try:
            spot_rows = current.instruments(spot_exchange)
            spot_aliases = {
                normalized_underlying,
                "NIFTY 50"
                if normalized_underlying == "NIFTY"
                else normalized_underlying,
                "NIFTY BANK"
                if normalized_underlying == "BANKNIFTY"
                else normalized_underlying,
            }
            spot_row = next(
                (
                    row
                    for row in spot_rows
                    if str(row.get("name") or "").strip().upper() in spot_aliases
                    and str(row.get("instrument_type") or "").strip() == ""
                ),
                None,
            )
            if spot_row is not None:
                spot_instrument_token = (
                    int(spot_row.get("instrument_token") or 0) or None
                )
        except Exception:
            spot_instrument_token = None

        quote_many = getattr(current, "quote_many", None)
        if callable(quote_many):
            qualified = [
                f"{exchange}:{str(row.get('tradingsymbol') or '')}"
                for row in contracts
                if row.get("tradingsymbol")
            ]
            qualified.append(underlying_symbol)
            try:
                quote_rows = quote_many(qualified)
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "KITE_QUOTES_UNAVAILABLE",
                        "message": str(exc),
                    },
                ) from exc
            contracts = [
                {
                    **row,
                    **{
                        key: quote_rows.get(
                            f"{exchange}:{str(row.get('tradingsymbol') or '')}",
                            {},
                        ).get(key)
                        for key in (
                            "last_price",
                            "volume",
                            "oi",
                            "oi_day_high",
                            "oi_day_low",
                            "oi_change",
                            "oi_change_percentage",
                            "average_price",
                            "ohlc",
                            "depth",
                            "change",
                            "exchange_timestamp",
                            "timestamp",
                        )
                    },
                }
                for row in contracts
            ]
            _previous_session_oi(current, contracts)
            underlying_price = float(
                quote_rows.get(underlying_symbol, {}).get("last_price") or 0
            )
            if underlying_price > 0:
                counterpart_prices = {
                    (
                        float(row.get("strike") or 0),
                        str(row.get("instrument_type") or "").upper(),
                    ): float(row.get("last_price") or 0)
                    for row in contracts
                }
                contracts = [
                    {
                        **row,
                        **_option_metrics(
                            spot=underlying_price,
                            strike=float(row.get("strike") or 0),
                            expiry=str(row.get("expiry") or ""),
                            option_type=str(row.get("instrument_type") or "").upper(),
                            premium=float(row.get("last_price") or 0),
                            counterpart_premium=counterpart_prices.get(
                                (
                                    float(row.get("strike") or 0),
                                    "PE"
                                    if str(row.get("instrument_type") or "").upper()
                                    == "CE"
                                    else "CE",
                                )
                            ),
                        ),
                        "underlying_price": underlying_price,
                    }
                    for row in contracts
                ]
        return {
            "exchange": exchange,
            "underlying": normalized_underlying,
            "underlying_instrument_token": spot_instrument_token,
            "expiry": selected_expiry,
            "expiries": expiries,
            "contracts": contracts,
        }

    @app.get("/api/quote/{exchange}/{tradingsymbol}")
    def quote(exchange: str, tradingsymbol: str) -> dict[str, Any]:
        current = require_broker()
        quote = current.quote(exchange.upper(), tradingsymbol.upper())
        return {
            "exchange": quote.exchange,
            "tradingsymbol": quote.tradingsymbol,
            "last_price": quote.last_price,
            "bid": quote.bid,
            "ask": quote.ask,
            "timestamp": (
                quote.timestamp.isoformat() if quote.timestamp is not None else None
            ),
        }

    @app.post("/api/live/preview")
    @serialize_mutation
    def live_preview(payload: LivePreviewRequest) -> dict[str, Any]:
        current = require_broker()
        instrument_rows = current.instruments(payload.exchange)
        leg_payload: list[dict[str, Any]] = []
        net_entry = 0.0
        net_exit = 0.0
        trade_legs: list[TradeLeg] = []
        quote_states: list[dict[str, Any]] = []
        notional_rupees = 0.0
        basket_margin_orders: list[dict[str, Any]] = []

        for leg in payload.legs:
            matches = [
                row
                for row in instrument_rows
                if str(row.get("tradingsymbol") or "").upper()
                == leg.tradingsymbol.upper()
                and (
                    leg.instrument_token is None
                    or int(row.get("instrument_token") or 0) == leg.instrument_token
                )
                and (leg.expiry is None or str(row.get("expiry"))[:10] == leg.expiry)
                and (leg.strike is None or float(row.get("strike") or 0) == leg.strike)
                and (
                    leg.option_type is None
                    or str(row.get("instrument_type") or "").upper() == leg.option_type
                )
            ]
            if len(matches) != 1:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "CONTRACT_AMBIGUOUS"
                        if len(matches) > 1
                        else "CONTRACT_NOT_FOUND",
                        "message": f"Leg {leg.tradingsymbol} resolved to {len(matches)} instruments.",
                    },
                )
            if leg.order_type in {"SL", "SL-M"} and leg.trigger_price is None:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "TRIGGER_PRICE_REQUIRED",
                        "message": f"{leg.order_type} orders require a trigger price.",
                    },
                )
            if leg.order_type == "SL" and leg.limit_price is None:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "LIMIT_PRICE_REQUIRED",
                        "message": "SL orders require a limit price.",
                    },
                )
            row = matches[0]
            lot_size = int(row.get("lot_size") or 1)
            quantity = leg.lots * lot_size
            quote = current.quote(payload.exchange, leg.tradingsymbol)
            entry_price = quote.ask if leg.side == "BUY" else quote.bid
            if entry_price is None or entry_price <= 0:
                entry_price = quote.last_price
            exit_price = quote.bid if leg.side == "BUY" else quote.ask
            if exit_price is None or exit_price <= 0:
                exit_price = quote.last_price
            try:
                _exit_gtt_plan(
                    entry_price=float(entry_price),
                    side=leg.side,
                    stop_loss=leg.stop_loss,
                    take_profit=leg.take_profit,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "LIVE_EXIT_PRICE_INVALID",
                        "message": str(exc),
                    },
                ) from exc

            if leg.side == "BUY":
                net_entry += entry_price * quantity
                net_exit += exit_price * quantity
            else:
                net_entry -= entry_price * quantity
                net_exit -= exit_price * quantity
            notional_rupees += abs(entry_price * quantity)
            quote_fresh = _quote_fresh(
                quote.timestamp,
                max_age_seconds=quote_max_age_seconds,
            )
            trade_legs.append(
                TradeLeg(
                    side=leg.side,
                    quantity=leg.lots,
                    entry_premium=entry_price,
                    exit_premium=exit_price,
                    strike=float(row["strike"]),
                    option_type=str(row["instrument_type"]).upper(),
                )
            )
            quote_states.append(
                {
                    "tradingsymbol": leg.tradingsymbol,
                    "timestamp": (
                        quote.timestamp.isoformat()
                        if quote.timestamp is not None
                        else None
                    ),
                    "fresh": quote_fresh,
                    "last_price": quote.last_price,
                    "bid": quote.bid,
                    "ask": quote.ask,
                }
            )
            basket_margin_orders.append(
                {
                    "exchange": leg.exchange,
                    "tradingsymbol": leg.tradingsymbol,
                    "transaction_type": leg.side,
                    "quantity": quantity,
                    "product": leg.product,
                    "order_type": leg.order_type,
                    "validity": leg.validity,
                    **(
                        {"validity_ttl": leg.validity_ttl}
                        if leg.validity == "TTL" and leg.validity_ttl
                        else {}
                    ),
                    **(
                        {"price": leg.limit_price}
                        if leg.order_type == "LIMIT" and leg.limit_price
                        else {}
                    ),
                    **(
                        {"price": leg.limit_price}
                        if leg.order_type == "SL" and leg.limit_price
                        else {}
                    ),
                    **(
                        {"trigger_price": leg.trigger_price}
                        if leg.order_type in {"SL", "SL-M"} and leg.trigger_price
                        else {}
                    ),
                }
            )

            leg_payload.append(
                {
                    "exchange": payload.exchange,
                    "tradingsymbol": leg.tradingsymbol,
                    "instrument_token": int(row["instrument_token"]),
                    "expiry": str(row.get("expiry"))[:10],
                    "strike": row.get("strike"),
                    "option_type": str(row.get("instrument_type") or "").upper(),
                    "side": leg.side,
                    "lot_count": leg.lots,
                    "lot_size": lot_size,
                    "quantity": quantity,
                    "product": leg.product,
                    "validity": leg.validity,
                    "validity_ttl": leg.validity_ttl,
                    "tick_size": float(row.get("tick_size") or 0.05),
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "order_type": leg.order_type,
                    "limit_price": leg.limit_price,
                    "status": "VALIDATED",
                    "order_id": None,
                    "fill_quantity": 0,
                    "average_fill_price": None,
                    "reconciliation_status": "PENDING",
                    "trigger_price": leg.trigger_price,
                    "stop_loss": leg.stop_loss,
                    "take_profit": leg.take_profit,
                    "quote_timestamp": (
                        quote.timestamp.isoformat()
                        if quote.timestamp is not None
                        else None
                    ),
                    "quote_fresh": quote_fresh,
                }
            )

        margins: dict[str, Any] = {}
        margin_required = 0.0
        try:
            margins = current.margins()
        except Exception:
            margins = {}
        margin_calculator = getattr(current, "order_margins", None)
        if callable(margin_calculator):
            try:
                margin_result = margin_calculator(
                    basket_margin_orders,
                    basket=True,
                )
                margin_required = _required_margin(margin_result)
            except Exception:
                margin_required = 0.0

        margin_available = _available_margin(margins)
        notional_limit_rupees = margin_available * max(0.0, max_notional_pct) / 100.0
        if margin_available <= 0:
            notional_limit_rupees = 0.0

        daily_loss_rupees = 0.0
        try:
            positions = current.positions()
            for position in positions.get("day", []):
                try:
                    daily_loss_rupees += float(
                        position.get("pnl") or position.get("m2m") or 0
                    )
                except (TypeError, ValueError):
                    continue
        except Exception:
            daily_loss_rupees = 0.0

        target_plan = build_strategy_trade_plan(
            strategy_name=payload.strategy,
            legs=trade_legs,
            basket_lots=max(1, sum(leg.lots for leg in payload.legs)),
            exchange_quantity=max(
                1,
                sum(leg["quantity"] for leg in leg_payload),
            ),
        )

        failed_gates: list[str] = []
        if not all(state["fresh"] for state in quote_states):
            failed_gates.append("STALE_QUOTE")
        if require_market_hours and not _market_hours_open(payload.exchange):
            failed_gates.append("MARKET_HOURS_CLOSED")
        if margin_available <= 0:
            failed_gates.append("MARGIN_UNAVAILABLE")
        if margin_required > 0 and margin_required > margin_available:
            failed_gates.append("INSUFFICIENT_MARGIN")
        if notional_limit_rupees > 0 and notional_rupees > notional_limit_rupees:
            failed_gates.append("NOTIONAL_LIMIT_EXCEEDED")
        if daily_loss_limit > 0 and daily_loss_rupees < -daily_loss_limit:
            failed_gates.append("DAILY_LOSS_LIMIT_EXCEEDED")
        if not target_plan.target_feasible:
            failed_gates.extend(target_plan.failed_gates)

        preview_id = f"preview-{uuid.uuid4().hex}"
        intent_id = f"intent-{uuid.uuid4().hex}"
        premium_target = 25.0
        risk = {
            "target_premium_points": premium_target,
            "net_entry_premium": net_entry,
            "net_exit_premium": net_exit,
            "net_premium_pnl_points": target_plan.net_premium_pnl,
            "target_feasible": target_plan.target_feasible,
            "market_hours_open": _market_hours_open(payload.exchange),
            "quotes": quote_states,
            "margin_available_rupees": margin_available,
            "margin_required_rupees": margin_required,
            "notional_rupees": notional_rupees,
            "notional_limit_rupees": notional_limit_rupees,
            "daily_loss_rupees": daily_loss_rupees,
            "daily_loss_limit_rupees": daily_loss_limit,
            "maximum_loss_rupees": max(notional_rupees, abs(net_entry)),
            "greeks": None,
            "greeks_status": "unavailable",
            "failed_gates": failed_gates,
            "execution_allowed": not failed_gates,
            "paper_trading": False,
        }
        preview_hash_payload = {
            "exchange": payload.exchange,
            "underlying": payload.underlying,
            "strategy": payload.strategy,
            "legs": leg_payload,
            "risk": risk,
        }
        preview_hash = _preview_hash(preview_hash_payload)
        intent = {
            "intent_id": intent_id,
            "preview_id": preview_id,
            "preview_hash": preview_hash,
            "status": "VALIDATED",
            "strategy": payload.strategy,
            "idempotency_key": payload.idempotency_key,
            "legs": leg_payload,
            "risk": risk,
            "broker": {
                "submitted": 0,
                "modified": 0,
                "cancelled": 0,
                "order_ids": [],
                "reconciliation_status": "PENDING",
            },
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        intents.save(intent)
        return intent

    def _live_execute(payload: LiveExecuteRequest) -> dict[str, Any]:
        current = require_broker()
        if kill_switch_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_KILL_SWITCH_ACTIVE",
                    "message": kill_switch_reason,
                },
            )
        if not execution_enabled:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_EXECUTION_NOT_ENABLED",
                    "message": "Live execution remains blocked until G0/G1 release controls are enabled.",
                },
            )
        startup_reconciliation = getattr(
            app.state,
            "startup_reconciliation",
            None,
        )
        if (
            isinstance(startup_reconciliation, dict)
            and startup_reconciliation.get("status") != "RECONCILED"
        ):
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_STARTUP_RECONCILIATION_REQUIRED",
                    "message": (
                        "Persisted broker state requires reconciliation before new "
                        "live entries are allowed."
                    ),
                },
            )
        intent = intents.get_by_preview_id(payload.preview_id)
        if intent is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "LIVE_PREVIEW_NOT_FOUND",
                    "message": "Live preview was not found.",
                },
            )
        if payload.idempotency_key != intent["idempotency_key"]:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "LIVE_IDEMPOTENCY_KEY_MISMATCH",
                    "message": "Execution idempotency key does not match the preview.",
                },
            )
        if payload.preview_hash is not None and payload.preview_hash != intent.get(
            "preview_hash"
        ):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "LIVE_PREVIEW_HASH_MISMATCH",
                    "message": "Execution preview hash does not match the immutable preview.",
                },
            )
        submitted_order_ids = intent["broker"].get("order_ids") or []
        if intent["status"] == "SUBMITTED" or (
            intent["status"]
            in {"PARTIAL_ENTRY", "MONITORING", "RECONCILIATION_REQUIRED"}
            and submitted_order_ids
        ):
            return intent
        if intent["status"] not in {"VALIDATED", "SUBMITTED"}:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "LIVE_INTENT_STATE_INVALID",
                    "message": "Intent cannot be submitted.",
                },
            )

        if require_market_hours and not _market_hours_open(
            intent["legs"][0]["exchange"]
        ):
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_MARKET_HOURS_CLOSED",
                    "message": "Live submission is blocked outside the configured market session.",
                },
            )
        if require_ticker:
            ticker_status = getattr(current, "ticker_status", None)
            if not callable(ticker_status) or not ticker_status().get("connected"):
                raise HTTPException(
                    status_code=423,
                    detail={
                        "code": "LIVE_TICKER_DISCONNECTED",
                        "message": "Live ticker is disconnected; REST-only execution is blocked.",
                    },
                )

        revalidated_legs: list[dict[str, Any]] = []
        basket_margin_orders: list[dict[str, Any]] = []
        revalidated_notional = 0.0
        resolver = getattr(current, "resolve_instrument", None)
        for leg in intent["legs"]:
            if callable(resolver):
                try:
                    resolved = resolver(
                        leg["exchange"],
                        tradingsymbol=leg["tradingsymbol"],
                        instrument_token=leg["instrument_token"],
                        expiry=leg["expiry"],
                        strike=leg["strike"],
                        option_type=leg["option_type"],
                    )
                except Exception as exc:
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "code": "LIVE_CONTRACT_REVALIDATION_FAILED",
                            "message": str(exc),
                        },
                    ) from exc
                lot_size = int(resolved.get("lot_size") or leg["lot_size"])
                freeze_qty = int(resolved.get("freeze_qty") or 0)
                quantity = leg["lot_count"] * lot_size
                if quantity <= 0 or (freeze_qty > 0 and quantity > freeze_qty):
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "code": "LIVE_QUANTITY_INVALID",
                            "message": "Lot quantity is invalid or exceeds the freeze quantity.",
                        },
                    )
                revalidated_leg = dict(leg)
                revalidated_leg["lot_size"] = lot_size
                revalidated_leg["quantity"] = quantity
                revalidated_legs.append(revalidated_leg)
            else:
                revalidated_legs.append(dict(leg))
                quantity = leg["quantity"]

            try:
                live_quote = current.quote(leg["exchange"], leg["tradingsymbol"])
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "LIVE_QUOTE_REVALIDATION_FAILED",
                        "message": str(exc),
                    },
                ) from exc
            if not _quote_fresh(
                live_quote.timestamp,
                max_age_seconds=quote_max_age_seconds,
            ):
                raise HTTPException(
                    status_code=423,
                    detail={
                        "code": "LIVE_STALE_QUOTE",
                        "message": "Live quote is missing or stale.",
                    },
                )
            executable_price = (
                live_quote.ask if leg["side"] == "BUY" else live_quote.bid
            )
            if executable_price is None or executable_price <= 0:
                executable_price = live_quote.last_price
            try:
                _exit_gtt_plan(
                    entry_price=float(executable_price),
                    side=leg["side"],
                    stop_loss=leg.get("stop_loss"),
                    take_profit=leg.get("take_profit"),
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "LIVE_EXIT_PRICE_INVALID",
                        "message": str(exc),
                    },
                ) from exc
            revalidated_legs[-1]["entry_price"] = float(executable_price)
            revalidated_notional += abs(executable_price * quantity)

            basket_margin_orders.append(
                {
                    "exchange": leg["exchange"],
                    "tradingsymbol": leg["tradingsymbol"],
                    "transaction_type": leg["side"],
                    "quantity": quantity,
                    "product": "NRML",
                    "order_type": leg["order_type"],
                    **(
                        {"price": leg["limit_price"]}
                        if leg["order_type"] == "LIMIT" and leg["limit_price"]
                        else {}
                    ),
                }
            )

        margin_calculator = getattr(current, "order_margins", None)
        margin_required = 0.0
        if callable(margin_calculator):
            try:
                margin_result = margin_calculator(
                    basket_margin_orders,
                    basket=True,
                )
                margin_required = _required_margin(margin_result)
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "LIVE_MARGIN_REVALIDATION_FAILED",
                        "message": str(exc),
                    },
                ) from exc

        try:
            margins = current.margins()
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "LIVE_MARGIN_REVALIDATION_FAILED",
                    "message": str(exc),
                },
            ) from exc
        margin_available = _available_margin(margins)
        if margin_available <= 0:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_MARGIN_UNAVAILABLE",
                    "message": "Available margin is unavailable or zero.",
                },
            )
        if margin_required > 0 and margin_required > margin_available:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_INSUFFICIENT_MARGIN",
                    "message": "Required basket margin exceeds available margin.",
                },
            )
        notional_limit = margin_available * max(0.0, max_notional_pct) / 100.0
        if notional_limit > 0 and revalidated_notional > notional_limit:
            raise HTTPException(
                status_code=423,
                detail={
                    "code": "LIVE_NOTIONAL_LIMIT_EXCEEDED",
                    "message": "Revalidated basket notional exceeds the configured limit.",
                },
            )

        if daily_loss_limit > 0:
            try:
                positions = current.positions()
                daily_loss = sum(
                    float(position.get("pnl") or position.get("m2m") or 0)
                    for position in positions.get("day", [])
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "LIVE_DAILY_LOSS_REVALIDATION_FAILED",
                        "message": str(exc),
                    },
                ) from exc
            if daily_loss < -daily_loss_limit:
                raise HTTPException(
                    status_code=423,
                    detail={
                        "code": "LIVE_DAILY_LOSS_LIMIT_EXCEEDED",
                        "message": "Daily-loss limit is breached.",
                    },
                )

        intent["legs"] = revalidated_legs
        previous_status = intent["status"]
        intent["status"] = "SUBMITTING"
        intent["updated_at"] = _utc_now().isoformat()
        for leg in intent["legs"]:
            leg["status"] = "SUBMITTING"
            leg["reconciliation_status"] = "PENDING"
        intents.save(intent)
        live_repository.record_transition(
            transition_id=f"transition-{uuid.uuid4().hex}",
            intent_id=intent["intent_id"],
            previous_status=previous_status,
            next_status="SUBMITTING",
            reason="All live preflight checks passed.",
            payload={"preview_id": intent["preview_id"]},
            created_at=intent["updated_at"],
        )

        order_ids: list[str] = list(intent["broker"].get("order_ids") or [])

        def correlate_broker_order(tag: str) -> dict[str, Any] | None:
            try:
                matches = [
                    order
                    for order in current.orders()
                    if str(order.get("tag") or "") == tag
                ]
            except Exception as exc:
                live_repository.record_event(
                    event_id=f"event-{uuid.uuid4().hex}",
                    intent_id=intent["intent_id"],
                    leg_index=None,
                    order_id=None,
                    event_type="ORDER_AMBIGUITY_LOOKUP_FAILED",
                    payload={"tag": tag, "error": str(exc)},
                    created_at=_utc_now().isoformat(),
                )
                return None
            return matches[0] if len(matches) == 1 else None

        def persist_compensation_state() -> None:
            intent["broker"]["submitted"] = len(order_ids)
            intent["broker"]["order_ids"] = order_ids
            intent["broker"]["reconciliation_status"] = "REQUIRED"
            intent["updated_at"] = _utc_now().isoformat()
            intents.save(intent)

        def compensate_partial_entry(submission_error: Exception) -> None:
            previous_status = intent["status"]
            intent["status"] = (
                "PARTIAL_ENTRY" if order_ids else "RECONCILIATION_REQUIRED"
            )
            persist_compensation_state()
            live_repository.record_transition(
                transition_id=f"transition-{uuid.uuid4().hex}",
                intent_id=intent["intent_id"],
                previous_status=previous_status,
                next_status=intent["status"],
                reason="Basket submission failed; broker state is being compensated.",
                payload={"error": str(submission_error), "order_ids": order_ids},
                created_at=intent["updated_at"],
            )

            cancelled = 0
            for leg_index, submitted_leg in enumerate(intent["legs"]):
                submitted_id = submitted_leg.get("order_id")
                if not submitted_id:
                    continue
                try:
                    current.cancel_order(str(submitted_id))
                except Exception as exc:
                    submitted_leg["status"] = "CANCEL_RECONCILIATION_REQUIRED"
                    live_repository.record_event(
                        event_id=f"event-{uuid.uuid4().hex}",
                        intent_id=intent["intent_id"],
                        leg_index=leg_index,
                        order_id=str(submitted_id),
                        event_type="ORDER_CANCEL_FAILED",
                        payload={"error": str(exc)},
                        created_at=_utc_now().isoformat(),
                    )
                else:
                    cancelled += 1
                    intent["broker"]["cancelled"] = cancelled
                    submitted_leg["status"] = "CANCEL_PENDING_RECONCILIATION"
                    live_repository.record_event(
                        event_id=f"event-{uuid.uuid4().hex}",
                        intent_id=intent["intent_id"],
                        leg_index=leg_index,
                        order_id=str(submitted_id),
                        event_type="ORDER_CANCEL_SUBMITTED",
                        payload={},
                        created_at=_utc_now().isoformat(),
                    )
                submitted_leg["reconciliation_status"] = "REQUIRED"
                persist_compensation_state()

            try:
                broker_orders = current.orders()
                broker_orders_by_id = {
                    str(order.get("order_id") or ""): order
                    for order in broker_orders
                    if order.get("order_id")
                }
            except Exception as exc:
                broker_orders_by_id = {}
                live_repository.record_event(
                    event_id=f"event-{uuid.uuid4().hex}",
                    intent_id=intent["intent_id"],
                    leg_index=None,
                    order_id=None,
                    event_type="COMPENSATION_RECONCILIATION_FAILED",
                    payload={"error": str(exc)},
                    created_at=_utc_now().isoformat(),
                )

            for leg_index, submitted_leg in enumerate(intent["legs"]):
                submitted_id = str(submitted_leg.get("order_id") or "")
                if not submitted_id:
                    continue
                broker_order = broker_orders_by_id.get(submitted_id)
                if broker_order is None:
                    continue
                filled_quantity = int(
                    broker_order.get("filled_quantity")
                    or broker_order.get("filled_qty")
                    or 0
                )
                if filled_quantity <= 0:
                    continue
                submitted_leg["fill_quantity"] = filled_quantity
                compensation_tag = _broker_order_tag(
                    intent["intent_id"],
                    leg_index,
                    compensating=True,
                )
                submitted_leg["compensation_broker_tag"] = compensation_tag
                submitted_leg["status"] = "COMPENSATING_EXIT_SUBMITTING"
                persist_compensation_state()
                compensation_side = "SELL" if submitted_leg["side"] == "BUY" else "BUY"
                try:
                    compensation_id = current.place_order(
                        KiteOrderRequest(
                            tradingsymbol=submitted_leg["tradingsymbol"],
                            exchange=submitted_leg["exchange"],
                            transaction_type=compensation_side,
                            quantity=filled_quantity,
                            product=(
                                submitted_leg.get("product")
                                if submitted_leg.get("product") in {"MIS", "NRML"}
                                else "NRML"
                            ),
                            order_type="MARKET",
                            tag=compensation_tag,
                            validity=(
                                submitted_leg.get("validity")
                                if submitted_leg.get("validity")
                                in {"DAY", "IOC", "TTL"}
                                else "DAY"
                            ),
                            validity_ttl=submitted_leg.get("validity_ttl"),
                        )
                    )
                except Exception as exc:
                    correlated_order = correlate_broker_order(compensation_tag)
                    compensation_id = str(
                        correlated_order.get("order_id") if correlated_order else ""
                    )
                    if compensation_id:
                        submitted_leg["compensation_order_id"] = compensation_id
                        submitted_leg["status"] = "COMPENSATING_EXIT_SUBMITTED"
                        live_repository.record_event(
                            event_id=f"event-{uuid.uuid4().hex}",
                            intent_id=intent["intent_id"],
                            leg_index=leg_index,
                            order_id=compensation_id,
                            event_type="AMBIGUOUS_COMPENSATING_EXIT_CORRELATED",
                            payload={
                                "broker_order": correlated_order,
                                "error": str(exc),
                                "tag": compensation_tag,
                            },
                            created_at=_utc_now().isoformat(),
                        )
                    else:
                        submitted_leg["status"] = (
                            "COMPENSATING_EXIT_RECONCILIATION_REQUIRED"
                        )
                        live_repository.record_event(
                            event_id=f"event-{uuid.uuid4().hex}",
                            intent_id=intent["intent_id"],
                            leg_index=leg_index,
                            order_id=None,
                            event_type="COMPENSATING_EXIT_FAILED",
                            payload={"error": str(exc), "tag": compensation_tag},
                            created_at=_utc_now().isoformat(),
                        )
                else:
                    submitted_leg["compensation_order_id"] = compensation_id
                    submitted_leg["status"] = "COMPENSATING_EXIT_SUBMITTED"
                    live_repository.record_event(
                        event_id=f"event-{uuid.uuid4().hex}",
                        intent_id=intent["intent_id"],
                        leg_index=leg_index,
                        order_id=compensation_id,
                        event_type="COMPENSATING_EXIT_SUBMITTED",
                        payload={
                            "entry_order_id": submitted_id,
                            "quantity": filled_quantity,
                            "tag": compensation_tag,
                        },
                        created_at=_utc_now().isoformat(),
                    )
                submitted_leg["reconciliation_status"] = "REQUIRED"
                persist_compensation_state()

            intent["status"] = "RECONCILIATION_REQUIRED"
            intent["broker"]["cancelled"] = cancelled
            persist_compensation_state()
            live_repository.record_transition(
                transition_id=f"transition-{uuid.uuid4().hex}",
                intent_id=intent["intent_id"],
                previous_status="PARTIAL_ENTRY",
                next_status="RECONCILIATION_REQUIRED",
                reason="Submission compensation was attempted; broker evidence is required.",
                payload={"cancelled": cancelled},
                created_at=intent["updated_at"],
            )

        for leg_index, leg in enumerate(intent["legs"]):
            broker_tag = _broker_order_tag(intent["intent_id"], leg_index)
            leg["broker_tag"] = broker_tag
            intent["updated_at"] = _utc_now().isoformat()
            intents.save(intent)
            order = KiteOrderRequest(
                tradingsymbol=leg["tradingsymbol"],
                exchange=leg["exchange"],
                transaction_type=leg["side"],
                quantity=leg["quantity"],
                product=leg.get("product", "NRML"),
                order_type=leg["order_type"],
                price=leg["limit_price"],
                trigger_price=leg.get("trigger_price"),
                validity=leg.get("validity", "DAY"),
                validity_ttl=leg.get("validity_ttl"),
                tag=broker_tag,
            )
            try:
                order_id = current.place_order(order)
            except Exception as exc:
                correlated_order = correlate_broker_order(broker_tag)
                if correlated_order is not None:
                    order_id = str(correlated_order.get("order_id") or "")
                    if order_id:
                        leg["order_id"] = order_id
                        leg["status"] = "SUBMITTED"
                        order_ids.append(order_id)
                        live_repository.record_event(
                            event_id=f"event-{uuid.uuid4().hex}",
                            intent_id=intent["intent_id"],
                            leg_index=leg_index,
                            order_id=order_id,
                            event_type="AMBIGUOUS_ORDER_CORRELATED",
                            payload={
                                "broker_order": correlated_order,
                                "error": str(exc),
                                "tag": broker_tag,
                            },
                            created_at=_utc_now().isoformat(),
                        )
                leg["status"] = "SUBMISSION_FAILED"
                leg["reconciliation_status"] = "REQUIRED"
                intent["status"] = "RECONCILIATION_REQUIRED"
                intent["updated_at"] = _utc_now().isoformat()
                intents.save(intent)
                live_repository.record_event(
                    event_id=f"event-{uuid.uuid4().hex}",
                    intent_id=intent["intent_id"],
                    leg_index=leg_index,
                    order_id=None,
                    event_type="ORDER_SUBMISSION_FAILED",
                    payload={"tradingsymbol": leg["tradingsymbol"], "error": str(exc)},
                    created_at=intent["updated_at"],
                )
                compensate_partial_entry(exc)
                raise HTTPException(
                    status_code=502,
                    detail={
                        "code": "KITE_ORDER_SUBMISSION_FAILED",
                        "message": str(exc),
                    },
                ) from exc
            order_ids.append(order_id)
            leg["status"] = "SUBMITTED"
            leg["order_id"] = order_id
            leg["reconciliation_status"] = "PENDING"
            stop_loss = leg.get("stop_loss")
            take_profit = leg.get("take_profit")
            if stop_loss is not None or take_profit is not None:
                entry_price = float(
                    leg.get("entry_price") or leg.get("limit_price") or 0
                )
                exit_side = "SELL" if leg["side"] == "BUY" else "BUY"
                exit_gtts = _exit_gtt_plan(
                    entry_price=entry_price,
                    side=leg["side"],
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                )
                leg["exit_gtts"] = []
                for exit_gtt in exit_gtts:
                    try:
                        result = current.place_gtt(
                            trigger_type=exit_gtt["trigger_type"],
                            tradingsymbol=leg["tradingsymbol"],
                            exchange=leg["exchange"],
                            trigger_values=exit_gtt["trigger_values"],
                            last_price=entry_price,
                            orders=[
                                {
                                    "transaction_type": exit_side,
                                    "quantity": leg["quantity"],
                                    "order_type": "LIMIT",
                                    "product": leg.get("product", "NRML"),
                                    "price": trigger_value,
                                }
                                for trigger_value in exit_gtt["trigger_values"]
                            ],
                        )
                        trigger_id = str(
                            result.get("trigger_id") or result.get("id") or ""
                        )
                        leg["exit_gtts"].append(
                            {
                                "trigger_id": trigger_id,
                                "trigger_type": exit_gtt["exit_type"],
                                "trigger_value": exit_gtt["trigger_values"][0],
                                "result": result,
                            }
                        )
                        if not trigger_id:
                            leg["exit_protection_status"] = "RECONCILIATION_REQUIRED"
                            leg["exit_protection_error"] = (
                                "Kite did not return a GTT trigger ID."
                            )
                            intent["status"] = "RECONCILIATION_REQUIRED"
                            intent["broker"]["reconciliation_status"] = "REQUIRED"
                            live_repository.record_event(
                                event_id=f"event-{uuid.uuid4().hex}",
                                intent_id=intent["intent_id"],
                                leg_index=leg_index,
                                order_id=order_id,
                                event_type="EXIT_GTT_AMBIGUOUS",
                                payload={"result": result},
                                created_at=_utc_now().isoformat(),
                            )
                    except Exception as exc:
                        leg["exit_protection_status"] = "FAILED"
                        leg["exit_protection_error"] = str(exc)
                        intent["status"] = "RECONCILIATION_REQUIRED"
                        intent["broker"]["reconciliation_status"] = "REQUIRED"
                        live_repository.record_event(
                            event_id=f"event-{uuid.uuid4().hex}",
                            intent_id=intent["intent_id"],
                            leg_index=leg_index,
                            order_id=order_id,
                            event_type="EXIT_GTT_FAILED",
                            payload={"error": str(exc)},
                            created_at=_utc_now().isoformat(),
                        )
                if leg["exit_gtts"] and leg.get("exit_protection_status") not in {
                    "FAILED",
                    "RECONCILIATION_REQUIRED",
                }:
                    leg["exit_protection_status"] = "ACTIVE"
            intent["broker"]["submitted"] = len(order_ids)
            intent["broker"]["order_ids"] = order_ids
            intent["updated_at"] = _utc_now().isoformat()
            intents.save(intent)
            live_repository.record_event(
                event_id=f"event-{uuid.uuid4().hex}",
                intent_id=intent["intent_id"],
                leg_index=leg_index,
                order_id=order_id,
                event_type="ORDER_SUBMITTED",
                payload={
                    "tradingsymbol": leg["tradingsymbol"],
                    "quantity": leg["quantity"],
                },
                created_at=_utc_now().isoformat(),
            )

        if intent["status"] == "SUBMITTING":
            intent["status"] = "SUBMITTED"
        intent["broker"]["submitted"] = len(order_ids)
        intent["broker"]["order_ids"] = order_ids
        if intent["status"] == "SUBMITTED":
            intent["broker"]["reconciliation_status"] = "PENDING"
        intent["updated_at"] = _utc_now().isoformat()
        intents.save(intent)
        live_repository.record_transition(
            transition_id=f"transition-{uuid.uuid4().hex}",
            intent_id=intent["intent_id"],
            previous_status="SUBMITTING",
            next_status=intent["status"],
            reason=(
                "All live leg submissions returned Kite order IDs."
                if intent["status"] == "SUBMITTED"
                else "Order submission completed with broker-state reconciliation required."
            ),
            payload={"order_ids": order_ids},
            created_at=intent["updated_at"],
        )
        return intent

    @app.post("/api/live/execute")
    def live_execute(payload: LiveExecuteRequest) -> dict[str, Any]:
        with live_mutation_lock:
            return _live_execute(payload)

    @app.get("/api/live/intents/{intent_id}")
    def live_intent(intent_id: str) -> dict[str, Any]:
        intent = intents.get(intent_id)
        if intent is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "LIVE_INTENT_NOT_FOUND",
                    "message": "Live intent was not found.",
                },
            )
        return intent

    def _live_cancel(intent_id: str) -> dict[str, Any]:
        current = require_broker()
        intent = intents.get(intent_id)
        if intent is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "LIVE_INTENT_NOT_FOUND",
                    "message": "Live intent was not found.",
                },
            )
        if intent["status"] == "CANCELLED":
            return intent
        if intent["status"] not in {
            "VALIDATED",
            "SUBMITTING",
            "SUBMITTED",
            "PARTIAL_ENTRY",
            "MONITORING",
            "RECONCILIATION_REQUIRED",
        }:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "LIVE_INTENT_STATE_INVALID",
                    "message": "Intent cannot be cancelled.",
                },
            )
        cancelled = 0
        cancellation_failed = False
        previous_status = intent["status"]
        for leg_index, leg in enumerate(intent["legs"]):
            order_id = leg.get("order_id")
            if not order_id:
                continue
            if leg.get("status") == "CANCELLED":
                continue
            try:
                cancelled_id = current.cancel_order(order_id)
            except Exception as exc:
                leg["status"] = "CANCEL_RECONCILIATION_REQUIRED"
                leg["reconciliation_status"] = "REQUIRED"
                intent["updated_at"] = _utc_now().isoformat()
                intents.save(intent)
                live_repository.record_event(
                    event_id=f"event-{uuid.uuid4().hex}",
                    intent_id=intent_id,
                    leg_index=leg_index,
                    order_id=order_id,
                    event_type="ORDER_CANCEL_FAILED",
                    payload={"order_id": order_id, "error": str(exc)},
                    created_at=_utc_now().isoformat(),
                )
                cancellation_failed = True
            else:
                cancelled += 1
                intent["broker"]["cancelled"] = cancelled
                leg["status"] = "CANCELLED"
                leg["reconciliation_status"] = "PENDING"
                intent["updated_at"] = _utc_now().isoformat()
                intents.save(intent)
                live_repository.record_event(
                    event_id=f"event-{uuid.uuid4().hex}",
                    intent_id=intent_id,
                    leg_index=leg_index,
                    order_id=cancelled_id,
                    event_type="ORDER_CANCELLED",
                    payload={"order_id": cancelled_id},
                    created_at=_utc_now().isoformat(),
                )
        if cancellation_failed:
            intent["status"] = "RECONCILIATION_REQUIRED"
            intent["broker"]["reconciliation_status"] = "REQUIRED"
        else:
            intent["status"] = "CANCELLED"
            intent["broker"]["reconciliation_status"] = "PENDING"
        intent["broker"]["cancelled"] = cancelled
        intent["updated_at"] = _utc_now().isoformat()
        intents.save(intent)
        live_repository.record_transition(
            transition_id=f"transition-{uuid.uuid4().hex}",
            intent_id=intent_id,
            previous_status=previous_status,
            next_status=intent["status"],
            reason="Operator cancellation request for live intent order IDs.",
            payload={"cancelled": cancelled},
            created_at=intent["updated_at"],
        )
        return intent

    @app.post("/api/live/intents/{intent_id}/cancel")
    def live_cancel(intent_id: str) -> dict[str, Any]:
        with live_mutation_lock:
            return _live_cancel(intent_id)

    @app.get("/api/live/reconciliation")
    def reconciliation() -> dict[str, Any]:
        with live_mutation_lock:
            current = require_broker()
            result = reconcile_live_intents(current)
            app.state.startup_reconciliation = result
            return result

    return app


def main() -> None:
    from pathlib import Path

    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    lock_path = Path(os.environ.get("LIVE_API_LOCK_FILE", ".live-api.lock"))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("a+b")
    lock_acquired = False
    try:
        import msvcrt

        if lock_file.seek(0, os.SEEK_END) == 0:
            lock_file.write(b"\0")
            lock_file.flush()
        lock_file.seek(0)
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        lock_acquired = True
    except ImportError:
        try:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_acquired = True
        except Exception:
            pass
    except OSError:
        lock_acquired = False
    if not lock_acquired:
        lock_file.close()
        raise SystemExit("OptionTrading live API is already running")

    try:
        uvicorn.run(
            "optopsy.live_server:app",
            host=host,
            port=port,
            reload=os.environ.get("RELOAD", "false").lower() in {"1", "true", "yes"},
        )
    finally:
        lock_file.close()


app = create_app()
