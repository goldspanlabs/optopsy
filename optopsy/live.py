"""Broker-neutral live and historical trading contracts for Optopsy.

This module provides reusable types for option-chain providers and live
trade-plan calculations. It deliberately has no Kite, TAFM, FastAPI or broker
SDK dependencies.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

TARGET_PREMIUM_POINTS = 25.0


class ProviderStatus(str, Enum):
    VALID = "valid"
    UNAVAILABLE = "unavailable"
    STALE = "stale"
    MALFORMED = "malformed"
    DERIVED = "derived"


@dataclass(frozen=True)
class ProviderResult:
    status: ProviderStatus
    data: Any = None
    reason: str | None = None
    source: str | None = None
    as_of: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.status == ProviderStatus.VALID

    def to_dict(self) -> dict[str, Any]:
        data = self.data
        if isinstance(data, pd.DataFrame):
            data = data.to_dict(orient="records")
        return {
            "status": self.status.value,
            "data": data,
            "reason": self.reason,
            "source": self.source,
            "as_of": self.as_of.isoformat() if self.as_of is not None else None,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class InstrumentSpec:
    exchange: str
    tradingsymbol: str
    instrument_token: int
    expiry: date | datetime | str | None = None
    strike: float | None = None
    option_type: str | None = None
    lot_size: int = 1
    tick_size: float = 0.05
    freeze_quantity: int | None = None
    instrument_class: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.instrument_token, bool) or int(self.instrument_token) <= 0:
            raise ValueError("instrument_token must be a positive integer")
        if isinstance(self.lot_size, bool) or int(self.lot_size) <= 0:
            raise ValueError("lot_size must be a positive integer")
        tick = float(self.tick_size)
        if not math.isfinite(tick) or tick <= 0:
            raise ValueError("tick_size must be finite and positive")
        object.__setattr__(self, "exchange", str(self.exchange).strip().upper())
        object.__setattr__(
            self, "tradingsymbol", str(self.tradingsymbol).strip().upper()
        )
        object.__setattr__(self, "instrument_token", int(self.instrument_token))
        object.__setattr__(self, "lot_size", int(self.lot_size))
        object.__setattr__(self, "tick_size", tick)


class HistoricalOptionChainProvider(ABC):
    @abstractmethod
    def get_option_chain(
        self,
        exchange: str,
        underlying: str,
        *,
        start: datetime | date | str,
        end: datetime | date | str,
        expiry: datetime | date | str | None = None,
    ) -> ProviderResult:
        """Return timestamped historical option-chain rows."""


class HistoricalUnderlyingProvider(ABC):
    @abstractmethod
    def get_underlying(
        self,
        exchange: str,
        underlying: str,
        *,
        start: datetime | date | str,
        end: datetime | date | str,
        interval: str = "day",
    ) -> ProviderResult:
        """Return historical underlying OHLCV rows."""


class InstrumentProvider(ABC):
    @abstractmethod
    def resolve(
        self,
        exchange: str,
        underlying: str,
        *,
        instrument: str = "SPOT",
        expiry: datetime | date | str | None = None,
        strike: float | None = None,
        option_type: str | None = None,
        tradingsymbol: str | None = None,
    ) -> ProviderResult:
        """Resolve exactly one live instrument or return a structured failure."""


@dataclass(frozen=True)
class TradeLeg:
    """One broker-neutral strategy leg."""

    side: str
    quantity: int = 1
    entry_premium: float | None = None
    exit_premium: float | None = None
    strike: float | None = None
    option_type: str | None = None
    instrument: InstrumentSpec | None = None

    def __post_init__(self) -> None:
        side = str(self.side).strip().upper()
        if side not in {"BUY", "SELL", "LONG", "SHORT"}:
            raise ValueError("side must be BUY/LONG or SELL/SHORT")
        normalized_side = "BUY" if side in {"BUY", "LONG"} else "SELL"
        object.__setattr__(self, "side", normalized_side)

        if isinstance(self.quantity, bool) or int(self.quantity) <= 0:
            raise ValueError("quantity must be a positive integer")
        object.__setattr__(self, "quantity", int(self.quantity))

        if self.option_type is not None:
            normalized = str(self.option_type).strip().upper()
            if normalized in {"CALL", "C", "CE"}:
                normalized = "CALL"
            elif normalized in {"PUT", "P", "PE"}:
                normalized = "PUT"
            else:
                raise ValueError("option_type must be CALL or PUT")
            object.__setattr__(self, "option_type", normalized)

        for name in ("entry_premium", "exit_premium", "strike"):
            value = getattr(self, name)
            if value is not None:
                numeric = float(value)
                if not math.isfinite(numeric) or numeric < 0:
                    raise ValueError(f"{name} must be finite and non-negative")
                object.__setattr__(self, name, numeric)


@dataclass(frozen=True)
class StrategyTradePlan:
    strategy_name: str
    legs: tuple[TradeLeg, ...]
    basket_lots: int
    exchange_quantity: int
    point_value: float
    target_premium_points: float = TARGET_PREMIUM_POINTS
    stop_premium_points: float | None = None
    normalized_net_entry: float = 0.0
    normalized_net_exit: float = 0.0
    net_premium_pnl: float = 0.0
    rupee_pnl: float = 0.0
    target_feasible: bool = True
    failed_gates: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "legs": [
                {
                    "side": leg.side,
                    "quantity": leg.quantity,
                    "entry_premium": leg.entry_premium,
                    "exit_premium": leg.exit_premium,
                    "strike": leg.strike,
                    "option_type": leg.option_type,
                    "instrument": (
                        {
                            "exchange": leg.instrument.exchange,
                            "tradingsymbol": leg.instrument.tradingsymbol,
                            "instrument_token": leg.instrument.instrument_token,
                            "lot_size": leg.instrument.lot_size,
                            "tick_size": leg.instrument.tick_size,
                            "freeze_quantity": leg.instrument.freeze_quantity,
                        }
                        if leg.instrument is not None
                        else None
                    ),
                }
                for leg in self.legs
            ],
            "basket_lots": self.basket_lots,
            "exchange_quantity": self.exchange_quantity,
            "point_value": self.point_value,
            "target_premium_points": self.target_premium_points,
            "stop_premium_points": self.stop_premium_points,
            "normalized_net_entry": self.normalized_net_entry,
            "normalized_net_exit": self.normalized_net_exit,
            "net_premium_pnl": self.net_premium_pnl,
            "rupee_pnl": self.rupee_pnl,
            "target_feasible": self.target_feasible,
            "failed_gates": list(self.failed_gates),
        }


def calculate_strategy_premium_pnl(
    legs: Sequence[TradeLeg],
) -> tuple[float, float, float]:
    """Return net entry, net exit and net P&L in premium points.

    Leg quantity is a strategy ratio unit, not the exchange basket lot count.
    """
    net_entry = 0.0
    net_exit = 0.0
    for leg in legs:
        entry = leg.entry_premium or 0.0
        exit_premium = leg.exit_premium or 0.0
        signed_entry = leg.quantity * entry
        signed_exit = leg.quantity * exit_premium
        if leg.side == "BUY":
            net_entry += signed_entry
            net_exit += signed_exit
        else:
            net_entry -= signed_entry
            net_exit -= signed_exit
    return net_entry, net_exit, net_exit - net_entry


def build_strategy_trade_plan(
    *,
    strategy_name: str,
    legs: Iterable[TradeLeg],
    basket_lots: int = 1,
    exchange_quantity: int | None = None,
    point_value: float = 1.0,
    target_premium_points: float = TARGET_PREMIUM_POINTS,
    stop_premium_points: float | None = None,
    maximum_profit_points: float | None = None,
) -> StrategyTradePlan:
    """Build a strategy-level 25-point plan."""
    leg_tuple = tuple(legs)
    if not leg_tuple:
        raise ValueError("at least one TradeLeg is required")
    if isinstance(basket_lots, bool) or basket_lots <= 0:
        raise ValueError("basket_lots must be a positive integer")
    if point_value <= 0 or not math.isfinite(point_value):
        raise ValueError("point_value must be finite and positive")
    if target_premium_points <= 0 or not math.isfinite(target_premium_points):
        raise ValueError("target_premium_points must be finite and positive")

    net_entry, net_exit, net_premium_pnl = calculate_strategy_premium_pnl(leg_tuple)
    quantity = exchange_quantity if exchange_quantity is not None else basket_lots
    if isinstance(quantity, bool) or quantity <= 0:
        raise ValueError("exchange_quantity must be a positive integer")

    rupee_pnl = net_premium_pnl * quantity * point_value
    target_feasible = True
    failed_gates: tuple[str, ...] = ()
    if maximum_profit_points is not None:
        target_feasible = maximum_profit_points >= target_premium_points
        if not target_feasible:
            failed_gates = ("TARGET_PREMIUM_POINTS_NOT_FEASIBLE",)

    return StrategyTradePlan(
        strategy_name=str(strategy_name),
        legs=leg_tuple,
        basket_lots=int(basket_lots),
        exchange_quantity=int(quantity),
        point_value=float(point_value),
        target_premium_points=float(target_premium_points),
        stop_premium_points=stop_premium_points,
        normalized_net_entry=net_entry,
        normalized_net_exit=net_exit,
        net_premium_pnl=net_premium_pnl,
        rupee_pnl=rupee_pnl,
        target_feasible=target_feasible,
        failed_gates=failed_gates,
    )


def parse_option_chain_frame(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize a provider option-chain DataFrame for Optopsy."""
    required = {
        "underlying_symbol",
        "option_type",
        "expiration",
        "quote_date",
        "strike",
        "bid",
        "ask",
        "delta",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            "historical option chain missing required columns: " + ", ".join(missing)
        )

    work = frame.copy()
    work["expiration"] = pd.to_datetime(work["expiration"], errors="coerce")
    work["quote_date"] = pd.to_datetime(work["quote_date"], errors="coerce")
    if work[["expiration", "quote_date"]].isna().any().any():
        raise ValueError("historical option chain contains invalid dates")

    work["option_type"] = work["option_type"].astype(str).str.lower().str.strip()
    work["option_type"] = work["option_type"].replace(
        {"c": "call", "ce": "call", "p": "put", "pe": "put"}
    )
    if set(work["option_type"].dropna()) - {"call", "put"}:
        raise ValueError("option_type must contain call/put or CE/PE")

    for column in ("strike", "bid", "ask", "delta"):
        work[column] = pd.to_numeric(work[column], errors="coerce")
    if work[["strike", "bid", "ask", "delta"]].isna().any().any():
        raise ValueError("historical option chain contains invalid numeric values")
    if (work["strike"] < 0).any():
        raise ValueError("historical option chain contains negative strikes")
    if (work["bid"] < 0).any() or (work["ask"] < 0).any():
        raise ValueError("historical option chain contains negative quotes")
    if (work["ask"] < work["bid"]).any():
        raise ValueError("historical option chain contains ask < bid")
    work = work.replace([float("inf"), float("-inf")], float("nan"))
    work = work.sort_values(["quote_date", "expiration", "strike"])
    return work


class CSVHistoricalOptionChainProvider(HistoricalOptionChainProvider):
    """Local CSV/Parquet provider for historical option-chain backtests."""

    def __init__(self, base_path: str | Path) -> None:
        self.base_path = Path(base_path)

    def get_option_chain(
        self,
        exchange: str,
        underlying: str,
        *,
        start: datetime | date | str,
        end: datetime | date | str,
        expiry: datetime | date | str | None = None,
    ) -> ProviderResult:
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize()
        if pd.isna(start_ts) or pd.isna(end_ts):
            return ProviderResult(
                ProviderStatus.MALFORMED,
                reason="Invalid start or end date",
                source="local",
            )
        if end_ts < start_ts:
            return ProviderResult(
                ProviderStatus.MALFORMED,
                reason="end date is before start date",
                source="local",
            )

        candidates: list[Path] = []
        if self.base_path.is_file():
            candidates = [self.base_path]
        elif self.base_path.exists():
            for suffix in ("*.csv", "*.parquet", "*.pq"):
                candidates.extend(self.base_path.glob(suffix))

        frames: list[pd.DataFrame] = []
        for candidate in candidates:
            try:
                if candidate.suffix.lower() == ".csv":
                    frame = pd.read_csv(candidate)
                elif candidate.suffix.lower() in {".parquet", ".pq"}:
                    frame = pd.read_parquet(candidate)
                else:
                    continue
                frames.append(frame)
            except Exception:
                continue
        if not frames:
            return ProviderResult(
                ProviderStatus.UNAVAILABLE,
                reason=f"No local historical chain data for {exchange}:{underlying}",
                source="local",
            )

        try:
            frame = pd.concat(frames, ignore_index=True)
            normalized = parse_option_chain_frame(frame)
            if "underlying_symbol" in normalized.columns:
                normalized = normalized[
                    normalized["underlying_symbol"].astype(str).str.upper()
                    == underlying.upper()
                ]
            normalized = normalized[
                (normalized["quote_date"] >= start_ts)
                & (normalized["quote_date"] <= end_ts)
            ]
            if expiry is not None:
                expiry_ts = pd.Timestamp(expiry).normalize()
                normalized = normalized[normalized["expiration"] == expiry_ts]
            if normalized.empty:
                return ProviderResult(
                    ProviderStatus.UNAVAILABLE,
                    reason="No rows match the requested historical range",
                    source="local",
                    data=normalized,
                )
            return ProviderResult(
                ProviderStatus.VALID,
                data=normalized,
                source="local",
            )
        except Exception as exc:
            return ProviderResult(
                ProviderStatus.MALFORMED,
                reason=f"Historical option-chain provider failed: {exc}",
                source="local",
            )
