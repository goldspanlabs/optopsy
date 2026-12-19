"""Durable SQLite lifecycle storage for live Optopsy intents."""

from __future__ import annotations

import json
import sqlite3
import threading
import weakref
from pathlib import Path
from typing import Any


class LiveExecutionRepository:
    def __init__(self, database_path: str | Path = "live_execution.sqlite3") -> None:
        self.database_path = str(database_path)
        self._lock = threading.RLock()
        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._connection: sqlite3.Connection | None = None
        self._finalizer: weakref.finalize | None = None
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        if self.database_path == ":memory:":
            if self._connection is None:
                self._connection = sqlite3.connect(
                    ":memory:",
                    check_same_thread=False,
                )
                self._connection.row_factory = sqlite3.Row
                self._finalizer = weakref.finalize(
                    self,
                    self._connection.close,
                )
            return self._connection
        connection = sqlite3.connect(
            self.database_path,
            timeout=30,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock:
            connection = self._connect()
            connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS live_intents (
                    intent_id TEXT PRIMARY KEY,
                    preview_id TEXT NOT NULL UNIQUE,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    preview_hash TEXT,
                    status TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    intent_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS live_intent_legs (
                    intent_id TEXT NOT NULL,
                    leg_index INTEGER NOT NULL,
                    tradingsymbol TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    leg_status TEXT NOT NULL,
                    order_id TEXT,
                    fill_quantity INTEGER NOT NULL DEFAULT 0,
                    average_fill_price REAL,
                    leg_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(intent_id, leg_index)
                );

                CREATE TABLE IF NOT EXISTS live_broker_events (
                    event_id TEXT PRIMARY KEY,
                    intent_id TEXT,
                    leg_index INTEGER,
                    order_id TEXT,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS live_state_transitions (
                    transition_id TEXT PRIMARY KEY,
                    intent_id TEXT NOT NULL,
                    previous_status TEXT,
                    next_status TEXT NOT NULL,
                    reason TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS live_reconciliation_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    intent_id TEXT,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS live_iv_percentile_history (
                    instrument_token INTEGER NOT NULL,
                    observation_date TEXT NOT NULL,
                    implied_volatility REAL NOT NULL,
                    window_days INTEGER NOT NULL,
                    PRIMARY KEY(instrument_token, observation_date, window_days)
                );
                """
            )
            connection.commit()
            if self.database_path != ":memory:":
                connection.close()

    def close(self) -> None:
        with self._lock:
            if self._finalizer is not None:
                self._finalizer()
            self._connection = None

    def save_iv_observation(
        self,
        instrument_token: int,
        observation_date: str,
        implied_volatility: float,
        window_days: int,
    ) -> None:
        with self._lock:
            connection = self._connect()
            connection.execute(
                """
                INSERT INTO live_iv_percentile_history (
                    instrument_token,
                    observation_date,
                    implied_volatility,
                    window_days
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(instrument_token, observation_date, window_days)
                DO UPDATE SET implied_volatility=excluded.implied_volatility
                """,
                (
                    instrument_token,
                    observation_date,
                    float(implied_volatility),
                    int(window_days),
                ),
            )
            connection.commit()
            if self.database_path != ":memory:":
                connection.close()

    def iv_observations(
        self,
        instrument_token: int,
        window_days: int,
    ) -> list[float]:
        with self._lock:
            connection = self._connect()
            rows = connection.execute(
                """
                SELECT implied_volatility
                FROM live_iv_percentile_history
                WHERE instrument_token=? AND window_days=?
                ORDER BY observation_date
                """,
                (instrument_token, window_days),
            ).fetchall()
            if self.database_path != ":memory:":
                connection.close()
            return [float(row["implied_volatility"]) for row in rows]

    def save_intent(self, intent: dict[str, Any]) -> None:
        with self._lock:
            connection = self._connect()
            connection.execute(
                """
                INSERT INTO live_intents (
                    intent_id,
                    preview_id,
                    idempotency_key,
                    preview_hash,
                    status,
                    strategy,
                    intent_json,
                    created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(intent_id) DO UPDATE SET
                    preview_hash=excluded.preview_hash,
                    status=excluded.status,
                    strategy=excluded.strategy,
                    intent_json=excluded.intent_json,
                    updated_at=excluded.updated_at
                """,
                (
                    intent["intent_id"],
                    intent["preview_id"],
                    intent["idempotency_key"],
                    intent.get("preview_hash"),
                    intent["status"],
                    intent.get("strategy", "MANUAL"),
                    json.dumps(intent, sort_keys=True, default=str),
                    intent["created_at"],
                    intent.get("updated_at", intent["created_at"]),
                ),
            )
            for index, leg in enumerate(intent.get("legs", [])):
                connection.execute(
                    """
                    INSERT INTO live_intent_legs (
                        intent_id,
                        leg_index,
                        tradingsymbol,
                        exchange,
                        leg_status,
                        order_id,
                        fill_quantity,
                        average_fill_price,
                        leg_json,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(intent_id, leg_index) DO UPDATE SET
                        leg_status=excluded.leg_status,
                        order_id=excluded.order_id,
                        fill_quantity=excluded.fill_quantity,
                        average_fill_price=excluded.average_fill_price,
                        leg_json=excluded.leg_json,
                        updated_at=excluded.updated_at
                    """,
                    (
                        intent["intent_id"],
                        index,
                        str(leg.get("tradingsymbol") or ""),
                        str(leg.get("exchange") or ""),
                        str(leg.get("status") or "VALIDATED"),
                        leg.get("order_id"),
                        int(leg.get("fill_quantity") or 0),
                        leg.get("average_fill_price"),
                        json.dumps(leg, sort_keys=True, default=str),
                        intent.get("updated_at", intent["created_at"]),
                    ),
                )
            connection.commit()
            if self.database_path != ":memory:":
                connection.close()

    def get_intent(self, intent_id: str) -> dict[str, Any] | None:
        with self._lock:
            connection = self._connect()
            row = connection.execute(
                "SELECT intent_json FROM live_intents WHERE intent_id=?",
                (intent_id,),
            ).fetchone()
            if self.database_path != ":memory:":
                connection.close()
            return json.loads(row["intent_json"]) if row is not None else None

    def get_by_preview_id(self, preview_id: str) -> dict[str, Any] | None:
        with self._lock:
            connection = self._connect()
            row = connection.execute(
                "SELECT intent_json FROM live_intents WHERE preview_id=?",
                (preview_id,),
            ).fetchone()
            if self.database_path != ":memory:":
                connection.close()
            return json.loads(row["intent_json"]) if row is not None else None

    def list_intents(self) -> list[dict[str, Any]]:
        with self._lock:
            connection = self._connect()
            rows = connection.execute(
                "SELECT intent_json FROM live_intents ORDER BY created_at"
            ).fetchall()
            if self.database_path != ":memory:":
                connection.close()
            return [json.loads(row["intent_json"]) for row in rows]

    def record_event(
        self,
        *,
        event_id: str,
        intent_id: str | None,
        leg_index: int | None,
        order_id: str | None,
        event_type: str,
        payload: dict[str, Any],
        created_at: str,
    ) -> None:
        with self._lock:
            connection = self._connect()
            connection.execute(
                """
                INSERT INTO live_broker_events (
                    event_id,
                    intent_id,
                    leg_index,
                    order_id,
                    event_type,
                    payload_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO NOTHING
                """,
                (
                    event_id,
                    intent_id,
                    leg_index,
                    order_id,
                    event_type,
                    json.dumps(payload, sort_keys=True, default=str),
                    created_at,
                ),
            )
            connection.commit()
            if self.database_path != ":memory:":
                connection.close()

    def record_transition(
        self,
        *,
        transition_id: str,
        intent_id: str,
        previous_status: str | None,
        next_status: str,
        reason: str,
        payload: dict[str, Any],
        created_at: str,
    ) -> None:
        with self._lock:
            connection = self._connect()
            connection.execute(
                """
                INSERT INTO live_state_transitions (
                    transition_id,
                    intent_id,
                    previous_status,
                    next_status,
                    reason,
                    payload_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    transition_id,
                    intent_id,
                    previous_status,
                    next_status,
                    reason,
                    json.dumps(payload, sort_keys=True, default=str),
                    created_at,
                ),
            )
            connection.commit()
            if self.database_path != ":memory:":
                connection.close()

    def save_reconciliation(
        self,
        *,
        snapshot_id: str,
        intent_id: str | None,
        status: str,
        payload: dict[str, Any],
        created_at: str,
    ) -> None:
        with self._lock:
            connection = self._connect()
            connection.execute(
                """
                INSERT INTO live_reconciliation_snapshots (
                    snapshot_id,
                    intent_id,
                    status,
                    payload_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    intent_id,
                    status,
                    json.dumps(payload, sort_keys=True, default=str),
                    created_at,
                ),
            )
            connection.commit()
            if self.database_path != ":memory:":
                connection.close()
