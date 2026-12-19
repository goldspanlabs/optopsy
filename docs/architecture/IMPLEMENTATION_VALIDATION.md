# Architecture Implementation Validation

**Validation date:** 2026-12-19

This report compares the implementation against
[LIVE_OPTIONS_ARCHITECTURE.md](LIVE_OPTIONS_ARCHITECTURE.md) and the supporting
architecture documents in this directory.

## Overall Status

The repository has a working live-read and authentication foundation, but it is
not G2/G3 production-ready. Live execution remains fail-safe by default:

- G0 kill switch: enabled
- G0 execution control: disabled
- G1 authenticated instrument masters: available
- G2 risk and strategy preflight: partial
- G3 execution binding and lifecycle: partial
- G4 reconciliation and ticker: partial
- G5-G6 controlled release: missing

## Canonical Plane and Broker

| Requirement | Status | Evidence |
|---|---|---|
| One FastAPI application | Implemented | `optopsy/live_server.py: create_app()` |
| Kite authentication and token exchange | Implemented | `optopsy/broker/kite.py: login_url()`, `exchange_request_token()`, `persist_session()` |
| Fail-safe session validation | Implemented | `optopsy/broker/kite.py: require_session()` |
| Official Kite REST coverage | Partial | Orders, quotes, historical candles, margins, positions, holdings, trades, GTT and instrument master are implemented; KiteTicker is implemented as a bounded manager but remains incomplete for controlled monitoring |
| Canonical operator session | Missing | FastAPI currently uses broker credentials and environment state; it does not issue HttpOnly authenticated operator sessions |

## G0 Operator and Compliance

| Requirement | Status | Evidence |
|---|---|---|
| Kill-switch endpoint | Implemented | `GET /api/live/gates`, `POST /api/live/kill-switch` |
| Execution-enable control | Implemented | `POST /api/live/execution-control` |
| Live mutations blocked when kill switch is active | Implemented | Live execute, modify, cancel, GTT and position mutation paths check G0 |
| Persistent kill-switch state | Partial | Environment and `.env` persistence exist; no independent audit store or external fail-safe process exists |
| Daily-loss kill switch | Partial | `LIVE_DAILY_LOSS_LIMIT_RUPEES` is checked in preview and execution; no persistent daily-loss ledger or external kill-switch process exists |
| Operator identity and authorization | Missing | No operator identity, scope or role is attached to mutation routes |

G0 is the only release gate that has a visible code and test implementation.
It is still not sufficient for live enablement because execution controls and
kill-switch state are process/configuration state rather than durable,
auditable operator state.

## G1 Contract and Market Data

| Requirement | Status | Evidence |
|---|---|---|
| Kite instrument master cache | Implemented | `KiteBroker.instruments()` and `refresh_instruments()` |
| Exact generic instrument resolution | Implemented | `KiteBroker.resolve_instrument()` |
| Instrument snapshots and hashes | Implemented | `KiteBroker.instrument_snapshot()` |
| G1 segment matrix | Partial | NSE, BSE, NFO, BFO, MCX and CDS are represented; exchange-specific session, product and margin behavior is not implemented |
| NFO/BFO/MCX/CDS option-chain view | Implemented | `/api/options-chain` |
| G1 instrument status routes | Implemented | `/api/g1/status`, `/api/g1/instrument-master/{exchange}` |
| Historical option-chain provider | Partial | `CSVHistoricalOptionChainProvider` validates local CSV/Parquet snapshots |
| Live historical option-chain provider | Missing | `/api/historical/{instrument_token}` returns candle data, not timestamped option-chain snapshots |
| Provider gap reporting | Missing | No reproducible Indian segment chain gap report or licensed feed adapter exists |

## G2 Strategy and Risk

| Requirement | Status | Evidence |
|---|---|---|
| Signed leg P&L | Implemented | `optopsy/live.py: calculate_strategy_premium_pnl()` |
| 25-point basket target | Implemented | `optopsy/live.py: build_strategy_trade_plan()` |
| Target infeasibility | Implemented | `target_feasible` and `failed_gates` |
| Live 25-point feasibility | Partial | Library contracts and live-preview strategy P&L fields exist; walk-forward/OOS calibration remains missing |
| Walk-forward and out-of-sample validation | Missing | No live strategy route or release evidence |
| Basket margin availability | Partial | Basket margin API is fetched and interpreted in preview/execution; persisted margin snapshots and Greeks are incomplete |
| Maximum loss and basket Greeks | Partial | Conservative notional/entry-loss fields exist; no Greek or exact theoretical-max-loss aggregation engine |
| Daily-loss and 5-percent exposure | Partial | Configurable 5-percent notional and optional daily-loss limits are enforced in preview/execution |
| Stale quote/depth/candle rejection | Partial | Quote timestamps and 60-second default freshness are enforced; depth and candle freshness remain incomplete |
| Lot/tick/freeze validation | Partial | Lot, tick and freeze metadata are revalidated at execution; live ticker price movement is not yet monitoring |

## G3 Execution

| Requirement | Status | Evidence |
|---|---|---|
| Strict live preview request | Implemented | Pydantic strict models in `optopsy/live_server.py` |
| Exact contract resolution | Implemented | Preview resolves one instrument from instrument master |
| Preview idempotency key | Partial | Preview stores one key; execute reuses the preview key in the React UI and rejects mismatched keys |
| Preview hash | Implemented | Preview returns a SHA-256 snapshot hash; execute rejects mismatched preview hashes |
| Preview-to-intent lookup | Implemented | `LiveIntentStore.get_by_preview_id()` indexes previews directly and is used by `/api/live/execute` |
| Duplicate execution prevention | Implemented | A module-level process mutation lock serializes preview, execute, cancel, reconciliation and broker mutation routes across app instances; SQLite idempotency prevents repeat preview keys |
| Per-leg order state | Implemented | Every preview/execution leg has status, order ID, fill quantity, average fill price and reconciliation status |
| Ambiguous broker response handling | Partial | Entry and compensating-exit submissions use deterministic tags for broker-order correlation before cancellation or fail-closed reconciliation; durable recovery workers and order-history correlation remain incomplete |
| Partial-fill compensation | Partial | Submission failures persist known entry acknowledgements, cancel open orders and submit deterministic market exits for reconciled fills; automatic restart compensation and transactional outbox remain incomplete |

Live execution must remain disabled until G3 is complete.

## G4 Reconciliation

| Requirement | Status | Evidence |
|---|---|---|
| Kite order/trade/position retrieval | Implemented | Broker wrapper and `/api/live/reconciliation` |
| Intent-to-order correlation | Partial | Reconciliation correlates order IDs, trades and positions into per-leg states and persists snapshots |
| Startup reconciliation | Implemented | SQLite intents load at startup, the first authenticated broker access reconciles orders, trades and positions, and unresolved startup state blocks new entries |
| Partial-fill recovery | Partial | Partial fills are identified, compensated best-effort and kept reconciliation-required; startup compensation retries and net-position verification remain incomplete |
| Unknown-state operator review | Implemented | Unknown or missing broker order IDs remain `RECONCILIATION_REQUIRED` |
| Broker-native protective recovery | Partial | GTT APIs exist, but GTTs are not linked to intents or reconciled after restart |

## G5/G6 Controlled Release

No evidence exists for G5 or G6:

- no one-lot/one-segment/one-strategy rollout record
- no positive live fill and reconciliation evidence
- no stability window
- no broker/exchange approval record
- no operator sign-off record
- no segment/strategy expansion gate

## Monitoring and Protection

| Requirement | Status | Evidence |
|---|---|---|
| Kite REST quote validation | Implemented | Quote, LTP and OHLC methods |
| KiteTicker | Partial | `KiteTickerManager` provides start/stop/subscribe/status/ticks and optional execution fail-close |
| Live SL/TP/trailing/time exits | Missing | No monitoring process |
| Kill-switch exit independence | Missing | No broker-native exit worker |
| GTT placement/modification/deletion | Implemented | `KiteBroker` and `/api/gtt` routes |
| GTT reconciliation | Missing | GTT state is not tied to durable positions or intents |

## Backtest and Simulation

| Requirement | Status | Evidence |
|---|---|---|
| Optopsy simulation engine | Implemented | `optopsy/simulator.py` |
| CSV/Parquet historical chain provider | Implemented | `CSVHistoricalOptionChainProvider` |
| Strict simulation API route | Implemented | `/api/optopsy/simulate` accepts strict provider and strategy parameters |
| Backtest API route | Implemented | `/api/optopsy/backtest` runs the same provider/simulator job |
| Historical/simulation UI | Implemented | React GUI includes an Optopsy Backtest page with JSON job results |

## Persistence

The live intents are mirrored into a structured SQLite repository when
`LIVE_DATABASE_PATH` is configured. It persists:

- live intents and legs
- preview snapshots and preview hashes
- broker order events
- lifecycle transitions
- reconciliation snapshots
- idempotency keys

Still missing:

- PostgreSQL/TimescaleDB production authority
- broker position snapshots and complete broker execution-event history
- transactional outbox
- kill-switch audit store
- restart leases or reconciliation ownership

The existing PostgreSQL provider in `optopsy/data/providers/pg_store.py` is for
historical data and does not satisfy live execution persistence requirements.

## UI Validation

| Requirement | Status | Evidence |
|---|---|---|
| Kite login page | Implemented | TAFM-style login in `gui/src/App.jsx` |
| TAFM-style shell | Implemented | Header, watchlist, option chain and portfolio views |
| G0 indicators | Implemented | Header gate indicator and live-workspace banner |
| G1 readiness indicator | Implemented | G1 segment count in the React header |
| Live preview and execute controls | Partial | Execution reuses preview hash and idempotency key; risk board is present but Greeks and preview details remain incomplete |
| Reconciliation panel | Partial | `/api/live/reconciliation` returns correlated intent states; no React reconciliation board |
| Partial-fill rendering | Partial | Per-leg fill fields exist in API intent state; no dedicated React fill board |

## Paper and Legacy Residue

Runtime live surfaces set `paper_trading=False` and do not expose paper order
submission. Supporting migrated TAFM documents remain in `docs/architecture`,
some of which describe superseded PAPER-ledger or analysis-only approaches.
These documents are retained as historical/reference material and are clearly
not the canonical live architecture.

## Release Gate Summary

| Gate | Status | Practical interpretation |
|---|---|---|
| G0 | Partial | Operator controls exist, but are not durable or audit-grade |
| G1 | Partial | Instrument and live market primitives exist; segment adapters remain incomplete |
| G2 | Partial | Strategy P&L, preview hash, margin, notional, daily-loss and quote-freshness preflight exist; Greeks, historical walk-forward and exact max-loss remain incomplete |
| G3 | Partial | Live binding, SQLite lifecycle, per-leg states and reconciliation exist; compensation, durable broker transactions and outbox remain incomplete |
| G4 | Partial | Broker reconciliation and ticker status exist; startup worker, fail-closed monitoring and protective recovery remain incomplete |
| G5 | Missing | Controlled one-lot live release is not approved |
| G6 | Missing | Production expansion is not approved |

## Immediate Priorities

1. Make G0 durable and independent: persistent kill-switch/audit state,
   authenticated operator scope, external kill-switch process and manual recovery.
2. Complete G2 and G3: preview hash, freshness, margin, Greeks, maximum loss,
   daily loss, 5% notional, immutable execution binding and typed errors.
3. Add durable G4 reconciliation: PostgreSQL intent/leg/order/fill tables,
   transactional outbox, startup worker and KiteTicker fail-closed monitoring.

## Latest Validation Evidence

- Full Python suite: `1462 passed`, `4 subtests passed`
- G2-G4 focused suite: `35 passed`
- Live execution-state suite: `31 passed`
- Live preview: preview hash and preview-idempotency mismatch tests pass
- SQLite repository: intent persistence round-trip test passes
- Optopsy simulation: strict CSV/Parquet provider job route test passes
- KiteTicker: status route and manager surface pass
- React GUI: 2 tests passed and the production build completed
- Strict MkDocs build: passed
- Ruff and Ty: passed
- API health: `live_trading=true`, `paper_trading=false`
- G0 gate: live execution blocked by default
- Preview execution: mismatched idempotency keys return `409`; preview lookup now uses the preview ID index
