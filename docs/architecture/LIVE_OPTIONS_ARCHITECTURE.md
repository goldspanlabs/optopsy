# TAFM Assistance — Live Options Architecture

## Document Decision Summary

- Execution target: live Kite trading only.
- Historical/simulation trading: Optopsy.
- Live trade target: collect 25 option-premium points at the complete
  strategy level.
- Lot count: scales rupee P&L and risk only; it does not change the 25-point
  strategy target.
- LLM, Pine Script, TradingView and UI actions: analysis inputs only.
- Server: sole authority for contract, lot, margin, R:R, risk and execution.
- Kite: sole authority for live order status, fills and positions.
- Paper trading: not used in the target architecture.

When a strategy contains multiple legs, evaluate the combined entry and exit
net premium:

```text
Net entry premium = paid premium - received premium
Net exit premium = paid premium - received premium
Collected premium points = net exit premium - net entry premium
Required target = 25 points
```

## Architecture Review Verdict

The document defines a strong high-level live-trading architecture, but it
must be treated as a target design rather than an implementation-ready
build specification until the following corrections are incorporated.

### Critical corrections

1. **No native atomic basket order**
   Kite Connect exposes basket margin calculation and individual
   `place_order()` calls. It does not make a group of individual leg orders
   atomic. The execution service must use explicit leg state, submission
   order, partial-fill handling and compensation logic.

2. **No paper or fake live fallback**
   The live implementation must not keep a paper branch hidden behind
   configuration. Development-only modes may replay historical or shadow
   live data, but they must not create broker-style fills or appear as an
   executable live position.

3. **The app entrypoint must be unified**
   TAFMAsistance currently contains a legacy `trading_bot/src/api.py` module,
   an `trading_bot/src/api/app.py` FastAPI app and a
   `trading_bot/src/ui_api.py` compatibility wrapper. A live implementation
   needs one canonical app with one dependency graph and one Kite session.

4. **Broker state is the authority**
   Kite orders, executions and positions must be authoritative. TAFM
   database state must be a lifecycle projection and audit record, never a
   substitute fill or position source.

5. **Premium P&L needs a signed leg formula**
   The 25-point target must be computed by leg side, quantity and lot size:

   ```text
   Signed entry cash flow for each leg =
     leg_quantity * lot_size * (-1 for BUY, +1 for SELL) * entry_premium

   Signed exit cash flow for each leg =
     leg_quantity * lot_size * (+1 for BUY, -1 for SELL) * exit_premium

   Strategy premium P&L =
     sum(signed_exit_cash_flow - signed_entry_cash_flow)
   ```

   This convention supports one-leg positions, debit spreads, credit spreads,
   ratio strategies and unequal quantities. The preview must show both net
   premium P&L and rupee P&L.

6. **Historical option-chain data is a separate provider**
   yfinance-based OHLCV is not a historical option-chain data source.
   It cannot reliably supply historical bid/ask, exact strike, Greeks,
   traded volume or open interest. Optopsy needs a provider with historical
   chain snapshots or a licensed exchange/vendor feed.

7. **Exchange coverage requires instrument adapters**
   NSE, BSE, NFO, BFO, CDS and MCX have different products, sessions,
   expiries, lot sizes, tick sizes, margin rules and option semantics.
   The system needs segment-specific adapters. BFO and every future Kite
   instrument change must be treated dynamically through the instrument
   master rather than hardcoded only.

8. **The 25-point target is a policy, not a guarantee**
   The target must be marked infeasible when a credit spread or other
   structured position has no possible 25-point net-profit outcome.
   The engine must calculate target feasibility, executable bid/ask,
   slippage, commission and maximum loss.

9. **Risk must be basket risk, not only 5% notional**
   The live engine must calculate theoretical maximum loss, margin,
   aggregate basket delta/gamma/vega/theta, open positions, M2M P&L,
   available margin and daily loss. A 5% notional proxy is not sufficient.

10. **Automated exits need exchange-native protection**
    Kite disconnect or API failure must not leave an open basket protected
    only by an application process. Use exchange-supported stop orders,
    GTT or other permitted protective orders where available, with explicit
    broker and exchange support checks.

11. **The signal score must be calibrated**
    A score of 80, opening-range assumptions and 60% scenario threshold are
    tuning defaults, not known profitable rules. They require walk-forward,
    out-of-sample and live slippage validation before activation.

12. **Compliance and controlled rollout are required**
    Live algorithmic trading may require exchange/broker approval, API
    permissions, strategy reporting, operator controls and an auditable
    kill-switch process. These must be part of the implementation plan.

## Improved Architecture Blueprint

The implementation should be organized as five explicit planes. A plane
must not call broker mutation APIs unless that capability is owned by the
execution plane.

### A. Canonical application plane

Create one FastAPI application:

```text
trading_bot/src/app.py
  FastAPI lifecycle
  one KiteSessionProvider
  one segmented market-data provider
  one optopsy service
  one live execution service
  one reconciliation worker
  one position monitor
```

Rules:

- `src/ui_api.py`, `src/api.py` and `src/api/app.py` must be consolidated
  or reduced to thin compatibility imports.
- Only the canonical app creates Kite sessions.
- Authentication, credentials and market sessions are initialized once.
- Routers receive dependencies only through FastAPI `Depends()`.
- No router imports another router's process-global state.
- Every process startup runs a reconciliation pass before accepting entries.

### B. Data and contract plane

Implement providers rather than one large instrument resolver:

```text
MarketDataProvider
  live quote
  depth
  candles
  historical candles

InstrumentProvider
  Kite instrument master
  exact tradingsymbol/token
  lot/tick/freeze quantity
  expiry/strike/option type

HistoricalOptionChainProvider
  timestamped option chain snapshots
  bid/ask/delta/volume/OI/IV

SegmentAdapter
  NSE/BSE/NFO/BFO/MCX/CDS validation
  session hours
  product and margin rules
```

The provider interface must distinguish:

- unavailable
- stale
- malformed
- valid
- reconstructed/derived

A missing provider result must never be converted to a zero or false success
result.

### C. Strategy and trade-plan plane

Optopsy calculates candidate strategies and historical statistics.
TAFM converts those candidates into a server-owned trade plan.

```text
StrategyRequest
  ->
StrategyCandidate
  ->
ExactInstrumentResolution
  ->
LiveContractSnapshot
  ->
BasketRiskAndMarginCheck
  ->
ImmutableTradePreview
```

The strategy plane must emit a versioned policy result:

```text
policy_version
strategy_name
strategy_parameters_hash
legs
normalized_net_entry
target_mark
stop_mark
target_feasible
maximum_loss
margin_required
greeks
signal_score
failed_gates
```

The UI is not a source of contract identity, quantity, entry, stop or target
values.

### D. Durable execution plane

The broker execution service owns state transitions and order workers.

```text
TradePreview
  ->
LiveIntent
  ->
OrderSubmissionWorker
  ->
Kite place/modify/cancel
  ->
BrokerEventRecorder
  ->
ReconciliationWorker
  ->
PositionStateProjection
```

Required infrastructure:

- PostgreSQL/TimescaleDB as the lifecycle database
- transactional outbox for order actions
- database unique constraint for idempotency keys
- worker lease/lock for each live intent
- append-only order, fill, position and reconciliation events
- no process-only Python list as execution authority
- no blind retries after ambiguous broker responses

### E. Monitoring and protection plane

Application monitoring is not the only order protection.

```text
Broker-native protective order
  +
Exchange-side trigger/status reconciliation
  +
KiteTicker live telemetry
  +
REST reconciliation fallback
  +
Kill-switch process
  +
TAFM exit monitor
```

Rules:

- The position monitor must fail closed if quote, position or broker status
  is contradictory.
- KiteTicker disconnect triggers `RECONCILIATION_REQUIRED`.
- Automated entry stops immediately on telemetry degradation.
- Broker-native protective status is reconciled after restart.
- REST is used for reconciliation and validation, not as a silent fail-open
  exit mechanism.

## 1. Purpose

This document defines the target architecture for using Optopsy and
TAFMAsistance as one live options-trading system.

The target is **live-only**:

- No PAPER trading mode.
- No internal PAPER position ledger.
- No simulated broker-side PAPER orders.
- No hidden fallback that converts live intent into a local simulation.
- Kite is the only order and position authority.
- Analysis may occur offline or during market hours.
- Live submission requires explicit server-side revalidation and a
  one-click execute action.

The existing analysis-only and PAPER-ledger implementation must be treated
as migration debt. It must not remain as a parallel execution mode.

---

## 2. System Objective

```text
GUI
  ├── Strategy selection
  ├── Historical backtest
  ├── Live option-chain view
  ├── Trade preview
  ├── One-click execute
  └── Position and order monitoring
        │
        ▼
TAFMAsistance FastAPI
  ├── Optopsy integration
  ├── Kite market-data access
  ├── Contract resolution
  ├── Risk validation
  ├── Idempotent order orchestration
  └── Reconciliation and exit monitoring
        │
        ├────────────────────┐
        ▼                    ▼
    Optopsy             Zerodha Kite
  ├── Strategy engine   ├── Quotes
  ├── Data adapter      ├── Instruments
  ├── Multi-leg P&L     ├── Margins
  ├── Simulator         ├── Orders
  └── Risk metrics      └── Positions
```

Optopsy owns strategy evaluation and historical trade construction.

TAFMAsistance owns:

- Authentication
- Live market data
- Exact contract resolution
- Risk policy
- Lot and margin validation
- Kite order submission
- Partial-fill handling
- Position reconciliation
- Stop-loss, target, trailing, and kill-switch exits
- Persistent audit records

The UI must never place, modify, or cancel orders directly.

## 2A. Indian Derivative Coverage Matrix

Every supported instrument must pass its own segment adapter.

| Segment | Kite exchange | Product families | Required adapter |
|---|---|---|---|
| NSE equity | NSE | Cash, intraday, delivery | spot price, lot quantity 1, delivery and MIS products |
| BSE equity | BSE | Cash, intraday, delivery | BSE symbol and session rules |
| NSE index/stock derivatives | NFO | Future, option, spread | exact expiry, strike, CE/PE, lot/tick/freeze quantity |
| BSE index derivatives | BFO | Future, option, spread | BSE instrument master and BFO session/risk rules |
| Currency derivatives | CDS | Future, option | INR currency unit, tick size and currency-lot rules |
| Commodity derivatives | MCX | Future, option | commodity lot/unit, currency and commodity-specific margins |

The system must not enable a strategy for a segment until that segment
provides:

- exact instrument resolution
- live quote and depth
- historical source or explicitly disclosed unsupported-history state
- session and expiry validation
- lot/tick/freeze quantity
- margin and broker-risk calculation
- commission and statutory-cost model
- close/exit rules
- reconciliation and partial-fill behavior
- explicit tests

Index futures, index options, stock futures, stock options, currency
derivatives and commodity derivatives are different product types. They
must not share a single P&L or risk formula.

---

## 3. Repository Responsibilities

### 3.1 Optopsy

Optopsy remains a Python backtesting library. It should not import
`kiteconnect`, FastAPI, React, or TAFM-specific persistence code.

Keep these Optopsy capabilities:

- CSV and option-chain DataFrame loading
- Calls and puts
- Vertical spreads
- Butterflies
- Condors
- Iron strategies
- Calendars and diagonals
- Raw trade output
- Aggregated DTE/delta statistics
- Slippage and commission
- Trade simulation
- Equity and risk metrics
- Stop-loss, take-profit, and hold-period exits

Add only reusable integration boundaries:

- A TAFM-neutral provider interface for option-chain snapshots
- A normalized live trade-plan DTO or pandas conversion helper
- Stable strategy names and definitions
- Deterministic serialization for strategy parameters
- Reusable strategy-to-raw-trade conversion

Do not add live broker mutations to Optopsy.

### 3.2 TAFMAsistance

TAFMAsistance owns the application and broker lifecycle.

Primary backend areas:

```text
trading_bot/src/
  api/routers/
    live_execution.py
    optopsy.py
    portfolio.py
    market.py
  services/
    optopsy_adapter.py
    trade_plan_builder.py
    live_order_service.py
    reconciliation_service.py
    position_monitor_service.py
  domain/
    trade_plan.py
    managed_position.py
    order_intent.py
  tools/
    kite_tools.py
    instruments.py
    market_data.py
    kite_ticker_manager.py
```

Primary UI areas:

```text
trading_ui/src/
  pages/
    Backtest.jsx
    Simulate.jsx
    StrategyBuilder.jsx
  features/
    options/
    optopsy/
    live-execution/
  services/
    api.js
  store/
    liveExecutionStore.js
    optopsyStore.js
```

Existing LLM, signal, and Pine modules remain analysis features. They must
not become alternate execution entry points.

---

## 4. Target Page Flow

### 4.1 Strategy Builder

The existing Strategy Builder becomes the trade-plan editor.

User actions:

1. Select underlying and exchange.
2. Select expiry.
3. Select a built-in or Optopsy strategy.
4. Configure legs, strikes, delta targets, quantity, DTE and exit DTE.
5. Fetch the current option chain.
6. Run a historical backtest or shadow/live-data preview.
7. Review the generated trade plan.
8. Execute with one live action.

The page must display:

- Exact NSE/BSE/NFO/BFO/MCX/CDS contracts
- Instrument tokens
- Current bid, ask and last price
- Delta and freshness
- Lot size
- Net debit or credit
- Maximum theoretical loss
- Maximum theoretical profit
- Breakeven points
- Estimated margin
- R:R
- Position-size percentage
- Daily-loss impact
- Kill-switch state
- Live-order preview

The UI must not show or accept a fake fill. Live quotes are previews only
until Kite returns order status and executions.

### 4.2 Simulation Page

The placeholder [Simulate.jsx](/C:/Source/TAFMAsistance/TAFMAsistance/trading_ui/src/pages/Simulate.jsx)
should be replaced by Optopsy results.

It should accept:

- Strategy
- Historical data range
- Capital
- Quantity
- Maximum concurrent positions
- Entry DTE
- Exit DTE
- Slippage
- Commission
- Stop-loss
- Take-profit
- Maximum hold days

It should display:

- Trade log
- Equity curve
- Win rate
- Profit factor
- Total P&L
- Sharpe and Sortino
- Maximum drawdown
- Exit reasons
- Commission and slippage impact

Simulation results are evidence for planning only. They must not
automatically create an order.

### 4.3 Live Execution Workspace

Add a dedicated live execution panel.

Each intent has:

- Immutable intent ID
- Snapshot hash
- Strategy and parameters
- Exact contracts
- Requested legs
- Requested quantities
- Server-derived entry prices
- Risk result
- Margin result
- Order status
- Per-leg Kite order IDs
- Partial-fill state
- Reconciliation state
- Kill-switch state

One-click execution means:

> Submit all validated legs as a server-orchestrated basket. Kite places
> individual leg orders; it does not provide an atomic multi-leg fill
> guarantee. The engine must therefore reconcile every leg and run a
> compensation policy for rejected or partial legs.

Kite may fill legs independently. The system must never claim a basket is
filled until every leg has a reconciled terminal status.

For a basket, submit in a platform-defined sequence. Initial release
policy should prefer:

1. Protective/hedge legs before tail exposure.
2. Limit/SL-M orders with validated tick and exchange limits.
3. Recheck broker positions and aggregate margin after each leg.
4. Cancel unfilled remaining entry legs if the desired basket no longer
   satisfies its risk or margin rule.
5. Close or hedge already-filled legs if continuing would create unintended
   naked risk.

The compensation action must be deterministic and persisted. It must never
depend on a new UI prompt or an unvalidated market quote.

---

## 5. Target Data Flow

### 5.1 Historical Backtest Flow

```text
UI strategy request
  ->
FastAPI Optopsy route
  ->
Load historical option-chain snapshot
  ->
Optopsy csv_data/options_data adapter
  ->
Optopsy process_strategy/simulate
  ->
Serialize StrategyResult
  ->
Persist result and trade-plan snapshot
  ->
UI chart/table/equity result
```

Historical option data must match this minimum contract:

| Column | Required |
|---|---|
| underlying_symbol | Yes |
| option_type | Yes |
| expiration | Yes |
| quote_date | Yes |
| strike | Yes |
| bid | Yes |
| ask | Yes |
| delta | Yes |
| volume | Slippage only |
| open_interest | Optional |
| implied_volatility | Optional |
| underlying_price | Optional |

The historical adapter must validate:

- File/row presence
- Column names and types
- Time ordering
- Duplicate contract snapshots
- Bid/ask validity
- Missing delta
- Duplicate entry/exit matches

The historical data source must be a provider contract, not yfinance:

```text
UnderlyingSpotProvider
  -> underlying OHLCV
HistoricalOptionChainProvider
  -> exact strikes, expiries, option type, bid, ask, delta,
     open interest, volume, IV and timestamp
InstrumentMasterProvider
  -> lot, tick, expiry, freeze quantity and exchange metadata
NormalizedChainSnapshot
  -> Optopsy-compatible or segment-specific DataFrame
```

For each supported segment, implementation must define:

- NSE/BSE cash or index spot source
- NFO/BFO future and option chain source
- MCX future and option chain source
- CDS future and option chain source
- provider license/data rights
- historical timestamp and timezone
- corporate-action and expiry adjustment rules
- missing-chain policy
- survivorship and delisting policy

An in-memory, CSV or Parquet adapter may be used for development and
backtesting, but live readiness requires a provider that can reproduce
the historical contract and quote assumptions used by the signal strategy.

Missing or invalid data must return a structured failure. It must not produce
a success-shaped empty DataFrame.

### 5.2 Live Trade Preview Flow

```text
UI strategy and lots
  ->
Server receives symbolic intent
  ->
Resolve exact Kite instruments
  ->
Fetch fresh quote/depth
  ->
Fetch candles and indicators
  ->
Fetch margins and existing positions
  ->
Select final contract quantities
  ->
Calculate debit/credit and R:R
  ->
Run all live risk gates
  ->
Persist immutable trade preview
  ->
Return preview to UI
```

The server must derive all contract identity and market values. The UI must
not send a filled entry price, SL, TP or ATR as execution authority.

### 5.3 Live Submission Flow

```text
One-click execute
  ->
Validate session and execution mode
  ->
Reload latest Kite contracts
  ->
Reload latest quote/depth
  ->
Recheck lot size and margin
  ->
Recheck kill switch and 2% daily-loss limit
  ->
Recheck 5% position notional limit
  ->
Recheck R:R >= 2
  ->
Recheck idempotency key
  ->
Submit one leg at a time or an exchange-supported basket abstraction
  ->
Persist each Kite order ID immediately
  ->
Poll and reconcile order status
  ->
Reconcile positions and average prices
  ->
Return submitted/filled/rejected/partial status
```

No simulated fallback is permitted when Kite submission fails.

---

## 6. Live Execution Architecture

### 6.1 Core Services

#### OptopsyAdapter

Responsibilities:

- Convert TAFM strategy requests to Optopsy kwargs
- Load a normalized historical DataFrame
- Call Optopsy strategy functions or `simulate()`
- Convert raw pandas output into JSON-safe DTOs
- Prevent NaN/inf values from leaking across API boundaries
- Preserve source, parameters and snapshot hash

#### TradePlanBuilder

Responsibilities:

- Convert an Optopsy strategy result or UI leg selection into an exact
  live trade plan
- Resolve one instrument per leg
- Preserve leg side and option type
- Calculate quantities in whole lots
- Reject unsupported or ambiguous contract mappings

#### LiveOrderService

Responsibilities:

- Revalidate the immutable preview
- Recheck market and risk state
- Submit Kite orders
- Attach tags and idempotency identifiers
- Persist order events before and after API calls
- Modify/cancel live orders
- Reconcile all partial fills

#### ReconciliationService

Responsibilities:

- Reconcile Kite orders, trades and positions
- Detect missing or extra broker state
- Recover from process restart
- Mark unknown state for operator review
- Never guess a fill price or quantity

#### PositionMonitorService

Responsibilities:

- Poll live quotes every 30 seconds or use KiteTicker
- Check TP
- Check SL
- Check trailing stop
- Check time and MTF exit rules
- Trigger the kill switch on a breach
- Exit live positions through Kite

### 6.2 Managed Position State

The broker is the authoritative source for open quantities and average
prices.

Store TAFM lifecycle state separately:

```text
intent
  -> VALIDATED
  -> SUBMITTING
  -> PARTIALLY_FILLED
  -> OPEN
  -> MONITORING
  -> EXIT_SUBMITTING
  -> EXITED
  -> RECONCILIATION_REQUIRED
  -> CANCELLED
  -> FAILED
```

The engine should add terminal basket states for predictable failure handling:

```text
PARTIAL_ENTRY
  -> RISK_RECHECK_FAILED
  -> COMPENSATING_EXIT_SUBMITTED
  -> PARTIALLY_RECONCILED
  -> RECONCILIATION_REQUIRED

MONITORING
  -> TELEMETRY_DEGRADED
  -> PROTECTIVE_ORDER_ACTIVE
  -> DISCONNECTED
  -> RECONCILED
```

Every transition must record:

- previous and next state
- intent ID and preview hash
- leg order ID
- broker status response
- fill quantity and average price
- quote timestamp
- margin snapshot
- risk snapshot
- compensation action
- repository epoch/version

Legal transitions must be enforced in code and persisted in a state table.
Arbitrary UI updates must be rejected.

Store:

- Intent ID
- Preview hash
- Strategy snapshot
- Exchange
- Instrument
- Leg side
- Instrument token
- Quantity
- Entry price
- SL
- TP
- Kite order ID
- Broker status
- Fill quantity
- Average fill price
- Commission
- Entry/exit timestamps
- Reconciliation timestamp
- Error reason
- Exit reason
- Version

---

## 7. Exact Kite Leg Mapping

An Optopsy strategy leg must map to one exact Kite instrument.

Required mapping fields:

```text
exchange
underlying
tradingsymbol
instrument_token
expiry
strike
option_type
lot_size
tick_size
product
```

Resolution rules:

- NSE/BSE: exact active cash instrument or index cash context.
- NFO/BFO: exact active index or stock derivative instrument.
- MCX: exact active commodity future or option contract.
- CDS: exact active currency future or option contract.
- NCO and other broker-supported exchange segments: add only through a
  segment-specific adapter after instrument, session and margin validation.
- Futures require expiry
- Options require expiry, strike and CE/PE
- Spot equities require exact NSE/BSE symbol
- Resolution must return one instrument
- Ambiguous or missing contracts are rejected
- Instrument tokens and lot sizes must be revalidated at execution

The implementation must not maintain only static lot-size tables. The live
instrument master is authoritative for:

- active/expired status
- tradingsymbol
- instrument token
- lot size
- tick size
- freeze quantity
- exchange segment
- expiry
- strike
- option/future type
- instrument class

Static tables may support offline development and startup caching, but they
must be invalidated by an authenticated Kite instrument master refresh.

Quantity conversion:

```text
requested_lots >= 1
quantity = lots * resolved_lot_size
quantity must be a whole multiple of lot_size
```

The current strategy screenshot or stale UI chain must not determine an
execution contract. Re-resolve at preview and submission.

---

## 8. Live Risk Gate

Every submission must pass all of these server-side gates:

| Gate | Rule |
|---|---|
| Execution mode | Live-only |
| Market hours | Exchange session open |
| Kite session | Fresh and authenticated |
| Kill switch | All three tiers off |
| Contract | Exact and active |
| Quote | Fresh, positive and finite |
| Candle | Fresh and internally coherent |
| Scenario confidence | >= 60% where applicable |
| R:R | >= 2.0 |
| SL distance | <= 3% of entry where applicable |
| Position notional | <= 5% of opening capital |
| Aggregate exposure | <= applicable configured exposure limit |
| Daily loss | <= 2% of opening capital |
| Margin | Available |
| Whole-lot quantity | Positive |
| Open-position conflict | Reconciled |
| Idempotency | No duplicate submission |

Basket risk must be evaluated in addition to the table:

| Risk dimension | Required calculation |
|---|---|
| Maximum loss | Broker-theoretical and strategy-theoretical max loss |
| Margin | Basket margin, available margin and post-order margin |
| Aggregate delta | Net and per-contract delta by lot |
| Gamma | Net gamma for short/long convexity risk |
| Vega | Net IV exposure |
| Theta | Intraday and overnight time decay |
| Open exposure | Existing positions plus the proposed basket |
| Daily P&L | Realized plus broker-authoritative unrealized P&L |
| Event risk | Expiry, economic event and exchange cutoff |
| Quantity freeze | Exchange freeze quantity and per-order limit |

The 5% position limit and 2% daily-loss limit are ceilings, not sufficient
conditions. The basket must fail if:

- theoretical maximum loss exceeds the configured loss budget;
- available margin is insufficient;
- aggregate exposure exceeds the configured portfolio limit;
- any existing position conflicts with the strategy;
- the loss limit is non-determinable;
- a leg cannot be assigned a valid tick, lot or margin.

The risk gate must run:

- When the preview is created
- Immediately before submission
- Before stop-loss or target modification
- Before an automated exit
- After a reconnect or startup reconciliation

An error must block submission. The UI must return the exact failed gate
and reason code.

Live mode must also check both the local Redis kill-switch key and the
on-disk kill-switch file after process restart.

---

## 9. One-Click Execution Policy

One-click means one authorized click submits a prevalidated plan. It does
not mean that the UI bypasses server validation.

Required behavior:

1. The UI sends an intent ID and idempotency key.
2. The server reloads the immutable plan.
3. The server verifies no plan mutation occurred.
4. The server rechecks contracts and market freshness.
5. The server rechecks risk and margin.
6. The server submits the legs.
7. The UI receives order IDs and broker statuses.
8. The UI polls reconciliation status.

Do not implement a local `confirm()` that merely closes a modal and trusts
frontend values.

For higher-risk basket types, TAFM should support an optional dual confirmation:

- First click: preview
- Second click: execute

But no separate paper mode should exist.

The final live submit endpoint must require an authenticated operator session
and a live execution scope.

---

## 10. Kite Integration

### 10.1 Authentication

- Keep the existing Kite OAuth/session flow.
- Persist access token securely outside source code.
- Monitor token age and show re-login state in the UI.
- On expiry, block execution and return `KITE_SESSION_EXPIRED`.
- Never keep an API secret in React.

The access token and refresh/session state must be redacted and protected.
The current `.env`-based access-token persistence may be suitable for a
single workstation prototype, but a production process should use an
encrypted secret store or approved operating-system credential mechanism.

### 10.2 Order Operations

The order service must support:

- Place
- Modify
- Cancel
- Exit
- Cancel all related leg orders
- Tail/trigger order creation
- Retry within explicit state and idempotency boundaries

Use Kite order tags or metadata where available.

Before submission, use:

- `basket_order_margins()` for an exchange basket margin estimate.
- `order_margins()` for individual margin checks when available.
- Account margin endpoints for available cash and segment margin.

These APIs are for margin calculation and individual basket placement
planning. They do not guarantee that a set of individually submitted orders
will fill as an atomic strategy. The state machine and reconciliation service
remain mandatory.

Every API call must be:

- Logged
- Retrievable by intent ID
- Timestamped
- Tagged with request ID
- Linked to the preview hash

### 10.3 KiteTicker

Add a bounded KiteTicker manager for:

- Live position monitoring
- Fast quote updates
- Reconnect handling
- Subscription deduplication
- Stale-quote detection

The REST quote endpoint remains a validation fallback.

On disconnect:

- Stop new entries immediately
- Do not present the monitor as fail-safe
- Reconcile broker-side protective orders through REST
- Activate a reconnect state
- Mark intent as `RECONCILIATION_REQUIRED`
- Revalidate through REST quote and portfolio APIs

The system may use REST for reconciliation and for a manually confirmed
broker action. It must not continue automated entry or exit decisions solely
from stale process state.

### 10.4 Order Response Handling

Never treat an order accepted by Kite as filled.

Terminal statuses should come from:

- Kite order history
- Kite executions
- Kite positions

Partial fills require a leg-level reconciliation result.

For an unhedged basket:

- Open or filled legs may require an immediate hedge or cancel action
- Risk exposure must be recalculated
- The UI must show `PARTIAL` with exact broker quantities
- The system must not wait silently or invent a net position

The submission worker must implement:

- local transaction lock and idempotency key
- deterministic tag format within Kite's tag limit
- no blind retries after an ambiguous place-order response
- order-history and trade-history reconciliation before retry
- cancel all unfilled remaining entry legs on compensation
- close or hedge filled legs where the target basket risk is no longer valid
- persist the final compensated state with broker evidence

---

## 11. Exit and Position Monitoring

The live monitor must support:

- Stop-loss
- Take-profit
- Trailing stop
- Time decay
- MTF reversal
- Expiry cutoff
- Max hold period
- Manual exit
- Kill-switch exit
- Basket-level exit
- Single-leg close
- Multi-leg close

Exit logic must use broker-authoritative positions and fresh quotes.

Where permitted by the exchange and broker, place or maintain a
broker/exchange-side protective order for the live basket or position.
The application monitor is secondary. It must not be the only protection
mechanism.

Protective order rules:

- OCO/linked behavior must be modeled explicitly because Kite GTT/SL
  support and segment eligibility may differ.
- A local trailing stop must not be represented as a protected broker
  position until a server call confirms it.
- GTT or other trigger state must be reconciled after restart.
- Automatic exit must stop if broker/position state is contradictory.
- Kill-switch exit must remain independent of UI availability.

Before a stop or target exit:

1. Resolve the position contract.
2. Recheck the kill switch.
3. Recheck quote freshness.
4. Recheck quantity and side.
5. Recheck idempotency.
6. Submit closing orders.
7. Reconcile exits.

On kill switch:

- Block all new entries.
- Cancel all open entry orders.
- Submit closing exits for reconciled open positions.
- Mark unknown states for manual reconciliation.

The kill-switch action must never depend on UI availability.

---

## 12. API Contract

### 12.1 Optopsy Routes

```text
POST /api/optopsy/backtest
GET  /api/optopsy/backtests/{job_id}

POST /api/optopsy/simulate
GET  /api/optopsy/simulations/{job_id}
```

Backtest/simulation routes should use strict Pydantic schemas and return
job IDs for long-running work.

### 12.2 Live Preview and Execution Routes

```text
POST /api/live/trade-preview
POST /api/live/execute
GET  /api/live/intents/{intent_id}
POST /api/live/intents/{intent_id}/cancel
POST /api/live/intents/{intent_id}/exit
GET  /api/live/intents
GET  /api/live/reconciliation
```

All live routes must return a stable envelope:

```json
{
  "intent_id": "uuid",
  "status": "VALIDATED",
  "data": {},
  "risk": {},
  "broker": {},
  "errors": []
}
```

### 12.3 Strict Request Principles

Live preview/execution requests must:

- Accept only exchange, underlying, strategy, contract identity,
  lots, order type and idempotency key
- Reject caller-supplied entry, SL, TP or ATR values
- Reject unknown JSON fields
- Reject bools for numeric fields
- Reject stale or ambiguous contract references
- Validate every string length and enum

Live execution must use a server-produced preview ID and preview hash.
The request must not accept an independently constructed order payload.

### 12.4 Broker Mutation Envelope

Every broker mutation result must include:

- Submitted count
- Modified count
- Cancelled count
- Kite order IDs
- Broker status
- Reconciliation status

Mutation failures must return typed errors, not generic HTTP 500 responses.

---

## 13. UI Architecture

### 13.1 Stores

Add:

- `optopsyStore.js` for backtest/simulation state
- `liveExecutionStore.js` for preview, intents and reconciliation

Remove paper-store dependencies from execution pages.

### 13.2 Services

All calls remain in `trading_ui/src/services/api.js`.

Required exports:

```text
runOptopsyBacktest
getOptopsyBacktest
runOptopsySimulation
getOptopsySimulation
createLiveTradePreview
executeLiveTrade
fetchLiveIntent
cancelLiveIntent
exitLiveIntent
fetchLiveReconciliation
```

### 13.3 Components

Create under `trading_ui/src/features/optopsy/`:

- Strategy parameters form
- Contract selector
- Delta/DTE controls
- Live preview board
- Historical trade table
- Equity chart
- Risk gates table
- One-click execution control
- Position reconciliation panel

No raw broker mutation method should exist in the React broker adapter.
The existing read-only TradingView broker adapter must be replaced or
explicitly isolated if TradingView Trading Platform is licensed later.

---

## 14. Security

- Never expose Kite API secret or access token to the browser.
- Use HttpOnly authenticated operator sessions for live execution.
- Require a live execution scope for submit, modify and cancel endpoints.
- Rate-limit live execution.
- Use idempotency keys with immutable preview hashes.
- Reject cross-site or stale operator sessions.
- Redact tokens and secrets from logs.
- Pin all Kite SDK and Optopsy dependency versions.
- Encrypt database secrets and credential storage according to deployment
  requirements.
- Keep kill-switch controls outside the normal UI action path.
- Do not let the LLM, Pine code or TradingView webhook submit an order.

The LLM and webhooks may generate or support analysis, but only the live
execution service may submit Kite orders.

---

## 15. Persistence

Use the existing TimescaleDB/SQL backend for:

- Live intents
- Live intent legs
- Broker order events
- Broker execution events
- Broker position snapshots
- Trade lifecycle transitions
- Preview snapshots
- Reconciliation results
- Kill-switch audit events
- Execution errors

Do not use JSON as the broker position authority.

Use durable execution infrastructure:

- PostgreSQL/TimescaleDB transaction tables for intent and leg state
- append-only broker order and execution events
- transactional outbox for order worker jobs
- database lock or Redis lease for each intent
- idempotency unique constraint
- reconciliation worker lease
- no broker-submission state in process-only Python lists
- no in-memory-only backtest jobs for live execution

The database must enforce:

- Immutable preview hash
- Unique idempotency key
- Unique intent ID
- One owner per reconciliation job
- Legal state transitions
- Append-only order events
- Stored source strategy and parameters
- Stored complete Kite response

---

## 16. Observability

Log structured events:

```text
live_preview_created
live_risk_gate_failed
live_submit_requested
kite_order_submitted
kite_order_modified
kite_order_cancelled
kite_order_filled
kite_position_reconciled
live_exit_requested
live_exit_filled
kill_switch_activated
reconciliation_required
kite_session_expired
```

Expose bounded operational metrics:

- Active intents
- Reconciliation lag
- Fill success
- Fill delay
- Partial-fill count
- Rejected order count
- Kill-switch state
- Kite session age
- Daily P&L
- Open notional
- Margin utilization

Do not log full API secrets or access tokens.

---

## 17. Migration Sequence

### Phase 0 — Architecture gate

- Confirm Kite API, exchange and app permissions for each supported segment.
- Confirm operator authorization and logging requirements.
- Choose one canonical FastAPI entrypoint.
- Remove process-global cross-router service dependencies.
- Create the database schema and transactional outbox.
- Define the live kill-switch operations and manual recovery procedure.
- Add source and environment guards that prevent live submission while
  paper-only code or a missing broker configuration remains active.

### Phase 1 — Contract and provider boundary

- Add Optopsy to the TAFM backend environment.
- Create the Optopsy adapter and strict strategy schema.
- Implement a historical underlying and historical option-chain provider
  abstraction.
- Implement Kite instrument-master/provider caches.
- Implement NSE/BSE/NFO/BFO/MCX/CDS segment adapters.
- Serialize raw trades and simulator results.
- Replace the Simulate placeholder with Optopsy results.
- Add end-to-end tests using local sample data.

### Phase 2 — Live preview

- Implement exact NSE/BSE/NFO/BFO/MCX/CDS contract resolution.
- Use Kite instrument master data for lot, tick, expiry and freeze quantity.
- Implement fresh quote/depth/candle validation.
- Implement margin, maximum-loss and basket-Greek validation.
- Implement target feasibility and signed leg P&L.
- Implement immutable live preview IDs and hashes.
- Remove all paper preview language from the UI.

### Phase 3 — Live order service

- Re-enable `KiteOrderManager.place_order()` or replace it with a dedicated
  `LiveOrderService`.
- Remove `PAPER_TRADING` from execution behavior.
- Consolidate legacy `src/api.py`, `src/api/app.py` and `src/ui_api.py`
  startup behavior into one canonical FastAPI app.
- Add idempotent leg submission.
- Persist every broker API request and response.
- Implement compensation policy and partial-fill state.
- Implement ambiguous-response reconciliation before blind retry.
- Add modify/cancel/exit endpoints.
- Add one-click UI execution.

### Phase 4 — Position and order reconciliation

- Reconcile Kite orders, executions and positions at startup.
- Add database lifecycle state.
- Detect partial fills and unknown positions.
- Add manual and automated live exit flows.
- Add startup recovery and reconnect handling.
- Add broker-native protective-order reconciliation.

### Phase 5 — Real-time monitoring

- Implement KiteTicker with fail-closed semantics.
- Use REST only for validation, reconciliation and explicit/manual fallback.
- Add live SL/TP and trailing exits.
- Add kill-switch exit action.
- Add live equity and P&L monitor.
- Add market-session controls.

### Phase 6 — Remove paper and analysis-only artifacts

- Remove paper environment variables.
- Remove paper store and paper routes.
- Remove paper-ledger repositories and UI routes.
- Remove paper-only options review paths.
- Remove read-only broker mutation claims.
- Update instructions and docs to live-only.

This phase must be validated by source searches and tests. Any remaining
paper or broker-mutation blocker must be intentional migration residue,
not a hidden runtime branch.

### Phase 7 — Controlled release

- Complete broker/exchange approval and operator authorization.
- Run only in a controlled market session.
- Use small lot sizes.
- Require a kill switch that is externally visible.
- Use shadow/replay validation and a provider-approved test environment
  only when such an environment exists. It must not be presented as live
  paper trading.
- Perform the first live order at one lot only, if risk and exchange
  rules permit.
- Validate one-leg and multi-leg fill behavior.
- Validate cancellation and partial fills.
- Validate restart/reconnect/reconciliation.
- Enable expanded live use only after audit.

---

## 18. File-Level Target Changes

### Backend

Add:

```text
trading_bot/src/api/routers/optopsy.py
trading_bot/src/api/routers/live_execution.py
trading_bot/src/services/optopsy_adapter.py
trading_bot/src/services/trade_plan_builder.py
trading_bot/src/services/live_order_service.py
trading_bot/src/services/reconciliation_service.py
trading_bot/src/services/position_monitor_service.py
trading_bot/src/domain/trade_plan.py
trading_bot/src/domain/live_intent.py
trading_bot/src/tools/kite_ticker_manager.py
trading_bot/tests/test_optopsy_adapter.py
trading_bot/tests/test_trade_plan_builder.py
trading_bot/tests/test_live_order_service.py
trading_bot/tests/test_reconciliation_service.py
trading_bot/tests/test_live_execution_router.py
```

Rework or remove:

```text
trading_bot/src/tools/kite_tools.py
trading_bot/src/utils/risk_manager.py
trading_bot/src/utils/paper_lifecycle.py
trading_bot/src/utils/paper_position_repository.py
trading_bot/src/api/routers/paper.py
trading_bot/src/api/routers/option_reviews.py
trading_bot/src/api/dependencies.py
trading_bot/src/main.py
trading_bot/src/ui_api.py
trading_bot/src/api.py
```

### Frontend

Add or rework:

```text
trading_ui/src/pages/Simulate.jsx
trading_ui/src/features/optopsy/
trading_ui/src/features/live-execution/
trading_ui/src/store/optopsyStore.js
trading_ui/src/store/liveExecutionStore.js
trading_ui/src/services/api.js
```

Remove or stop mounting:

- Paper lifecycle workspace
- Paper store routes
- Read-only `APPROVED_FOR_PAPER` execution claims
- Options confirmation flows that create review-only intents

---

## 19. Test Strategy

### Unit Tests

- Optopsy adapter data normalization
- Strategy parameter serialization
- Contract resolution
- Lot rounding
- Whole-lot quantity validation
- R:R tick rounding
- Kill-switch state
- Idempotency collision
- Live state transition rules
- Partial-fill reconciliation
- Stale quote rejection
- Missing margin rejection
- Multi-leg quantity mapping

### Integration Tests

- Kite authentication and session expiry
- Kite quote/option-chain integration
- Historical backtest job
- Live preview
- Live execution
- Order modification
- Order cancellation
- Position reconciliation
- Basket partial fill
- Restart/reconnect recovery
- Kill-switch entry and exit

### UI Tests

- One-click execution request shape
- Preview hash/idempotency propagation
- Live status rendering
- Partial-fill rendering
- Reconciliation-required rendering
- Session expiry rendering
- Kill-switch state rendering
- No paper controls in live UI

### Safety Tests

Run these as release gates:

- Stale quote blocks submission.
- Stale candle blocks submission.
- Ambiguous contract blocks submission.
- Duplicate idempotency key returns original result.
- Kill switch blocks entry and exit submission only according to the exit
  policy; kill-switch exit action must remain available.
- Daily-loss breach blocks new entries.
- 5% notional breach blocks entry.
- Insufficient margin blocks entry.
- Process restart reconciles existing Kite orders.
- Kite disconnect prevents fail-open execution.
- Zero/negative quantity blocks submission.
- Partial fills are not marked fully OPEN.
- UI values cannot override server-derived entry/SL/TP.
- Signed leg P&L works for debit, credit and ratio baskets.
- Historical option-chain provider data is reproducible and timestamped.
- NSE, BSE, NFO, BFO, MCX and CDS adapters reject unsupported or ambiguous
  contracts.

---

## 20. Explicitly Removed Concepts

The final target must not include:

- `PAPER_TRADING`
- Internal paper position states
- Paper operator sessions
- Paper-only option review intents
- Broker mutation counts that remain permanently zero
- Simulated order IDs presented as live fills
- LLM-generated execution permission
- Pine-script-generated execution permission
- Direct UI-to-broker mutation
- Mock success after a Kite API failure

Paper code may remain temporarily during migration, but it must not remain
as an execution branch in the released live architecture.

---

## 21. Completion Definition

The live architecture is complete only when:

1. Optopsy runs from TAFM backend routes.
2. TAFM UI can configure and run historical/simulation results.
3. TAFM UI can preview exact live option legs.
4. Server derives and revalidates contract, quantity, margin and risk.
5. One-click live execution submits only through Kite.
6. Every order has an intent and idempotency key.
7. Partial fills and rejected legs are reconciled.
8. Existing positions are recovered after restart.
9. Kill switch and daily-loss limits block new entries.
10. SL/TP/trailing/time/kill-switch exits operate against live positions.
11. Paper routes and stores are absent.
12. Broker mutation endpoints are live-enabled and audited.
13. UI and backend tests pass for success and fail-safe states.
14. One canonical FastAPI app owns the Kite session and live execution flow.
15. Every supported segment has a contract, session, margin and order adapter.
16. Broker/exchange approval and operator controls are documented and enabled.
17. The segment coverage matrix is implemented and tested, not only documented.
18. A strategy cannot be enabled for a segment without validated historical
    and live data for that segment.
19. Broker-native or exchange-native protective behavior is available or
    the system blocks entry for that segment.

---

## 21A. Release Gates

| Gate | Required evidence |
|---|---|
| G0 — Design and compliance | Canonical app, operator scope, broker permissions and kill-switch procedure |
| G1 — Contract data | Exact instrument resolution for all enabled segments |
| G1 — Historical data | Timestamped chain/underlying provider and provider gap report |
| G2 — Strategy | Walk-forward, out-of-sample and 25-point feasibility tests |
| G2 — Risk | Basket margin, Greeks, maximum loss, daily loss and exposure tests |
| G3 — Execution | Idempotency, ambiguity, partial fill and compensation tests |
| G4 — Reconciliation | Restart, Kite disconnect and protective-order recovery tests |
| G5 — Controlled live | One lot, one segment, one strategy, visible kill switch |
| G6 — Production expansion | Expanded strategy/segment only after audit and stability |

The system must remain blocked below G5. G5 does not become G6 without
positive live reconciliation, fill-quality evidence and operator sign-off.

---

## 22. Relationship to Existing Plans

This live architecture supersedes the analysis-only and PAPER-ledger
execution sections of:

- [DERIVATIVE_TRADING_AGENT_PLAN.md](DERIVATIVE_TRADING_AGENT_PLAN.md)
- [ALGO_ENGINE_DESIGN.md](ALGO_ENGINE_DESIGN.md)
- Existing analysis-only statements in project instruction files

Those documents remain useful for market-analysis, signal-ingress and
strategy design, but execution sections must be updated when implementation
begins.

---

## 23. Day-Trading Target: Capture 25 Option-Premium Points

The direct target model is an option-premium target:
buy at approximately ₹50 and exit at approximately ₹75, capturing
25 premium points. Underlying movement may confirm the entry, but the
profit target and stop must be based primarily on the selected option's or
net strategy's premium points.

The base target is **25 premium points**. The server must calculate the
actual rupee P&L by multiplying premium movement by the exchange-lot
quantity and subtracting slippage and commission.

The target is independent of the lot count. One lot, two lots or multiple
lots use the same strategy-level target:

```text
Target net strategy premium P&L = +25 points
Rupee profit = +25 points × exchange quantity × point value
```

Lot count does not increase or decrease the 25-point strategy target.
It changes only the rupee value and the position-notional/risk size.

For multi-leg ratios, the normalized P&L must use signed per-leg values:

```text
strategy_premium_pnl =
  Σ [
    side_i
    * quantity_i
    * lot_size_i
    * (exit_premium_i - entry_premium_i)
  ]

strategy_target_pnl = 25 * normalized_units * reference_point_value
```

For a conventional 1:1 one-lot basket, `normalized_units` is one complete
basket. For ratios, 1:2 or 2:1 positions must be normalized explicitly.
The target must never be implemented by adding 25 points to every leg.

A fixed 25-point target is invalid for a credit strategy if maximum
favorable net P&L is below 25 points after spread, commission and slippage.
The preview must return `target_feasible=false` for that case.

For credit, debit and ratio strategies, target/stop values must be
unambiguous net strategy marks:

```text
target_mark = entry_mark + expected_favorable_25_point_net_pnl
stop_mark = entry_mark - approved_maximum_adverse_net_pnl
```

The user-facing target must show net premium P&L in points and rupees, not
the premium of only the first long or short leg.

### 23.1 Base Trade Model

Recommended initial parameters:

| Setting | Initial value |
|---|---|
| Target | 25 option-premium points |
| Initial stop | 10–12 option-premium points |
| Maximum stop distance | 12 option-premium points |
| Minimum R:R | 2.0 |
| Preferred entry window | 09:20–14:45 IST |
| Monitoring interval | 30 seconds or KiteTicker |
| Maximum trades per session | Start with 3 |
| Trade cooldown | 15–30 minutes after rejection, stop or invalidation |
| Contract selection | ATM or first OTM with acceptable liquidity |
| Mode | Live only |

These values are guardrails, not guaranteed targets. The server must
calculate the final stop, target and quantity from fresh market data.

The base one-leg example is:

```text
Buy one selected option leg at ₹50
Exit or close it at ₹75
Whole-strategy net premium profit = +25 points
Rupee P&L = 25 × contract lot quantity
```

For an index lot of 50 units, ₹25 of option premium movement means
₹25 × 50 = ₹1,250 before brokerage, taxes and slippage.

If two lots are used, the strategy target remains 25 net premium points,
while the rupee P&L becomes ₹25 × 100 = ₹2,500 before costs.

The system must not use the underlying's strike distance as the profit
target. The target is the selected option premium or the net combined
premium of the complete multi-leg strategy.

For every strategy format, the target is evaluated on the complete
position, not on an individual leg:

```text
Net strategy entry premium = cash paid - cash received
Net strategy exit premium = cash paid - cash received
Net premium P&L = net strategy exit premium - net strategy entry premium
Required net premium gain = 25 points
```

Example:

```text
Single long call:
  Entry premium = 50
  Exit premium = 75
  Collected points = 75 - 50 = 25

Two-leg debit strategy:
  Leg 1 bought at 70
  Leg 2 sold at 20
  Net entry premium = 70 - 20 = 50
  Exit leg 1 = 90
  Exit leg 2 = 15
  Net exit premium = 90 - 15 = 75
  Collected points = 75 - 50 = 25
```

The system must not sum each leg's points independently. It must calculate
the **combined net premium gain** for the complete strategy and accept an
exit only when the strategy is worth at least 25 premium points more than
the server-calculated entry value.

For a multi-leg trade:

```text
Net entry premium = paid premium - received premium
Net exit premium = exit paid premium - exit received premium
Strategy premium profit = net exit premium - net entry premium
Target = 25 premium points for the complete strategy
```

Net credit and debit strategies need a normalized payoff:

- Long call/put: long premium entry minus long premium exit.
- Debit spread: net entry debit minus net exit debit; target can be a
  25-point net-credit improvement.
- Credit spread: collect net credit at entry and compare it with net exit
  cost; target is a 25-point net-P&L improvement where structurally valid.
- Iron condor/butterfly: use total combined premium P&L, not the profit
  of one leg alone.

### 23.2 Why Not a Fixed Premium Target

An index option premium can move differently depending on:

- Option delta
- Gamma
- Theta
- Implied volatility
- Bid/ask spread
- Liquidity
- Contract distance from ATM
- Time to expiry

Example:

```text
Entry premium = ₹50
Target premium = ₹75
Premium target = 25 points
Underlying movement = informational confirmation only
```

This is only a rough estimate. The live target must be calculated from the
chosen contract, current option Greek, spread and observed quote.

The trade-plan preview should show both:

```text
Premium entry: live server-calculated value
Premium target: entry + 25 points
Premium stop: entry - 10 to 12 points
Estimated underlying move: informational
```

An underlying-price target must not replace the 25-premium-point target.
For a multi-leg strategy, show the net premium entry and net premium target.

### 23.3 Valid-Signal Pipeline

A candidate is only valid after the complete pipeline passes:

```text
Fresh 1-minute, 5-minute and 15-minute candles
  ->
Opening-range or swing-level detection
  ->
VWAP/EMA trend confirmation
  ->
15-minute and 1-hour higher-timeframe bias
  ->
Scenario confidence >= 60%
  ->
Fresh option-chain liquidity check
  ->
Call/put OI and volume confirmation
  ->
Contract and strike selection
  ->
R:R >= 2.0
  ->
25-premium-point target feasible
  ->
Margin, quantity and kill-switch checks
  ->
Live preview
```

No LLM, webhook or UI choice may create an entry by itself.

### 23.4 Opening-Range Setup

Do not enter immediately at the open.

Recommended first phase:

1. Wait for at least 15 minutes of valid opening candles.
2. Calculate the opening high and opening low.
3. Wait for a 5-minute candle to close outside the opening range.
4. Require the next candle to confirm or hold above/below VWAP.
5. Require 3/4 timeframe EMA trend alignment for the first implementation.
6. Require enough open interest and volume in the selected option contract.

The opening-range breakout is an entry structure, not a stand-alone entry
signal.

### 23.5 Trend and Momentum Confirmation

Use a BUY candidate only if:

- Price is above VWAP.
- EMA 9 is above EMA 21.
- EMA 9/21 directional state agrees with the 15-minute and 1-hour trend.
- RSI is not already above an overbought threshold.
- The breakout candle is not excessively extended from VWAP.
- A 5-minute close confirms the move.

Use a SELL candidate only if:

- Price is below VWAP.
- EMA 9 is below EMA 21.
- EMA 9/21 directional state agrees with the 15-minute and 1-hour trend.
- RSI is not already below an oversold threshold.
- The breakout candle is not excessively extended from VWAP.
- A 5-minute close confirms the move.

Missing or contradictory timeframe evidence is `WAIT`, not an inferred buy
or sell.

### 23.6 Option-Chain Confirmation

For a CALL buy setup:

- Prefer a long call in the ATM or first OTM band.
- Confirm positive call-side volume and useful open interest.
- Reject a strike with a wide bid/ask spread.
- Reject contracts with stale quotes or invalid Greeks.
- Check for call-side OI declining or put-side OI declining in a
  call-favorable move only if the data is reliable.

For a PUT buy setup:

- Prefer a long put in the ATM or first OTM band.
- Confirm positive put-side volume and useful open interest.
- Reject a strike with a wide bid/ask spread.
- Reject contracts with stale quotes or invalid Greeks.
- Check for put-side OI declining or call-side OI declining in a
  put-favorable move only if the data is reliable.

Open Interest alone is not an entry confirmation. It must be evaluated with:

- OI change
- Volume change
- Price direction
- Strike proximity
- Bid/ask quality
- Implied-volatility context

OI change and volume must be interpreted as supporting context, not
universal directional signals. The strategy must store and test the exact
rule used for OI/volume confirmation rather than using prose-only signals
such as "OI declining confirms a trend."

Avoid a setup where:

- The underlying trend is strong but the selected option spread is too wide.
- Delta is too low for the 25-premium-point target.
- Delta is too high and gamma risk is too expensive.
- The contract has thin volume.
- Implied volatility is rising rapidly after an event.
- An expiry, economic event or market close is too close.

### 23.7 Strike Selection

Do not choose strikes emotionally.

Initial selection policy:

```text
For BUY CALL:
  prefer ATM call
  then first OTM call
  if ATM spread is not liquid

For BUY PUT:
  prefer ATM put
  then first OTM put
  if ATM spread is not liquid
```

The server must calculate:

- Absolute delta
- Distance from ATM
- Lot size
- Bid/ask spread
- Volume
- Open interest
- Estimated premium movement

The selected contract must have enough liquidity for entry and exit.

### 23.8 Trade Lifecycle

Entry is valid only if:

```text
Premium stop: entry - 10 to 12 points
Premium target: entry + 25 points
R:R >= 2.0
Target and stop are executable against live bid/ask
Position notional <= 5%
Daily-loss limit remains available
Kite quote and margin are fresh
Kill switch is off
```

After entry:

1. Monitor live underlying price.
2. Monitor live option bid/ask/last price.
3. Activate profit protection after approximately 12–15 premium points.
4. Move the stop only after a higher 5-minute confirmation.
5. Exit when the selected option or net strategy reaches +25 premium points
   only if the live premium spread provides a credible executable price.
6. Exit on underlying invalidation or a 10–12 premium-point stop.
7. Exit when a 15-minute reversal closes through VWAP/EMA structure.
8. Exit at the configured max hold time.
9. Exit before the exchange/product-specific cutoff.

The exact option premium stop and target must be recalculated from live
delta and quote evidence. It must not remain an arbitrary frontend value.

### 23.9 Next-Trade Rule

The system must not immediately repeat a failed setup.

After every trade:

```text
After TARGET:
  mark setup as completed
  cooldown: 15–30 minutes
  require a new structure

After STOP:
  mark the setup as invalid
  cooldown: at least 30 minutes
  require an opposite or materially different structure

After TIME_EXIT:
  mark the setup as no-confidence
  cooldown: 30 minutes
  require a fresh opening range or swing condition

After KILL_SWITCH:
  stop all entries for the session
```

Limit the first live implementation to:

- Maximum 3 completed trade attempts
- One open basket at a time
- No reverse trade immediately after a stop
- No trade in the final 30 minutes for a pilot

The next setup must be independently evaluated. The previous trade's P&L
must not alter the signal score or bypass the risk gate.

### 23.10 Signal Quality Score

Use a deterministic score before live execution:

| Component | Maximum points |
|---|---|
| Direction and opening-range confirmation | 20 |
| VWAP/EMA trend alignment | 20 |
| 15-minute/1-hour bias | 15 |
| Call/put OI and volume confirmation | 15 |
| 5-minute momentum and candle confirmation | 15 |
| Option liquidity and spread quality | 10 |
| Feasible 25-point premium R:R | 5 |

Initial live policy:

```text
Minimum score: 80
Minimum timeframe alignment: 3 out of 4
Minimum R:R: 2.0
Maximum allowed premium stop: 12 points
Premium target: 25 points
```

A score of 80 is a candidate threshold, not a guarantee. The server must
support calibrated thresholds after historical validation.

The score must not be enabled from fixed weights alone. It must be:

- frozen in a versioned model/policy
- tested on walk-forward and out-of-sample data
- evaluated by segment and trading window
- checked against spread, commission and slippage
- recalibrated if live performance differs

### 23.11 Required Historical Validation

Before live use, Optopsy or TAFM backtests must measure:

- Win rate
- Profit factor
- Average underlying move reached
- Average option premium move reached
- Maximum drawdown
- MAE: maximum adverse excursion
- MFE: maximum favorable excursion
- Average time to 25 premium points
- Percentage of trades that reverse before target
- False-breakout rate
- Spread and slippage impact
- Gamma/theta decay impact
- Performance by first, second and third trade
- Performance by 09:20–11:00, 11:00–13:00 and 13:00–14:45
- Performance by NFO, BFO, MCX and CDS adapter
- Broker-like fill assumptions using bid/ask and depth
- Market-impact and rejected/partial-fill events

The historical data provider must also support an exact per-segment options
universe. A strategy cannot be considered validated because it works on
NIFTY alone if the live implementation will also apply it to BSE, MCX or CDS.

A strategy should not be enabled live if historical 25-premium-point targets
depend on unrealistically perfect fill assumptions.
