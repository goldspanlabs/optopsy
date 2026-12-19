# Derivative Trading Agent Architecture and Implementation Plan

## 1. Goal

Build one persistent trading agent that owns a derivative trade from the first
TradingView alert until the position is closed:

```text
TradingView signal
    |
FastAPI webhook
    |
Authenticate and reject duplicate/stale alerts
    |
Resolve the exact futures/options contract
    |
Pull Kite market data and calculate indicators
    |
Apply deterministic risk rules
    |
Calculate lot- and margin-aware quantity
    |
Place entry and broker-side protective orders
    |
Monitor ticks through KiteTicker
    |
Trail stop-loss and detect exits
    |
Close the position and persist the final result
```

This is a **target architecture and implementation plan**. It does not mean live
order execution is already enabled. The current repository remains in
analysis-only mode until the plan's safety gates are completed and explicitly
approved.

---

## 2. Current Application Position

### 2.1 Existing building blocks

| Area | Current state | Reusable for the target design |
|---|---|---|
| Kite authentication | Implemented | Yes |
| Kite quote and historical candles | Implemented | Yes |
| NFO instrument cache | Implemented | Yes, with contract-resolution improvements |
| Futures contract metadata and lot sizes | Partially implemented | Yes |
| RSI, EMA, MACD, Bollinger Bands, ATR | Implemented | Yes |
| Scenario confidence gate | Implemented | Yes |
| R:R calculation with ATR | Implemented | Yes |
| Daily-loss kill-switch | Implemented | Yes |
| Position notional limit | Implemented | Needs derivative/margin redesign |
| LangGraph analysis cycle | Implemented | Can become the analysis sub-agent |
| Paper-order simulation | Implemented | Needs persistent position state |
| Backtesting | Implemented | Can validate strategies before activation |
| Exit and trailing calculations | Partially implemented | Needs KiteTicker and broker modification |
| PostgreSQL/TimescaleDB trade logging | Partially implemented | Needs lifecycle and order tables |

### 2.2 Major missing pieces

1. TradingView webhook endpoint.
2. Webhook secret validation and replay/duplicate protection.
3. A trusted resolver for expiry, strike, option type and exact Kite symbol.
4. Persistent signal and managed-position state.
5. Margin-, stop-risk- and lot-aware sizing.
6. Entry order plus SL/TP lifecycle.
7. KiteTicker subscription and reconnect management.
8. Broker order modification for trailing stops.
9. Startup reconciliation with Kite orders and positions.
10. A controlled `ANALYSIS -> PAPER -> LIVE` execution policy.

### 2.3 Readiness estimate

| Capability | Readiness |
|---|---:|
| Market analysis and indicator engine | 80% |
| Derivative contract metadata | 55% |
| Risk guardrails | 65% |
| Execution lifecycle | 20% |
| TradingView ingestion | 0% |
| Real-time KiteTicker manager | 0% |
| End-to-end derivative automation | 30-35% |

---

## 3. SignalBuilder Review

### 3.1 Proposed product experience

Add the following primary navigation:

```text
SignalBuilder
    └── Signal
```

The `Signal` page should contain four coordinated areas:

```text
+------------------------------------------------------------------+
| Market toolbar: symbol, exchange, expiry, interval               |
+------------------------------------------------------------------+
|                                                                  |
| Default in-app candlestick chart                                 |
| - Kite market data                                               |
| - BUY / SELL / WAIT markers                                      |
| - entry, SL, TP and trailing levels                              |
|                                                                  |
+------------------------------------------------------------------+
| Pine assistant chat                                              |
| - Explain strategy logic                                         |
| - Draft or refine Pine Script                                    |
| - Show validation warnings                                       |
| - "Apply Changes" to update the editor draft                     |
+-------------------------------+----------------------------------+
| Pine Script editor            | Draft / version actions          |
|                               | - Apply                          |
|                               | - Validate                       |
|                               | - Save version                   |
|                               | - Copy to TradingView            |
|                               | - Activate monitor               |
+-------------------------------+----------------------------------+
```

`Apply Changes` must only update the editor's current draft. It must not
activate a strategy or modify a live managed position.

`Save` must create a versioned script record. The saved record should contain:

- name and description;
- Pine Script source;
- strategy version;
- target symbol, exchange, instrument and timeframe;
- expected webhook payload version;
- draft/validated/active status;
- creation and update audit fields.

### 3.2 What "TradingView chart in the app" means

The current application uses Lightweight Charts with Kite data. This remains
the recommended default chart because the application can fully control:

- candles and interval;
- indicator overlays;
- TradingView webhook signal markers;
- agent decisions;
- entry, SL, TP and trailing levels;
- position and order status.

This chart should be called the **application chart** unless an actual
TradingView widget is embedded. Lightweight Charts does not execute Pine Script.

If a TradingView-hosted widget is embedded later, it is an additional chart
source, not the execution engine. A public TradingView widget does not provide
full control over private Pine scripts, alerts or broker lifecycle state.

#### Licensed TradingView Trading Platform integration

The URLs supplied for review refer to TradingView's private, licensed
**Trading Platform**, which is based on Advanced Charts and adds the Broker
API, Account Manager, chart trading, order ticket and order/position overlays.

This product can be used in SignalBuilder as the chart implementation after
obtaining licensed access to the private `trading_platform` package.

The package requires three application adapters:

```text
TradingView Trading Platform
    |
    +-- Datafeed API ----> TAFM market-data endpoints / WebSocket stream
    |
    +-- Broker API ------> TAFM broker facade
    |                         |
    |                         +--> Trading agent risk gate
    |                         +--> Kite execution/reconciliation
    |                         +--> persistent managed-position state
    |
    +-- Save/Load API ----> TAFM layout and indicator-template storage
```

##### Verified TradingView repositories

TradingView publishes the following useful public integration references:

| Repository | Use in this project |
|---|---|
| `tradingview/charting-library-tutorial` | Datafeed and Trading Platform tutorial; includes installation scripts for authorized packages |
| `tradingview/charting-library-examples` | React and TypeScript widget integration examples |
| `tradingview/saveload_backend` | Reference save/load backend; its authentication and access control must be hardened |
| `tradingview/lightweight-charts` | Current public chart engine used by the application |

The following runtime repositories are private:

- `tradingview/charting_library` for Advanced Charts.
- `tradingview/trading_platform` for Trading Platform.

The public examples explicitly require granted GitHub access before their
package-install helpers can download the runtime. Visibility of the public
TradingView organization page does not itself grant access to these private
repositories.

After authorized GitHub SSH access is configured, the verified package flow
documented by TradingView is conceptually:

```bash
npm run tv:install:tp -- 33.1.0
```

That helper is part of the public tutorial project; it installs the tested
Trading Platform package and Broker Demo bundle into a vendor location. Our
project should implement an equivalent version-pinned, non-interactive setup
script rather than committing licensed runtime files.

Before development starts, access must be proven from the development machine
for:

```text
tradingview/charting_library
tradingview/trading_platform
```

If SSH access is absent, development should continue with Lightweight Charts
and the TAFM datafeed/broker contracts. The Trading Platform component remains
behind a runtime capability flag until the licensed package is installed.

##### Datafeed adapter

Implement the TradingView Datafeed API in the frontend adapter:

- configuration and supported resolutions;
- exact symbol search and symbol resolution;
- historical bar retrieval;
- real-time bar subscription;
- quote retrieval;
- quote subscription for Trading Platform.

The FastAPI backend can expose Kite-backed UDF-compatible endpoints for a
quick prototype, but a custom datafeed is preferred for live quotes because
it supports the WebSocket stream already planned for KiteTicker.

##### Broker adapter

Implement TradingView's `IBrokerTerminal` interface through a React/JavaScript
broker facade. The facade calls TAFM APIs rather than Kite directly.

Required capabilities include:

- account information and balances;
- account-specific supported order types;
- open orders, positions and executions;
- place, modify and cancel requests;
- quote and order preview;
- broker status and connection state;
- asynchronous updates sent through the Trading Host callbacks.

Important: the TradingView Broker API is not permission to place orders. A
broker request from the chart must enter the same TAFM risk and lifecycle
services as a webhook signal. Manual chart trading may only bypass Pine
analysis, not the deterministic risk, sizing, reconciliation and execution
controls.

##### Save/load adapter

TradingView layouts and indicator templates should be persisted by the
application, not by browser-only local storage. Implement the library's
save/load API or adapter against TAFM endpoints. Pine editor source remains a
separate versioned `signal_script` record; a chart layout is not a Pine script.

##### Signals and studies

The library provides custom-study integration through `custom_indicators_getter`
and PineJS-compatible JavaScript study definitions. That is not equivalent to
accepting arbitrary Pine source text or running a private TradingView-hosted
Pine strategy inside the library.

Therefore:

- chart indicators can be loaded by the library as registered custom studies;
- the source Pine editor is for authoring/versioning;
- TradingView-hosted Pine execution remains responsible for webhook alerts in
  Option A;
- or a separately built local strategy runtime executes an explicitly supported
  subset in Option B.

The licensed chart package itself does not provide a server-side Pine compiler
or webhook processor for the application's own broker.

##### Proposed frontend integration

```text
trading_ui/
  public/charting_library/             # licensed package, not committed
  src/features/signals/tradingview/
    TradingTerminal.jsx
    TradingViewDatafeed.js
    TradingViewBrokerAdapter.js
    TradingViewSaveLoadAdapter.js
    tradingViewTypes.js
```

The licensed package should stay outside source control according to its
license and distribution instructions. A setup script/document should state how
an authorized developer places the package in the expected runtime directory.
Add the package path and versioned downloaded folders to `.gitignore`.

##### Recommended UI behavior

- SignalBuilder uses TradingView Trading Platform after licensing is available.
- The Kite-backed application datafeed supplies derivatives and live quotes.
- TradingView chart signals and drawing overlays call the TAFM state service.
- Webhook-generated candidates appear as chart markers.
- Agent approval, entry, SL, TP and trailing status appear in the Account
  Manager/custom tabs.
- The order ticket is gated to `ANALYSIS`, `PAPER`, or `LIVE` mode.
- In `LIVE`, manual chart orders still use the same TAFM risk policy.

#### API boundary decision

Do not embed Kite credentials or secrets in the TradingView browser adapters.
The TradingView Broker API and Datafeed API call TAFM's authenticated FastAPI
routes. FastAPI owns Kite authentication, instrument resolution, agent policy,
execution and audit persistence.

SignalBuilder should therefore contain four distinct channels:

1. TradingView-hosted Pine alert -> webhook -> agent.
2. TradingView chart manual order -> Broker API -> agent risk gate -> Kite.
3. TAFM chat/script tools -> saved script/version only.
4. KiteTicker -> agent position manager -> Trading Host/UI updates.

This separation prevents the chart, editor or Pine code from becoming the
trading authority.

### 3.3 Important Pine Script boundary

A Pine Script saved in this application cannot automatically run merely because
it exists in the editor or is displayed below a chart.

There are two supported architecture options:

#### Option A - TradingView executes Pine Script

Recommended first option:

```text
Pine code drafted/saved in SignalBuilder
    |
User copies code to TradingView
    |
TradingView runs strategy and evaluates bars
    |
TradingView alert fires
    |
Application webhook receives the candidate signal
    |
Trading agent independently confirms using Kite data
```

Advantages:

- Pine remains compatible with TradingView's own execution environment.
- The first release does not require a Pine language interpreter.
- The application receives an existing TradingView alert.

Limitation:

- TradingView alert creation and activation currently require user action
  inside TradingView. Saving in TAFM Assistance alone is not activation.

#### Option B - TAFM executes a Pine subset locally

```text
Saved local Pine/strategy definition
    |
Local parser and strategy runtime
    |
Kite candles and ticks
    |
Local strategy signal
    |
Trading agent analysis
```

This option requires a Pine parser/interpreter or a strictly supported custom
strategy language. It is a separate large subsystem and cannot be assumed to
have full TradingView Pine compatibility. It should not be included in the
initial SignalBuilder release.

### 3.4 Correct webhook flow

The webhook is a **candidate signal ingress**, not the trading decision:

```text
1. TradingView Pine condition occurs
2. TradingView sends JSON to the public HTTPS webhook
3. FastAPI authenticates, timestamps and deduplicates the alert
4. Signal is queued and persisted
5. Agent resolves the exact derivative contract
6. Agent pulls fresh Kite quote/candles
7. Agent confirms direction and calculates indicators
8. Risk engine validates R:R, confidence, liquidity, expiry and limits
9. Sizing engine calculates lots from loss, margin and exposure
10. Execution service opens the position in the configured mode
11. KiteTicker monitor owns the position until it closes
```

The webhook receiver must not send a live order directly. It must send the
candidate alert to the trading agent.

### 3.5 "Monitor the charts and then fire the agent"

SignalBuilder can display that the system is waiting and receiving signals, but
the source must be explicit:

- **TradingView source:** TradingView detects the condition and sends a webhook.
- **Kite/local source:** TAFM's own strategy runtime detects the condition from
  Kite candles or ticks.

These should not be mixed into one unstated "chart monitor". Every signal must
persist its source:

```text
TRADINGVIEW_WEBHOOK
LOCAL_STRATEGY
MANUAL
```

For the first implementation, `TRADINGVIEW_WEBHOOK` is the recommended source.
The receiving agent still validates the candidate against fresh Kite data.

### 3.6 SignalBuilder backend services

The page requires:

```text
GET/POST/PUT  /api/signal-scripts
GET/PUT       /api/signal-scripts/{id}
POST          /api/signal-scripts/{id}/validate
POST          /api/signal-scripts/{id}/activate
POST          /api/webhooks/tradingview
GET           /api/signals
GET           /api/signals/{id}
GET           /api/signals/{id}/decision
```

For Option A, `/activate` means the application is prepared to associate an
incoming webhook with that script/version. It does not activate the Pine
execution inside TradingView. The UI should state "Activate TAFM listener"
instead of implying "Activate TradingView alert".

### 3.7 SignalBuilder frontend feature structure

```text
trading_ui/src/
  pages/SignalBuilder.jsx
  features/signals/
    SignalChart.jsx
    PineAssistantChat.jsx
    PineEditor.jsx
    ScriptToolbar.jsx
    ScriptVersions.jsx
    SignalStatus.jsx
  services/signalApi.js
  store/signalStore.js
```

The existing chart adapter, market store and chat service should be reused, but
Pine-script state should remain in a dedicated signal store. UI/API requests
must use the shared service pattern rather than direct `fetch` or `axios`
calls inside components.

Use a Pine-aware editor component with at least:

- syntax highlighting;
- bracket/quote completion;
- line numbers and current-line marker;
- undo/redo;
- find/replace;
- read-only saved-version viewer;
- assistant-proposed diff preview;
- unsaved-change warning;
- keyboard save command.

The editor package and Pine highlighting strategy require a separate
implementation decision. Monaco is a likely option, but it must be introduced
through the project's dependency and design-system process.

### 3.8 Script-to-agent safety rules

The script assistant may create and edit Pine source, but it must not:

- create a Kite order;
- bypass the script validation state;
- change risk-policy constants;
- silently modify an active script version;
- treat Pine-supplied SL/TP values as final;
- execute an unapproved TradingView webhook;
- attach a webhook without contract identity and `alert_id`;
- mutate an already-managed position from normal chat text.

The agent recalculates the trade plan from fresh Kite data. Pine values are
candidate inputs, not trusted risk instructions.

### 3.9 Revised first release

The first SignalBuilder release should be:

1. Application chart at the top.
2. Pine assistant chat and editor below it.
3. Save/load/version Pine scripts.
4. Generate a copyable TradingView webhook JSON template.
5. User copies the Pine script into TradingView and configures the alert.
6. Activate a TAFM webhook listener for the saved script version.
7. Receive authenticated webhook signals.
8. Show received signals on the chart.
9. Send each signal to the trading-agent analysis state machine.
10. Remain in `PAPER` mode while the lifecycle is completed.

Local Pine execution is intentionally excluded from this release.

---

## 4. Target Architecture

```mermaid
flowchart TD
    TV[TradingView Pine Script] -->|HTTPS JSON alert| WH[FastAPI Webhook Receiver]

    WH --> AUTH[Authenticate Secret]
    AUTH --> DEDUP[Timestamp and Duplicate Validation]
    DEDUP --> QUEUE[Signal Queue]

    QUEUE --> RESOLVE[Derivative Contract Resolver]
    RESOLVE --> MARKET[Market Data Service]
    MARKET --> ANALYSIS[Trading Agent Analysis]

    ANALYSIS --> SCENARIO[Scenarios and MTF Confirmation]
    SCENARIO --> RR[ATR, SL, TP and R:R]
    RR --> RISK[Risk Policy Engine]
    RISK --> SIZING[Margin, Lot and Loss-Based Sizing]

    SIZING -->|Rejected| REJECTED[Persist Rejection]
    SIZING -->|Approved| EXEC[Execution Service]

    EXEC --> ENTRY[Place Entry Order]
    ENTRY --> PROTECT[Place or Verify Protective SL]
    PROTECT --> POSITION[Persistent Managed Position]

    POSITION --> TICKER[KiteTicker Monitor]
    TICKER --> MANAGER[Position Manager]
    MANAGER -->|Trail SL| MODIFY[Modify Broker Stop Order]
    MANAGER -->|Exit trigger| EXIT[Place Exit Order]
    MANAGER -->|Continue| TICKER

    EXIT --> RECONCILE[Broker Reconciliation]
    RECONCILE --> CLOSED[Persist Closed Trade]

    DB[(TimescaleDB)] --- WH
    DB --- ANALYSIS
    DB --- EXEC
    DB --- POSITION
    REDIS[(Redis)] --- QUEUE
    REDIS --- DEDUP
    REDIS --- MANAGER
    KITE[(Zerodha Kite Connect and KiteTicker)] --- MARKET
    KITE --- EXEC
    KITE --- TICKER
```

---

## 5. Architectural Principle: One Agent Owns One Trade

The current trade endpoint is a stateless, one-time function call. The target
system needs a managed object whose lifetime covers the complete position:

```text
SIGNAL_RECEIVED
    |
CONTRACT_RESOLVED
    |
ANALYSIS_COMPLETE
    |
RISK_APPROVED
    |
ENTRY_PENDING
    |
POSITION_OPEN
    |
SL_PROTECTED
    |
MANAGED
    |
EXIT_PENDING
    |
CLOSED
```

Failure and rejection states:

```text
REJECTED
EXPIRED
CANCELLED
BROKER_REJECTED
RECONCILIATION_REQUIRED
ERROR
```

The position should be persisted after every important transition. FastAPI
handles requests; it must not be the owner of in-memory trading state.

---

## 6. Component Responsibilities

### 5.1 TradingView webhook receiver

**Responsibility**

- Receive the alert over HTTPS.
- Validate a secret without exposing it in logs.
- Reject malformed, stale or duplicate payloads.
- Persist the original signal for audit.
- Return quickly after enqueueing the signal.

**Proposed endpoint**

```text
POST /api/webhooks/tradingview
```

The endpoint should not call Kite or run expensive analysis inline.

### 5.2 Signal worker

**Responsibility**

- Process queued alerts sequentially or with controlled concurrency.
- Prevent the same strategy/symbol/timeframe signal from opening duplicate
  positions.
- Retry safe temporary failures.
- Mark permanent validation and risk failures as rejected.

### 5.3 Derivative contract resolver

**Responsibility**

- Resolve the alert into one exact Kite instrument.
- Resolve the instrument token, exchange, tradingsymbol, expiry and lot size.
- Resolve futures expiry selection such as explicit, current month or near month.
- Resolve options by expiry, strike and CE/PE.
- Reject unknown, expired, inactive, suspended or ambiguous contracts.

The resolver must not select a contract from a symbol prefix alone.

### 5.4 Analysis engine

**Responsibility**

- Fetch fresh quote and candles for the exact executable contract.
- Use the underlying and derivative data where each is appropriate.
- Calculate RSI, EMA, MACD, Bollinger Bands, ATR, volume, trend and multi-
  timeframe confluence.
- Confirm or reject the TradingView direction.
- Produce a structured decision with reasons and evidence.

TradingView is a **signal source**, not final permission to trade. Kite market
data and the deterministic risk engine remain authoritative.

### 5.5 Risk policy engine

The initial non-negotiable policies are:

- Minimum R:R: `1:2`.
- Scenario confidence: `>= 60%`.
- Maximum daily loss: 2% of opening capital.
- Maximum position allocation: 5% of opening capital.
- Three-tier kill-switch remains active.
- Broker-side protective SL must be verified after entry.
- Market data and webhook signals must be fresh.
- Expired or near-expiry restricted contracts are rejected.
- Spread/volume/liquidity policy must pass.

The policy result must be deterministic and explain why a signal was rejected.

### 5.6 Derivative sizing engine

Futures and options cannot use equity-share sizing unchanged.

```text
lot_size from Kite contract metadata

risk_budget = opening_capital × configured risk per trade
max_loss_per_lot = abs(entry_price - stop_loss) × lot_size

risk_lots = floor(risk_budget / max_loss_per_lot)
margin_lots = floor(available_margin / estimated_margin_per_lot)
exposure_lots = floor(position_allocation_limit / contract_notional_per_lot)

final_lots = min(risk_lots, margin_lots, exposure_lots, strategy_limit)
quantity = final_lots × lot_size
```

Options require additional rules:

- Long option and short option policies must be separate.
- Buying premium has limited loss, but premium decay and gaps must be considered.
- Option selling requires stricter margin, gap-risk and volatility controls.
- `qty = lots × lot_size`; fractional or non-lot quantities must never be sent.

### 5.7 Execution service

**Responsibility**

- Use an explicit execution mode:

```text
ANALYSIS  - decision and audit only
PAPER     - simulate orders and managed position
LIVE      - submit orders to Kite
```

- Place the entry idempotently.
- Read broker order status instead of assuming success.
- Handle partial fills and rejected orders.
- Place or verify protective SL immediately.
- Persist every broker order and update ID.
- Never transition to `POSITION_OPEN` from a local success assumption.

### 5.8 KiteTicker monitor

**Responsibility**

- Maintain one WebSocket connection.
- Subscribe to active managed-position tokens.
- Reconnect with backoff.
- Resubscribe after reconnect.
- Keep a bounded in-memory candle/tick window.
- Send tick updates to the position manager.
- Reconcile against Kite REST data after reconnect.

KiteTicker should not contain risk policy. It delivers market events to the
position manager.

### 5.9 Position manager

The position manager controls an open derivative position until close:

```text
SL / TP hit
Momentum weakening
TradingView exit alert
Market-level crash gate
Maximum holding time
Expiry-risk gate
Manual kill-switch
Trailing-stop update
```

Stop-loss updates must be monotonic:

- BUY position: trailing SL can only increase.
- SELL position: trailing SL can only decrease.

Trailing calculations should never replace the broker-side SL with a local-only
value. The broker order must be modified and the new trigger verified.

### 5.10 Reconciliation service

**Responsibility**

- Run on startup.
- Periodically reconcile local `managed_positions`, Kite orders and Kite
  positions.
- Recover missing order/position transitions.
- Mark uncertain states as `RECONCILIATION_REQUIRED`.
- Prevent a second entry while reconciliation is unresolved.

---

## 7. Data Model

### 6.1 `trading_signals`

| Field | Purpose |
|---|---|
| `id` | Internal primary key |
| `alert_id` | TradingView idempotency key |
| `strategy_id` | Pine strategy identifier |
| `payload` | Original validated payload |
| `received_at` | Alert receive time |
| `signal_time` | Time reported by TradingView |
| `status` | `NEW`, `PROCESSING`, `APPROVED`, `REJECTED`, `CONSUMED` |
| `decision_reason` | Human-readable result |
| `managed_position_id` | Link to resulting trade |

### 6.2 `managed_positions`

| Field | Purpose |
|---|---|
| `id` | Internal position ID |
| `signal_id` | Source signal |
| `state` | Lifecycle state |
| `exchange` | `NFO`, `MCX`, etc. |
| `tradingsymbol` | Exact executable symbol |
| `instrument_token` | Kite token |
| `instrument_type` | `FUTURES`, `CE`, `PE` |
| `expiry` | Contract expiry |
| `strike` | Option strike if applicable |
| `direction` | `BUY` or `SELL` |
| `quantity` | Broker quantity |
| `entry_price` | Actual or intended fill |
| `current_sl` | Current effective SL |
| `tp` | Planned TP |
| `risk_amount` | Expected amount at SL |
| `mode` | `ANALYSIS`, `PAPER`, `LIVE` |
| `opened_at` | Position opened time |
| `closed_at` | Position closed time |
| `close_reason` | SL/TP/manual/momentum/expiry |
| `pnl` | Final realised P&L |

### 6.3 `broker_orders`

Store all entry, SL, TP, modification and exit orders with:

- internal order role;
- broker order ID;
- parent order ID;
- variety;
- product;
- order type;
- trigger price;
- quantity and filled quantity;
- broker status and status messages;
- request and response audit data;
- created, updated and filled timestamps.

### 6.4 `position_events`

An append-only event log for state transitions, risk decisions, trailing updates,
broker responses, reconciliations and operator actions.

---

## 8. Proposed TradingView Contract

### 7.1 Futures alert

```json
{
  "alert_id": "tv-unique-alert-id",
  "secret": "configured-webhook-secret",
  "strategy": "nifty_breakout_v1",
  "underlying": "NIFTY",
  "exchange": "NFO",
  "instrument": "FUTURES",
  "expiry": "2026-11-26",
  "direction": "BUY",
  "timeframe": "15m",
  "signal_price": 25810.50,
  "timestamp": "2026-11-24T13:05:00+05:30"
}
```

### 7.2 Options alert

```json
{
  "alert_id": "tv-unique-option-alert-id",
  "secret": "configured-webhook-secret",
  "strategy": "banknifty_momentum_v1",
  "underlying": "BANKNIFTY",
  "exchange": "NFO",
  "instrument": "OPTIONS",
  "expiry": "2026-11-25",
  "strike": 59000,
  "option_type": "CE",
  "direction": "BUY",
  "timeframe": "5m",
  "signal_price": 250.30,
  "timestamp": "2026-11-24T13:05:00+05:30"
}
```

`alert_id` must be stable and unique for that TradingView event. The server
must never treat the body `secret` as trusted after logging; it should be
redacted from stored/debug output where possible.

---

## 9. End-to-End Request Flow

```mermaid
sequenceDiagram
    participant TV as TradingView
    participant API as FastAPI
    participant Q as Signal Queue
    participant A as Trading Agent
    participant R as Risk/Sizing
    participant K as Kite
    participant DB as Database
    participant T as KiteTicker

    TV->>API: POST validated alert JSON
    API->>API: Verify secret, timestamp and duplicate
    API->>DB: Persist signal
    API->>Q: Enqueue alert_id
    API-->>TV: 202 Accepted

    Q->>A: Process signal
    A->>A: Resolve exact derivative contract
    A->>K: Fetch quote, candles and margin
    A->>A: Indicators, scenarios and R:R
    A->>R: Request risk approval and quantity
    R-->>A: Approved lots/quantity or rejection
    A->>DB: Persist decision

    alt Rejected
        A->>DB: Set signal to REJECTED
    else Approved
        A->>K: Place entry order
        K-->>A: Order ID/status
        A->>K: Place or verify protective SL
        A->>DB: Persist managed position
        A->>T: Subscribe instrument token
    end

    loop Until closed
        T->>A: Tick update
        A->>A: Momentum and exit evaluation
        alt Trailing update
            A->>K: Modify SL order
            A->>DB: Persist new SL
        else Exit
            A->>K: Place/cancel required orders
            A->>DB: Close position
        end
    end
```

---

## 10. Implementation Plan

### Phase 0 - Planning and safety decisions

**Output**

- Approve architecture.
- Choose initial product scope.
- Confirm option-buying versus option-selling scope.
- Confirm futures index/stock scope.
- Confirm `PAPER` as the only initial executable mode.
- Define the maximum simultaneous managed positions.
- Define per-trade risk budget separately from 5% notional allocation.

No live trading should be enabled in this phase.

### Phase 1 - Persistent derivative lifecycle

**Work**

- Add signal, managed-position, broker-order and event tables.
- Add repository/service methods for state transitions.
- Add a state-machine validator so illegal transitions fail.
- Add startup restoration and reconciliation service.
- Define structured errors and broker-state mapping.

**Exit criteria**

- A simulated position can survive an API restart.
- Illegal state transitions are rejected.
- Every transition is auditable.

### Phase 2 - TradingView ingestion

**Work**

- Add the Pydantic webhook schemas.
- Add webhook secret authentication.
- Add timestamp freshness validation.
- Add duplicate prevention by `alert_id`.
- Add Redis-backed queue with a database fallback strategy.
- Add a worker endpoint/service and signal status API.

**Exit criteria**

- Valid alerts are accepted exactly once.
- Duplicate/replayed alerts do not create new positions.
- Invalid alerts return explicit client errors.

### Phase 3 - Exact derivative contract resolution

**Work**

- Add an instrument-resolution service.
- Resolve exact expiry, strike, CE/PE, lot size and token.
- Validate tradable status and liquidity.
- Add explicit contract metadata to the analysis state.
- Support only the approved initial derivative scope.

**Exit criteria**

- A futures/options alert resolves to exactly one active Kite instrument.
- Expired, missing and ambiguous contracts are rejected.

### Phase 4 - Analysis and derivative risk policy

**Work**

- Reuse indicator, scenario, MTF and ATR calculators.
- Add derivative-specific freshness and liquidity checks.
- Add options-specific premium/risk checks.
- Add spread, expiry and maximum-holding policies.
- Preserve the existing 1:2 R:R, 60% confidence and kill-switch gates.

**Exit criteria**

- Every decision contains machine-readable approvals/rejections for all rules.
- Backtests and unit tests cover key reject cases.

### Phase 5 - Margin and lot-aware sizing

**Work**

- Fetch and normalize Kite margins.
- Calculate futures contract notional and estimated margin requirement.
- Calculate stop-risk per lot.
- Calculate whole-lot quantity using risk, margin, exposure and strategy limits.
- Validate existing open exposure before sizing.

**Exit criteria**

- Quantity is always a non-negative whole-lot multiple.
- All three caps are independently testable.
- Margin API failures fail closed.

### Phase 6 - Paper execution lifecycle

**Work**

- Create a persistent paper broker implementation.
- Simulate entry, fill, SL, TP, partial failure and rejection paths.
- Connect the webhook-to-close lifecycle entirely in paper mode.
- Add operator status and event endpoints.

**Exit criteria**

- TradingView alert to paper close works end to end.
- Restart recovery and reconciliation tests pass.
- No PAPER code path can call live Kite order placement.

### Phase 7 - KiteTicker managed-position monitor

**Work**

- Add KiteTicker service and subscription registry.
- Build rolling tick/candle buffers.
- Add momentum signals and event throttling.
- Add reconnect, resubscribe and REST reconciliation.
- Integrate monotonic trailing updates in paper mode.

**Exit criteria**

- WebSocket disconnect/reconnect is handled.
- Active contracts remain subscribed.
- Trailing values never move against the position.

### Phase 8 - Broker protective order lifecycle

**Work**

- Extend the Kite order wrapper for trigger price and order modification.
- Implement entry, SL, TP, exit and cancellation coordination.
- Handle partial fills and broker statuses.
- Verify protective order existence and quantity.
- Keep all behavior gated to PAPER first.

**Exit criteria**

- Entry without verified protection becomes an immediate failure state.
- Duplicate execution does not create duplicate exposure.
- Order modifications are idempotent.

### Phase 9 - Controlled live enablement

This phase is only entered after paper validation and explicit approval.

**Required controls**

- `EXECUTION_MODE=LIVE` must be explicit.
- UI and API must show live mode clearly.
- Manual kill and daily kill controls must be tested.
- Maximum loss, position and trade-count limits must be configurable and logged.
- Live credential and token expiry checks must pass.
- Startup reconciliation must be healthy.
- First rollout should use one contract, one lot and a small capital limit.

**Exit criteria**

- A controlled live canary trade completes successfully.
- All SL, exit and restart paths have been observed.
- Emergency stop is tested before and during the canary.

### Phase 10 - Expansion

Only after Phase 9:

- add additional NFO futures;
- add option buying strategies;
- add option selling only with separate risk review;
- add MCX/CDS if contract, margin and market-hour logic are validated;
- add strategy-specific risk profiles.

---

## 11. Initial Scope Recommendation

Start with the smallest reliable scope:

| Dimension | Recommended first scope |
|---|---|
| Exchange | NFO |
| Instruments | One liquid index future |
| Direction | BUY and SELL futures |
| Product | MIS/intraday |
| Execution mode | `PAPER` |
| Quantity | One lot |
| Signals | One TradingView strategy and one timeframe |
| Position limit | One managed position initially |
| Order model | Regular entry plus verified protective SL |
| Options | Later, in a separate phase |

Futures should come first because one contract has simpler risk and lifecycle
semantics than an option strike/expiry/premium combination.

---

## 12. Testing Strategy

### Unit tests

- Webhook schema and secret validation.
- Alert timestamp and duplicate handling.
- Exact contract resolution.
- R:R, confidence, liquidity and expiry gates.
- Margin-, risk- and lot-sizing boundaries.
- State-machine transitions.
- Monotonic trailing-stop updates.

### Integration tests

- Webhook to queued signal.
- Signal to paper managed position.
- Broker response to state transition.
- Restart recovery.
- Duplicate alert under concurrency.
- Disconnect and KiteTicker reconnect.
- Partial fill and rejected order behavior.

### End-to-end tests

- One complete paper futures lifecycle:

```text
BUY alert
→ approved
→ entry
→ protective SL
→ one trailing update
→ close
→ persisted P&L
```

- One rejected signal for R:R failure.
- One daily-loss kill-switch case.
- One stale/duplicate webhook case.
- One broker-unavailable case.

---

## 13. Operational Safety Requirements

- HTTPS is required for the TradingView webhook.
- Webhook secrets remain in environment/configuration, not source control.
- Never log the complete secret-bearing payload.
- All live broker calls must be idempotent or guarded by persisted identifiers.
- Every restart runs reconciliation before accepting a new live signal.
- The kill-switch prevents new entries and triggers the configured safe response
  for open positions.
- Unknown broker state fails closed into manual review.
- Database failures must be visible; an order must not be silently committed
  without an auditable record.
- PAPER and LIVE implementations must be separate, not a Boolean scattered
  across order functions.

---

## 14. Decisions Required Before Implementation

1. Which first market should be implemented: index futures, stock futures, or
   both?
2. Which initial underlying should be supported first: NIFTY, BANKNIFTY, or a
   stock?
3. Is option trading excluded from the first release?
4. What amount of capital should determine risk per trade, separately from the
   existing 5% position cap?
5. Is the first rollout strictly intraday `MIS`?
6. How many simultaneous managed positions should be allowed initially?
7. Should TradingView's direction be accepted directly, or must the agent
   independently confirm it before entry?
8. Should a manual approval checkpoint exist before every initial live trade?

Recommended first answers:

1. One liquid NFO index future.
2. NIFTY.
3. Yes, options excluded initially.
4. A separate small percentage budget, e.g. 0.5-1% risk per trade.
5. Yes, strictly intraday MIS.
6. One position.
7. Independent agent confirmation required.
8. Yes, for the first live canary rollout.

---

## 15. Definition of Done

The target is complete only when:

- a TradingView alert is authenticated and deduplicated;
- exactly one derivative contract is resolved;
- the agent confirms/rejects the signal with visible reasons;
- sizing uses risk, lots and margin;
- entry and protection are persisted and broker-verified;
- KiteTicker manages the open position;
- trailing SL is modified at the broker;
- exit closes and reconciles the position;
- restart, reconnect and duplicate scenarios pass tests;
- the full lifecycle works in PAPER mode before LIVE is considered.

