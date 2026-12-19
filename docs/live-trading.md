# Live Trade-Plan Contracts

Optopsy does not place orders or depend on a broker SDK. It provides
broker-neutral contracts that a downstream application can use to build,
validate and execute live option trades.

## Public API

The live integration types are available from the package root:

```python
import optopsy as op

op.ProviderStatus
op.ProviderResult
op.InstrumentSpec
op.TradeLeg
op.StrategyTradePlan
op.build_strategy_trade_plan
op.calculate_strategy_premium_pnl
op.CSVHistoricalOptionChainProvider
```

## Historical Option-Chain Provider

Providers return structured statuses rather than silently treating missing
data as success:

- `valid`
- `unavailable`
- `stale`
- `malformed`
- `derived`

Implement `HistoricalOptionChainProvider`, `HistoricalUnderlyingProvider`,
or `InstrumentProvider` for a data source.

The built-in CSV/Parquet provider validates:

- required option-chain columns
- date columns
- call/put option types
- strike and quote values
- ask/bid ordering
- requested date range

```python
provider = op.CSVHistoricalOptionChainProvider("historical_chains")
result = provider.get_option_chain(
    "NFO",
    "NIFTY",
    start="2026-12-01",
    end="2026-12-31",
    expiry="2026-12-24",
)

if result.status != op.ProviderStatus.VALID:
    raise RuntimeError(result.reason)

data = op.parse_option_chain_frame(result.data)
```

## Strategy-Level Premium Target

The default target is 25 premium points for the complete strategy:

```python
legs = (
    op.TradeLeg("BUY", quantity=1, entry_premium=50, exit_premium=75),
)

plan = op.build_strategy_trade_plan(
    strategy_name="long_call",
    legs=legs,
    basket_lots=1,
    exchange_quantity=75,
    point_value=1.0,
)

print(plan.net_premium_pnl)  # 25
print(plan.rupee_pnl)        # 1875
```

Lot count is not the target. It only scales the rupee P&L and risk.

For a multi-leg debit or credit strategy, the target is the combined net
premium P&L:

```python
net_entry = paid_premium - received_premium
net_exit = exit_paid_premium - exit_received_premium
net_premium_pnl = net_exit - net_entry
```

The target must be marked infeasible for a structure whose maximum profit
cannot reach 25 points after spread, commission and slippage:

```python
plan = op.build_strategy_trade_plan(
    strategy_name="credit_spread",
    legs=legs,
    maximum_profit_points=10,
)

if not plan.target_feasible:
    raise RuntimeError(plan.failed_gates)
```

## Broker Integration Boundary

Optopsy owns:

- strategy calculations
- option-chain normalization
- signed leg P&L
- strategy-level target feasibility
- raw and simulated trade outputs

The downstream application owns:

- broker authentication
- exact contract resolution
- live quote and depth
- margin and order preview
- one-click execution
- fill reconciliation
- partial-fill compensation
- kill switch and broker-native protection

## Kite Authentication Flow

The live FastAPI application exposes the same broker-authentication contract used
by the TAFM Assistant login page:

- `GET /api/auth/status`
- `GET /api/auth/credentials-status`
- `POST /api/auth/save-credentials`
- `GET /api/auth/login-url`
- `POST /api/auth/exchange`
- `POST /api/auth/test-connection`

Configure the Kite app API key and secret, then complete the browser OAuth flow:

```text
UI -> save-credentials -> login-url -> Zerodha login
   -> callback relay -> exchange -> authenticated session
```

Set `KITE_CALLBACK_URL=https://127.0.0.1:7049` as the Kite app redirect URL.
Start the local callback relay with:

```powershell
uv run python scripts/kite_callback_relay.py
```

The relay generates a local certificate and forwards Zerodha's `request_token`
to the GUI. The access token is persisted only through the live server and
cleared when new API credentials are saved.

No live order should be submitted directly from Optopsy.
