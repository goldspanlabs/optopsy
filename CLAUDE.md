# OptionTrading.AmoSave

This repository is the major live options-trading project.

## Purpose

- Backtest options strategies with Optopsy.
- Build broker-neutral strategy and trade-plan contracts.
- Integrate Zerodha Kite for live market data and order mutations.
- Provide a FastAPI live API.
- Provide a React GUI for preview and live execution.

No live order should originate from an LLM, Pine Script, browser JavaScript,
or a paper-trading fallback. The FastAPI server and broker reconciliation
layer are the execution authority.

## Commands

```bash
uv sync --extra live
uv run ruff format optopsy/ tests/
uv run ruff check optopsy/ tests/
uv run pytest tests/ -v
uv run ty check optopsy/

optiontrading-api

cd gui
npm install
npm run dev
npm test
npm run build
```

## Architecture

```text
React GUI
  -> FastAPI live API
  -> Kite session and instrument service
  -> Strategy preview/risk validation
  -> Live OrderService
  -> Kite individual leg orders
  -> Kite reconciliation
  -> Position monitor
```

## Core Modules

- `optopsy/core.py` — strategy execution engine
- `optopsy/simulator.py` — strategy and portfolio simulation
- `optopsy/live.py` — broker-neutral live/historical contracts
- `optopsy/broker/kite.py` — Kite SDK integration
- `optopsy/live_server.py` — FastAPI live API
- `gui/` — React live-trading GUI

## Trading Rules

- Live-only. Do not add paper-trading branches.
- Compute the complete strategy P&L.
- The default strategy-level target is 25 premium points.
- Lot count scales rupee P&L and risk, not the target.
- Revalidate contracts, quotes, margin and kill switch before execution.
- Never claim a fill until Kite orders, trades or positions confirm it.
- Fail closed on stale, malformed or contradictory broker state.
- Every broker mutation must have an intent ID and idempotency key.

## Removing Legacy AI UI

The repository no longer installs or documents Chainlit or LiteLLM.
Do not reintroduce AI chat as an execution path.
