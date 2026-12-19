# OptionTrading.AmoSave

A live Indian and international options trading platform built around the
Optopsy strategy engine.

## What is OptionTrading.AmoSave?

OptionTrading.AmoSave combines historical strategy backtesting, live option
data, strategy-level premium P&L, Zerodha Kite execution and a React GUI.
Broker execution is live-only and is never inferred from a conversational
interface or a UI-only order payload.

## Key Features

- **40 Built-in Strategies** - From simple calls/puts to iron condors, butterflies, condors, ratio spreads, collars, calendars, and diagonals
- **Per-Leg Delta Targeting** - Select strikes by delta with `TargetRange(target, min, max)` per leg
- **Strategy Simulation** - Chronological simulation with capital tracking, position limits, and equity curves via `simulate()`
- **Portfolio Simulation** - Weighted multi-strategy portfolio backtesting via `simulate_portfolio()`
- **Early Exits** - Stop-loss, take-profit, and max-hold-days rules for automatic position management
- **Commissions** - Model broker fees with per-contract, per-share, base fee, and min fee structures
- **Risk Metrics** - Sharpe, Sortino, VaR, CVaR, Calmar, Omega, tail ratio, and more via `compute_risk_metrics()`
- **Entry Signals** - Filter entries with TA indicators (RSI, MACD, Bollinger Bands, EMA, ATR, IV Rank) via [pandas-ta-classic](https://github.com/xgboosted/pandas-ta-classic)
- **Custom Signals** - Use `custom_signal()` to drive entries from any DataFrame with a boolean flag column
- **Slippage Modeling** - Realistic fills with mid, spread, or liquidity-based slippage
- **Flexible Grouping** - Analyze results by DTE and delta intervals
- **Any Data Source** - Works with any options data in CSV or DataFrame format
- **Pandas Native** - Returns DataFrames that integrate with your existing workflow
- **Data CLI** - Standalone `optopsy-data` CLI for [downloading and caching](data.md) historical options/stock data
- **Plugin System** - Extend with custom strategies, signals, data providers, and auth via entry points
- **Live Kite API** - Broker session, quote, instrument, margin and order services
- **Live React GUI** - Option-chain view, leg builder, preview and execute workflow

## Quick Example

```python
import optopsy as op

# Load your options data
data = op.csv_data('SPX_options.csv')

# Backtest an iron condor strategy
results = op.iron_condor(
    data,
    max_entry_dte=45,
    exit_dte=21,
    leg2_delta={"target": 0.20, "min": 0.15, "max": 0.25},
    leg3_delta={"target": 0.20, "min": 0.15, "max": 0.25},
)

print(results)
```

## Installation

```bash
# Core library (strategies, signals, simulation, metrics)
pip install optiontrading-amosave

# With Data CLI (download & cache market data)
pip install optiontrading-amosave[data]

# With live Kite API and GUI dependencies
pip install optiontrading-amosave[live]
```

**Requirements:** Python 3.12-3.13, Pandas 2.0+, NumPy 1.26+

## Getting Help

- Check the [Getting Started](getting-started.md) guide for a detailed walkthrough
- Browse [Strategies](strategies.md) for available options strategies
- Review [Parameters](parameters.md) for configuration options
- Learn about [Entry Signals](entry-signals.md) for TA-based entry filtering
- Try the [Live Trade-Plan Contracts](live-trading.md) for strategy-level execution planning
- Download and cache market data with the [Data CLI](data.md)
- Extend with [Plugins](plugins.md) for custom strategies, signals, and providers
- See [Examples](examples.md) for common use cases
- View the [API Reference](api-reference.md) for complete function documentation

## Contributing

Contributions are welcome! See the [Contributing Guide](contributing.md) for details.

## License

OptionTrading.AmoSave is released under the AGPL-3.0 License. See the [GitHub repository](https://github.com/kosurucs/OptionTrading.AmoSave) for more information.
