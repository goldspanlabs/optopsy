# Getting Started

This guide will walk you through setting up Optopsy and running your first backtest.

## Installation

Install Optopsy using pip:

```bash
# Core library (strategies, signals, simulation, metrics)
pip install optopsy

# With Data CLI (download & cache market data, no Chainlit needed)
pip install optopsy[data]

# With AI Chat UI (includes data package)
pip install optopsy[ui]
```

### Requirements

- Python 3.12-3.13
- Pandas 2.0 or higher
- NumPy 1.26 or higher

### Package Architecture

Optopsy is organized into three tiers:

- **Core** (`optopsy`) — Strategies, entry signals, trade simulation, and risk metrics. No external data dependencies.
- **Data** (`optopsy[data]`) — Standalone `optopsy-data` CLI for downloading historical options/stock data, provider system, and smart Parquet caching. See [Data Management](data.md).
- **UI** (`optopsy[ui]`) — AI-powered chat interface for natural language backtesting. Includes the data package. See [AI Chat UI](chat-ui.md).

## Data Format

Optopsy requires historical options chain data with the following columns:

| Column | Description | Example |
|--------|-------------|---------|
| `underlying_symbol` | Ticker symbol | SPX, SPY, QQQ |
| `option_type` | Call or Put | 'c', 'p', 'call', 'put' |
| `expiration` | Option expiration date | 2023-01-20 |
| `quote_date` | Date of the quote | 2023-01-01 |
| `strike` | Strike price | 4500 |
| `bid` | Bid price | 10.50 |
| `ask` | Ask price | 11.00 |
| `delta` | Option delta | 0.30 |

!!! warning "Delta is required"
    The `delta` column is **required** for all strategies. Optopsy uses per-leg delta targeting to select strikes — without delta values in your data, no strategies can run.

### Optional Columns

| Column | Description |
|--------|-------------|
| `underlying_price` | Stock/index price (used by some signals) |
| `close` | Stock/index close price |
| `gamma` | Option gamma |
| `theta` | Option theta |
| `vega` | Option vega |
| `implied_volatility` | Implied volatility |
| `volume` | Trading volume (required for `slippage='liquidity'`) |
| `open_interest` | Open interest |

## Loading Data

### From CSV

Use `csv_data()` to load options data from a CSV file:

```python
import optopsy as op

data = op.csv_data(
    'options_data.csv',
    underlying_symbol=0,      # Column index (0-based)
    option_type=1,
    expiration=2,
    quote_date=3,
    strike=4,
    bid=5,
    ask=6,
    delta=7
)
```

Column parameters are **integer indices** (0-based) specifying the position of each column in your CSV.

### Mapping Columns by Header Name

If your CSV has a header row, you can look up each column's index by name instead of counting positions. The lookup is ordinary pandas code; `csv_data()` itself still takes integer indices.

```python
import pandas as pd
import optopsy as op

headers = pd.read_csv('options_data.csv', nrows=0).columns.tolist()
idx = {
    name: headers.index(name)
    for name in ['Symbol', 'Type', 'Expiry', 'Date', 'Strike', 'Bid', 'Ask', 'Delta']
}

data = op.csv_data(
    'options_data.csv',
    underlying_symbol=idx['Symbol'],
    option_type=idx['Type'],
    expiration=idx['Expiry'],
    quote_date=idx['Date'],
    strike=idx['Strike'],
    bid=idx['Bid'],
    ask=idx['Ask'],
    delta=idx['Delta'],
)
```

#### Counting Missing Deltas and Quotes

`csv_data()` keeps rows with missing `bid`, `ask` or `delta` values. When a strategy runs, it removes rows whose `bid` or `ask` is missing or at/below `min_bid_ask` (default `0.05`) before delta targeting. To count rows missing delta that still have a usable quote, exclude the quote failures first so the same rows are not counted twice.

```python
min_bid_ask = 0.05  # Optopsy's default
missing_delta = data['delta'].isna()
bad_quote = ~((data['bid'] > min_bid_ask) & (data['ask'] > min_bid_ask))

print('Missing delta:', missing_delta.sum())
print('Failing quote:', bad_quote.sum())
print('Both:', (missing_delta & bad_quote).sum())
print('Missing delta with usable quote:', (missing_delta & ~bad_quote).sum())
```

This is a quote-and-delta diagnostic, not a complete strategy eligibility count: DTE limits and other strategy conditions still apply. If you pass a different `min_bid_ask` value to your strategy, use that same value in this diagnostic.

For a runnable check, save this ten-row CSV as `options_data.csv`. The 490 call has no delta and no bid, the 530 call and 460 put have a usable quote but no delta, and the 500 and 520 calls have a delta but fail the quote threshold:

```csv
Date,Symbol,Type,Expiry,Strike,Bid,Ask,Delta
2024-01-02,SPY,C,2024-02-16,480,2.10,2.20,0.45
2024-01-02,SPY,C,2024-02-16,490,,2.00,
2024-01-02,SPY,C,2024-02-16,500,0.00,0.00,0.30
2024-01-02,SPY,C,2024-02-16,510,1.50,1.65,0.28
2024-01-02,SPY,C,2024-02-16,520,0.03,0.06,0.10
2024-01-02,SPY,C,2024-02-16,530,0.40,0.50,
2024-01-02,SPY,C,2024-02-16,540,3.00,3.20,0.62
2024-01-02,SPY,P,2024-02-16,470,1.80,1.90,-0.32
2024-01-02,SPY,P,2024-02-16,460,1.20,1.30,
2024-01-03,SPY,C,2024-02-16,480,2.05,2.15,0.44
```

The script prints:

```text
Missing delta: 3
Failing quote: 3
Both: 1
Missing delta with usable quote: 2
```

The reporter of issue [#328](https://github.com/goldspanlabs/optopsy/issues/328) observed this on a real SPY options chain: 1,280 rows were missing delta, and 725 of those also failed the quote check. The numbers above are from the synthetic example.

### From DataFrame

If you already have a pandas DataFrame, ensure it has the required columns:

```python
import pandas as pd
import optopsy as op

# Your existing DataFrame
df = pd.read_csv('options_data.csv')

# Rename columns to match Optopsy's expected format
df = df.rename(columns={
    'Symbol': 'underlying_symbol',
    'Type': 'option_type',
    'Expiration': 'expiration',
    'QuoteDate': 'quote_date',
    'Strike': 'strike',
    'Bid': 'bid',
    'Ask': 'ask',
    'Delta': 'delta'
})

# Now you can use it directly
results = op.long_calls(df)
```

## Running Your First Backtest

### Example: Long Calls

Let's backtest a simple long call strategy:

```python
import optopsy as op

# Load data
data = op.csv_data('SPX_2023.csv')

# Run backtest with default parameters
results = op.long_calls(data)

print(results)
```

### Example with Custom Parameters

Customize the backtest parameters:

```python
results = op.long_calls(
    data,
    max_entry_dte=60,        # Enter with 60 days to expiration
    exit_dte=30,             # Exit at 30 DTE
    dte_interval=7,          # Group results by 7-day intervals
    leg1_delta={"target": 0.30, "min": 0.20, "max": 0.40},  # Target 30-delta
    min_bid_ask=0.10         # Minimum $0.10 bid-ask spread
)

print(results.head())
```

## Understanding the Output

### Aggregated Results (Default)

By default, strategies return aggregated statistics grouped by DTE and delta ranges:

```python
results = op.long_calls(data)
print(results.columns)
# ['dte_range', 'delta_range', 'count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']
```

Example output:

| dte_range | delta_range | count | mean | std | min | 50% | max |
|-----------|-------------|-------|------|-----|-----|-----|-----|
| (0, 7] | (0.2, 0.3] | 1250 | 0.23 | 0.45 | -1.0 | 0.15 | 2.8 |
| (0, 7] | (0.3, 0.4] | 980 | 0.18 | 0.52 | -1.0 | 0.10 | 3.2 |

### Raw Trade Data

Get individual trade details by setting `raw=True`:

```python
results = op.long_calls(data, raw=True)
print(results.columns)
# ['underlying_symbol', 'expiration', 'dte_entry', 'strike', 'entry', 'exit', 'pct_change', ...]
```

This gives you every individual trade for custom analysis.

## Next Steps

- Explore [all 40 strategies](strategies.md)
- Learn about [strategy parameters](parameters.md)
- Run full simulations with `simulate()` for equity curves and risk metrics — see [Examples](examples.md#strategy-simulation)
- Filter entries with [technical analysis signals](entry-signals.md) including IV Rank and custom DataFrame signals
- Try the [AI Chat UI](chat-ui.md) for natural language backtesting
- See more [examples](examples.md) with delta targeting, slippage, and risk metrics
- Read the [API Reference](api-reference.md) for detailed function documentation

## Common Issues

### Date Format Errors

If you encounter date parsing errors, ensure your dates are in a standard format:
- ISO format: `2023-01-20`
- US format: `01/20/2023`
- European format: `20/01/2023`

The `csv_data()` function will attempt to auto-detect date formats.

### Missing Columns

If you see a "KeyError" for a column, check that:
1. The column exists in your data
2. You've specified the correct column index in `csv_data()`
3. Column names match exactly (case-sensitive)

### Empty Results

If your backtest returns no results:
- Check that your data includes a `delta` column with valid values
- Verify your `leg1_delta` range isn't too narrow for the available data
- Verify your data covers the time period you're testing
- Ensure bid/ask spreads meet the `min_bid_ask` threshold
