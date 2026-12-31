# Covered & Collar Strategies

Covered strategies combine stock positions with options for income generation, downside protection, or hedging.

## Stock Data

`covered_call`, `protective_put`, and `collar` accept an optional `stock_data` parameter for actual stock prices. When provided, the underlying leg uses real stock close prices instead of a synthetic deep ITM call.

We recommend [yfinance](https://github.com/ranaroussi/yfinance) for downloading stock data:

```bash
pip install yfinance
```

The `stock_data` parameter accepts yfinance output directly for symbols that haven't split since the backtest dates:

```python
import yfinance as yf
import optopsy as op

stock = yf.download("SPY", start="2023-01-01", end="2023-12-31")
data = op.csv_data("SPY_options.csv")

results = op.covered_call(data, stock_data=stock)
```

Any DataFrame with a `close`/`Close` column and dates (as index or column) will work. The `underlying_symbol` is inferred from the options data for single-symbol datasets.

!!! warning "Splits after the backtest period"
    Yahoo adjusts past closes for every later split, also with `auto_adjust=False`, while strikes and premiums in an option chain stay as traded. If the stock has split since your backtest dates, the two don't match and a `ValueError` is raised. Pass closes as they traded instead, for example from the chain's `underlying_price` column:

    ```python
    stock = data[["underlying_symbol", "quote_date", "underlying_price"]].rename(
        columns={"underlying_price": "close"}
    )
    ```

    Closes are compared on every entry and exit date. Dates without an `underlying_price` use put-call parity, which needs a call and a put quote at the same strike, within 180 days to expiration and not more than 4 times above the price. If a date has neither, a warning says its close wasn't compared.

    By default a close may be up to 25% below the underlying price, or 33% above it. Change this with [`stock_price_tolerance`](../parameters.md#stock_price_tolerance-covered-strategies-with-stock_data). What to expect from it:

    - Splits of 3:2 and larger are found. Smaller ones such as 5:4, and small stock dividends, are within the default.
    - Dividend-adjusted closes pass until the adjustment reaches 25%, about 9 years at a 3% yield. They still differ from the traded price, and returns are computed from them as given.
    - Put-call parity ignores interest and dividends. At 5% interest it can be off by 2.5% at the money and by up to 10% at the highest strikes used. Go below 0.1 only when the chain has `underlying_price`.

!!! note "Synthetic Fallback"
    When `stock_data` is omitted, covered strategies use deep ITM calls as synthetic stock positions. This is useful when you only have options data available.

### As-traded closes for a historical option chain

If your chain lacks `underlying_price` and the stock later split, request
**unadjusted** daily closes. After a 4-for-1 split, an adjusted chart would show
a historical close of 200 as 50, while the strike in the original file stays at 200.

This example pairs an AAPL options CSV with [daily candles](https://sosovalue.com/developer/docs/reference/v3-candles).
It uses `requests` (included in `optopsy[data]`) and a [SoSoValue Develop](https://sosovalue.com/developer)
key in `SOSO_API_KEY`. Use a range that fits one page of up to 2,000 daily bars.

```python
import os

import pandas as pd
import requests

import optopsy as op

data = op.csv_data("AAPL_options.csv")
if set(data["underlying_symbol"]) != {"AAPL"} or data["quote_date"].isna().any():
    raise ValueError("Expected a single AAPL chain with dated quotes")
dates = set(data["quote_date"].dt.strftime("%Y-%m-%d"))

response = requests.get(
    "https://openapi.sosovalue.com/openapi/v3/instruments/AAPL.US/candles",
    headers={"x-soso-api-key": os.environ["SOSO_API_KEY"]},
    params={
        "interval": "1d",
        "price_type": "official_close",
        "adjust": "unadjusted",
        "from": min(dates),
        "to": max(dates),
        "limit": 2000,
    },
    timeout=15,
    allow_redirects=False,
)
if response.status_code != 200:
    raise RuntimeError(f"HTTP {response.status_code}")
page = response.json()
if str(page.get("code")) != "0" or page.get("warnings"):
    raise ValueError("Check candle access and coverage")

closes = {}
for bar in page["data"]["candles"]:
    day, close = bar["trade_date"], float(bar["close"])
    if day in closes or bar.get("provisional") or not 0 < close < float("inf"):
        raise ValueError(f"Invalid or unfinalized close on {day}")
    closes[day] = close
if not dates.issubset(closes):
    raise ValueError("Missing quote dates. Check coverage or request smaller windows.")

stock = pd.DataFrame(closes.items(), columns=["quote_date", "close"])
results = op.covered_call(data, stock_data=stock)
```

Match `trade_date` to the option quote date. Optopsy joins on both entry and exit
dates, so a missing close can silently drop a trade. The coverage check catches
that before the strategy runs.

## Covered Call

#### Description
Generate income by selling calls against a long stock position.

**Composition:**
- Long underlying position (actual stock or synthetic deep ITM call)
- Short 1 call at higher strike

#### Example
```python
import yfinance as yf
import optopsy as op

# With actual stock data (recommended)
stock = yf.download("SPY", start="2023-01-01", end="2023-12-31")
results = op.covered_call(data, stock_data=stock, max_entry_dte=45, exit_dte=21)

# Without stock data (synthetic approach)
results = op.covered_call(data, max_entry_dte=45, exit_dte=21)
```

#### Use Cases
- Generate income on stock holdings
- Willing to sell stock at higher price
- Neutral to slightly bullish outlook

---

## Protective Put (Married Put) {#protective-put}

#### Description
Buy downside protection by purchasing puts against a long stock position.

**Composition:**
- Long underlying position (actual stock or synthetic deep ITM call)
- Long 1 put at lower strike for protection

#### Example
```python
import yfinance as yf
import optopsy as op

# With actual stock data (recommended)
stock = yf.download("SPY", start="2023-01-01", end="2023-12-31")
results = op.protective_put(data, stock_data=stock, max_entry_dte=90, exit_dte=60)

# Without stock data (synthetic approach)
results = op.protective_put(data, max_entry_dte=90, exit_dte=60)
```

#### Use Cases
- Hedging long stock positions
- Protection during uncertain periods
- Portfolio insurance

---

## Collar

#### Description
Hedge a stock position by adding both a short call (caps upside) and a long put (protects downside). This limits the range of outcomes in exchange for reduced risk.

**Composition:**
- Long underlying position (actual stock or synthetic deep ITM call)
- Short 1 call at higher strike (caps upside, generates premium)
- Long 1 put at lower strike (protects downside)

#### Example
```python
import yfinance as yf
import optopsy as op

# With actual stock data (recommended)
stock = yf.download("SPY", start="2023-01-01", end="2023-12-31")
results = op.collar(data, stock_data=stock, max_entry_dte=45, exit_dte=21)

# Without stock data (synthetic approach)
results = op.collar(data, max_entry_dte=45, exit_dte=21)
```

#### Use Cases
- Hedging a stock position with defined risk
- Protecting gains while maintaining some upside
- Low-cost or zero-cost hedge when call premium offsets put cost

---

## Cash-Secured Put {#cash-secured-put}

#### Description
Sell a put while holding enough cash to buy the underlying if assigned. This is functionally identical to `short_puts` — the cash-secured put name is provided as a convenience for common retail terminology.

**Composition:**
- Short 1 put

#### Example
```python
import optopsy as op
results = op.cash_secured_put(data, max_entry_dte=45, exit_dte=21)
```

#### Use Cases
- Income generation with willingness to buy the underlying
- Entering a stock position at a lower price
- Bullish or neutral market outlook
