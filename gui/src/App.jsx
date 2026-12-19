import { useEffect, useMemo, useRef, useState } from "react";
import {
  createLivePreview,
  executeLiveIntent,
  exchangeKiteToken,
  fetchDerivativeSymbols,
  fetchOptionChain,
  fetchPortfolio,
  fetchLiveGates,
  fetchG1Status,
  fetchTickerStatus,
  fetchTickerTicks,
  startTicker,
  subscribeTicker,
  fetchIvPercentile,
  runOptopsySimulation,
  getAuthStatus,
  getHealth,
  getLoginUrl,
  getProfile,
  logoutKite,
  saveKiteCredentials,
  setLiveKillSwitch,
  setLiveExecutionControl,
  placeGtt,
  fetchGtts,
  deleteGtt,
  modifyGtt,
  fetchOrders,
  fetchTrades,
  cancelOrder,
  fetchBasketMargins,
  fetchReconciliation,
} from "./api";

const EXCHANGES = ["NFO", "BFO", "MCX", "CDS"];
const DEFAULT_UNDERLYINGS = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"];

function createIdempotencyKey(prefix) {
  const random = Math.random().toString(36).slice(2);
  return `${prefix}-${Date.now()}-${random}`.slice(0, 64);
}

function isMarketOpen() {
  const now = new Date();
  const ist = new Date(now.getTime() + (330 + now.getTimezoneOffset()) * 60000);
  const minutes = ist.getHours() * 60 + ist.getMinutes();
  return ist.getDay() !== 0 && ist.getDay() !== 6 && minutes >= 555 && minutes < 930;
}

function formatCompactNumber(value) {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  return new Intl.NumberFormat("en-IN", {
    notation: "compact",
    maximumFractionDigits: 2,
  }).format(Number(value));
}

function formatPrice(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return number.toLocaleString("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

function formatGreek(value, digits = 2) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return number.toFixed(digits);
}

function formatIv(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "—";
}

function marginRequired(margins) {
  if (!margins || typeof margins !== "object") return null;
  const keys = ["total", "required", "total_required", "total_margin", "final_margin", "initial_margin"];
  for (const key of keys) {
    const value = Number(margins[key]);
    if (Number.isFinite(value) && value >= 0) return value;
  }
  for (const value of Object.values(margins)) {
    if (value && typeof value === "object") {
      const nested = marginRequired(value);
      if (nested != null) return nested;
    }
  }
  return null;
}

function gttTriggerValue(gtt) {
  if (Array.isArray(gtt?.trigger_values) && gtt.trigger_values.length) {
    return gtt.trigger_values.join(", ");
  }
  return gtt?.trigger_price ?? gtt?.trigger_value ?? "—";
}

function normalCdf(value) {
  return 0.5 * (1 + erfApprox(value / Math.sqrt(2)));
}

function erfApprox(value) {
  const sign = value < 0 ? -1 : 1;
  const absolute = Math.abs(value);
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const p = 0.3275911;
  const t = 1 / (1 + p * absolute);
  const y = 1 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-absolute * absolute);
  return sign * y;
}

function bsOptionMetrics(contract, spot) {
  const strike = Number(contract?.strike);
  const premium = Number(contract?.last_price);
  const expiry = String(contract?.expiry || "").slice(0, 10);
  if (!(spot > 0) || !(strike > 0) || !(premium > 0) || !expiry) return {};
  const expiresAt = new Date(`${expiry}T15:30:00+05:30`);
  let timeToExpiry = (expiresAt.getTime() - Date.now()) / (365 * 86400000);
  if (!(timeToExpiry > 0)) return {};
  const riskFree = 0.065;
  let low = 0.0001;
  let high = 5;
  let volatility = 0;
  const optionType = String(contract?.instrument_type || "").toUpperCase();
  for (let index = 0; index < 60; index += 1) {
    volatility = (low + high) / 2;
    const root = Math.sqrt(timeToExpiry);
    const d1 = (
      Math.log(spot / strike)
      + (riskFree + 0.5 * volatility * volatility) * timeToExpiry
    ) / (volatility * root);
    const d2 = d1 - volatility * root;
    const discounted = strike * Math.exp(-riskFree * timeToExpiry);
    const estimate = optionType === "PE"
      ? discounted * normalCdf(-d2) - spot * normalCdf(-d1)
      : spot * normalCdf(d1) - discounted * normalCdf(d2);
    if (estimate < premium) low = volatility;
    else high = volatility;
  }
  const root = Math.sqrt(timeToExpiry);
  const d1 = (
    Math.log(spot / strike)
    + (riskFree + 0.5 * volatility * volatility) * timeToExpiry
  ) / (volatility * root);
  const d2 = d1 - volatility * root;
  const pdf = Math.exp(-0.5 * d1 * d1) / Math.sqrt(2 * Math.PI);
  const gamma = pdf / (spot * volatility * root);
  const vega = spot * pdf * root / 100;
  const firstTheta = -spot * pdf * volatility / (2 * root);
  const discounted = strike * Math.exp(-riskFree * timeToExpiry);
  if (optionType === "CE") {
    return {
      implied_volatility: volatility,
      delta: normalCdf(d1),
      gamma,
      theta: (firstTheta - riskFree * discounted * normalCdf(d2)) / 365,
      vega,
    };
  }
  return {
    implied_volatility: volatility,
    delta: normalCdf(d1) - 1,
    gamma,
    theta: (firstTheta + riskFree * discounted * normalCdf(-d2)) / 365,
    vega,
  };
}

function quoteChange(contract) {
  const last = Number(contract?.last_price);
  const close = Number(contract?.ohlc?.close);
  if (!Number.isFinite(last) || !Number.isFinite(close) || close <= 0) return null;
  return ((last - close) / close) * 100;
}

function oiChange(contract, mode) {
  const absolute = Number(contract?.oi_change);
  const percentage = Number(contract?.oi_change_percentage);
  if (mode === "percentage" && Number.isFinite(percentage)) return percentage;
  if (mode === "absolute" && Number.isFinite(absolute)) return absolute;
  const currentOi = Number(contract?.oi);
  if (
    mode === "percentage"
    && Number.isFinite(absolute)
    && Number.isFinite(currentOi)
    && currentOi - absolute !== 0
  ) {
    return (absolute / (currentOi - absolute)) * 100;
  }
  return null;
}

function formatOi(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return Math.abs(number) >= 100000
    ? (number / 100000).toLocaleString("en-IN", {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      })
    : number.toLocaleString("en-IN");
}

function formatOiChange(value, mode) {
  if (!Number.isFinite(value)) return "—";
  const sign = value >= 0 ? "+" : "";
  return mode === "percentage"
    ? `${sign}${value.toFixed(2)}%`
    : `${sign}${value.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
}

function ISTClock() {
  const [time, setTime] = useState("");
  useEffect(() => {
    const tick = () => {
      const now = new Date();
      const ist = new Date(now.getTime() + (330 + now.getTimezoneOffset()) * 60000);
      setTime(
        ist.toLocaleTimeString("en-IN", {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
          hour12: false,
        }),
      );
    };
    tick();
    const timer = setInterval(tick, 1000);
    return () => clearInterval(timer);
  }, []);
  return <span className="hdr-clock">{time} IST</span>;
}

function LoginView({ auth, loginUrl, setLoginUrl, setAuth, setError }) {
  const [phase, setPhase] = useState("idle");
  const [errorMsg, setErrorMsg] = useState("");
  const [manualToken, setManualToken] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [apiKey, setApiKey] = useState("");
  const [apiSecret, setApiSecret] = useState("");

  const openLogin = async () => {
    setError("");
    setErrorMsg("");
    if (loginUrl) {
      window.location.assign(loginUrl);
      return;
    }
    setPhase("fetching_url");
    const result = await getLoginUrl();
    if (result.error) {
      setPhase("error");
      setErrorMsg(result.error);
      return;
    }
    setLoginUrl(result.data.login_url);
    setPhase("idle");
    window.location.assign(result.data.login_url);
  };

  const saveCredentials = async () => {
    setError("");
    setErrorMsg("");
    const result = await saveKiteCredentials(apiKey, apiSecret);
    if (result.error) {
      setErrorMsg(result.error);
      return;
    }
    const status = await getAuthStatus();
    setAuth(status.data);
    setLoginUrl(status.data?.login_url || "");
  };

  const exchangeManualToken = async () => {
    const value = manualToken.trim();
    if (!value) return;
    setPhase("exchanging");
    setErrorMsg("");
    const result = await exchangeKiteToken(value);
    if (result.error) {
      setPhase("error");
      setErrorMsg(result.error);
      return;
    }
    const status = await getAuthStatus();
    setAuth(status.data);
    setLoginUrl(status.data?.login_url || "");
    setPhase(status.data?.authenticated ? "idle" : "error");
  };

  return (
    <main className="lp-bg">
      <section className="lp-card">
        <div className="lp-brand">
          <span className="lp-logo">⚡</span>
          <div>
            <div className="lp-title">OptionTrading.AmoSave</div>
            <div className="lp-tagline">Live Kite Options Trading</div>
          </div>
        </div>

        <ul className="lp-features">
          <li><span className="lp-check">✓</span>Live Zerodha Kite market data and option chains</li>
          <li><span className="lp-check">✓</span>Derivative symbol lookup and strategy construction</li>
          <li><span className="lp-check">✓</span>Server-validated live preview and order reconciliation</li>
          <li><span className="lp-check">✓</span>Kite positions, trades, holdings and margins</li>
        </ul>

        {auth?.token_expired && auth?.has_credentials && (
          <div className="lp-notice lp-notice--warning">
            <strong>Session expired</strong> — complete Kite login again.
          </div>
        )}
        {(errorMsg || auth?.requires_credentials) && (
          <div className="lp-notice lp-notice--error">
            {errorMsg || "Configure Kite API credentials to begin."}
          </div>
        )}

        {auth?.requires_credentials && (
          <div className="lp-advanced-body">
            <label>
              Kite API key
              <input
                type="password"
                value={apiKey}
                onChange={(event) => setApiKey(event.target.value)}
              />
            </label>
            <label>
              Kite API secret
              <input
                type="password"
                value={apiSecret}
                onChange={(event) => setApiSecret(event.target.value)}
              />
            </label>
            <button
              className="lp-btn lp-btn--outline lp-btn--sm"
              onClick={saveCredentials}
              disabled={!apiKey || !apiSecret}
            >
              Save Kite credentials
            </button>
          </div>
        )}

        {phase === "fetching_url" || phase === "exchanging" ? (
          <div className="lp-card lp-card--center">
            <div className="lp-spinner" />
            <p className="lp-processing-msg">
              {phase === "fetching_url" ? "Connecting to Kite…" : "Exchanging token…"}
            </p>
          </div>
        ) : (
          <div className="lp-actions">
            <button
              className="lp-btn lp-btn--primary"
              onClick={openLogin}
              disabled={!auth?.has_credentials}
            >
              <span className="lp-btn-icon">🔐</span>
              Login with Kite (Zerodha)
            </button>

            <button
              className="lp-advanced-toggle"
              onClick={() => setShowAdvanced((current) => !current)}
            >
              {showAdvanced ? "▲" : "▼"} Advanced — paste request token manually
            </button>
            {showAdvanced && (
              <div className="lp-advanced-body">
                <textarea
                  className="lp-manual-input"
                  value={manualToken}
                  onChange={(event) => setManualToken(event.target.value)}
                  placeholder="Paste full callback URL or just the request_token value"
                  rows={2}
                />
                <button
                  className="lp-btn lp-btn--outline lp-btn--sm"
                  onClick={exchangeManualToken}
                  disabled={!manualToken.trim()}
                >
                  Exchange Token
                </button>
              </div>
            )}
          </div>
        )}

        <p className="lp-footnote">
          Kite opens in the same tab. After 2FA, the callback returns here and the
          authenticated application loads.
        </p>
      </section>
    </main>
  );
}

function SymbolSearch({ exchange: selectedExchange, underlying, onSelect }) {
  const [watchlist, setWatchlist] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("optiontrading_watchlist"));
      return (saved || DEFAULT_UNDERLYINGS).map((item) =>
        typeof item === "string"
          ? { symbol: item, exchange: "NFO" }
          : item,
      );
    } catch {
      return DEFAULT_UNDERLYINGS.map((symbol) => ({ symbol, exchange: "NFO" }));
    }
  });
  const [open, setOpen] = useState(false);
  const [exchange, setExchange] = useState(selectedExchange);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [searching, setSearching] = useState(false);
  const timerRef = useRef(null);

  useEffect(() => {
    localStorage.setItem("optiontrading_watchlist", JSON.stringify(watchlist));
  }, [watchlist]);

  useEffect(() => {
    setExchange(selectedExchange);
  }, [selectedExchange]);

  useEffect(() => {
    clearTimeout(timerRef.current);
    if (!query.trim()) {
      setResults([]);
      setSearching(false);
      return undefined;
    }
    timerRef.current = setTimeout(async () => {
      setSearching(true);
      const result = await fetchDerivativeSymbols(
        exchange,
        "OPTIONS",
        query.trim(),
      );
      setResults(result.data?.symbols || []);
      setSearching(false);
    }, 320);
    return () => clearTimeout(timerRef.current);
  }, [query, exchange]);

  const selectSymbol = (symbol, symbolExchange = selectedExchange) => {
    onSelect(symbol, symbolExchange);
    setOpen(false);
    setQuery("");
  };

  return (
    <div className="wl-bar">
      <div className="wl-symbols">
        {watchlist.map((item, index) => (
          <span className="wl-sym-group" key={`${item.exchange}-${item.symbol}`}>
            {index > 0 && <span className="wl-pipe">|</span>}
            <button
              className={`wl-pill ${
                underlying === item.symbol && selectedExchange === item.exchange
                  ? "wl-pill--active"
                  : ""
              }`}
              onClick={() => selectSymbol(item.symbol, item.exchange)}
            >
              <span
                className={
                  underlying === item.symbol && selectedExchange === item.exchange
                    ? "wl-dot wl-dot--active"
                    : "wl-dot"
                }
              />
              {item.symbol}
            </button>
          </span>
        ))}
      </div>
      <div className="wl-search-wrap">
        {!open ? (
          <button className="wl-add-btn" onClick={() => setOpen(true)}>
            <span className="wl-add-icon">+</span> Add
          </button>
        ) : (
          <div className="wl-search-box">
            <select value={exchange} onChange={(event) => setExchange(event.target.value)}>
              {EXCHANGES.map((item) => <option key={item}>{item}</option>)}
            </select>
            <span className="wl-search-icon">⌕</span>
            <input
              className="wl-search-input"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search derivative symbol…"
              autoFocus
            />
            {searching && <span className="wl-search-spin">⟳</span>}
          </div>
        )}
        {open && (results.length > 0 || query.trim()) && (
          <div className="wl-results">
            {results.length === 0 && (
              <div className="wl-results-empty">
                {searching ? "Searching…" : "No symbols found"}
              </div>
            )}
            {results.map((item) => {
              const symbol = item.symbol || item.tradingsymbol;
              const symbolExchange = item.exchange || exchange;
              return (
                <button
                  className="wl-result-item"
                  key={`${item.exchange}-${item.instrument_token || symbol}`}
                  onClick={() => {
                    const watchlistItem = {
                      symbol,
                      exchange: symbolExchange,
                    };
                    if (
                      !watchlist.some(
                        (current) =>
                          current.symbol === symbol
                          && current.exchange === symbolExchange,
                      )
                    ) {
                      setWatchlist((current) => [...current, watchlistItem]);
                    }
                    selectSymbol(symbol, symbolExchange);
                  }}
                >
                  <span className="wl-result-sym">{symbol}</span>
                  <span className="wl-result-name">{item.name} · {symbolExchange} · OPTIONS</span>
                  <span className="wl-result-badge">+</span>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [auth, setAuth] = useState(null);
  const [loginUrl, setLoginUrl] = useState("");
  const [profile, setProfile] = useState(null);
  const [page, setPage] = useState("options");
  const [exchange, setExchange] = useState("NFO");
  const [underlying, setUnderlying] = useState("NIFTY");
  const [expiry, setExpiry] = useState("");
  const [contracts, setContracts] = useState([]);
  const [expiries, setExpiries] = useState([]);
  const [chainMode, setChainMode] = useState("greeks");
  const [oiChangeMode, setOiChangeMode] = useState("percentage");
  const [strikeRange, setStrikeRange] = useState(10);
  const [legs, setLegs] = useState([]);
  const [preview, setPreview] = useState(null);
  const [intent, setIntent] = useState(null);
  const [liveGates, setLiveGates] = useState(null);
  const [g1Status, setG1Status] = useState(null);
  const [tickerStatus, setTickerStatus] = useState(null);
  const [backtestDataPath, setBacktestDataPath] = useState("");
  const [backtestStrategy, setBacktestStrategy] = useState("long_calls");
  const [backtestResult, setBacktestResult] = useState(null);
  const [error, setError] = useState("");
  const [orderTicket, setOrderTicket] = useState(null);
  const [orderMargin, setOrderMargin] = useState(null);
  const [ivPercentile, setIvPercentile] = useState(null);
  const [underlyingInstrumentToken, setUnderlyingInstrumentToken] = useState(null);
  const [gttOrders, setGttOrders] = useState([]);
  const [brokerOrders, setBrokerOrders] = useState([]);
  const [brokerTrades, setBrokerTrades] = useState([]);
  const chainTableRef = useRef(null);

  const selectUnderlying = (symbol, selectedExchange = exchange) => {
    setExchange(selectedExchange);
    setUnderlying(String(symbol || "").trim().toUpperCase());
    setExpiry("");
    setContracts([]);
    setExpiries([]);
    setLegs([]);
    setPreview(null);
    setIntent(null);
    setError("");
  };

  useEffect(() => {
    getHealth().then((result) => setHealth(result.data));
    const refreshAuthStatus = () => {
      getAuthStatus().then((result) => {
        if (!result.error) {
          setAuth(result.data);
          setLoginUrl(result.data?.login_url || "");
        }
      });
    };
    refreshAuthStatus();
    const authTimer = window.setInterval(refreshAuthStatus, 30000);
    const params = new URLSearchParams(window.location.search);
    const callbackToken = params.get("request_token");
    const callbackStatus = params.get("status");
    if (callbackToken && (!callbackStatus || callbackStatus === "success")) {
      exchangeKiteToken(callbackToken).then((result) => {
        if (result.error) {
          setError(result.error);
          refreshAuthStatus();
          return;
        }
        refreshAuthStatus();
        setAuth({ authenticated: true, requires_login: false, paper_trading: false });
      });
      window.history.replaceState({}, "", window.location.pathname);
    } else if (callbackStatus && callbackStatus !== "success") {
      setError("Kite login was cancelled or failed.");
      window.history.replaceState({}, "", window.location.pathname);
    }
    return () => window.clearInterval(authTimer);
  }, []);

  useEffect(() => {
    if (!auth?.authenticated) return;
    getProfile().then((result) => {
      if (!result.error) setProfile(result.data);
    });
    fetchLiveGates().then((result) => {
      if (!result.error) setLiveGates(result.data);
    });
    fetchG1Status().then((result) => {
      if (!result.error) setG1Status(result.data);
    });
    fetchTickerStatus().then((result) => {
      if (!result.error) setTickerStatus(result.data);
    });
    fetchGtts().then((result) => {
      if (!result.error) setGttOrders(result.data?.gtt || []);
    });
    fetchOrders().then((result) => {
      if (!result.error) setBrokerOrders(result.data?.orders || []);
    });
    fetchTrades().then((result) => {
      if (!result.error) setBrokerTrades(result.data?.trades || []);
    });
  }, [auth?.authenticated]);

  useEffect(() => {
    if (!auth?.authenticated) return;
    let active = true;
    startTicker().then(() => {
      if (!active) return;
      fetchTickerStatus().then((result) => {
        if (!result.error) setTickerStatus(result.data);
      });
    });
    const statusTimer = window.setInterval(() => {
      fetchTickerStatus().then((result) => {
        if (!result.error) {
          setTickerStatus(result.data);
          if (!result.data?.connected) {
            startTicker();
          }
        }
      });
    }, 5000);
    return () => {
      active = false;
      window.clearInterval(statusTimer);
    };
  }, [auth?.authenticated, underlyingInstrumentToken]);

  useEffect(() => {
    const tokens = [...new Set(
      [
        ...contracts
          .map((contract) => Number(contract.instrument_token))
          .filter((token) => Number.isInteger(token) && token > 0),
        underlyingInstrumentToken,
      ].filter((token) => Number.isInteger(token) && token > 0),
    )];
    if (underlyingInstrumentToken) tokens.push(underlyingInstrumentToken);
    if (!auth?.authenticated || !tickerStatus?.connected || !tokens.length) return;
    subscribeTicker(tokens, "full").then((result) => {
      if (!result.error) setTickerStatus(result.data);
    });
  }, [
    auth?.authenticated,
    tickerStatus?.connected,
    contracts
      .map((contract) => Number(contract.instrument_token))
      .filter((token) => Number.isInteger(token) && token > 0)
      .sort((a, b) => a - b)
      .join(","),
    underlyingInstrumentToken,
  ]);

  useEffect(() => {
    if (!orderTicket) {
      setOrderMargin(null);
      return;
    }
    const quantity = Math.max(
      1,
      (Number(orderTicket.lots) || 1) * (Number(orderTicket.contract.lot_size) || 1),
    );
    const order = {
      exchange,
      tradingsymbol: orderTicket.contract.tradingsymbol,
      transaction_type: orderTicket.side,
      quantity,
      product: orderTicket.product,
      order_type: orderTicket.orderType,
      validity: orderTicket.validity === "GTT" || orderTicket.validity === "GTC"
        ? "DAY"
        : orderTicket.validity,
      ...(orderTicket.orderType === "LIMIT" || orderTicket.orderType === "SL"
        ? { price: Number(orderTicket.limitPrice) > 0 ? Number(orderTicket.limitPrice) : undefined }
        : {}),
      ...(orderTicket.orderType === "SL" || orderTicket.orderType === "SL-M"
        ? { trigger_price: Number(orderTicket.triggerPrice) > 0 ? Number(orderTicket.triggerPrice) : undefined }
        : {}),
    };
    const timeout = window.setTimeout(() => {
      fetchBasketMargins([order]).then((result) => {
        if (!result.error) setOrderMargin(result.data?.margins || null);
      });
    }, 180);
    return () => window.clearTimeout(timeout);
  }, [orderTicket, exchange]);

  useEffect(() => {
    if (!auth?.authenticated) return;
    let active = true;
    const refresh = () => {
      fetchOptionChain({ exchange, underlying, expiry, strikeRange }).then((result) => {
        if (!active) return;
        if (result.error) {
          setError(result.error);
          setContracts([]);
          setExpiries([]);
          return;
        }
        setError("");
        setContracts(result.data?.contracts || []);
        setExpiries(result.data?.expiries || []);
        setUnderlyingInstrumentToken(
          Number(result.data?.underlying_instrument_token) || null,
        );
        if (result.data?.expiry) setExpiry(result.data.expiry);
      });
    };
    refresh();
    const restTimer = window.setInterval(refresh, 5000);
    return () => {
      active = false;
      window.clearInterval(restTimer);
    };
  }, [auth?.authenticated, exchange, underlying, expiry, strikeRange]);

  useEffect(() => {
    if (!auth?.authenticated) return;
    let active = true;
    const applyTicks = () => {
      fetchTickerTicks().then((result) => {
        if (!active || result.error) return;
        const ticks = result.data?.ticks || {};
        if (!Object.keys(ticks).length) return;
        const spotTick = underlyingInstrumentToken
          ? ticks[String(underlyingInstrumentToken)]
          : null;
        const tickSpot = Number(spotTick?.last_price) || 0;
        setContracts((current) => current.map((contract) => {
          const tick = ticks[String(contract.instrument_token)];
          if (!tick) {
            if (!(tickSpot > 0)) return contract;
            const metrics = bsOptionMetrics(contract, tickSpot);
            return {
              ...contract,
              underlying_price: tickSpot,
              ...metrics,
            };
          }
          let updated = {
            ...contract,
            last_price: Number(tick.last_price) || contract.last_price,
            volume: Number(tick.volume) || contract.volume,
            oi: Number(tick.oi) || contract.oi,
            oi_day_high: Number(tick.oi_day_high) || contract.oi_day_high,
            oi_day_low: Number(tick.oi_day_low) || contract.oi_day_low,
            average_price: Number(tick.average_price) || contract.average_price,
            ohlc: tick.ohlc || contract.ohlc,
            depth: tick.depth || contract.depth,
            change: tick.change ?? contract.change,
            timestamp: tick.exchange_timestamp
              || tick.timestamp
              || contract.timestamp,
          };
          if (tickSpot > 0) {
            updated = {
              ...updated,
              underlying_price: tickSpot,
              ...bsOptionMetrics(updated, tickSpot),
            };
          }
          return updated;
        }));
      });
    };
    const tickTimer = window.setInterval(applyTicks, 1000);
    return () => {
      active = false;
      window.clearInterval(tickTimer);
    };
  }, [auth?.authenticated, underlyingInstrumentToken]);

  const strikes = useMemo(
    () => [...new Set(contracts.map((contract) => Number(contract.strike)))].sort((a, b) => a - b),
    [contracts],
  );

  const maximumOiChange = useMemo(
    () => Math.max(
      0,
      ...contracts
        .map((contract) => Math.abs(oiChange(contract, oiChangeMode) || 0))
        .filter(Number.isFinite),
    ),
    [contracts, oiChangeMode],
  );

  const chainMetrics = useMemo(() => {
    const totals = contracts.reduce(
      (accumulator, contract) => {
        const type = String(contract.instrument_type || "").toUpperCase();
        if (type === "CE") {
          accumulator.callOi += Number(contract.oi) || 0;
          accumulator.callVolume += Number(contract.volume) || 0;
        } else if (type === "PE") {
          accumulator.putOi += Number(contract.oi) || 0;
          accumulator.putVolume += Number(contract.volume) || 0;
        }
        return accumulator;
      },
      { callOi: 0, putOi: 0, callVolume: 0, putVolume: 0 },
    );
    const pcr = totals.callOi > 0 ? totals.putOi / totals.callOi : 0;
    const spot = Number(contracts[0]?.underlying_price) || 0;
    const atm = spot > 0
      ? strikes.reduce(
          (best, strike) => Math.abs(strike - spot) < Math.abs(best - spot) ? strike : best,
          strikes[0],
        )
      : null;
    const atmContracts = contracts.filter((contract) => Number(contract.strike) === atm);
    const atmIvs = atmContracts
      .map((contract) => Number(contract.implied_volatility))
      .filter(Number.isFinite);
    const atmIv = atmIvs.length
      ? atmIvs.reduce((sum, value) => sum + value, 0) / atmIvs.length
      : null;
    let maxPain = null;
    let minimumPain = Number.POSITIVE_INFINITY;
    if (strikes.length) {
      for (const settlement of strikes) {
        const pain = contracts.reduce((sum, contract) => {
          const strike = Number(contract.strike);
          const oi = Number(contract.oi) || 0;
          const type = String(contract.instrument_type || "").toUpperCase();
          const payoff = type === "CE"
            ? Math.max(settlement - strike, 0)
            : type === "PE"
              ? Math.max(strike - settlement, 0)
              : 0;
          return sum + payoff * oi;
        }, 0);
        if (pain < minimumPain) {
          minimumPain = pain;
          maxPain = settlement;
        }
      }
    }
    const daysToExpiry = expiry
      ? Math.max(0, Math.ceil((new Date(`${expiry}T15:30:00+05:30`) - new Date()) / 86400000))
      : null;
    return { ...totals, pcr, daysToExpiry, spot, atm, atmIv, maxPain };
  }, [contracts, expiry, strikes]);

    useEffect(() => {
      setIvPercentile(null);
      if (!chainMetrics.atm || !expiry || !chainMetrics.atmIv) return;
      const atmContract = contracts.find(
        (contract) =>
          Number(contract.strike) === chainMetrics.atm
          && String(contract.instrument_type).toUpperCase() === "CE",
      );
      if (!atmContract?.instrument_token) return;
      fetchIvPercentile({
        instrumentToken: atmContract.instrument_token,
        exchange,
        underlying,
        expiry,
        strike: chainMetrics.atm,
        optionType: "CE",
        currentIv: chainMetrics.atmIv,
      }).then((result) => {
        if (!result.error) setIvPercentile(result.data);
      });
    }, [contracts, exchange, underlying, expiry, chainMetrics.atm, chainMetrics.atmIv]);

  useEffect(() => {
    const container = chainTableRef.current;
    const atmRow = container?.querySelector(".chain-row-atm");
    if (!container || !atmRow) return;
    container.scrollTop = Math.max(
      0,
      atmRow.offsetTop - container.clientHeight / 2 + atmRow.clientHeight / 2,
    );
  }, [chainMetrics.atm, expiry]);

  const addLeg = (side, optionType, strike) => {
    const contract = contracts.find(
      (item) =>
        Number(item.strike) === Number(strike)
        && String(item.instrument_type).toUpperCase() === optionType,
    );
    if (!contract) return;
    setLegs((current) => [
      ...current,
      {
        exchange,
        tradingsymbol: contract.tradingsymbol,
        instrument_token: contract.instrument_token,
        expiry: contract.expiry,
        strike: Number(contract.strike),
        option_type: optionType,
        side,
        lots: 1,
        order_type: "MARKET",
      },
    ]);
  };

  const submitChainLeg = async (side, optionType, strike) => {
    const contract = contracts.find(
      (item) =>
        Number(item.strike) === Number(strike)
        && String(item.instrument_type).toUpperCase() === optionType,
    );
    if (!contract) {
      setError("The selected option contract is no longer available.");
      return;
    }
    if (liveGates?.release_blocked !== false) {
      setError("Live execution is blocked. Release G0 controls before placing an order.");
      return;
    }
    setOrderTicket({
      side,
      optionType,
      strike: Number(contract.strike),
      contract,
      lots: 1,
      orderType: "MARKET",
      limitPrice: Number(contract.last_price) > 0 ? Number(contract.last_price) : "",
      validity: "DAY",
      validityTtl: null,
      product: "NRML",
      triggerPrice: Number(contract.last_price) > 0 ? Number(contract.last_price) : "",
      stopLoss: "",
      target: "",
    });
    setError("");
  };

  const submitOrderTicket = async () => {
    if (!orderTicket) return;
    if (
      orderTicket.orderType === "SL"
      && (!Number(orderTicket.limitPrice) || !Number(orderTicket.triggerPrice))
    ) {
      setError("SL orders require both limit and trigger prices.");
      return;
    }
    if (
      orderTicket.orderType === "SL-M"
      && !Number(orderTicket.triggerPrice)
    ) {
      setError("SL-M orders require a trigger price.");
      return;
    }
    if (orderTicket.validity === "GTT" || orderTicket.validity === "GTC") {
      const triggerPrice = Number(orderTicket.triggerPrice);
      const limitPrice = orderTicket.orderType === "LIMIT"
        ? Number(orderTicket.limitPrice)
        : triggerPrice;
      if (!Number.isFinite(triggerPrice) || triggerPrice <= 0) {
        setError("Enter a valid trigger price for GTT/GTC.");
        return;
      }
      if (!Number.isFinite(limitPrice) || limitPrice <= 0) {
        setError("Enter a valid limit price for GTT/GTC.");
        return;
      }
      setError("");
      setIntent(null);
      const quantity = Math.max(
        1,
        (Number(orderTicket.lots) || 1) * (Number(orderTicket.contract.lot_size) || 1),
      );
      const result = await placeGtt({
        trigger_type: "single",
        tradingsymbol: orderTicket.contract.tradingsymbol,
        exchange,
        trigger_values: [triggerPrice],
        last_price: Number(orderTicket.contract.last_price) || triggerPrice,
        orders: [
          {
            transaction_type: orderTicket.side,
            quantity,
            order_type: "LIMIT",
            product: orderTicket.product,
            price: limitPrice,
          },
        ],
      });
      if (result.error) {
        setError(result.error);
        return;
      }
      setOrderTicket(null);
      setIntent({ status: "GTT_SUBMITTED", result: result.data });
      return;
    }

    const leg = {
      exchange,
      tradingsymbol: orderTicket.contract.tradingsymbol,
      instrument_token: orderTicket.contract.instrument_token,
      expiry: orderTicket.contract.expiry,
      strike: orderTicket.strike,
      option_type: orderTicket.optionType,
      side: orderTicket.side,
      lots: Math.max(1, Number(orderTicket.lots) || 1),
      order_type: orderTicket.orderType,
      ...(orderTicket.orderType === "LIMIT" || orderTicket.orderType === "SL"
        ? { limit_price: Number(orderTicket.limitPrice) > 0 ? Number(orderTicket.limitPrice) : null }
        : {}),
      product: orderTicket.product,
      validity: orderTicket.validity,
      ...(orderTicket.validity === "TTL" && orderTicket.validityTtl
        ? { validity_ttl: orderTicket.validityTtl }
        : {}),
      ...(orderTicket.orderType === "SL" || orderTicket.orderType === "SL-M"
        ? { trigger_price: Number(orderTicket.triggerPrice) > 0 ? Number(orderTicket.triggerPrice) : null }
        : {}),
      ...(Number(orderTicket.stopLoss) < 0
        ? { stop_loss: Number(orderTicket.stopLoss) }
        : {}),
      ...(Number(orderTicket.target) > 0
        ? { take_profit: Number(orderTicket.target) }
        : {}),
    };
    setLegs([leg]);
    setError("");
    setIntent(null);
    const previewResult = await createLivePreview({
      exchange,
      underlying,
      strategy: "TAFM_OPTION_STRATEGY",
      legs: [leg],
      idempotency_key: createIdempotencyKey("chain-preview"),
    });
    if (previewResult.error) {
      setError(previewResult.error);
      return;
    }

    setPreview(previewResult.data);
    const executeResult = await executeLiveIntent(
      previewResult.data.preview_id,
      previewResult.data.idempotency_key,
      previewResult.data.preview_hash,
    );
    if (executeResult.error) {
      setError(executeResult.error);
      return;
    }
    setIntent(executeResult.data);
    setOrderTicket(null);
  };

  const applyPreset = (preset) => {
    if (!strikes.length) return;
    const spotIndex = strikes.reduce(
      (best, strike, index) => Math.abs(strike - (strikes[best] || strike)) < 0 ? best : index,
      0,
    );
    const atm = strikes[spotIndex];
    const nextIndex = Math.min(spotIndex + 2, strikes.length - 1);
    const prevIndex = Math.max(spotIndex - 2, 0);
    const recipes = {
      "Buy Call": [["BUY", "CE", atm]],
      "Buy Put": [["BUY", "PE", atm]],
      "Bull Call Spread": [["BUY", "CE", atm], ["SELL", "CE", strikes[nextIndex]]],
      "Bull Put Spread": [["SELL", "PE", atm], ["BUY", "PE", strikes[prevIndex]]],
      "Long Straddle": [["BUY", "CE", atm], ["BUY", "PE", atm]],
      "Iron Condor": [
        ["BUY", "PE", strikes[prevIndex]],
        ["SELL", "PE", atm],
        ["SELL", "CE", atm],
        ["BUY", "CE", strikes[nextIndex]],
      ],
    };
    setLegs(
      (recipes[preset] || []).map(([side, type, strike]) => {
        const contract = contracts.find(
          (item) => Number(item.strike) === Number(strike)
            && String(item.instrument_type).toUpperCase() === type,
        );
        return contract ? {
          exchange,
          tradingsymbol: contract.tradingsymbol,
          instrument_token: contract.instrument_token,
          expiry: contract.expiry,
          strike: Number(contract.strike),
          option_type: type,
          side,
          lots: 1,
          order_type: "MARKET",
        } : null;
      }).filter(Boolean),
    );
  };

  const createPreview = async () => {
    setError("");
    setIntent(null);
    const result = await createLivePreview({
      exchange,
      underlying,
      strategy: "TAFM_OPTION_STRATEGY",
      legs,
      idempotency_key: createIdempotencyKey("preview"),
    });
    if (result.error) setError(result.error);
    else setPreview(result.data);
  };

  const runBacktest = async () => {
    if (!backtestDataPath.trim()) {
      setError("Enter a local historical option-chain CSV or Parquet path.");
      return;
    }
    setError("");
    setBacktestResult(null);
    const result = await runOptopsySimulation({
      data_path: backtestDataPath.trim(),
      exchange,
      underlying,
      strategy: backtestStrategy,
      capital: 100000,
      quantity: 1,
      max_positions: 1,
      multiplier: 100,
      selector: "nearest",
      idempotency_key: createIdempotencyKey("backtest"),
    });
    if (result.error) setError(result.error);
    else setBacktestResult(result.data);
  };

  const execute = async () => {
    if (!preview?.preview_id) {
      setError("Create and validate a live preview first.");
      return;
    }
    setError("");
    const result = await executeLiveIntent(
      preview.preview_id,
      preview.idempotency_key,
      preview.preview_hash,
    );
    if (result.error) setError(result.error);
    else setIntent(result.data);
  };

  const refreshBrokerState = async () => {
    const [gtts, orders, trades] = await Promise.all([
      fetchGtts(),
      fetchOrders(),
      fetchTrades(),
    ]);
    if (!gtts.error) setGttOrders(gtts.data?.gtt || []);
    if (!orders.error) setBrokerOrders(orders.data?.orders || []);
    if (!trades.error) setBrokerTrades(trades.data?.trades || []);
  };

  useEffect(() => {
    if (!auth?.authenticated || page !== "live") return;
    const refresh = () => {
      refreshBrokerState();
      fetchReconciliation();
    };
    refresh();
    const timer = window.setInterval(refresh, 3000);
    return () => window.clearInterval(timer);
  }, [auth?.authenticated, page]);

  const cancelGtt = async (triggerId) => {
    const result = await deleteGtt(triggerId);
    if (result.error) setError(result.error);
    else await refreshBrokerState();
  };

  const modifyGttFromRow = async (gtt) => {
    const triggerId = gtt.id || gtt.trigger_id;
    if (!triggerId) {
      setError("GTT trigger ID is unavailable.");
      return;
    }
    const currentTrigger = gtt.trigger_values?.[0] || gtt.trigger_price || gtt.trigger_value;
    const nextTrigger = window.prompt(
      "New GTT trigger price",
      String(currentTrigger || ""),
    );
    if (!nextTrigger) return;
    const trigger = Number(nextTrigger);
    if (!Number.isFinite(trigger) || trigger <= 0) {
      setError("Enter a valid GTT trigger price.");
      return;
    }
    const tradingsymbol = gtt.tradingsymbol || gtt.symbol;
    const order = gtt.orders?.[0] || {};
    const result = await modifyGtt(triggerId, {
      trigger_type: "single",
      tradingsymbol,
      exchange: order.exchange || exchange,
      trigger_values: [trigger],
      last_price: Number(gtt.last_price) || trigger,
      orders: [
        {
          transaction_type: order.transaction_type || "SELL",
          quantity: Number(order.quantity) || 1,
          order_type: order.order_type || "LIMIT",
          product: order.product || "NRML",
          price: Number(order.price) || trigger,
        },
      ],
    });
    if (result.error) setError(result.error);
    else await refreshBrokerState();
  };

  const cancelBrokerOrder = async (orderId) => {
    const result = await cancelOrder(orderId);
    if (result.error) setError(result.error);
    else await refreshBrokerState();
  };

  const toggleKillSwitch = async () => {
    const enabled = !liveGates?.kill_switch_enabled;
    const result = await setLiveKillSwitch(
      enabled,
      enabled ? "Operator enabled the live kill switch." : "Operator released the live kill switch.",
    );
    if (result.error) setError(result.error);
    else {
      fetchLiveGates().then((gates) => {
        if (!gates.error) setLiveGates(gates.data);
      });
    }
  };

  const toggleExecutionControl = async () => {
    const enabled = !liveGates?.execution_enabled;
    const result = await setLiveExecutionControl(
      enabled,
      enabled ? "Operator enabled live execution." : "Operator disabled live execution.",
    );
    if (result.error) setError(result.error);
    else {
      fetchLiveGates().then((gates) => {
        if (!gates.error) setLiveGates(gates.data);
      });
    }
  };

  const logout = async () => {
    const result = await logoutKite();
    if (result.error) setError(result.error);
    else {
      setAuth({ authenticated: false, requires_login: true, paper_trading: false });
      setProfile(null);
      setLiveGates(null);
      setG1Status(null);
    }
  };

  if (!auth?.authenticated) {
    return (
      <LoginView
        auth={auth}
        loginUrl={loginUrl}
        setLoginUrl={setLoginUrl}
        setAuth={setAuth}
        setError={setError}
      />
    );
  }

  const portfolioPage = page === "portfolio";

  return (
    <div className="app-layout">
      <header className="app-header">
        <div className="app-header__brand">
          <span className="app-header__logo">⚡</span>
          <span className="app-header__title">OptionTrading</span>
          <span className="app-header__subtitle">AmoSave</span>
        </div>
        <nav className="app-nav">
          {[
            ["options", "Option Chain"],
            ["strategy", "Strategy Builder"],
            ["backtest", "Backtest"],
            ["portfolio", "Portfolio"],
            ["live", "Live Trade"],
          ].map(([key, label]) => (
            <button
              key={key}
              className={`app-nav__tab ${page === key ? "app-nav__tab--active" : ""}`}
              onClick={() => setPage(key)}
            >
              {label}
            </button>
          ))}
        </nav>
        <div className="app-header__right">
          <ISTClock />
          <span className={`market-status ${isMarketOpen() ? "market-status--open" : "market-status--closed"}`}>
            <span className={isMarketOpen() ? "status-dot status-dot--live" : "status-dot status-dot--closed"} />
            {isMarketOpen() ? "Market Open" : "Market Closed"}
          </span>
          <button
            className={`gate-indicator ${liveGates?.release_blocked ? "gate-indicator--blocked" : "gate-indicator--ready"}`}
            onClick={toggleKillSwitch}
            title={liveGates?.kill_switch_reason || "G0 live execution gate"}
          >
            {liveGates?.release_blocked ? "G0 BLOCKED" : "G0 READY"}
          </button>
          <span
            className={`g1-indicator ${
              g1Status?.enabled_segments?.length
                ? "g1-indicator--ready"
                : "g1-indicator--blocked"
            }`}
            title="G1 instrument-master segment readiness"
          >
            G1 {g1Status?.enabled_segments?.length ?? 0}/6
          </span>
          <span
            className={`g1-indicator ${
              tickerStatus?.connected
                ? "g1-indicator--ready"
                : "g1-indicator--blocked"
            }`}
            title={tickerStatus?.last_error || "KiteTicker real-time status"}
          >
            Ticker {tickerStatus?.connected ? "LIVE" : "REST"}
          </span>
          <button className="auth-profile" onClick={logout} title="Logout from Kite">
            {profile?.user_name || profile?.user_id || "Kite Live"}
          </button>
        </div>
      </header>

      <main className="app-main">
        {page !== "portfolio" && (
          <section className="options-toolbar">
            <label className="options-label">
              Exchange
              <select
                value={exchange}
                onChange={(event) => selectUnderlying(underlying, event.target.value)}
              >
                {EXCHANGES.map((item) => <option key={item}>{item}</option>)}
              </select>
            </label>
            <label className="options-label">
              Underlying
              <input
                value={underlying}
                onChange={(event) => selectUnderlying(event.target.value, exchange)}
              />
            </label>
            <SymbolSearch
              exchange={exchange}
              underlying={underlying}
              onSelect={selectUnderlying}
            />
          </section>
        )}

        {page === "options" && (
          <section className="panel chain-panel">
            <div className="chain-heading">
              <div>
                <div className="chain-title-row">
                  <h2>{underlying}</h2>
                  <span className={`market-status ${isMarketOpen() ? "market-status--open" : "market-status--closed"}`}>
                    {isMarketOpen() ? "LIVE" : "REST"}
                  </span>
                </div>
                <p>{exchange} option chain · {expiry || "Loading expiry"}</p>
              </div>
              <div className="chain-heading-controls">
                <span>{contracts.length} contracts</span>
                <div className="chain-mode-tabs" role="tablist" aria-label="Chain mode">
                  <button
                    className={chainMode === "oi" ? "active" : ""}
                    role="tab"
                    aria-selected={chainMode === "oi"}
                    onClick={() => setChainMode("oi")}
                    type="button"
                  >
                    OI
                  </button>
                  <button
                    className={chainMode === "greeks" ? "active" : ""}
                    role="tab"
                    aria-selected={chainMode === "greeks"}
                    onClick={() => setChainMode("greeks")}
                    type="button"
                  >
                    Greeks
                  </button>
                </div>
                {chainMode === "oi" && (
                  <label className="chain-oi-mode">
                    <span>OI change</span>
                    <select
                      aria-label="OI change display type"
                      value={oiChangeMode}
                      onChange={(event) => setOiChangeMode(event.target.value)}
                    >
                      <option value="absolute">Absolute</option>
                      <option value="percentage">Percentage</option>
                    </select>
                  </label>
                )}
                <label className="chain-strike-range">
                  <span>Strike range</span>
                  <select
                    aria-label="Strike range from ATM"
                    value={strikeRange}
                    onChange={(event) => setStrikeRange(Number(event.target.value))}
                  >
                    {[5, 10, 15, 20, 25, 30, 35, 40, 45, 50].map((range) => (
                      <option key={range} value={range}>± {range}</option>
                    ))}
                    <option value="0">All</option>
                  </select>
                </label>
                <label>
                  <span>Expiry</span>
                  <select
                    aria-label="Option expiry"
                    value={expiry}
                    onChange={(event) => setExpiry(event.target.value)}
                  >
                    {expiries.map((item) => (
                      <option key={item} value={item}>{item}</option>
                    ))}
                  </select>
                </label>
                <button
                  className="chain-refresh"
                  onClick={() => {
                    fetchOptionChain({ exchange, underlying, expiry, strikeRange }).then((result) => {
                      if (result.error) {
                        setError(result.error);
                        return;
                      }
                      setContracts(result.data?.contracts || []);
                      setExpiries(result.data?.expiries || []);
                    });
                  }}
                  title="Refresh chain"
                  type="button"
                >
                  ↻
                </button>
              </div>
            </div>
            {contracts.length === 0 ? (
              <p className="muted chain-empty">No live contracts loaded.</p>
            ) : (
              <div className="chain-shell">
                <div className="options-table-wrap" ref={chainTableRef}>
                  <table className={`options-table options-table--${chainMode}`}>
                    {chainMode === "greeks" ? (
                      <colgroup>
                        <col className="greeks-data-column" />
                        <col className="greeks-data-column" />
                        <col className="greeks-data-column" />
                        <col className="greeks-data-column" />
                        <col className="greeks-data-column" />
                        <col className="ltp-column" />
                        <col className="trade-column" />
                        <col className="strike-column" />
                        <col className="trade-column" />
                        <col className="ltp-column" />
                        <col className="greeks-data-column" />
                        <col className="greeks-data-column" />
                        <col className="greeks-data-column" />
                        <col className="greeks-data-column" />
                        <col className="greeks-data-column" />
                      </colgroup>
                    ) : (
                      <colgroup>
                        <col className="oi-column" />
                        <col className="oi-change-column" />
                        <col className="volume-column" />
                        <col className="ltp-column" />
                        <col className="trade-column" />
                        <col className="strike-column" />
                        <col className="trade-column" />
                        <col className="ltp-column" />
                        <col className="volume-column" />
                        <col className="oi-change-column" />
                        <col className="oi-column" />
                      </colgroup>
                    )}
                    <thead>
                      {chainMode === "greeks" ? (
                        <>
                          <tr className="options-group-head">
                            <th colSpan="7" className="calls-heading" title="Calculated Black-Scholes Greeks">CALLS · CALCULATED</th>
                            <th className="strike-heading">STRIKE</th>
                            <th colSpan="7" className="puts-heading" title="Calculated Black-Scholes Greeks">PUTS · CALCULATED</th>
                          </tr>
                          <tr className="options-columns-head">
                            <th>Gamma</th><th>Vega</th><th>Theta</th><th>Delta</th><th>IV</th><th>Call LTP</th><th>Trade</th>
                            <th>Price</th>
                            <th>Trade</th><th>Put LTP</th><th>IV</th><th>Delta</th><th>Theta</th><th>Vega</th><th>Gamma</th>
                          </tr>
                        </>
                      ) : (
                        <>
                          <tr className="options-group-head">
                            <th colSpan="5" className="calls-heading">CALLS</th>
                            <th className="strike-heading">STRIKE</th>
                            <th colSpan="5" className="puts-heading">PUTS</th>
                          </tr>
                          <tr className="options-columns-head">
                            <th>OI</th><th>OI Change</th><th>Volume</th><th>Call LTP</th><th>Trade</th>
                            <th>Price</th>
                            <th>Trade</th><th>Put LTP</th><th>Volume</th><th>OI Change</th><th>OI</th>
                          </tr>
                        </>
                      )}
                    </thead>
                    <tbody>
                      {strikes.map((strike) => {
                        const ce = contracts.find((item) => Number(item.strike) === strike && item.instrument_type === "CE");
                        const pe = contracts.find((item) => Number(item.strike) === strike && item.instrument_type === "PE");
                        const callChange = quoteChange(ce);
                        const putChange = quoteChange(pe);
                        const callOiChange = oiChange(ce, oiChangeMode);
                        const putOiChange = oiChange(pe, oiChangeMode);
                        return (
                          <tr className={strike === chainMetrics.atm ? "chain-row-atm" : ""} key={strike}>
                            {chainMode === "greeks" ? (
                              <>
                                <td className="options-greek">{formatGreek(ce?.gamma, 6)}</td>
                                <td className="options-greek">{formatGreek(ce?.vega)}</td>
                                <td className="options-greek options-theta">{formatGreek(ce?.theta)}</td>
                                <td className="options-greek">{formatGreek(ce?.delta, 3)}</td>
                                <td className="options-iv">{formatIv(ce?.implied_volatility)}</td>
                                <td className="options-price calls-cell">
                                  <span>{formatPrice(ce?.last_price)}</span>
                                  {callChange != null && <small className={callChange >= 0 ? "positive" : "negative"}>{callChange >= 0 ? "+" : ""}{callChange.toFixed(2)}%</small>}
                                </td>
                                <td>
                                  {ce && <div className="options-actions">
                                    <button aria-label={`Buy ${strike} call`} className="options-buy" onClick={() => submitChainLeg("BUY", "CE", strike)}>B</button>
                                    <button aria-label={`Sell ${strike} call`} className="options-sell" onClick={() => submitChainLeg("SELL", "CE", strike)}>S</button>
                                  </div>}
                                </td>
                              </>
                            ) : (
                              <>
                                <td className="options-oi">{formatOi(ce?.oi)}</td>
                                <td className="options-oi-change">
                                  {Number.isFinite(callOiChange) && (
                                    <span className={`oi-change-value ${callOiChange >= 0 ? "positive" : "negative"}`}>
                                      <span
                                        className="oi-change-bar"
                                        style={{ width: `${maximumOiChange > 0 ? Math.abs(callOiChange) / maximumOiChange * 100 : 0}%` }}
                                      />
                                      {formatOiChange(callOiChange, oiChangeMode)}
                                    </span>
                                  )}
                                  {!Number.isFinite(callOiChange) && <span className="oi-change-unavailable">—</span>}
                                </td>
                                <td className="options-volume">{Number.isFinite(Number(ce?.volume)) ? Number(ce.volume).toLocaleString("en-IN") : "—"}</td>
                                <td className="options-price calls-cell">
                                  <span>{formatPrice(ce?.last_price)}</span>
                                  {callChange != null && <small className={callChange >= 0 ? "positive" : "negative"}>{callChange >= 0 ? "+" : ""}{callChange.toFixed(2)}%</small>}
                                </td>
                                <td>
                                  {ce && <div className="options-actions">
                                    <button aria-label={`Buy ${strike} call`} className="options-buy" onClick={() => submitChainLeg("BUY", "CE", strike)}>B</button>
                                    <button aria-label={`Sell ${strike} call`} className="options-sell" onClick={() => submitChainLeg("SELL", "CE", strike)}>S</button>
                                  </div>}
                                </td>
                              </>
                            )}
                            <td className="options-strike">{Number(strike).toLocaleString("en-IN")}</td>
                            {chainMode === "greeks" ? (
                              <>
                                <td>
                                  {pe && <div className="options-actions">
                                    <button aria-label={`Buy ${strike} put`} className="options-buy" onClick={() => submitChainLeg("BUY", "PE", strike)}>B</button>
                                    <button aria-label={`Sell ${strike} put`} className="options-sell" onClick={() => submitChainLeg("SELL", "PE", strike)}>S</button>
                                  </div>}
                                </td>
                                <td className="options-price puts-cell">
                                  <span>{formatPrice(pe?.last_price)}</span>
                                  {putChange != null && <small className={putChange >= 0 ? "positive" : "negative"}>{putChange >= 0 ? "+" : ""}{putChange.toFixed(2)}%</small>}
                                </td>
                                <td className="options-iv">{formatIv(pe?.implied_volatility)}</td>
                                <td className="options-greek">{formatGreek(pe?.delta, 3)}</td>
                                <td className="options-greek options-theta">{formatGreek(pe?.theta)}</td>
                                <td className="options-greek">{formatGreek(pe?.vega)}</td>
                                <td className="options-greek">{formatGreek(pe?.gamma, 6)}</td>
                              </>
                            ) : (
                              <>
                                <td>
                                  {pe && <div className="options-actions">
                                    <button aria-label={`Buy ${strike} put`} className="options-buy" onClick={() => submitChainLeg("BUY", "PE", strike)}>B</button>
                                    <button aria-label={`Sell ${strike} put`} className="options-sell" onClick={() => submitChainLeg("SELL", "PE", strike)}>S</button>
                                  </div>}
                                </td>
                                <td className="options-price puts-cell">
                                  <span>{formatPrice(pe?.last_price)}</span>
                                  {putChange != null && <small className={putChange >= 0 ? "positive" : "negative"}>{putChange >= 0 ? "+" : ""}{putChange.toFixed(2)}%</small>}
                                </td>
                                <td className="options-volume">{Number.isFinite(Number(pe?.volume)) ? Number(pe.volume).toLocaleString("en-IN") : "—"}</td>
                                <td className="options-oi-change">
                                  {Number.isFinite(putOiChange) && (
                                    <span className={`oi-change-value ${putOiChange >= 0 ? "positive" : "negative"}`}>
                                      <span
                                        className="oi-change-bar"
                                        style={{ width: `${maximumOiChange > 0 ? Math.abs(putOiChange) / maximumOiChange * 100 : 0}%` }}
                                      />
                                      {formatOiChange(putOiChange, oiChangeMode)}
                                    </span>
                                  )}
                                  {!Number.isFinite(putOiChange) && <span className="oi-change-unavailable">—</span>}
                                </td>
                                <td className="options-oi">{formatOi(pe?.oi)}</td>
                              </>
                            )}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <div className="chain-summary">
                  <div className="chain-summary-item">
                    <span>PCR</span>
                    <strong>{chainMetrics.pcr.toFixed(2)}</strong>
                  </div>
                  <div className="chain-summary-item">
                    <span>Max Pain</span>
                    <strong>{chainMetrics.maxPain == null ? "—" : Number(chainMetrics.maxPain).toLocaleString("en-IN")}</strong>
                  </div>
                  <div className="chain-summary-item chain-summary-item--accent">
                    <span>ATM IV</span>
                    <strong>{formatIv(chainMetrics.atmIv)}</strong>
                  </div>
                  <div className="chain-summary-item" title="IV percentile requires historical IV observations">
                    <span>IV Percentile</span>
                    <strong className={ivPercentile?.iv_percentile == null ? "summary-unavailable" : ""}>
                      {ivPercentile?.iv_percentile == null
                        ? "Needs history"
                        : `${ivPercentile.iv_percentile.toFixed(1)}%`}
                    </strong>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}

        {page === "strategy" && (
          <section className="panel">
            <h2>Derivative Strategy Builder</h2>
            <div className="strategy-presets">
              {["Buy Call", "Buy Put", "Bull Call Spread", "Bull Put Spread", "Long Straddle", "Iron Condor"].map((preset) => (
                <button key={preset} onClick={() => applyPreset(preset)}>{preset}</button>
              ))}
            </div>
            <LegEditor legs={legs} setLegs={setLegs} />
            <div className="actions">
              <button onClick={createPreview} disabled={!legs.length}>Preview live trade</button>
            </div>
          </section>
        )}

        {page === "backtest" && (
          <section className="panel">
            <h2>Optopsy Backtest</h2>
            <div className="controls">
              <label>
                Historical option-chain CSV/Parquet path
                <input
                  value={backtestDataPath}
                  onChange={(event) => setBacktestDataPath(event.target.value)}
                  placeholder="C:\\data\\NIFTY.csv"
                />
              </label>
              <label>
                Strategy
                <select
                  value={backtestStrategy}
                  onChange={(event) => setBacktestStrategy(event.target.value)}
                >
                  <option value="long_calls">Long Calls</option>
                  <option value="long_puts">Long Puts</option>
                  <option value="short_calls">Short Calls</option>
                  <option value="short_puts">Short Puts</option>
                  <option value="bull_call_spreads">Bull Call Spreads</option>
                  <option value="bull_put_spreads">Bull Put Spreads</option>
                  <option value="iron_condor">Iron Condor</option>
                  <option value="iron_butterfly">Iron Butterfly</option>
                </select>
              </label>
            </div>
            <div className="actions">
              <button onClick={runBacktest} disabled={!backtestDataPath.trim()}>
                Run Optopsy simulation
              </button>
            </div>
            {backtestResult && (
              <pre>{JSON.stringify(backtestResult, null, 2)}</pre>
            )}
          </section>
        )}

        {page === "live" && (
          <section className="panel">
            <h2>Live Trade Workspace</h2>
            <div className={`g0-banner ${liveGates?.release_blocked ? "g0-banner--blocked" : "g0-banner--ready"}`}>
              <strong>{liveGates?.release_blocked ? "G0 LIVE BLOCKED" : "G0 LIVE READY"}</strong>
              <span>{liveGates?.kill_switch_reason || "Live execution gate status unavailable."}</span>
              <button onClick={toggleKillSwitch}>
                {liveGates?.kill_switch_enabled ? "Release kill switch" : "Enable kill switch"}
              </button>
              {!liveGates?.kill_switch_enabled && (
                <button onClick={toggleExecutionControl}>
                  {liveGates?.execution_enabled ? "Disable execution" : "Enable execution"}
                </button>
              )}
            </div>
            <div className="g1-banner">
              <strong>G1 CONTRACT DATA</strong>
              <span>
                {g1Status?.enabled_segments?.length
                  ? `${g1Status.enabled_segments.join(", ")} instrument masters ready`
                  : "Authenticate and refresh instrument masters"}
              </span>
            </div>
            <div className="live-monitor-grid">
              <section className="live-monitor-panel">
                <div className="live-monitor-header">
                  <h3>Regular orders</h3>
                  <button type="button" onClick={refreshBrokerState}>Refresh</button>
                </div>
                {brokerOrders.length ? (
                  <div className="live-monitor-list">
                    {brokerOrders.map((order) => (
                      <div className="live-monitor-row" key={order.order_id}>
                        <strong>{order.tradingsymbol}</strong>
                        <span>{order.transaction_type} · {order.status}</span>
                        <span>{order.filled_quantity || 0}/{order.quantity} filled</span>
                        {order.average_price != null && (
                          <span>Avg ₹{Number(order.average_price).toLocaleString("en-IN")}</span>
                        )}
                        {(order.status_message || order.reason) && (
                          <span>{order.status_message || order.reason}</span>
                        )}
                        {order.status && !["COMPLETE", "CANCELLED", "REJECTED"].includes(order.status) && (
                          <button type="button" onClick={() => cancelBrokerOrder(order.order_id)}>
                            Cancel
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                ) : <p className="muted">No live regular orders.</p>}
              </section>

              <section className="live-monitor-panel">
                <div className="live-monitor-header">
                  <h3>GTT / GTC orders</h3>
                  <button type="button" onClick={refreshBrokerState}>Refresh</button>
                </div>
                {gttOrders.length ? (
                  <div className="live-monitor-list">
                    {gttOrders.map((gtt) => (
                      <div className="live-monitor-row" key={gtt.id || gtt.trigger_id}>
                        <strong>{gtt.tradingsymbol || gtt.symbol || "GTT"}</strong>
                        <span>{gtt.status || gtt.type || "ACTIVE"}</span>
                        <span>Trigger {gttTriggerValue(gtt)}</span>
                        <div>
                          <button type="button" onClick={() => modifyGttFromRow(gtt)}>Modify</button>
                          <button type="button" onClick={() => cancelGtt(gtt.id || gtt.trigger_id)}>
                            Cancel
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : <p className="muted">No GTT / GTC orders.</p>}
              </section>
            </div>
            <LegEditor legs={legs} setLegs={setLegs} />
            <div className="actions">
              <button onClick={createPreview} disabled={!legs.length}>Preview live trade</button>
              <button
                className="execute"
                onClick={execute}
                disabled={!preview?.preview_id || liveGates?.release_blocked !== false}
              >
                Execute live
              </button>
            </div>
            {preview && <pre>{JSON.stringify(preview, null, 2)}</pre>}
            {intent && <pre>{JSON.stringify(intent, null, 2)}</pre>}
          </section>
        )}

        {portfolioPage && <PortfolioPage />}

        {error && <div className="error" role="alert">{error}</div>}

        {orderTicket && (
          <div className="order-ticket-backdrop" role="presentation" onMouseDown={(event) => {
            if (event.target === event.currentTarget) setOrderTicket(null);
          }}>
            <section
              className={`order-ticket order-ticket--${orderTicket.side.toLowerCase()}`}
              role="dialog"
              aria-modal="true"
              aria-label={`${orderTicket.side} ${orderTicket.contract.tradingsymbol}`}
            >
              <header className="order-ticket-header">
                <div>
                  <strong>{underlying} {orderTicket.contract.expiry?.slice(5).replace("-", "/")} {orderTicket.contract.tradingsymbol}</strong>
                  <span>{exchange} <b>{formatPrice(orderTicket.contract.last_price)}</b></span>
                </div>
                <button
                  type="button"
                  className="order-ticket-close"
                  aria-label="Close order ticket"
                  onClick={() => setOrderTicket(null)}
                >
                  ×
                </button>
              </header>

              <div className="order-ticket-tabs" aria-label="Order category">
                <button type="button" className="active">Quick</button>
                <button type="button">Regular</button>
              </div>

              <div className="order-ticket-body">
                <div className="order-ticket-row order-ticket-row--products">
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.product === "MIS"}
                      onChange={() => setOrderTicket((ticket) => ({ ...ticket, product: "MIS" }))}
                    />
                    <span>Intraday MIS</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.product === "NRML"}
                      onChange={() => setOrderTicket((ticket) => ({ ...ticket, product: "NRML" }))}
                    />
                    <span>Overnight NRML</span>
                  </label>
                </div>

                <div className="order-ticket-grid">
                  <label>
                    Qty
                    <div className="order-ticket-stepper">
                      <input
                        type="number"
                        min="1"
                        value={orderTicket.lots}
                        onChange={(event) => setOrderTicket((ticket) => ({
                          ...ticket,
                          lots: Math.max(1, Number(event.target.value) || 1),
                        }))}
                      />
                      <span>{orderTicket.contract.lot_size || 1} per lot</span>
                    </div>
                  </label>
                  <label>
                    Price
                    <input
                      type="number"
                      min="0"
                      step="0.05"
                      value={orderTicket.orderType === "LIMIT" || orderTicket.orderType === "SL"
                        ? orderTicket.limitPrice
                        : 0}
                      disabled={orderTicket.orderType !== "LIMIT" && orderTicket.orderType !== "SL"}
                      onChange={(event) => setOrderTicket((ticket) => ({
                        ...ticket,
                        limitPrice: event.target.value,
                      }))}
                    />
                  </label>
                  <label>
                    Trigger price
                    <input
                      type="number"
                      min="0"
                      step="0.05"
                      value={orderTicket.triggerPrice}
                      disabled={
                        orderTicket.validity !== "GTT"
                        && orderTicket.validity !== "GTC"
                        && orderTicket.orderType !== "SL"
                        && orderTicket.orderType !== "SL-M"
                      }
                      onChange={(event) => setOrderTicket((ticket) => ({
                        ...ticket,
                        triggerPrice: event.target.value,
                      }))}
                    />
                  </label>
                </div>

                <div className="order-ticket-row order-ticket-order-types">
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.orderType === "MARKET"}
                      onChange={() => setOrderTicket((ticket) => ({ ...ticket, orderType: "MARKET" }))}
                    />
                    <span>Market</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.orderType === "LIMIT"}
                      onChange={() => setOrderTicket((ticket) => ({ ...ticket, orderType: "LIMIT" }))}
                    />
                    <span>Limit</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.orderType === "SL"}
                      onChange={() => setOrderTicket((ticket) => ({ ...ticket, orderType: "SL" }))}
                    />
                    <span>SL</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.orderType === "SL-M"}
                      onChange={() => setOrderTicket((ticket) => ({ ...ticket, orderType: "SL-M" }))}
                    />
                    <span>SL-M</span>
                  </label>
                </div>

                <div className="order-ticket-grid order-ticket-risk">
                  <label>
                    Stop loss
                    <input
                      type="number"
                      step="0.05"
                      value={orderTicket.stopLoss}
                      onChange={(event) => setOrderTicket((ticket) => ({
                        ...ticket,
                        stopLoss: event.target.value,
                      }))}
                    />
                  </label>
                  <label>
                    Target
                    <input
                      type="number"
                      step="0.05"
                      value={orderTicket.target}
                      onChange={(event) => setOrderTicket((ticket) => ({
                        ...ticket,
                        target: event.target.value,
                      }))}
                    />
                  </label>
                </div>

                <div className="order-ticket-row order-ticket-validity">
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.validity === "DAY"}
                      onChange={() => setOrderTicket((ticket) => ({ ...ticket, validity: "DAY" }))}
                    />
                    <span>Day</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.validity === "IOC"}
                      onChange={() => setOrderTicket((ticket) => ({ ...ticket, validity: "IOC" }))}
                    />
                    <span>Immediate IOC</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.validity === "TTL"}
                      onChange={() => setOrderTicket((ticket) => ({ ...ticket, validity: "TTL", validityTtl: 1 }))}
                    />
                    <span>Minutes</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.validity === "GTT"}
                      onChange={() => setOrderTicket((ticket) => ({
                        ...ticket,
                        validity: "GTT",
                        orderType: "LIMIT",
                      }))}
                    />
                    <span>GTT</span>
                  </label>
                  <label>
                    <input
                      type="radio"
                      checked={orderTicket.validity === "GTC"}
                      onChange={() => setOrderTicket((ticket) => ({
                        ...ticket,
                        validity: "GTC",
                        orderType: "LIMIT",
                      }))}
                    />
                    <span>GTC</span>
                  </label>
                  <select
                    aria-label="Validity duration"
                    value={orderTicket.validityTtl || 1}
                    disabled={orderTicket.validity !== "TTL"}
                    onChange={(event) => setOrderTicket((ticket) => ({
                      ...ticket,
                      validity: "TTL",
                      validityTtl: Number(event.target.value),
                    }))}
                  >
                    <option value="1">1 minute</option>
                    <option value="5">5 minutes</option>
                    <option value="15">15 minutes</option>
                  </select>
                </div>
              </div>

              <footer className="order-ticket-footer">
                <span>
                  Required margin
                  <strong>{orderMargin
                    ? marginRequired(orderMargin) == null
                      ? " Live margin ready"
                      : ` ₹${marginRequired(orderMargin).toLocaleString("en-IN")}`
                    : " Calculating"}</strong>
                </span>
                <div>
                  <button type="button" className="order-ticket-submit" onClick={submitOrderTicket}>
                    {orderTicket.side}
                  </button>
                  <button type="button" className="order-ticket-cancel" onClick={() => setOrderTicket(null)}>
                    Cancel
                  </button>
                </div>
              </footer>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}

function LegEditor({ legs, setLegs }) {
  if (!legs.length) return <p className="muted">No live legs selected.</p>;
  return (
    <div>
      {legs.map((leg, index) => (
        <div className="leg-row" key={`${leg.tradingsymbol}-${index}`}>
          <strong>{leg.side}</strong>
          <span>{leg.tradingsymbol}</span>
          <label>
            Lots
            <input
              type="number"
              min="1"
              value={leg.lots}
              onChange={(event) => setLegs((current) =>
                current.map((item, itemIndex) =>
                  itemIndex === index
                    ? { ...item, lots: Math.max(1, Number(event.target.value) || 1) }
                    : item,
                ),
              )}
            />
          </label>
          <button onClick={() => setLegs((current) => current.filter((_, itemIndex) => itemIndex !== index))}>
            Remove
          </button>
        </div>
      ))}
    </div>
  );
}

function PortfolioPage() {
  const [tab, setTab] = useState("Positions");
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchPortfolio().then((result) => {
      if (result.error) setError(result.error);
      else setData(result.data);
    });
  }, []);

  const positions = data?.positions?.net || [];
  const holdings = data?.holdings || [];
  const trades = data?.trades || [];

  return (
    <section className="panel portfolio-panel">
      <div className="portfolio-header">
        <h2>Portfolio</h2>
        <strong className="portfolio-pnl">Day P&amp;L ₹{Number(data?.day_pnl || 0).toLocaleString("en-IN")}</strong>
      </div>
      <div className="portfolio-tabs">
        {["Positions", "Holdings", "Trades", "Margins"].map((item) => (
          <button
            key={item}
            className={tab === item ? "active" : ""}
            onClick={() => setTab(item)}
          >
            {item}
          </button>
        ))}
      </div>
      {error && <div className="error" role="alert">{error}</div>}
      {!data && !error && <p className="muted">Loading Kite portfolio…</p>}
      {tab === "Positions" && (
        <Table
          columns={["Symbol", "Exchange", "Qty", "Avg", "LTP", "P&L", "Product"]}
          rows={positions.map((item) => [
            item.tradingsymbol,
            item.exchange,
            item.quantity,
            item.average_price,
            item.last_price,
            item.pnl,
            item.product,
          ])}
        />
      )}
      {tab === "Holdings" && (
        <Table
          columns={["Symbol", "Qty", "Avg", "LTP", "P&L", "T1"]}
          rows={holdings.map((item) => [
            item.tradingsymbol,
            item.quantity,
            item.average_price,
            item.last_price,
            item.pnl,
            item.t1_quantity,
          ])}
        />
      )}
      {tab === "Trades" && (
        <Table
          columns={["Symbol", "Side", "Qty", "Price", "Status", "Order ID"]}
          rows={trades.map((item) => [
            item.tradingsymbol,
            item.transaction_type,
            item.quantity,
            item.average_price,
            item.status,
            item.order_id,
          ])}
        />
      )}
      {tab === "Margins" && <pre>{JSON.stringify(data?.margins || {}, null, 2)}</pre>}
    </section>
  );
}

function Table({ columns, rows }) {
  if (!rows.length) return <p className="muted">No live records.</p>;
  return (
    <div className="options-table-wrap">
      <table className="options-table">
        <thead><tr>{columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr key={rowIndex}>
              {row.map((value, columnIndex) => <td key={columnIndex}>{value ?? "—"}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
