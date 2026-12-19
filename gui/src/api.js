async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  });
  const data = response.status === 204
    ? null
    : await response.json().catch(() => null);
  if (!response.ok) {
    return {
      data: null,
      error: data?.detail?.message || data?.detail || response.statusText,
      status: response.status,
    };
  }
  return { data, error: null, status: response.status };
}

export const getHealth = () => request("/health");
export const getAuthStatus = () => request("/api/auth/status");
export const getCredentialsStatus = () => request("/api/auth/credentials-status");
export const getProfile = () => request("/api/auth/profile");
export const getLoginUrl = () => request("/api/auth/login-url");
export const exchangeKiteToken = (requestToken) =>
  request("/api/auth/exchange", {
    method: "POST",
    body: JSON.stringify(
      requestToken.includes("?")
        ? { callback_url: requestToken }
        : { request_token: requestToken },
    ),
  });
export const saveKiteCredentials = (apiKey, apiSecret) =>
  request("/api/auth/save-credentials", {
    method: "POST",
    body: JSON.stringify({ api_key: apiKey, api_secret: apiSecret }),
  });
export const fetchOptionChain = ({
  exchange,
  underlying,
  expiry,
  limit = 0,
  strikeRange = 10,
}) => {
  const params = new URLSearchParams({
    exchange,
    underlying,
    limit: String(limit),
    strike_range: String(strikeRange),
  });
  if (expiry) params.set("expiry", expiry);
  return request(`/api/options-chain?${params}`);
};
export const searchSymbols = ({ search, exchange = "", instrument = "" }) => {
  const params = new URLSearchParams({ search });
  if (exchange) params.set("exchange", exchange);
  if (instrument) params.set("instrument", instrument);
  return request(`/api/symbols?${params}`);
};
export const fetchDerivativeSymbols = (exchange = "NFO", instrument = "OPTIONS", search = "") => {
  const params = new URLSearchParams({ exchange, instrument, search });
  return request(`/api/symbols?${params}`);
};
export const fetchPortfolio = () => request("/api/portfolio");
export const fetchQuote = (exchange, tradingsymbol) =>
  request(`/api/quote/${encodeURIComponent(exchange)}/${encodeURIComponent(tradingsymbol)}`);
export const createLivePreview = (payload) =>
  request("/api/live/preview", {
    method: "POST",
    body: JSON.stringify(payload),
  });
export const executeLiveIntent = (previewId, idempotencyKey, previewHash) =>
  request("/api/live/execute", {
    method: "POST",
    body: JSON.stringify({
      preview_id: previewId,
      idempotency_key: idempotencyKey,
      preview_hash: previewHash,
    }),
  });
export const fetchLiveIntent = (intentId) =>
  request(`/api/live/intents/${encodeURIComponent(intentId)}`);
export const cancelLiveIntent = (intentId) =>
  request(`/api/live/intents/${encodeURIComponent(intentId)}/cancel`, {
    method: "POST",
  });
export const fetchReconciliation = () =>
  request("/api/live/reconciliation");
export const fetchLiveGates = () => request("/api/live/gates");
export const fetchG1Status = () => request("/api/g1/status");
export const setLiveKillSwitch = (enabled, reason = "") =>
  request("/api/live/kill-switch", {
    method: "POST",
    body: JSON.stringify({ enabled, reason }),
  });
export const setLiveExecutionControl = (enabled, reason = "") =>
  request("/api/live/execution-control", {
    method: "POST",
    body: JSON.stringify({ enabled, reason }),
  });
export const placeGtt = (payload) =>
  request("/api/gtt", {
    method: "POST",
    body: JSON.stringify(payload),
  });
export const fetchGtts = () => request("/api/gtt");
export const deleteGtt = (triggerId) =>
  request(`/api/gtt/${encodeURIComponent(triggerId)}`, { method: "DELETE" });
export const modifyGtt = (triggerId, payload) =>
  request(`/api/gtt/${encodeURIComponent(triggerId)}`, {
    method: "PUT",
    body: JSON.stringify(payload),
  });
export const fetchOrders = () => request("/api/orders");
export const fetchTrades = () => request("/api/trades");
export const cancelOrder = (orderId) =>
  request(`/api/orders/${encodeURIComponent(orderId)}/cancel`, { method: "POST" });
export const fetchBasketMargins = (orders) =>
  request("/api/margins/basket", {
    method: "POST",
    body: JSON.stringify({ orders, consider_positions: true }),
  });
export const logoutKite = () => request("/api/auth/logout", { method: "POST" });
export const fetchLtp = (symbols) =>
  request(`/api/quote-ltp?symbols=${encodeURIComponent(symbols.join(","))}`);
export const fetchOhlc = (symbols) =>
  request(`/api/quote-ohlc?symbols=${encodeURIComponent(symbols.join(","))}`);
export const fetchTriggerRange = (transactionType, symbols) =>
  request(`/api/trigger-range?transaction_type=${encodeURIComponent(transactionType)}&symbols=${encodeURIComponent(symbols.join(","))}`);
export const fetchHistorical = ({
  instrumentToken,
  start,
  end,
  interval = "day",
  continuous = false,
  oi = false,
}) => {
  const params = new URLSearchParams({
    start,
    end,
    interval,
    continuous: String(continuous),
    oi: String(oi),
  });
  return request(`/api/historical/${encodeURIComponent(instrumentToken)}?${params}`);
};
export const fetchIvPercentile = ({
  instrumentToken,
  exchange,
  underlying,
  expiry,
  strike,
  optionType,
  currentIv,
  windowDays = 252,
}) => {
  const params = new URLSearchParams({
    instrument_token: String(instrumentToken),
    exchange,
    underlying,
    expiry,
    strike: String(strike),
    option_type: optionType,
    current_iv: String(currentIv),
    window_days: String(windowDays),
  });
  return request(`/api/iv-percentile?${params}`);
};
export const fetchTickerStatus = () => request("/api/ticker/status");
export const startTicker = () => request("/api/ticker/start", { method: "POST" });
export const fetchTickerTicks = () => request("/api/ticker/ticks");
export const subscribeTicker = (instrumentTokens, mode = "full") =>
  request("/api/ticker/subscribe", {
    method: "POST",
    body: JSON.stringify({ instrument_tokens: instrumentTokens, mode }),
  });
export const stopTicker = () => request("/api/ticker/stop", { method: "POST" });
export const runOptopsySimulation = (payload) =>
  request("/api/optopsy/simulate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
export const runOptopsyBacktest = (payload) =>
  request("/api/optopsy/backtest", {
    method: "POST",
    body: JSON.stringify(payload),
  });
export const fetchOptopsySimulation = (jobId) =>
  request(`/api/optopsy/simulations/${encodeURIComponent(jobId)}`);
export const fetchOptopsyBacktest = (jobId) =>
  request(`/api/optopsy/backtests/${encodeURIComponent(jobId)}`);
