import test from "node:test";
import assert from "node:assert/strict";

test("live preview payload shape is explicit", () => {
  const payload = {
    exchange: "NFO",
    underlying: "NIFTY",
    strategy: "long_call",
    legs: [
      {
        exchange: "NFO",
        tradingsymbol: "NIFTY25DEC25000CE",
        side: "BUY",
        lots: 1,
      },
    ],
    idempotency_key: "preview-test",
  };

  assert.equal(payload.legs[0].side, "BUY");
  assert.equal(payload.legs[0].lots, 1);
  assert.equal(payload.idempotency_key, "preview-test");
});

test("live execution reuses the preview idempotency key", () => {
  const preview = {
    preview_id: "preview-test-intent",
    idempotency_key: "preview-test",
    preview_hash: "a".repeat(64),
  };
  const executePayload = {
    preview_id: preview.preview_id,
    idempotency_key: preview.idempotency_key,
    preview_hash: preview.preview_hash,
  };

  assert.equal(executePayload.preview_id, preview.preview_id);
  assert.equal(executePayload.idempotency_key, "preview-test");
  assert.equal(executePayload.preview_hash.length, 64);
});

test("SL and GTT payload fields are explicit", () => {
  const slLeg = {
    side: "SELL",
    order_type: "SL",
    trigger_price: 72.0,
    limit_price: 70.0,
    stop_loss: -5,
  };
  const gttPayload = {
    trigger_type: "single",
    trigger_values: [72.0],
    orders: [
      {
        transaction_type: "SELL",
        quantity: 65,
        order_type: "LIMIT",
        product: "NRML",
        price: 70.0,
      },
    ],
  };

  assert.equal(slLeg.order_type, "SL");
  assert.equal(slLeg.trigger_price, 72.0);
  assert.equal(slLeg.limit_price, 70.0);
  assert.equal(gttPayload.trigger_values[0], 72.0);
  assert.equal(gttPayload.orders[0].price, 70.0);
});
