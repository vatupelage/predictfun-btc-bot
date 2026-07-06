# 5-Minute BTC Up/Down Predict.fun Bot

A live trading bot that predicts the direction of every 5-minute BTC up/down market on Predict.fun and places one-shot directional buys via the Predict.fun REST API + on-chain CTF exchange on BNB Smart Chain. The predictor is a multi-timeframe LSTM (1m/5m/15m features) layered with a "Price-To-Beat" (PTB) distance signal, an order-book imbalance signal, and a crowd signal. Bot logic is a self-contained Python process: fetch OHLC → predict → place a MARKET order → monitor cash-out → auto-redeem after settlement.

The venue is [Predict.fun](https://predict.fun) — same CTF / CLOB architecture as Polymarket, but on BNB Smart Chain with USDT collateral. This codebase was originally a Polymarket bot; the port lives on the `predictfun-port` branch.

---

## Quickstart

```bash
# 1. Install runtime deps
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-live.txt

# 2. Configure secrets — edit .env (or copy .env.example and fill in if starting fresh)
#    Make sure BOT_DRY_RUN=false for live trading.
#    Mainnet requires PREDICT_API_KEY from predict.fun account settings.

# 3. (One-time only, fresh wallet) approve USDT + CTF spending
python3 -m live_trader.approve

# 4. Run the bot
python3 -u run_live_bot.py 2>&1 | tee -a live_bot.log
```

First boot takes ~90s (Bitstamp OHLC fetch + LSTM training). After that, it predicts on every odd 5-min window (every 10 min) and trades within ~5s of the prediction.

---

## File layout

```
binance/
├── CLAUDE.md                  # this file
├── .env                       # secrets — PREDICT_PRIVATE_KEY, API key, gate knobs
├── .env.example               # template / documentation of every BOT_* knob
├── requirements-live.txt      # pip deps
├── run_live_bot.py            # entrypoint — wires predictor → bot.on_prediction
├── run_baseline.py            # v4 predictor: OHLC fetch + multi-TF LSTM + signals
└── live_trader/
    ├── __init__.py
    ├── config.py              # BotConfig dataclass + .env loader
    ├── bot.py                 # HighSameBot — gates, order placement, cash-out, redeem
    ├── predictfun.py          # PredictFunClient — slug→tokens, MARKET BUY, resolve
    ├── llm_reviewer.py        # optional Claude veto (off by default)
    ├── approve.py             # one-time USDT + CTF approvals
    └── redeem.py              # manual `python -m live_trader.redeem <slug>` redeem
```

Runtime artifacts (created next to `run_live_bot.py` on first trade):

- `trade_history.jsonl` — one line per fill, includes pnl, won, signals.
- `skip_history.jsonl` — one line per gated trade with counterfactual `would_have_won` after settlement.
- `live_bot.log` — full process stdout (only if you tee to it).

---

## Architecture in detail

### Data pipeline (run_baseline.py)

- **OHLC source**: Bitstamp `/api/v2/ohlc/btcusd/` at 1m/5m/15m, 3 days of history pulled on boot.
- **Live BTC price** for PTB drift: **Chainlink BTC/USD aggregator on BNB Smart Chain** (`0x264990fbd0A4796A3E3d8E37C4d5F87a3aCa5Ebf`). Predict.fun settles its 5-min BTC up/down markets against the Chainlink BTC/USD data stream, so we read the same on-chain feed. Falls back to Bitstamp ticker if all 4 BSC RPCs (`bsc-dataseed.bnbchain.org`, `bsc-dataseed1.binance.org`, `bsc-dataseed2.binance.org`, `rpc.ankr.com/bsc`) fail.
- **Features**: `ta` indicators on each timeframe (`mom_5m`, RSI, bbands, etc.) → wide table merged on the 1m grid.
- **Model**: stacked `LSTM(64)` → `LSTM(32)` → `Dense(1, sigmoid)`. Binary classification: will the next 5-min window close above its open? Trained for 30 epochs, retrained every 15 predictions (~2.5h).

### Window timing

A Predict.fun 5-min "up/down" window spans `[start_ts, start_ts+300)` where `start_ts = (now // 300) * 300`. Slug format: `btc-updown-5m-<start_ts>` — the same scheme Polymarket uses. On Predict.fun the slug is the categorySlug; one category contains exactly one binary market (Yes=UP, No=DOWN).

`run_baseline.py` predicts at `PREDICT_AT = 60` seconds into the window — that leaves 240s (4 min) before close for the bot to: gate the trade, re-check the ask, submit the MARKET order, and wait on the fill. It only predicts on every **other** window (every 10 min), using the skip window for additional book/crowd polling.

### Signal blend (final_up_prob)

Multiple signals are fused into a single up-probability:

1. **PTB (Price-To-Beat) distance** — dominant signal. `(live_price - market_strike_price) / market_strike_price * 100`. The strike comes from the slug's start_ts (the price at window-open from Chainlink). Positive drift → UP advantage.
2. **Order book imbalance** — Predict.fun CLOB depth weighted average.
3. **Crowd signal** — implied probability from current top-of-book on Predict.fun.
4. **LSTM** — empirically anti-predictive on the lifetime ablation, so the v4 fuser uses it with **inverted weight** as a contrarian signal. Don't "fix" this — it's intentional.

`confidence` (in percent units) is `|final_up_prob - 0.5| * 200`. So a `confidence=10` means the fused model is at 60% UP or 60% DOWN.

### Trade-hook flow (bot.py)

`run_baseline.main()` calls `TRADE_HOOK(window, ptb, live_price, direction, confidence, final_up, signals, lstm_prob)` after every prediction. `run_live_bot.py` sets `TRADE_HOOK = HighSameBot.on_prediction`.

`HighSameBot.on_prediction` runs these gates in order. Any failure records a skip with the canonical `reason` string into `skip_history.jsonl`:

| # | Reason | Condition | Knob |
|---|---|---|---|
| 1 | `conf_too_low` | `confidence < high_conf_threshold` | `BOT_HIGH_CONF` |
| 2 | `conf_too_high` | `confidence >= max_conf_threshold` (when > 0) | `BOT_MAX_CONF` |
| 3 | `drift_noise` | `confidence >= floor` AND `|drift_pct| < threshold` | `BOT_NOISE_DRIFT_PCT`, `BOT_NOISE_CONF_FLOOR` |
| 4 | `contra_drift` | drift sign opposes prediction and `|drift| >= min_drift_pct` | `BOT_MIN_DRIFT_PCT` |
| 5 | `position_open` | another window's trade hasn't settled yet | `BOT_MAX_CONCURRENT` |

If gates pass, it enters `_execute_trade()`. More gates:

| # | Reason | Condition | Knob |
|---|---|---|---|
| 6 | `contra_book` | `ask < 0.40` AND `confidence < contra_book_max_conf` | `BOT_CONTRA_BOOK_MAX_CONF` |
| 7 | `mid_price_high_conf` | `ask < mid_price_cap` AND `confidence >= conf_floor` | `BOT_MID_PRICE_CAP`, `BOT_MID_PRICE_CONF_FLOOR` |
| 8 | `up_ask_too_low` / `up_ask_too_high` | UP-side ask outside `[up_min_ask, up_max_ask]` | `BOT_UP_MIN_ASK`, `BOT_UP_MAX_ASK` |
| 9 | `up_drift_negative` | UP trade with negative drift, when `require_drift_positive_up=true` | `BOT_REQUIRE_DRIFT_POSITIVE_UP` |
| 10 | `up_no_ptb_support` | UP trade with PTB signal < 0.50, when required | `BOT_REQUIRE_PTB_SUPPORT_UP` |
| 11 | `up_too_expensive` | UP ask > `up_max_ask` without strong PTB+drift override | `BOT_STRONG_PTB_UP_PROB`, `BOT_STRONG_DRIFT_PCT` |
| 12 | `crowd_indecision_contra` | both asks ≤ 0.50 and we'd be buying the side the crowd is selling | `BOT_UP_FILTER_CROWD_INDECISION` |
| 13 | `expensive_fill` | `ask > expensive_fill_threshold` without override | `BOT_EXPENSIVE_FILL_THRESHOLD` |
| 14 | `llm_skip` | LLM reviewer vetoed (only if `BOT_USE_LLM=true`) | `BOT_USE_LLM`, `BOT_LLM_MIN_CONF`, `BOT_LLM_MIN_EDGE` |

Finally, after all gates clear, the bot does an **ask re-check** at T+8s: re-fetch the ask, abort if it has moved against us by more than 5¢ (skip reason: `ask_moved_against`).

### Order placement (predictfun.py)

- **Slug resolution**: `GET /v1/categories/{slug}` returns one category with one market. The market has `outcomes[]` with `onChainId` (CTF token ID), `bestAsk`/`bestBid`, `conditionId`, `isNegRisk`, `isYieldBearing`, `feeRateBps`.
- **Orderbook**: `GET /v1/markets/{marketId}/orderbook` — quoted on YES outcome only. NO-side prices derived by inverting (`ask_no = 1 - top_bid_yes`).
- **Auth**: `x-api-key` (mainnet) + JWT obtained via `GET /v1/auth/message` → sign with EOA → `POST /v1/auth`. JWT refreshed automatically on 401.
- **Order build**: `predict_sdk.OrderBuilder.build_order("MARKET", ...)` → `build_typed_data(is_neg_risk, is_yield_bearing)` → `sign_typed_data_order(...)`. Posted to `POST /v1/orders` with `strategy=MARKET`, `slippageBps`, `isMinAmountOut=True`.
- **No FOK** — the SDK has only MARKET and LIMIT. We use `MarketHelperValueInput(value_wei=stake_usdt_wei, slippage_bps=BOT_MAX_SLIPPAGE_BPS, is_min_amount_out=True)` as the FOK-equivalent: BUY commits the full notional but caps minimum shares out at the slippage tolerance.
- **EIP-712 signing type 0** (raw EOA). Shares land directly on `PREDICT_FUNDER_ADDRESS`. The Binance Wallet / Predict.fun web UI may not show EOA-mode positions; verify via the ConditionalTokens contract directly (`PredictFunClient.get_conditional_balance(token_id)`).

### Position monitoring + cash-out

After fill, `_monitor_position` polls every few seconds:
- If `BOT_ENABLE_CASH_OUT=true` and the YES bid drops by `BOT_CASH_OUT_DROP` from the fill, it SELLs at market with `BOT_CASH_OUT_FLOOR` as the minimum acceptable price.
- Otherwise it waits for the window to close, then queries `GET /v1/categories/{slug}` for the `resolution` payload to determine win/loss.
- On a win, `client.redeem_position(condition_id)` is invoked from within `_execute_trade` to claim USDT from the CTF / NegRiskAdapter contract. Auto-redeem makes the bot self-healing across restarts.

### LLM reviewer (optional, off)

`live_trader/llm_reviewer.py` wraps Anthropic's API to ask a Claude model "is this trade defensible?" Triggered only when `BOT_USE_LLM=true` AND `confidence >= BOT_LLM_MIN_CONF` AND drift edge meets `BOT_LLM_MIN_EDGE`. Currently disabled in `.env`.

---

## .env knobs explained

Every `PREDICT_*` and `BOT_*` env var, grouped by purpose. Read `.env.example` for the canonical descriptions.

### Venue
- `PREDICT_NETWORK` = `mainnet` or `testnet`. Default `mainnet`.
- `PREDICT_API_KEY` — required on mainnet; from predict.fun account settings.
- `PREDICT_PRIVATE_KEY` — 0x-prefixed EOA private key.
- `PREDICT_FUNDER_ADDRESS` — must equal `Account.from_key(PREDICT_PRIVATE_KEY).address`. Asserted on boot.
- `PREDICT_RPC_URL` — optional BSC RPC override.

### Money
- `BOT_STAKE_USDC=1.0` — DOWN-trade stake (USDT, despite the historical knob name).
- `BOT_UP_STAKE_USDC=1.0` — UP-trade stake (asymmetric).
- `BOT_MAX_CONCURRENT=1` — max simultaneous open positions.
- `BOT_DAILY_PROFIT_TARGET=40` — stop trading after $X profit today. `0`=off.
- `BOT_HARD_STOP_LOSS=75` — stop trading after $X loss today.

### Confidence gates
- `BOT_HIGH_CONF=7.0` — minimum prediction confidence (%).
- `BOT_MAX_CONF=0` — confidence ceiling (`0`=off).
- `BOT_STRICT_CONF=15.0` — threshold for "strict" branch (legacy).

### Drift gates
- `BOT_MIN_DRIFT_PCT=0.05` — minimum |drift%| to NOT trigger `contra_drift` skip.
- `BOT_NOISE_DRIFT_PCT=0.0005` — drift-noise band: at conf ≥ floor, skip when |drift| is below this. `0`=disable.
- `BOT_NOISE_CONF_FLOOR=10.0` — confidence floor for the drift-noise gate.

### Price gates
- `BOT_EXTREME_PRICE_LOW=0.15` / `BOT_EXTREME_PRICE_HIGH=0.85` — legacy ask bounds.
- `BOT_MAX_DISAGREE=0.20` — max signal disagreement (legacy).
- `BOT_MID_PRICE_CAP=0.55` — mid-price-high-conf gate: at conf ≥ floor, skip if ask < cap. `0`=disable.
- `BOT_MID_PRICE_CONF_FLOOR=12.0` — confidence floor for mid-price gate.
- `BOT_CONTRA_BOOK_MAX_CONF=7.0` — contra-book gate (`ask<0.40`) only fires below this conf. `0`=disable contra_book.
- `BOT_EXPENSIVE_FILL_THRESHOLD=0.85` — skip trades with ask above this, unless overridden.

### UP-direction-specific
- `BOT_UP_MIN_ASK=0.50` / `BOT_UP_MAX_ASK=0.75` — UP-side ask band.
- `BOT_UP_FILTER_CROWD_INDECISION=true` — apply crowd-indecision gate to UP trades.
- `BOT_REQUIRE_PTB_SUPPORT_UP=true` — require PTB > 0.5 for UP trades.
- `BOT_REQUIRE_DRIFT_POSITIVE_UP=true` — require drift > 0 for UP trades.
- `BOT_STRONG_PTB_UP_PROB=0.60` / `BOT_STRONG_DRIFT_PCT=0.05` — "strong signal" override thresholds.

### Slippage / fills
- `BOT_MAX_SLIPPAGE_BPS=200` — MARKET orders cap minimum shares out at this slippage tolerance (2%). Replaces Polymarket's FOK behavior.

### LLM reviewer (off)
- `BOT_USE_LLM=false`
- `BOT_LLM_MODEL=claude-haiku-4-5`
- `BOT_LLM_MIN_CONF=60`
- `BOT_LLM_MIN_EDGE=0.03`

### Misc
- `BOT_ENABLE_CASH_OUT=true` — monitor and bail at a loss-cap instead of holding to settlement.
- `BOT_DRY_RUN=false` — `true` simulates fills without sending orders.

---

## Important behavioral nuances (read before tweaking)

### `drift_pct` units

In all logs and JSONL, `drift_pct` is stored **as-is in percent units**. So a value of `0.027` means **0.027%**, NOT 2.7%. The drift-noise threshold is `0.0005` which means 0.0005% — a true noise band.

### LSTM has inverted weight

`run_baseline.py` weights the LSTM signal **negatively** in the fused probability. This is empirical, not a bug. Inverted LSTM has held up across multiple ablations.

### Asks are top-of-book at decision time

The mid-price-high-conf gate uses the **initial** ask at decision time, not the post-recheck fill price.

### MARKET-with-slippage replaces FOK

Predict.fun's SDK doesn't expose a fill-or-kill order type. `MarketHelperValueInput(value_wei=..., slippage_bps=200, is_min_amount_out=True)` is the FOK-equivalent we use: BUY commits the full USDT notional and caps the minimum-shares-out at the slippage tolerance. If the book moves more than 2% during signing, the venue rejects rather than partial-fills at a worse price.

### USDT is 18-decimal on BSC

Polymarket used USDC.e at 6 decimals. Predict.fun uses USDT at 18 decimals. `predictfun.py` converts wei → display units before returning fills (so the existing `_parse_fill` heuristic in `bot.py` still works). Do NOT multiply share counts by 1e6 if you're reading raw API responses — they may already be display floats.

### Yes/No orderbook quoting

The Predict.fun orderbook endpoint quotes prices for the YES outcome only. NO-side ask = `1 - top_bid_yes`, NO-side bid = `1 - top_ask_yes`. `PredictFunClient.get_top_ask/bid` handle this; the SDK's market-order pricing helpers don't, so `_book_for_side` inverts the book for NO trades before calling them.

### Auto-redeem is in `_execute_trade`

The redeem call happens at the **end of the same trade's lifecycle** (after the window resolves), not on a polling timer. If the bot is killed mid-window, the position is left open and will be redeemed next time the bot processes any trade and reaches the settlement-handling path. To redeem manually:

```bash
python3 -m live_trader.redeem btc-updown-5m-1778743200
```

This is idempotent — re-running on an already-redeemed slug reverts harmlessly.

### EOA mode is intentional

The SDK only supports EOA signing (`SignatureType.EOA = 0`). Shares land on the signing address. The Binance Wallet / Predict.fun UI primarily shows positions on the Predict-Account (Privy MPC smart wallet); EOA-mode positions may not appear there. You verify via on-chain CTF balances using `client.get_conditional_balance(token_id)`.

### Concurrent on-chain writes are serialized

`PredictFunClient._tx_lock` is a `threading.Lock` that wraps redeem + (future) approvals. This prevents two near-simultaneous trades from racing for the same EOA nonce. The order BUY flow itself goes through the REST API and doesn't touch chain state, so it doesn't need the lock.

### NegRisk vs standard markets

5-min BTC up/down markets on Predict.fun are listed as `isNegRisk=false` in early observations, so they use the standard `CTFExchange` contract and standard redeem (`indexSets=[1]` or `[2]`). If a future market ships as NegRisk, redeem requires an explicit `amount` (set from the on-chain CTF balance of the winning index_set). `PredictFunClient.redeem_position` handles both paths.

---

## Common operations

### Watch the live tail

```bash
tail -f live_bot.log
```

### Compute current win rate / PnL

```bash
python3 -c "
import json
trades = [json.loads(l) for l in open('trade_history.jsonl')]
w = sum(1 for t in trades if t.get('won'))
pnl = sum(t.get('pnl', 0) for t in trades)
print(f'trades={len(trades)} W={w}/{len(trades)} pnl=\${pnl:+.2f}')
"
```

### Verify on-chain positions

Use `client.get_conditional_balance(token_id)` from a small script. 0 = already redeemed.

### Reset a position that got stuck

```bash
python3 -m live_trader.redeem <slug>
```

If the market hasn't closed yet, the script will print "Market not yet closed" and exit.

### Test a new gate without trading

```bash
# In .env:
BOT_DRY_RUN=true
# Re-run the bot. Skips are still recorded; fills are simulated.
```

---

## Failure modes you might hit

| Symptom | Likely cause | Fix |
|---|---|---|
| `Dry run: True` on boot when expected live | `.env` not read or `BOT_DRY_RUN` set in shell | `unset BOT_DRY_RUN; python3 run_live_bot.py` |
| `401 unauthorized` from `api.predict.fun` | API key missing / wrong / wallet not registered | Re-create via predict.fun account settings; the JWT auto-refreshes |
| `invalid signature` / chain mismatch | Private key doesn't match funder address | `Account.from_key(pk).address` must equal `PREDICT_FUNDER_ADDRESS` |
| Bot starts but never trades | `BOT_HIGH_CONF` too high, or all gates blocking | Inspect `skip_history.jsonl` — top reason wins |
| Redeem tx reverts | Position already redeemed (idempotent revert) | Ignore; check on-chain balance to confirm 0 |
| `all BSC RPCs failed` | Network blip | Bot auto-falls-back to Bitstamp for the live price; check logs |
| LSTM training fails with shape error | OHLC fetch returned partial data | Bot retries up to 3 times then exits — restart |
| Order POST returns 400 | Body schema mismatch with `/v1/orders` | Field names in `_signed_order_to_payload` are a best-guess until the docs page comes back; check the response body and adjust |

---

## Strategy history (context for future tuning)

Inherited from the Polymarket build. Strategy evolved through:

- **v1**: PTB-only directional, no gates. Edged out break-even.
- **v2**: Added order-book imbalance + crowd signal.
- **v3**: Added LSTM (positive weight). **Lost money.**
- **v4 (current)**: Added LSTM with **inverted weight**. Profitable on Polymarket.

The Predict.fun port keeps the same v4 signal blend and gate stack. Whether the gate calibration (thresholds, knob defaults) transfers cleanly to Predict.fun's order book is an open question — Predict.fun has thinner books and a different fee structure, both of which can shift the optimal cutoffs. Treat the first 30 trades as a paper-trading sample before scaling stakes.

---

## Pointers to deeper analysis

The original `predictor/` dir (sibling directory, Polymarket version) contains numerous one-off analysis scripts:

- `analyze_skips_v2.py` — counterfactual analysis of skipped trades.
- `analyze_losses.py` — drill into losing trades by entry price / confidence / drift bucket.
- `analyze_winning_skips.py` — find which skip reasons gated profitable trades.
- `backtest_new_gates.py` — replay history with a candidate gate enabled.
- `mc_target.py` / `mc_time.py` — Monte Carlo expectancy at varying stake/horizon.

These are NOT runtime dependencies. Copy them over only if you want to re-run the analysis here.

---

## Support

If this work helped you, you can support me:

- **USDT** (ERC-20): `0xfba2de3360ae0d98ec44216191d143bc28676af5`
- **USDC** (ERC-20): `0xfba2de3360ae0d98ec44216191d143bc28676af5`
- **BTC**: `14EVe4ejvXrSS6s34AUBP9TMoSsuzShJ8o`

Have a vibe-coding project you'd like to collaborate on? Get in touch: **rawanaholdingslk@gmail.com**
