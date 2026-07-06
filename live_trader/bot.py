"""HIGH-same live trading bot for Predict.fun BTC up/down 5m.

On every v4 prediction:
  - Arbitrage scan: if top_ask(UP) + top_ask(DOWN) < 1.00 - min_edge,
    buy both sides — guaranteed profit, direction irrelevant.
  - Else: flat-stake directional trade gated on confidence + drift.
  - After fill, monitor the position and cash-out if the price drops
    enough (buy_price - drop, floor) before resolution.

One position at a time, enforced by a lock.
"""

import concurrent.futures as cf
import json
import os
import threading
import time
import datetime

from .config import BotConfig
from .predictfun import PredictFunClient, PredictFunError
from . import llm_reviewer


# Ask re-check (T+8s drift gate). After all decision gates pass, sleep briefly,
# re-fetch the ask, and abort if it has moved up beyond the tolerance — biased
# toward filtering trades the market just turned against. 3¢ tolerance avoids
# tripping on single-tick noise; 3s timeout prevents a slow API from missing
# the window.
_ASK_RECHECK_DELAY_S = 8.0
_ASK_RECHECK_TOLERANCE = 0.05
_ASK_RECHECK_TIMEOUT_S = 3.0
_ASK_RECHECK_MAX_REF_ASK = 0.70  # only abort on adverse move when original ask is cheap


TRADE_LOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "trade_history.jsonl",
)
SKIP_LOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "skip_history.jsonl",
)


def _fmt_ts():
    return datetime.datetime.now().strftime("%H:%M:%S")


def _flatten_signals(signals):
    """Compress {ptb,orderbook,lstm,polymarket}->{up_prob,weight} into a flat dict."""
    if not signals:
        return None
    out = {}
    for name, raw in signals.items():
        if not isinstance(raw, dict):
            continue
        p = raw.get("up_prob")
        w = raw.get("weight")
        if p is not None:
            out[f"{name}_up_prob"] = round(float(p), 4)
        if w is not None:
            out[f"{name}_weight"] = round(float(w), 4)
    return out or None


def _parse_fill(order_resp: dict, stake_usdc: float):
    """BUY: extract (shares_received, avg_fill_price, actual_filled_usdc).

    `makingAmount` (USDC spent) is the source of truth — using `stake_usdc`
    overstates cost on partial fills.
    """
    if not isinstance(order_resp, dict):
        return None
    if order_resp.get("dry_run"):
        return (stake_usdc / 0.5, 0.5, stake_usdc)
    shares = None
    for shares_key in ("takingAmount", "filledSize", "size_matched"):
        raw = order_resp.get(shares_key)
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if val <= 0:
            continue
        shares = val / 1e6 if val >= 1e5 else val
        if shares > 0:
            break
        shares = None
    if shares is None:
        return None
    actual_usdc = None
    raw_making = order_resp.get("makingAmount")
    if raw_making is not None:
        try:
            mv = float(raw_making)
            if mv >= 1e5:
                mv /= 1e6
            if mv > 0:
                actual_usdc = mv
        except (TypeError, ValueError):
            pass
    if actual_usdc is None:
        actual_usdc = stake_usdc  # fall back to intent if response is missing field
    px = actual_usdc / shares
    return (shares, px, actual_usdc)


def _parse_sell_fill(order_resp: dict, shares_attempted: float) -> tuple[float, float, float] | None:
    """SELL: extract (usdc_received, shares_filled, avg_sell_price)."""
    if not isinstance(order_resp, dict):
        return None
    if order_resp.get("dry_run"):
        return (shares_attempted * 0.5, shares_attempted, 0.5)
    raw_usdc = order_resp.get("takingAmount")
    raw_shares = order_resp.get("makingAmount")
    if raw_usdc is None or raw_shares is None:
        return None
    try:
        usdc = float(raw_usdc)
        shares_f = float(raw_shares)
    except (TypeError, ValueError):
        return None
    if usdc >= 1e5:
        usdc /= 1e6
    if shares_f >= 1e5:
        shares_f /= 1e6
    if shares_f <= 0:
        return None
    return (usdc, shares_f, usdc / shares_f)


class HighSameBot:
    def __init__(self, cfg: BotConfig, client: PredictFunClient):
        self.cfg = cfg
        self.client = client
        self._lock = threading.Lock()
        self._active = 0
        self._wins = 0
        self._losses = 0
        self._pnl = 0.0
        self._trades: list[dict] = []
        self._session_pnl = 0.0
        self._daily_pnl = 0.0
        self._daily_date = datetime.date.today()
        self._daily_target_hit = False

    def on_prediction(self, *, window, ptb, live_price, direction, confidence,
                      final_up, signals, lstm_prob):
        today = datetime.date.today()
        if today != self._daily_date:
            print(f"  [BOT {_fmt_ts()}] new day {today} — resetting daily PnL "
                  f"(was ${self._daily_pnl:+.2f} on {self._daily_date})")
            self._daily_date = today
            self._daily_pnl = 0.0
            self._daily_target_hit = False

        if self.cfg.hard_stop_loss > 0 and self._session_pnl <= -self.cfg.hard_stop_loss:
            print(f"  [BOT {_fmt_ts()}] HARD STOP LOSS hit: session_pnl="
                  f"${self._session_pnl:+.2f} <= -${self.cfg.hard_stop_loss:.2f} — EXITING")
            os._exit(0)

        if self.cfg.daily_profit_target > 0 and self._daily_pnl >= self.cfg.daily_profit_target:
            print(f"  [BOT {_fmt_ts()}] DAILY TARGET hit: daily_pnl="
                  f"${self._daily_pnl:+.2f} >= ${self.cfg.daily_profit_target:.2f} — EXITING")
            os._exit(0)

        slug = window["slug"]
        end_ts = window["end_ts"]
        drift_pct = (live_price - ptb) / ptb * 100 if ptb else 0.0

        if confidence < self.cfg.high_conf_threshold:
            self._record_skip(
                slug=slug, end_ts=end_ts, direction=direction, confidence=confidence,
                reason="conf_too_low",
                details=f"{confidence:.2f}% < {self.cfg.high_conf_threshold:.1f}% floor",
                ptb=ptb, live_price=live_price, drift_pct=drift_pct, final_up=final_up,
                signals=signals,
            )
            return
        if self.cfg.max_conf_threshold > 0 and confidence > self.cfg.max_conf_threshold:
            print(f"  [BOT {_fmt_ts()}] SKIP (conf too high): {confidence:.2f}% "
                  f"> {self.cfg.max_conf_threshold:.1f}% cap")
            self._record_skip(
                slug=slug, end_ts=end_ts, direction=direction, confidence=confidence,
                reason="conf_too_high",
                details=f"{confidence:.2f}% > {self.cfg.max_conf_threshold:.1f}% cap",
                ptb=ptb, live_price=live_price, drift_pct=drift_pct, final_up=final_up,
                signals=signals,
            )
            return

        # Drift-noise gate: at high confidence the bot's signals collapse to
        # noise when BTC isn't moving. Fitted on lifetime data: 2/2 lifetime
        # 12%+ trades with |drift|<0.0005% lost full stake (incl. the
        # 2026-05-06 $30 bomb at drift=-0.00028%). Set noise_drift_pct=0
        # to disable.
        if (self.cfg.noise_drift_pct > 0
                and confidence >= self.cfg.noise_conf_floor
                and drift_pct is not None
                and abs(drift_pct) < self.cfg.noise_drift_pct):
            print(f"  [BOT {_fmt_ts()}] SKIP (drift-noise): {direction} "
                  f"|drift|={abs(drift_pct):.5f}% < {self.cfg.noise_drift_pct:.5f}% "
                  f"at conf={confidence:.1f}% (>= {self.cfg.noise_conf_floor:.1f}%)")
            self._record_skip(
                slug=slug, end_ts=end_ts, direction=direction, confidence=confidence,
                reason="drift_noise",
                details=f"|drift|={abs(drift_pct):.5f}% < {self.cfg.noise_drift_pct:.5f}% "
                        f"at conf={confidence:.1f}%",
                ptb=ptb, live_price=live_price, drift_pct=drift_pct, final_up=final_up,
                signals=signals,
            )
            return

        if not self.cfg.use_llm:
            noise_band = self.cfg.min_drift_pct
            contradicts = (
                (direction == "UP" and drift_pct < -noise_band) or
                (direction == "DOWN" and drift_pct > noise_band)
            )
            # Override the gate when (a) drift magnitude is already extreme
            # (gate is anti-predictive at |drift|>=0.04%, hit rate 38%) or
            # (b) model conviction is high (gate hit rate drops to 33-40%
            # at conf>=10%). Both fitted on 79 lifetime contra_drift skips.
            abs_drift = abs(drift_pct) if drift_pct is not None else 0.0
            extreme_drift = abs_drift >= 0.04
            high_conf = confidence >= 10.0
            if contradicts and not extreme_drift and not high_conf:
                print(f"  [BOT {_fmt_ts()}] SKIP (contra-drift): {direction} "
                      f"vs drift={drift_pct:+.4f}% ({confidence:.1f}%)")
                self._record_skip(
                    slug=slug, end_ts=end_ts, direction=direction, confidence=confidence,
                    reason="contra_drift",
                    details=f"{direction} vs drift={drift_pct:+.4f}% (band ±{noise_band:.4f})",
                    ptb=ptb, live_price=live_price, drift_pct=drift_pct, final_up=final_up,
                )
                return
            if contradicts and (extreme_drift or high_conf):
                print(f"  [BOT {_fmt_ts()}] contra-drift override: "
                      f"{direction} drift={drift_pct:+.4f}% conf={confidence:.1f}% "
                      f"({'extreme_drift' if extreme_drift else ''}"
                      f"{' & ' if extreme_drift and high_conf else ''}"
                      f"{'high_conf' if high_conf else ''}) — proceeding")

        print(f"  [BOT {_fmt_ts()}] decision: {direction} conf={confidence:.1f}% "
              f"drift={drift_pct:+.4f}%")

        with self._lock:
            if self._active >= self.cfg.max_concurrent_trades:
                print(f"  [BOT {_fmt_ts()}] skip: {self._active} positions already open "
                      f"(cap={self.cfg.max_concurrent_trades})")
                self._record_skip(
                    slug=slug, end_ts=end_ts, direction=direction, confidence=confidence,
                    reason="position_open",
                    details=f"{self._active} active >= cap {self.cfg.max_concurrent_trades}",
                    ptb=ptb, live_price=live_price, drift_pct=drift_pct, final_up=final_up,
                )
                return
            self._active += 1

        threading.Thread(
            target=self._execute_trade,
            args=(window, direction, confidence, ptb, live_price, drift_pct, signals, final_up),
            daemon=True,
        ).start()

    def _execute_trade(self, window, direction, confidence, ptb=None, live_price=None,
                       drift_pct=None, signals=None, final_up=None):
        slug = window["slug"]
        end_ts = window["end_ts"]
        try:
            market = self.client.resolve_market(slug)
            up_token = market["up_token"]
            down_token = market["down_token"]
            condition_id = market.get("condition_id")
            market_id = market.get("market_id")
            top_bid_up = market.get("up_best_bid")
            top_bid_down = market.get("down_best_bid")

            top_ask_up = self.client.get_top_ask(up_token)
            top_ask_down = self.client.get_top_ask(down_token)

            if (self.cfg.enable_arb
                    and top_ask_up is not None and top_ask_down is not None
                    and top_ask_up > 0 and top_ask_down > 0):
                sum_asks = top_ask_up + top_ask_down
                arb_edge = 1.0 - sum_asks
                if arb_edge >= self.cfg.arb_min_edge:
                    self._execute_arb(
                        slug=slug, end_ts=end_ts, condition_id=condition_id,
                        up_token=up_token, down_token=down_token,
                        ask_up=top_ask_up, ask_down=top_ask_down,
                        arb_edge=arb_edge,
                    )
                    return

            our_ask = top_ask_up if direction == "UP" else top_ask_down
            skip_kw = dict(
                slug=slug, end_ts=end_ts, direction=direction, confidence=confidence,
                ptb=ptb, live_price=live_price, drift_pct=drift_pct, final_up=final_up,
                top_ask_up=top_ask_up, top_ask_down=top_ask_down, signals=signals,
            )
            # contra-book: only fire at low confidence. At conf>=7 the bot's
            # signal beats the book's disagreement — lifetime per-$1 EV is
            # +$0.10/skip (7-12%) and +$0.21/skip (12%+). Confidence floor
            # is configurable via BOT_CONTRA_BOOK_MAX_CONF (default 7.0).
            if (our_ask is not None and our_ask < 0.40
                    and confidence < self.cfg.contra_book_max_conf):
                print(f"  [BOT {_fmt_ts()}] SKIP (contra-book): {direction} "
                      f"top_ask={our_ask:.3f} < 0.40 at conf={confidence:.1f}% "
                      f"(< {self.cfg.contra_book_max_conf:.1f}% ceiling) — book disagrees")
                self._record_skip(reason="contra_book",
                                  details=f"{direction} top_ask={our_ask:.3f} < 0.40 at conf={confidence:.1f}%",
                                  **skip_kw)
                return
            # Mid-price gate: at high confidence the bot loses 9/13 historically
            # when buying mid-priced (entry < 0.55) sides — net -$16.97 across
            # blocked subset. Wider/configurable replacement for the old
            # hardcoded `ask<0.50 & conf>12` overconfident_contra rule.
            # Set mid_price_cap=0 to disable.
            if (self.cfg.mid_price_cap > 0
                    and our_ask is not None
                    and our_ask < self.cfg.mid_price_cap
                    and confidence >= self.cfg.mid_price_conf_floor):
                print(f"  [BOT {_fmt_ts()}] SKIP (mid-price-high-conf): {direction} "
                      f"ask={our_ask:.3f} < {self.cfg.mid_price_cap:.2f} cap at "
                      f"conf={confidence:.1f}% (>= {self.cfg.mid_price_conf_floor:.1f}%)")
                self._record_skip(reason="mid_price_high_conf",
                                  details=f"ask={our_ask:.3f} < {self.cfg.mid_price_cap:.2f} "
                                          f"with conf={confidence:.1f}% >= {self.cfg.mid_price_conf_floor:.1f}%",
                                  **skip_kw)
                return
            ptb_up_prob = (signals.get("ptb") or {}).get("up_prob") if signals else None
            strong_ptb_up = ptb_up_prob is not None and ptb_up_prob >= self.cfg.strong_ptb_up_prob
            strong_ptb_dn = ptb_up_prob is not None and (1 - ptb_up_prob) >= self.cfg.strong_ptb_up_prob
            strong_drift_up = drift_pct is not None and drift_pct >= self.cfg.strong_drift_pct
            strong_drift_dn = drift_pct is not None and drift_pct <= -self.cfg.strong_drift_pct

            # === UP-only stricter gates ===
            if direction == "UP":
                if our_ask is not None and our_ask < self.cfg.up_min_ask:
                    print(f"  [BOT {_fmt_ts()}] SKIP (up-ask-too-low): "
                          f"ask_up={our_ask:.3f} < {self.cfg.up_min_ask:.2f}")
                    self._record_skip(reason="up_ask_too_low",
                                      details=f"ask_up={our_ask:.3f} < {self.cfg.up_min_ask:.2f}",
                                      **skip_kw)
                    return
                if (self.cfg.require_drift_positive_up
                        and drift_pct is not None and drift_pct < 0):
                    print(f"  [BOT {_fmt_ts()}] SKIP (up-drift-negative): "
                          f"drift={drift_pct:+.4f}% < 0 — UP requires non-negative drift")
                    self._record_skip(reason="up_drift_negative",
                                      details=f"drift={drift_pct:+.4f}% < 0",
                                      **skip_kw)
                    return
                if (self.cfg.require_ptb_support_up
                        and ptb_up_prob is not None and ptb_up_prob < 0.50):
                    print(f"  [BOT {_fmt_ts()}] SKIP (up-no-ptb-support): "
                          f"ptb_up_prob={ptb_up_prob:.2f} < 0.50 — PTB doesn't support UP")
                    self._record_skip(reason="up_no_ptb_support",
                                      details=f"ptb_up_prob={ptb_up_prob:.2f} < 0.50",
                                      **skip_kw)
                    return
                # ask > up_max_ask cap (default 0.75) — override if PTB+drift strongly agree.
                if (our_ask is not None
                        and self.cfg.up_max_ask > 0
                        and our_ask > self.cfg.up_max_ask
                        and not (strong_ptb_up and strong_drift_up)):
                    print(f"  [BOT {_fmt_ts()}] SKIP (up-too-expensive): "
                          f"ask_up={our_ask:.3f} > {self.cfg.up_max_ask:.2f} cap (no PTB+drift override)")
                    self._record_skip(reason="up_too_expensive",
                                      details=f"ask_up={our_ask:.3f} > {self.cfg.up_max_ask:.2f}",
                                      **skip_kw)
                    return

            # === Crowd-indecision filter (UP and DOWN both) ===
            # Lifetime data: when this triggers, BOT is wrong 73% of the time
            # (16/22 firings). Inverting the direction historically nets +$52
            # vs $0 from skipping. We FLIP and continue through remaining gates
            # (Option B — keep expensive_fill / position_open as safety nets).
            if (self.cfg.up_filter_crowd_indecision
                    and signals
                    and our_ask is not None):
                crowd_up = (signals.get("polymarket") or {}).get("up_prob")
                if crowd_up is not None and abs(crowd_up - 0.5) < 0.05 and our_ask <= 0.50:
                    orig_dir, orig_ask = direction, our_ask
                    direction = "DOWN" if orig_dir == "UP" else "UP"
                    our_ask = top_ask_up if direction == "UP" else top_ask_down
                    if our_ask is None:
                        print(f"  [BOT {_fmt_ts()}] SKIP (crowd-indecision-contra): "
                              f"flip {orig_dir}→{direction} aborted — no opposite ask available")
                        self._record_skip(reason="crowd_indecision_contra",
                                          details=f"crowd_up={crowd_up:.3f} ask={orig_ask:.3f} (flip aborted)",
                                          **skip_kw)
                        return
                    print(f"  [BOT {_fmt_ts()}] FLIP (crowd-indecision-contra): "
                          f"{orig_dir}@{orig_ask:.3f} → {direction}@{our_ask:.3f} "
                          f"(crowd_up={crowd_up:.3f} indecisive; bot 73% wrong here historically)")
                    confidence = abs((1 - final_up) - 0.5) * 200 if final_up is not None else confidence
                    skip_kw["direction"] = direction
                    skip_kw["confidence"] = confidence

            # === Expensive-fill (both directions) — relaxed from 0.75 to configurable threshold ===
            # Override: skip only if NOT (strong PTB + strong drift agreeing with direction).
            if our_ask is not None and our_ask > self.cfg.expensive_fill_threshold:
                if direction == "UP":
                    override = strong_ptb_up and strong_drift_up
                else:
                    override = strong_ptb_dn and strong_drift_dn
                if not override:
                    print(f"  [BOT {_fmt_ts()}] SKIP (expensive-fill): {direction} "
                          f"ask={our_ask:.3f} > {self.cfg.expensive_fill_threshold:.2f} (no PTB+drift override)")
                    self._record_skip(reason="expensive_fill",
                                      details=f"ask={our_ask:.3f} > {self.cfg.expensive_fill_threshold:.2f}",
                                      **skip_kw)
                    return

            if self.cfg.use_llm:
                decision = self._llm_decide(
                    window=window, direction=direction, confidence=confidence,
                    final_up=final_up, ptb=ptb, live_price=live_price,
                    drift_pct=drift_pct, signals=signals,
                    top_ask_up=top_ask_up, top_ask_down=top_ask_down,
                )
                if decision is None:
                    self._record_skip(reason="llm_skip",
                                      details="LLM reviewer voted SKIP or low llm_conf/edge",
                                      **skip_kw)
                    return
                direction = decision

            token_id = up_token if direction == "UP" else down_token

            stake = self.cfg.up_stake_usdc if direction == "UP" else self.cfg.stake_usdc

            # T+8s ask re-check: sleep, re-fetch, abort if ask moved up.
            if our_ask is not None:
                print(f"  [BOT {_fmt_ts()}] ask-recheck: waiting {_ASK_RECHECK_DELAY_S:.0f}s "
                      f"(ref ${our_ask:.3f})")
                time.sleep(_ASK_RECHECK_DELAY_S)
                fresh_ask = None
                try:
                    with cf.ThreadPoolExecutor(max_workers=1) as _ex:
                        fresh_ask = _ex.submit(self.client.get_top_ask, token_id).result(
                            timeout=_ASK_RECHECK_TIMEOUT_S
                        )
                except cf.TimeoutError:
                    print(f"  [BOT {_fmt_ts()}] ask-recheck: timeout — proceeding with original")
                except Exception as e:
                    print(f"  [BOT {_fmt_ts()}] ask-recheck: error "
                          f"{type(e).__name__}: {e} — proceeding")
                if fresh_ask is not None:
                    delta = fresh_ask - our_ask
                    cheap_enough = our_ask <= _ASK_RECHECK_MAX_REF_ASK
                    if delta > _ASK_RECHECK_TOLERANCE and cheap_enough:
                        print(f"  [BOT {_fmt_ts()}] SKIP (ask-moved): {direction} "
                              f"ask ${our_ask:.3f} → ${fresh_ask:.3f} "
                              f"(+${delta:.3f}) > tol ${_ASK_RECHECK_TOLERANCE:.2f} "
                              f"(ref<=${_ASK_RECHECK_MAX_REF_ASK:.2f})")
                        self._record_skip(
                            reason="ask_moved_against",
                            details=f"ref={our_ask:.3f} fresh={fresh_ask:.3f} "
                                    f"delta=+{delta:.3f} tol={_ASK_RECHECK_TOLERANCE:.2f}",
                            **skip_kw,
                        )
                        return
                    sign = "+" if delta >= 0 else ""
                    if delta > _ASK_RECHECK_TOLERANCE and not cheap_enough:
                        print(f"  [BOT {_fmt_ts()}] ask-recheck: ${our_ask:.3f} → ${fresh_ask:.3f} "
                              f"({sign}${delta:.3f}) — over tol but ref>${_ASK_RECHECK_MAX_REF_ASK:.2f}, proceeding")
                    else:
                        print(f"  [BOT {_fmt_ts()}] ask-recheck: ${our_ask:.3f} → ${fresh_ask:.3f} "
                              f"({sign}${delta:.3f}) — within tol, proceeding")
                    our_ask = fresh_ask  # use fresh value in downstream logging

            print(f"  [BOT {_fmt_ts()}] BUY {direction:>4} {slug} "
                  f"conf={confidence:.1f}% stake=${stake:.2f}"
                  + ("  (DRY RUN)" if self.cfg.dry_run else ""))

            order_resp = self.client.buy_market(token_id, stake)
            if isinstance(order_resp, dict) and "skipped" in order_resp:
                print(f"  [BOT {_fmt_ts()}] skipped: {order_resp['skipped']}")
                self._record_skip(reason="book_vanished",
                                  details=str(order_resp.get('skipped')),
                                  **skip_kw)
                return
            print(f"  [BOT {_fmt_ts()}] raw resp: {order_resp}")
            order_id = order_resp.get("orderId") if isinstance(order_resp, dict) else None
            order_hash = order_resp.get("orderHash") if isinstance(order_resp, dict) else None
            fill = _parse_fill(order_resp, stake)
            if fill:
                shares, fill_px, actual_filled_usdc = fill
                print(f"  [BOT {_fmt_ts()}] filled: {shares:.2f} shares @ ~${fill_px:.3f} "
                      f"(${actual_filled_usdc:.3f} of ${stake:.2f} stake used)")
            else:
                shares, fill_px, actual_filled_usdc = None, None, None
                print(f"  [BOT {_fmt_ts()}] order resp: {order_resp}")

            cashed = None
            if shares and fill_px and self.cfg.enable_cash_out:
                cashed = self._monitor_cash_out(
                    token_id=token_id, shares=shares, fill_px=fill_px,
                    stake=stake, end_ts=end_ts,
                )

            extras = dict(
                ptb=ptb, live_price=live_price, drift_pct=drift_pct,
                final_up=final_up, signals=signals,
                top_ask_up=top_ask_up, top_ask_down=top_ask_down,
                top_bid_up=top_bid_up, top_bid_down=top_bid_down,
                shares=shares, fill_px=fill_px, stake=stake,
                actual_filled_usdc=actual_filled_usdc,
                token_id=token_id, market_id=market_id, condition_id=condition_id,
                order_id=order_id, order_hash=order_hash,
                network=self.cfg.network,
            )
            if cashed is not None:
                extras["cash_out"] = cashed
                self._record(slug, direction, confidence, cashed["won"], cashed["pnl"], **extras)
                badge = "CASHOUT"
                print(f"  [BOT {_fmt_ts()}] {slug}: {badge} pnl=${cashed['pnl']:+.2f} "
                      f"(sold {cashed['shares_sold']:.2f} @ ~${cashed['sell_px']:.3f})")
                self._print_summary()
                return

            resolution = self.client.wait_for_resolution(slug, end_ts + 600)
            if resolution is None:
                print(f"  [BOT {_fmt_ts()}] {slug}: resolution timeout")
                self._record(slug, direction, confidence, None, 0.0, **extras)
                return

            won = (direction == "UP" and resolution["up_won"]) or \
                  (direction == "DOWN" and not resolution["up_won"])

            cost_basis = actual_filled_usdc if actual_filled_usdc is not None else stake
            if won and shares is not None:
                pnl = shares - cost_basis
            elif won:
                pnl = cost_basis
            else:
                pnl = -cost_basis

            # Redeem winning side first so we can persist the tx hash with the trade.
            redeem_tx = None
            if won and condition_id:
                redeem_tx = self.client.redeem_position(condition_id)
                if redeem_tx:
                    print(f"  [BOT {_fmt_ts()}] redeemed -> {redeem_tx}")
                else:
                    print(f"  [BOT {_fmt_ts()}] redeem failed or no shares")

            extras["resolution_up_price"] = resolution.get("up_price")
            extras["resolution_down_price"] = resolution.get("down_price")
            extras["redeem_tx"] = redeem_tx

            self._record(slug, direction, confidence, won, pnl, **extras)
            badge = "WIN " if won else "LOSS"
            print(f"  [BOT {_fmt_ts()}] {slug}: {badge} pnl=${pnl:+.2f} "
                  f"(up_px={resolution['up_price']:.2f} down_px={resolution['down_price']:.2f})")

            self._print_summary()

        except PredictFunError as e:
            print(f"  [BOT {_fmt_ts()}] predict.fun error: {e}")
            self._record(slug, direction, confidence, None, 0.0,
                         ptb=ptb, live_price=live_price, drift_pct=drift_pct,
                         final_up=final_up, signals=signals)
        except Exception as e:
            print(f"  [BOT {_fmt_ts()}] trade error: {type(e).__name__}: {e}")
            self._record(slug, direction, confidence, None, 0.0,
                         ptb=ptb, live_price=live_price, drift_pct=drift_pct,
                         final_up=final_up, signals=signals)
        finally:
            with self._lock:
                self._active = max(0, self._active - 1)

    def _execute_arb(self, *, slug, end_ts, condition_id,
                     up_token, down_token, ask_up, ask_down, arb_edge):
        """Buy both sides when their asks sum to < $1. Guaranteed arb profit.

        Sizing: split the stake proportionally so we end up with roughly equal
        share counts on both sides. Guaranteed payout = share count (one side
        wins $1, the other pays $0 — we redeem the winner at resolution).
        """
        stake = self.cfg.stake_usdc
        sum_asks = ask_up + ask_down
        usdc_up = stake * ask_up / sum_asks
        usdc_down = stake * ask_down / sum_asks
        target_shares = stake / sum_asks
        locked_pnl = target_shares - stake

        print(f"  [BOT {_fmt_ts()}] ARB: ask_up=${ask_up:.3f} ask_down=${ask_down:.3f} "
              f"sum=${sum_asks:.3f} edge={arb_edge:+.3f}")
        print(f"  [BOT {_fmt_ts()}] ARB buy: UP ${usdc_up:.2f} + DOWN ${usdc_down:.2f} "
              f"→ ~{target_shares:.2f} guaranteed shares (locked ~${locked_pnl:+.2f})")

        resp_up = self.client.buy_market(up_token, usdc_up)
        if isinstance(resp_up, dict) and "skipped" in resp_up:
            print(f"  [BOT {_fmt_ts()}] ARB abort: UP leg {resp_up['skipped']}")
            return
        fill_up = _parse_fill(resp_up, usdc_up)
        print(f"  [BOT {_fmt_ts()}] ARB UP raw: {resp_up}")

        resp_down = self.client.buy_market(down_token, usdc_down)
        if isinstance(resp_down, dict) and "skipped" in resp_down:
            print(f"  [BOT {_fmt_ts()}] ARB PARTIAL: UP filled, DOWN {resp_down['skipped']} "
                  f"— now UP-directional at fill")
            if fill_up:
                s, p = fill_up
                self._record(slug, "UP", 0.0, None, 0.0)
                print(f"  [BOT {_fmt_ts()}] ARB leaked: {s:.2f} UP shares @ ~${p:.3f}, no hedge")
            return
        fill_down = _parse_fill(resp_down, usdc_down)
        print(f"  [BOT {_fmt_ts()}] ARB DOWN raw: {resp_down}")

        shares_up = fill_up[0] if fill_up else 0.0
        shares_down = fill_down[0] if fill_down else 0.0
        guaranteed = min(shares_up, shares_down)
        total_cost = usdc_up + usdc_down
        realized_pnl = guaranteed - total_cost

        print(f"  [BOT {_fmt_ts()}] ARB locked: UP={shares_up:.2f} DOWN={shares_down:.2f} "
              f"guaranteed=${guaranteed:.2f} cost=${total_cost:.2f} pnl=${realized_pnl:+.2f}")

        resolution = self.client.wait_for_resolution(slug, end_ts + 600)
        if resolution is None:
            print(f"  [BOT {_fmt_ts()}] ARB resolution timeout — pnl still locked")

        self._record(slug, "ARB", 0.0, True, realized_pnl)

        if condition_id:
            tx = self.client.redeem_position(condition_id)
            if tx:
                print(f"  [BOT {_fmt_ts()}] ARB redeemed -> 0x{tx.lstrip('0x')}")
            else:
                print(f"  [BOT {_fmt_ts()}] ARB redeem failed")

        self._print_summary()

    def _monitor_cash_out(self, *, token_id, shares, fill_px, stake, end_ts):
        """Wait cash_out_delay_sec, then peek at top bid. If bid has dropped
        below threshold, dump the position and return the realized PnL.

        Threshold = max(floor, fill_px - drop). If we bought near the floor
        already (fill_px <= floor+drop), effectively no cash-out trigger.
        Returns None if we held the position through to resolution.
        """
        target = time.time() + self.cfg.cash_out_delay_sec
        if end_ts - target < 30:
            return None

        time.sleep(max(0.0, target - time.time()))

        bid = self.client.get_top_bid(token_id)
        threshold = max(self.cfg.cash_out_floor, fill_px - self.cfg.cash_out_drop)

        if bid is None:
            print(f"  [BOT {_fmt_ts()}] cash-out check: bid unavailable — holding")
            return None

        if bid > threshold:
            print(f"  [BOT {_fmt_ts()}] cash-out check: bid=${bid:.3f} > "
                  f"threshold=${threshold:.3f} — holding")
            return None

        print(f"  [BOT {_fmt_ts()}] CASH-OUT trigger: bid=${bid:.3f} ≤ "
              f"threshold=${threshold:.3f} (fill=${fill_px:.3f})")
        sell_resp = self.client.sell_market(token_id, shares)
        if isinstance(sell_resp, dict) and "skipped" in sell_resp:
            print(f"  [BOT {_fmt_ts()}] cash-out SELL skipped: {sell_resp['skipped']} — holding")
            return None
        print(f"  [BOT {_fmt_ts()}] cash-out raw: {sell_resp}")
        sell_fill = _parse_sell_fill(sell_resp, shares)
        if not sell_fill:
            print(f"  [BOT {_fmt_ts()}] cash-out fill parse failed — holding")
            return None

        usdc_received, shares_sold, sell_px = sell_fill
        pnl = usdc_received - stake
        won = pnl > 0
        return {
            "won": won, "pnl": pnl,
            "shares_sold": shares_sold, "sell_px": sell_px,
            "usdc_received": usdc_received,
        }

    def _llm_decide(self, *, window, direction, confidence, final_up, ptb, live_price,
                    drift_pct, signals, top_ask_up, top_ask_down) -> str | None:
        recent = [
            {"direction": t["direction"], "conf": round(t["confidence"], 1),
             "won": t["won"], "pnl": round(t["pnl"], 2)}
            for t in self._trades[-5:]
        ]
        features = {
            "window": window.get("window") or window.get("slug"),
            "predicted_direction": direction,
            "predicted_confidence_pct": round(confidence, 2),
            "model_prob_up": round(final_up, 4) if final_up is not None else None,
            "drift_pct": round(drift_pct, 4) if drift_pct is not None else None,
            "ptb": ptb,
            "live_price": live_price,
            "signals": signals or {},
            "top_ask_up": top_ask_up,
            "top_ask_down": top_ask_down,
            "recent_trades": recent,
        }
        try:
            review = llm_reviewer.review_trade(
                features,
                model=self.cfg.llm_model,
                api_key=self.cfg.anthropic_api_key,
            )
        except Exception as e:
            print(f"  [LLM {_fmt_ts()}] error: {type(e).__name__}: {e} — falling back to SKIP")
            return None

        action = review["action"]
        llm_conf = review["confidence"]
        reason = review["reason"]
        print(f"  [LLM {_fmt_ts()}] action={action} conf={llm_conf} reason={reason!r}")

        if action == "SKIP":
            return None
        if llm_conf < self.cfg.llm_min_conf:
            print(f"  [LLM {_fmt_ts()}] SKIP (low llm_conf): {llm_conf} < {self.cfg.llm_min_conf:.0f}")
            return None

        final = "UP" if action == "BUY_UP" else "DOWN"

        if final_up is not None:
            if final == "UP" and top_ask_up is not None:
                edge = final_up - top_ask_up
            elif final == "DOWN" and top_ask_down is not None:
                edge = (1.0 - final_up) - top_ask_down
            else:
                edge = None
            if edge is not None and edge < self.cfg.llm_min_edge:
                print(f"  [LLM {_fmt_ts()}] OVERRIDE SKIP: {final} edge={edge:+.3f} "
                      f"< min={self.cfg.llm_min_edge:+.3f}")
                return None

        if final != direction:
            print(f"  [LLM {_fmt_ts()}] FLIP: predictor={direction} -> llm={final}")
        return final

    def _record_skip(self, *, slug, end_ts, direction, confidence, reason, details,
                     ptb=None, live_price=None, drift_pct=None, final_up=None,
                     top_ask_up=None, top_ask_down=None, signals=None):
        """Log a skipped prediction with its eventual real-world outcome.

        Spawns a daemon thread that waits for the market to settle, computes
        what the bot *would* have won/lost, and appends to skip_history.jsonl.
        Skips that share a window with an active trade are logged the same way
        — analysis later will tell us whether each skip rule earned its keep.
        """
        threading.Thread(
            target=self._resolve_skip_and_log,
            kwargs=dict(
                slug=slug, end_ts=end_ts, direction=direction, confidence=confidence,
                reason=reason, details=details,
                ptb=ptb, live_price=live_price, drift_pct=drift_pct, final_up=final_up,
                top_ask_up=top_ask_up, top_ask_down=top_ask_down, signals=signals,
            ),
            daemon=True,
        ).start()

    def _resolve_skip_and_log(self, *, slug, end_ts, direction, confidence, reason,
                              details, ptb, live_price, drift_pct, final_up,
                              top_ask_up, top_ask_down, signals=None):
        try:
            # Fetch book snapshot if caller didn't have one (early-skip cases).
            if top_ask_up is None or top_ask_down is None:
                try:
                    market = self.client.resolve_market(slug)
                    if top_ask_up is None:
                        top_ask_up = self.client.get_top_ask(market["up_token"])
                    if top_ask_down is None:
                        top_ask_down = self.client.get_top_ask(market["down_token"])
                except Exception:
                    pass

            deadline = (end_ts + 600) if end_ts else (int(time.time()) + 1200)
            resolution = self.client.wait_for_resolution(slug, deadline)
            if resolution is None:
                return  # don't write incomplete entries — no outcome means no signal

            up_won = resolution["up_won"]
            would_have_won = (
                (direction == "UP" and up_won) or
                (direction == "DOWN" and not up_won)
            )
            our_ask = top_ask_up if direction == "UP" else top_ask_down
            stake = self.cfg.up_stake_usdc if direction == "UP" else self.cfg.stake_usdc
            if our_ask and 0 < our_ask < 1:
                shares = stake / our_ask
                would_have_pnl = (shares - stake) if would_have_won else -stake
            else:
                would_have_pnl = None

            sig = _flatten_signals(signals) or {}
            market_mid = None
            if top_ask_up is not None and top_ask_down is not None:
                market_mid = round((top_ask_up + (1.0 - top_ask_down)) / 2.0, 4)
            entry = {
                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                "slug": slug,
                "direction": direction,
                "confidence": confidence,
                "skip_reason": reason,
                "skip_details": details,
                # counterfactual outcome (would_have_*)
                "would_have_won": would_have_won,
                "would_have_pnl": would_have_pnl,
                "up_price": resolution["up_price"],
                "down_price": resolution["down_price"],
                # sizing (would-be)
                "stake_usdc": stake,
                "actual_filled_usdc": None,
                "shares": None,
                "entry_price": (top_ask_up if direction == "UP" else top_ask_down),
                # book snapshot
                "top_ask_up": top_ask_up,
                "top_ask_down": top_ask_down,
                "market_mid": market_mid,
                # price / drift
                "ptb": ptb,
                "live_price": live_price,
                "ptb_distance_pct": drift_pct,
                "btc_drift_pct": drift_pct,
                # signal components
                "lstm_prob": sig.get("lstm_up_prob"),
                "orderbook_prob": sig.get("orderbook_up_prob"),
                "ptb_prob": sig.get("ptb_up_prob"),
                "crowd_prob": sig.get("polymarket_up_prob"),
                "final_blended_prob": final_up,
                "signals": sig or None,
            }
            with open(SKIP_LOG_PATH, "a") as f:
                f.write(json.dumps(entry) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            print(f"  [BOT {_fmt_ts()}] skip log error: {type(e).__name__}: {e}")

    def _record(self, slug, direction, confidence, won, pnl, *,
                ptb=None, live_price=None, drift_pct=None, final_up=None,
                signals=None, top_ask_up=None, top_ask_down=None,
                top_bid_up=None, top_bid_down=None,
                shares=None, fill_px=None, stake=None, actual_filled_usdc=None,
                token_id=None, market_id=None, condition_id=None,
                order_id=None, order_hash=None,
                resolution_up_price=None, resolution_down_price=None,
                redeem_tx=None, cash_out=None, network=None):
        sig = _flatten_signals(signals) or {}
        market_mid = None
        if top_ask_up is not None and top_ask_down is not None:
            market_mid = round((top_ask_up + (1.0 - top_ask_down)) / 2.0, 4)
        entry = {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "slug": slug,
            "direction": direction,
            "confidence": confidence,
            "won": won,
            "pnl": pnl,
            # venue
            "network": network,
            "market_id": market_id,
            "condition_id": condition_id,
            "token_id": token_id,
            "order_id": order_id,
            "order_hash": order_hash,
            # sizing / fill
            "stake_usdc": stake,
            "actual_filled_usdc": actual_filled_usdc,
            "shares": shares,
            "entry_price": fill_px,
            # book snapshot at decision time
            "top_ask_up": top_ask_up,
            "top_ask_down": top_ask_down,
            "top_bid_up": top_bid_up,
            "top_bid_down": top_bid_down,
            "market_mid": market_mid,
            # price / drift
            "ptb": ptb,
            "live_price": live_price,
            "ptb_distance_pct": drift_pct,
            "btc_drift_pct": drift_pct,
            # signal components (top-level for jq-friendly queries)
            "lstm_prob": sig.get("lstm_up_prob"),
            "orderbook_prob": sig.get("orderbook_up_prob"),
            "ptb_prob": sig.get("ptb_up_prob"),
            "crowd_prob": sig.get("polymarket_up_prob"),
            "final_blended_prob": final_up,
            # raw signals dict (with weights) preserved for analysis
            "signals": sig or None,
            # settlement
            "resolution_up_price": resolution_up_price,
            "resolution_down_price": resolution_down_price,
            "redeem_tx": redeem_tx,
            "cash_out": cash_out,
        }
        self._trades.append(entry)
        if won is True:
            self._wins += 1
            self._pnl += pnl
            self._session_pnl += pnl
            self._daily_pnl += pnl
        elif won is False:
            self._losses += 1
            self._pnl += pnl
            self._session_pnl += pnl
            self._daily_pnl += pnl
        try:
            with open(TRADE_LOG_PATH, "a") as f:
                f.write(json.dumps(entry) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            print(f"  [BOT {_fmt_ts()}] trade log write failed: {e}")

    def _print_summary(self):
        total = self._wins + self._losses
        acc = (self._wins / total * 100) if total else 0.0
        print(f"  [BOT] RUNNING: {self._wins}W/{self._losses}L "
              f"({acc:.1f}%) pnl=${self._pnl:+.2f}")
