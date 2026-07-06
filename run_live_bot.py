#!/usr/bin/env python3
"""Entrypoint: run the v4 predictor with a live Predict.fun HIGH-same bot.

Usage:
    python3 -u run_live_bot.py

Env (via .env or shell):
    PREDICT_NETWORK          "mainnet" or "testnet" (default mainnet)
    PREDICT_API_KEY          x-api-key from predict.fun account settings (mainnet only)
    PREDICT_PRIVATE_KEY      EOA private key used for order signing
    PREDICT_FUNDER_ADDRESS   Wallet address that holds USDT / receives shares
    PREDICT_RPC_URL          Optional BSC RPC override
    BOT_STAKE_USDC           Notional USDT per trade (default 1.0)
    BOT_HIGH_CONF            HIGH confidence threshold, in % (default 7.0)
    BOT_DRY_RUN              "true" to skip real order submission
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import run_baseline  # noqa: E402
from live_trader.config import load_config  # noqa: E402
from live_trader.predictfun import PredictFunClient  # noqa: E402
from live_trader.bot import HighSameBot  # noqa: E402


def main():
    dotenv = os.path.join(HERE, ".env")
    cfg = load_config(dotenv_path=dotenv)

    print("=" * 70)
    print("LIVE BOT — HIGH-same on Predict.fun BTC 5m up/down")
    print("=" * 70)
    print(f"  Network:         {cfg.network}")
    print(f"  API base:        {cfg.api_base}")
    print(f"  RPC:             {cfg.rpc_url}")
    print(f"  Funder:          {cfg.funder_address}")
    print(f"  Stake DOWN:      ${cfg.stake_usdc:.2f} USDT")
    print(f"  Stake UP:        ${cfg.up_stake_usdc:.2f} USDT (asymmetric)")
    cap = f"{cfg.max_conf_threshold:.1f}%" if cfg.max_conf_threshold > 0 else "off"
    print(f"  Conf band:       {cfg.high_conf_threshold:.1f}% to {cap}")
    print(f"  Max concurrent:  {cfg.max_concurrent_trades} trade(s)")
    up_cap = f"{cfg.up_max_ask:.2f}" if cfg.up_max_ask > 0 else "off"
    print(f"  UP ask range:    [{cfg.up_min_ask:.2f}, {up_cap}] (override >cap if PTB+drift strong)")
    print(f"  UP gates:        ptb_support={cfg.require_ptb_support_up} "
          f"drift_positive={cfg.require_drift_positive_up}")
    print(f"  Crowd-indec:     {'on' if cfg.up_filter_crowd_indecision else 'off'} "
          f"(both dirs, ask<=0.50)")
    print(f"  Expensive fill:  ask>{cfg.expensive_fill_threshold:.2f} "
          f"(override: PTB>={cfg.strong_ptb_up_prob:.2f} & |drift|>={cfg.strong_drift_pct:.2f}%)")
    print(f"  Dry run:         {cfg.dry_run}")
    print("=" * 70)

    client = PredictFunClient(cfg)
    bot = HighSameBot(cfg, client)

    run_baseline.TRADE_HOOK = bot.on_prediction
    run_baseline.main()


if __name__ == "__main__":
    main()
