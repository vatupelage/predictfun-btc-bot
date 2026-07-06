"""Redeem resolved Predict.fun positions held on the EOA directly to USDT.

Shares from EOA-mode trading land on the raw signer address. The Predict.fun
web UI may only show Predict-Account (smart-wallet) positions, so any positions
on the EOA must be redeemed on-chain. The SDK's redeem_positions handles both
standard and NegRisk markets.

Usage:
    python -m live_trader.redeem <slug>

Safe to re-run: redeeming an already-redeemed position reverts harmlessly and
this script swallows the revert.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live_trader.config import load_config  # noqa: E402
from live_trader.predictfun import PredictFunClient, PredictFunError  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print("usage: python -m live_trader.redeem <slug>")
        sys.exit(1)
    slug = sys.argv[1]

    dotenv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    cfg = load_config(dotenv_path=dotenv)
    client = PredictFunClient(cfg)

    try:
        market = client.resolve_market(slug)
    except PredictFunError as e:
        print(f"resolve failed: {e}")
        sys.exit(1)
    condition_id = market["condition_id"]
    print(f"Slug:        {slug}")
    print(f"conditionId: {condition_id}")
    print(f"end_ts:      {market['end_ts']}  ({market['end_date_iso']})")
    if not market["closed"]:
        # Check if resolution actually happened
        res = client.fetch_resolution(slug)
        if res is None:
            print(f"Market not yet closed: {slug}")
            sys.exit(1)
        print(f"Resolution:  up_won={res['up_won']} up_px={res['up_price']:.3f} "
              f"down_px={res['down_price']:.3f}")

    tx = client.redeem_position(
        condition_id,
        is_neg_risk=market["is_neg_risk"],
        is_yield_bearing=market["is_yield_bearing"],
    )
    if tx:
        print(f"  tx: {tx}")
    else:
        print("  no redeem tx — either already redeemed or no winning shares")

    # Show USDT balance after
    usdt_bal = client._builder.balance_of("USDT")
    print(f"  USDT balance: {usdt_bal / 1e18:.6f}")


if __name__ == "__main__":
    main()
