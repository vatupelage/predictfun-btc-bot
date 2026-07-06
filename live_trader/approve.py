"""One-shot ERC20 + CTF approvals for Predict.fun trading.

Approves USDT spending for the CTF Exchange + NegRisk CTF Exchange, and sets
ConditionalTokens setApprovalForAll so SELL/redeem works later. Idempotent —
re-running on an already-approved wallet is a no-op (the SDK skips if the
allowance is already MAX).

Run once per EOA after funding the wallet with BNB (gas) and USDT (collateral).

Usage:
    python -m live_trader.approve
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live_trader.config import load_config  # noqa: E402
from live_trader.predictfun import PredictFunClient  # noqa: E402


def main():
    dotenv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    cfg = load_config(dotenv_path=dotenv)
    client = PredictFunClient(cfg)
    builder = client._builder
    w3 = client._w3
    signer = client._signer

    print(f"Signer: {signer.address}")
    bnb_balance = w3.from_wei(w3.eth.get_balance(signer.address), "ether")
    print(f"BNB:    {bnb_balance}")
    if bnb_balance < 0.001:
        print("WARNING: BNB balance is low — approvals will fail without gas.")

    print(f"Network:    {cfg.network}")
    print(f"USDT addr:  {client._addresses.USDT}")

    # set_approvals handles: USDT allowance to CTFExchange + NegRiskCTFExchange,
    # and ConditionalTokens setApprovalForAll for both. Idempotent.
    print("Setting all approvals (standard + neg-risk)…")
    result = builder.set_approvals(is_yield_bearing=False)

    if result.success:
        print("All approvals set successfully.")
    else:
        print("Some approvals failed:")
        for tx in result.transactions:
            if not tx.success:
                print(f"  FAILED: {tx.cause}")


if __name__ == "__main__":
    main()
