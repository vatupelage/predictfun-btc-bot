"""Runtime config for the live Predict.fun bot.

Secrets are loaded from environment variables (or a .env file sitting next to
run_live_bot.py). Nothing is hardcoded — rotate any key that ever hits disk in
plaintext elsewhere.
"""

import os
from dataclasses import dataclass


@dataclass
class BotConfig:
    # Predict.fun venue
    network: str            # "mainnet" or "testnet"
    api_base: str           # https://api.predict.fun or testnet
    api_key: str            # x-api-key (empty on testnet)
    private_key: str        # EOA private key for signing
    funder_address: str     # signer EOA address (shares land here)
    rpc_url: str            # BSC RPC endpoint
    # Strategy knobs (unchanged from Polymarket bot — venue-agnostic)
    stake_usdc: float
    high_conf_threshold: float
    max_conf_threshold: float
    strict_conf_threshold: float
    min_drift_pct: float
    extreme_price_low: float
    extreme_price_high: float
    max_market_disagreement: float
    max_slippage_bps: int
    dry_run: bool
    use_llm: bool
    llm_model: str
    llm_min_conf: float
    llm_min_edge: float
    anthropic_api_key: str | None
    enable_arb: bool
    arb_min_edge: float
    enable_cash_out: bool
    cash_out_delay_sec: int
    cash_out_drop: float
    cash_out_floor: float
    direction_filter: str
    daily_profit_target: float
    hard_stop_loss: float
    max_concurrent_trades: int
    up_max_ask: float
    up_filter_crowd_indecision: bool
    up_stake_usdc: float
    up_min_ask: float
    expensive_fill_threshold: float
    strong_ptb_up_prob: float
    strong_drift_pct: float
    require_ptb_support_up: bool
    require_drift_positive_up: bool
    noise_drift_pct: float
    noise_conf_floor: float
    mid_price_cap: float
    mid_price_conf_floor: float
    contra_book_max_conf: float


_MAINNET_API = "https://api.predict.fun"
_TESTNET_API = "https://api-testnet.predict.fun"
_MAINNET_RPC = "https://bsc-dataseed.bnbchain.org/"
_TESTNET_RPC = "https://bsc-testnet-dataseed.bnbchain.org/"


def _load_dotenv(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            os.environ.setdefault(k, v)


def _require(key: str) -> str:
    val = os.environ.get(key)
    if not val:
        raise RuntimeError(f"Missing required env var: {key}")
    return val


def load_config(dotenv_path: str | None = None) -> BotConfig:
    if dotenv_path:
        _load_dotenv(dotenv_path)

    network = os.environ.get("PREDICT_NETWORK", "mainnet").lower()
    if network not in ("mainnet", "testnet"):
        raise RuntimeError(f"PREDICT_NETWORK must be 'mainnet' or 'testnet', got: {network}")
    api_base = _MAINNET_API if network == "mainnet" else _TESTNET_API
    rpc_url = os.environ.get(
        "PREDICT_RPC_URL",
        _MAINNET_RPC if network == "mainnet" else _TESTNET_RPC,
    )
    # API key is mandatory on mainnet, ignored on testnet
    api_key = os.environ.get("PREDICT_API_KEY", "")
    if network == "mainnet" and not api_key:
        raise RuntimeError("PREDICT_API_KEY required on mainnet (get from predict.fun account settings)")

    return BotConfig(
        network=network,
        api_base=api_base,
        api_key=api_key,
        private_key=_require("PREDICT_PRIVATE_KEY"),
        funder_address=_require("PREDICT_FUNDER_ADDRESS"),
        rpc_url=rpc_url,
        stake_usdc=float(os.environ.get("BOT_STAKE_USDC", "1.0")),
        high_conf_threshold=float(os.environ.get("BOT_HIGH_CONF", "7.0")),
        max_conf_threshold=float(os.environ.get("BOT_MAX_CONF", "0")),
        strict_conf_threshold=float(os.environ.get("BOT_STRICT_CONF", "15.0")),
        min_drift_pct=float(os.environ.get("BOT_MIN_DRIFT_PCT", "0.05")),
        extreme_price_low=float(os.environ.get("BOT_EXTREME_PRICE_LOW", "0.15")),
        extreme_price_high=float(os.environ.get("BOT_EXTREME_PRICE_HIGH", "0.85")),
        max_market_disagreement=float(os.environ.get("BOT_MAX_DISAGREE", "0.20")),
        max_slippage_bps=int(os.environ.get("BOT_MAX_SLIPPAGE_BPS", "200")),
        dry_run=os.environ.get("BOT_DRY_RUN", "false").lower() in ("1", "true", "yes"),
        use_llm=os.environ.get("BOT_USE_LLM", "false").lower() in ("1", "true", "yes"),
        llm_model=os.environ.get("BOT_LLM_MODEL", "claude-haiku-4-5"),
        llm_min_conf=float(os.environ.get("BOT_LLM_MIN_CONF", "60")),
        llm_min_edge=float(os.environ.get("BOT_LLM_MIN_EDGE", "0.03")),
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"),
        enable_arb=os.environ.get("BOT_ENABLE_ARB", "true").lower() in ("1", "true", "yes"),
        arb_min_edge=float(os.environ.get("BOT_ARB_MIN_EDGE", "0.03")),
        enable_cash_out=os.environ.get("BOT_ENABLE_CASH_OUT", "true").lower() in ("1", "true", "yes"),
        cash_out_delay_sec=int(os.environ.get("BOT_CASH_OUT_DELAY_SEC", "120")),
        cash_out_drop=float(os.environ.get("BOT_CASH_OUT_DROP", "0.30")),
        cash_out_floor=float(os.environ.get("BOT_CASH_OUT_FLOOR", "0.10")),
        direction_filter=os.environ.get("BOT_DIRECTION_FILTER", "").strip().upper(),
        daily_profit_target=float(os.environ.get("BOT_DAILY_PROFIT_TARGET", "0")),
        hard_stop_loss=float(os.environ.get("BOT_HARD_STOP_LOSS", "0")),
        max_concurrent_trades=int(os.environ.get("BOT_MAX_CONCURRENT", "1")),
        up_max_ask=float(os.environ.get("BOT_UP_MAX_ASK", "0.75")),
        up_filter_crowd_indecision=os.environ.get("BOT_UP_FILTER_CROWD_INDECISION", "true").lower() in ("1", "true", "yes"),
        up_stake_usdc=float(os.environ.get("BOT_UP_STAKE_USDC", os.environ.get("BOT_STAKE_USDC", "1.0"))),
        up_min_ask=float(os.environ.get("BOT_UP_MIN_ASK", "0.50")),
        expensive_fill_threshold=float(os.environ.get("BOT_EXPENSIVE_FILL_THRESHOLD", "0.85")),
        strong_ptb_up_prob=float(os.environ.get("BOT_STRONG_PTB_UP_PROB", "0.60")),
        strong_drift_pct=float(os.environ.get("BOT_STRONG_DRIFT_PCT", "0.05")),
        require_ptb_support_up=os.environ.get("BOT_REQUIRE_PTB_SUPPORT_UP", "true").lower() in ("1", "true", "yes"),
        require_drift_positive_up=os.environ.get("BOT_REQUIRE_DRIFT_POSITIVE_UP", "true").lower() in ("1", "true", "yes"),
        noise_drift_pct=float(os.environ.get("BOT_NOISE_DRIFT_PCT", "0.0005")),
        noise_conf_floor=float(os.environ.get("BOT_NOISE_CONF_FLOOR", "10.0")),
        mid_price_cap=float(os.environ.get("BOT_MID_PRICE_CAP", "0.55")),
        mid_price_conf_floor=float(os.environ.get("BOT_MID_PRICE_CONF_FLOOR", "12.0")),
        contra_book_max_conf=float(os.environ.get("BOT_CONTRA_BOOK_MAX_CONF", "7.0")),
    )
