"""Thin wrapper around predict-sdk for the BTC up/down 5m bot.

Responsibilities:
  - Resolve Predict.fun slug -> (yes/no token IDs, conditionId, end_ts) via REST.
  - Submit a BUY market order at a given USDT notional.
  - Submit SELL for cash-out.
  - Read on-chain CTF token balance.
  - After settlement, redeem the winning side -> USDT on the EOA.

Predict.fun is on BNB Chain (BSC), collateral is USDT (18 decimals), and uses
the same Conditional Tokens Framework (CTF) as Polymarket. Order signing is
EIP-712 against the chain-specific CTF exchange contract. Strategy is MARKET
with slippage (no FOK in the SDK — slippage_bps is the closest equivalent).

The Predict.fun REST API is the source of truth for market metadata, orderbook,
and order intake. Settlement and redeem go on-chain via web3.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any

import requests
from eth_account import Account
from eth_account.messages import encode_defunct
from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

from predict_sdk import (
    ADDRESSES_BY_CHAIN_ID,
    Book,
    BuildOrderInput,
    ChainId,
    MarketHelperValueInput,
    MarketHelperInput,
    OrderBuilder,
    Side,
)


CONDITIONAL_TOKENS_ABI = [
    {
        "name": "balanceOf",
        "type": "function",
        "stateMutability": "view",
        "inputs": [
            {"name": "owner", "type": "address"},
            {"name": "id", "type": "uint256"},
        ],
        "outputs": [{"name": "", "type": "uint256"}],
    },
]


class PredictFunError(RuntimeError):
    pass


def _parse_iso8601(s: str) -> int:
    """ISO-8601 UTC string -> unix seconds. Accepts trailing Z."""
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return int(datetime.fromisoformat(s).astimezone(timezone.utc).timestamp())


def _book_from_orderbook_json(resp: dict[str, Any]) -> Book:
    """Convert /v1/markets/{id}/orderbook response into the SDK's Book type.

    The orderbook quotes prices for the YES outcome. asks/bids are
    [[price, qty], ...] floats. The SDK's Book carries DepthLevel tuples
    (price, qty). market_id and update_timestamp_ms are passed through.
    """
    def _to_levels(rows: list[list[Any]]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for row in rows or []:
            try:
                price = float(row[0])
                qty = float(row[1])
            except (TypeError, ValueError, IndexError):
                continue
            out.append((price, qty))
        return out

    data = resp.get("data") or {}
    return Book(
        market_id=int(data.get("marketId", 0)),
        update_timestamp_ms=int(data.get("updateTimestampMs", 0)),
        asks=_to_levels(data.get("asks") or []),
        bids=_to_levels(data.get("bids") or []),
    )


class PredictFunClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self._chain_id = ChainId.BNB_MAINNET if cfg.network == "mainnet" else ChainId.BNB_TESTNET
        self._addresses = ADDRESSES_BY_CHAIN_ID[self._chain_id]
        self._signer = Account.from_key(cfg.private_key)
        if self._signer.address.lower() != cfg.funder_address.lower():
            raise PredictFunError(
                f"PREDICT_PRIVATE_KEY derives {self._signer.address} but "
                f"PREDICT_FUNDER_ADDRESS is {cfg.funder_address}"
            )

        self._builder = OrderBuilder.make(self._chain_id, cfg.private_key)
        self._w3 = Web3(Web3.HTTPProvider(cfg.rpc_url))
        self._w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)

        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/json"})
        if cfg.api_key:
            self._session.headers["x-api-key"] = cfg.api_key
        self._jwt: str | None = None
        self._jwt_lock = threading.Lock()

        # Cache token_id -> (market_id, outcome_name, is_neg_risk, is_yield_bearing,
        # condition_id, fee_rate_bps, index_set). Populated by resolve_market.
        self._token_meta: dict[str, dict[str, Any]] = {}

        # Serialize on-chain writes (redeem, approvals) to avoid nonce races.
        self._tx_lock = threading.Lock()

    # ----- HTTP -----

    def _auth(self) -> None:
        """Fetch JWT via the sign-message flow. Idempotent under the lock."""
        with self._jwt_lock:
            if self._jwt:
                return
            msg_url = f"{self.cfg.api_base}/v1/auth/message"
            msg_resp = self._session.get(
                msg_url,
                params={"address": self._signer.address},
                timeout=8,
            )
            msg_resp.raise_for_status()
            message = (msg_resp.json().get("data") or {}).get("message")
            if not message:
                raise PredictFunError(f"auth/message returned no message: {msg_resp.text[:200]}")
            signed = self._signer.sign_message(encode_defunct(text=message))
            signature = signed.signature.hex()
            if not signature.startswith("0x"):
                signature = "0x" + signature

            auth_resp = self._session.post(
                f"{self.cfg.api_base}/v1/auth",
                json={
                    "signer": self._signer.address,
                    "message": message,
                    "signature": signature,
                },
                timeout=8,
            )
            auth_resp.raise_for_status()
            token = (auth_resp.json().get("data") or {}).get("token")
            if not token:
                raise PredictFunError(f"auth returned no token: {auth_resp.text[:200]}")
            self._jwt = token
            self._session.headers["Authorization"] = f"Bearer {token}"

    def _request(self, method: str, path: str, *, params=None, json_body=None,
                 authed: bool = False, timeout: int = 8) -> dict[str, Any]:
        url = f"{self.cfg.api_base}{path}"
        if authed and not self._jwt:
            self._auth()
        resp = self._session.request(method, url, params=params, json=json_body, timeout=timeout)
        if resp.status_code == 401 and authed:
            self._jwt = None  # force re-auth on next call
            self._auth()
            resp = self._session.request(method, url, params=params, json=json_body, timeout=timeout)
        if not resp.ok:
            raise PredictFunError(f"{method} {path} -> {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    # ----- Market metadata -----

    def resolve_market(self, slug: str) -> dict[str, Any]:
        """Resolve Predict.fun categorySlug -> {up_token, down_token, condition_id, ...}.

        For 5-min BTC up/down, one category contains exactly one binary market
        with two outcomes. Naming varies by product:
          - Crypto up/down markets use outcome names "Up" / "Down".
          - Event markets use "Yes" / "No".
        We accept either pairing. The orderbook endpoint quotes prices in the
        indexSet=1 outcome's basis regardless of name, so we track index_set
        on each token for later inversion.
        """
        resp = self._request("GET", f"/v1/categories/{slug}")
        data = resp.get("data")
        if not data or not data.get("markets"):
            raise PredictFunError(f"No category/market found for slug: {slug}")
        mkt = data["markets"][0]
        outcomes = mkt.get("outcomes") or []
        if len(outcomes) != 2:
            raise PredictFunError(f"Expected 2 outcomes, got {len(outcomes)}: {slug}")

        _UP_NAMES = {"up", "yes"}
        _DOWN_NAMES = {"down", "no"}
        up_outcome = next((o for o in outcomes if o.get("name", "").lower() in _UP_NAMES), None)
        down_outcome = next((o for o in outcomes if o.get("name", "").lower() in _DOWN_NAMES), None)
        if not up_outcome or not down_outcome:
            raise PredictFunError(
                f"Could not identify Up/Down (or Yes/No) outcomes in {slug}: {outcomes}"
            )

        end_ts = _parse_iso8601(data["endsAt"])
        is_neg_risk = bool(mkt.get("isNegRisk", False))
        is_yield_bearing = bool(mkt.get("isYieldBearing", False))
        fee_rate_bps = int(mkt.get("feeRateBps", 200))
        market_id = int(mkt["id"])
        condition_id = mkt["conditionId"]

        meta_common = {
            "market_id": market_id,
            "is_neg_risk": is_neg_risk,
            "is_yield_bearing": is_yield_bearing,
            "condition_id": condition_id,
            "fee_rate_bps": fee_rate_bps,
        }
        up_idx = int(up_outcome.get("indexSet", 1))
        down_idx = int(down_outcome.get("indexSet", 2))
        self._token_meta[str(up_outcome["onChainId"])] = {
            **meta_common,
            "outcome": up_outcome.get("name", "Up"),
            "index_set": up_idx,
            "is_book_base": (up_idx == 1),
        }
        self._token_meta[str(down_outcome["onChainId"])] = {
            **meta_common,
            "outcome": down_outcome.get("name", "Down"),
            "index_set": down_idx,
            "is_book_base": (down_idx == 1),
        }

        return {
            "up_token": str(up_outcome["onChainId"]),
            "down_token": str(down_outcome["onChainId"]),
            "closed": (mkt.get("tradingStatus") or "").upper() != "OPEN",
            "condition_id": condition_id,
            "question": mkt.get("question") or mkt.get("title") or slug,
            "end_date_iso": data["endsAt"],
            "end_ts": end_ts,
            "market_id": market_id,
            "is_neg_risk": is_neg_risk,
            "is_yield_bearing": is_yield_bearing,
            "fee_rate_bps": fee_rate_bps,
            "slug": slug,
            "up_index_set": up_idx,
            "down_index_set": down_idx,
            "up_best_ask": (up_outcome.get("bestAsk") or {}).get("price"),
            "up_best_bid": (up_outcome.get("bestBid") or {}).get("price"),
            "down_best_ask": (down_outcome.get("bestAsk") or {}).get("price"),
            "down_best_bid": (down_outcome.get("bestBid") or {}).get("price"),
        }

    def _get_orderbook(self, market_id: int) -> dict[str, Any]:
        return self._request("GET", f"/v1/markets/{market_id}/orderbook")

    def _meta(self, token_id: str) -> dict[str, Any]:
        meta = self._token_meta.get(str(token_id))
        if not meta:
            raise PredictFunError(
                f"token_id {token_id} unknown — call resolve_market first"
            )
        return meta

    # ----- Top-of-book -----

    def get_top_ask(self, token_id: str) -> float | None:
        """Lowest ask for `token_id`.

        The orderbook endpoint is quoted in the indexSet=1 outcome's basis. For
        the indexSet=2 side: ask_2 = 1.0 - top_bid_1.
        """
        try:
            meta = self._meta(token_id)
            ob = self._get_orderbook(meta["market_id"]).get("data") or {}
            if meta["is_book_base"]:
                asks = ob.get("asks") or []
                prices = [float(a[0]) for a in asks if a]
                return min(prices) if prices else None
            else:
                bids = ob.get("bids") or []
                prices = [float(b[0]) for b in bids if b]
                top_bid = max(prices) if prices else None
                return (1.0 - top_bid) if top_bid is not None else None
        except Exception:
            return None

    def get_top_bid(self, token_id: str) -> float | None:
        """Highest bid for `token_id`. For indexSet=2: bid_2 = 1.0 - top_ask_1."""
        try:
            meta = self._meta(token_id)
            ob = self._get_orderbook(meta["market_id"]).get("data") or {}
            if meta["is_book_base"]:
                bids = ob.get("bids") or []
                prices = [float(b[0]) for b in bids if b]
                return max(prices) if prices else None
            else:
                asks = ob.get("asks") or []
                prices = [float(a[0]) for a in asks if a]
                top_ask = min(prices) if prices else None
                return (1.0 - top_ask) if top_ask is not None else None
        except Exception:
            return None

    # ----- Orders -----

    def _book_for_side(self, token_id: str) -> Book:
        """Build an SDK Book oriented toward `token_id`.

        The SDK's market-order pricing helpers assume the book is quoted for the
        token being traded. The venue's orderbook is in indexSet=1 basis, so we
        invert for indexSet=2: bid_2 = 1 - ask_1, ask_2 = 1 - bid_1; quantities
        are the same shares since CTF outcome tokens share the same supply.
        """
        meta = self._meta(token_id)
        ob = self._get_orderbook(meta["market_id"]).get("data") or {}
        if meta["is_book_base"]:
            return _book_from_orderbook_json({"data": ob})

        # NO side: invert prices.
        def _invert(rows: list[list[Any]]) -> list[tuple[float, float]]:
            out: list[tuple[float, float]] = []
            for row in rows or []:
                try:
                    p = float(row[0])
                    q = float(row[1])
                except (TypeError, ValueError, IndexError):
                    continue
                out.append((round(1.0 - p, 6), q))
            return out

        return Book(
            market_id=int(ob.get("marketId", 0)),
            update_timestamp_ms=int(ob.get("updateTimestampMs", 0)),
            asks=_invert(ob.get("bids") or []),  # index-1 bids → index-2 asks
            bids=_invert(ob.get("asks") or []),  # index-1 asks → index-2 bids
        )

    def _build_and_sign(self, *, token_id: str, side: Side, amounts,
                        is_neg_risk: bool, is_yield_bearing: bool,
                        fee_rate_bps: int):
        order = self._builder.build_order(
            "MARKET",
            BuildOrderInput(
                side=side,
                token_id=str(token_id),
                maker_amount=str(amounts.maker_amount),
                taker_amount=str(amounts.taker_amount),
                fee_rate_bps=fee_rate_bps,
            ),
        )
        typed_data = self._builder.build_typed_data(
            order,
            is_neg_risk=is_neg_risk,
            is_yield_bearing=is_yield_bearing,
        )
        signed = self._builder.sign_typed_data_order(typed_data)
        return order, signed

    def _signed_order_to_payload(self, signed) -> dict[str, Any]:
        """Match ContractOrder schema. Most fields are strings, but `expiration`,
        `side`, and `signatureType` are integers per the API spec."""
        sig = signed.signature
        if isinstance(sig, bytes):
            sig = "0x" + sig.hex()
        elif isinstance(sig, str) and not sig.startswith("0x"):
            sig = "0x" + sig
        payload = {
            "salt": str(signed.salt),
            "maker": signed.maker,
            "signer": signed.signer,
            "taker": signed.taker,
            "tokenId": str(signed.token_id),
            "makerAmount": str(signed.maker_amount),
            "takerAmount": str(signed.taker_amount),
            "expiration": int(signed.expiration),
            "nonce": str(signed.nonce),
            "feeRateBps": str(signed.fee_rate_bps),
            "side": int(signed.side),
            "signatureType": int(signed.signature_type),
            "signature": sig,
        }
        if getattr(signed, "hash", None):
            payload["hash"] = signed.hash
        return payload

    def _post_order(self, *, signed, amounts, strategy: str = "MARKET") -> dict[str, Any]:
        """POST signed order to /v1/orders.

        Body shape (CreateOrderRequest):
            {"data": {"order": <ContractOrder>, "strategy": "MARKET"|"LIMIT",
                      "pricePerShare": str, ..."slippageBps": str,
                      "isMinAmountOut": bool}}
        """
        inner: dict[str, Any] = {
            "order": self._signed_order_to_payload(signed),
            "strategy": strategy,
            "pricePerShare": str(amounts.price_per_share),
        }
        if amounts.slippage_bps:
            inner["slippageBps"] = str(int(amounts.slippage_bps))
        if amounts.is_min_amount_out:
            inner["isMinAmountOut"] = True
        return self._request("POST", "/v1/orders", json_body={"data": inner}, authed=True)

    def buy_market(self, token_id: str, usdt_amount: float) -> dict[str, Any]:
        """Submit a MARKET BUY for `usdt_amount` USDT of `token_id`.

        Predict.fun uses MARKET-with-slippage in place of FOK. We size the
        slippage_bps from cfg.max_slippage_bps. Returns the raw API response
        on success, or {'skipped': reason} if we bail early.
        """
        if self.cfg.dry_run:
            return {"dry_run": True, "token_id": token_id, "amount": usdt_amount}

        try:
            meta = self._meta(token_id)
        except PredictFunError as e:
            return {"skipped": f"meta missing: {e}"}

        # USDT is 18-decimal on BSC. Convert via float -> wei using the SDK's
        # decimal-safe helper to avoid IEEE-754 drift on small notionals.
        from predict_sdk._internal.utils import float_to_wei
        value_wei = float_to_wei(usdt_amount, 10**18)

        try:
            book = self._book_for_side(token_id)
        except Exception as e:
            return {"skipped": f"book query failed: {e}"}
        if not book.asks:
            return {"skipped": "empty ask side"}

        try:
            amounts = self._builder.get_market_order_amounts(
                MarketHelperValueInput(
                    side=Side.BUY,
                    value_wei=value_wei,
                    slippage_bps=self.cfg.max_slippage_bps,
                    is_min_amount_out=True,
                ),
                book,
            )
        except Exception as e:
            return {"skipped": f"amount calc failed: {type(e).__name__}: {e}"}

        try:
            _order, signed = self._build_and_sign(
                token_id=token_id,
                side=Side.BUY,
                amounts=amounts,
                is_neg_risk=meta["is_neg_risk"],
                is_yield_bearing=meta["is_yield_bearing"],
                fee_rate_bps=meta["fee_rate_bps"],
            )
        except Exception as e:
            return {"skipped": f"sign failed: {type(e).__name__}: {e}"}

        try:
            resp = self._post_order(signed=signed, amounts=amounts, strategy="MARKET")
        except PredictFunError as e:
            msg = str(e).lower()
            if "insufficient" in msg or "no liquidity" in msg or "fully filled or killed" in msg:
                return {"skipped": f"venue rejected: {e}"}
            raise

        # /v1/orders returns {"data": {"orderId", "orderHash", "code"}}.
        # USDT + CTF shares are both 18-decimal on BSC. bot._parse_fill expects
        # display units (its <1e5 branch). Convert from wei before returning.
        # BUY: maker=USDT spent (intent), taker=min shares out (after slippage).
        display_usdt = float(amounts.maker_amount) / 1e18
        display_shares = float(amounts.taker_amount) / 1e18
        data = resp.get("data") if isinstance(resp, dict) else None
        out: dict[str, Any] = dict(data) if isinstance(data, dict) else {}
        out["makingAmount"] = display_usdt
        out["takingAmount"] = display_shares
        out.setdefault("raw", resp)
        return out

    def sell_market(self, token_id: str, shares: float) -> dict[str, Any]:
        if self.cfg.dry_run:
            return {"dry_run": True, "token_id": token_id, "shares": shares}

        try:
            meta = self._meta(token_id)
        except PredictFunError as e:
            return {"skipped": f"meta missing: {e}"}

        actual = self.get_conditional_balance(token_id)
        if actual is not None:
            shares = min(shares, actual * 0.99)
        if shares <= 0.01:
            return {"skipped": f"balance too low to sell (have {actual})"}

        from predict_sdk._internal.utils import float_to_wei
        quantity_wei = float_to_wei(shares, 10**18)

        try:
            book = self._book_for_side(token_id)
        except Exception as e:
            return {"skipped": f"book query failed: {e}"}
        if not book.bids:
            return {"skipped": "empty bid side"}

        try:
            amounts = self._builder.get_market_order_amounts(
                MarketHelperInput(
                    side=Side.SELL,
                    quantity_wei=quantity_wei,
                    slippage_bps=self.cfg.max_slippage_bps,
                    is_min_amount_out=True,
                ),
                book,
            )
        except Exception as e:
            return {"skipped": f"amount calc failed: {type(e).__name__}: {e}"}

        try:
            _order, signed = self._build_and_sign(
                token_id=token_id,
                side=Side.SELL,
                amounts=amounts,
                is_neg_risk=meta["is_neg_risk"],
                is_yield_bearing=meta["is_yield_bearing"],
                fee_rate_bps=meta["fee_rate_bps"],
            )
        except Exception as e:
            return {"skipped": f"sign failed: {type(e).__name__}: {e}"}

        try:
            resp = self._post_order(signed=signed, amounts=amounts, strategy="MARKET")
        except PredictFunError as e:
            msg = str(e).lower()
            if "insufficient" in msg or "no liquidity" in msg or "fully filled or killed" in msg:
                return {"skipped": f"venue rejected: {e}"}
            raise

        # SELL: maker=shares offered, taker=USDT received. Convert wei → display.
        display_shares = float(amounts.maker_amount) / 1e18
        display_usdt = float(amounts.taker_amount) / 1e18
        data = resp.get("data") if isinstance(resp, dict) else None
        out: dict[str, Any] = data if isinstance(data, dict) else {}
        out["makingAmount"] = display_shares
        out["takingAmount"] = display_usdt
        out.setdefault("raw", resp)
        return out

    # ----- On-chain balance -----

    def get_conditional_balance(self, token_id: str) -> float | None:
        """ERC-1155 share balance for a CTF outcome token (held by the EOA)."""
        try:
            meta = self._meta(token_id)
            if meta["is_yield_bearing"]:
                ct_addr = (self._addresses.YIELD_BEARING_NEG_RISK_CONDITIONAL_TOKENS
                           if meta["is_neg_risk"]
                           else self._addresses.YIELD_BEARING_CONDITIONAL_TOKENS)
            else:
                ct_addr = (self._addresses.NEG_RISK_CONDITIONAL_TOKENS
                           if meta["is_neg_risk"]
                           else self._addresses.CONDITIONAL_TOKENS)
            ct = self._w3.eth.contract(
                address=Web3.to_checksum_address(ct_addr),
                abi=CONDITIONAL_TOKENS_ABI,
            )
            raw = ct.functions.balanceOf(
                Web3.to_checksum_address(self._signer.address),
                int(token_id),
            ).call()
            return raw / 1e18  # USDT/CTF shares both 18-decimal on BSC
        except Exception:
            return None

    # ----- Resolution -----

    def fetch_resolution(self, slug: str) -> dict[str, Any] | None:
        """After window close, return {'up_won', 'up_price', 'down_price'}.

        Predict.fun reports settlement on the market's `resolution` field, with
        prices on outcomes' `bestAsk`/payouts. We treat tradingStatus != OPEN
        with non-null resolution as settled, and read payouts from `resolution`.
        """
        try:
            resp = self._request("GET", f"/v1/categories/{slug}")
            data = resp.get("data") or {}
            mkt = (data.get("markets") or [{}])[0]
            res = mkt.get("resolution")
            status = (mkt.get("tradingStatus") or "").upper()
            if not res and status == "OPEN":
                return None
            # `resolution` shape varies; check common payout-shaped fields.
            if isinstance(res, dict):
                payouts = res.get("payouts") or res.get("indexSetPayouts")
                if isinstance(payouts, list) and len(payouts) >= 2:
                    up_price = float(payouts[0])
                    down_price = float(payouts[1])
                else:
                    # Fallback: winning outcome name.
                    winner = (res.get("winningOutcome") or res.get("winner") or "").lower()
                    up_price = 1.0 if winner == "yes" else 0.0
                    down_price = 1.0 - up_price
            else:
                # Try reading the final ask/bid as a settlement proxy.
                outcomes = mkt.get("outcomes") or []
                up_o = next((o for o in outcomes if o.get("name", "").lower() == "yes"), {})
                up_price = float(((up_o.get("bestAsk") or {}).get("price")
                                  or (up_o.get("bestBid") or {}).get("price") or 0))
                down_price = 1.0 - up_price
            return {
                "up_won": up_price >= 0.99,
                "up_price": up_price,
                "down_price": down_price,
            }
        except Exception:
            return None

    def wait_for_resolution(self, slug: str, deadline_ts: int,
                            poll_sec: int = 5) -> dict[str, Any] | None:
        while int(time.time()) < deadline_ts:
            res = self.fetch_resolution(slug)
            if res:
                return res
            time.sleep(poll_sec)
        return self.fetch_resolution(slug)

    # ----- Redeem -----

    def redeem_position(self, condition_id: str, *,
                        index_set: int | None = None,
                        is_neg_risk: bool | None = None,
                        is_yield_bearing: bool | None = None,
                        amount_wei: int | None = None) -> str | None:
        """Claim winning CTF shares -> USDT on the EOA.

        index_set: which CTF index to redeem (1=Yes/UP, 2=No/DOWN). If not
        provided, we redeem both — the loser pays 0, the winner pays out.
        is_neg_risk/is_yield_bearing: forwarded to the SDK. If omitted, we look
        up from token_meta (any token under this condition will do).
        """
        if self.cfg.dry_run:
            return None

        # Resolve market type if not given.
        if is_neg_risk is None or is_yield_bearing is None:
            meta = None
            for m in self._token_meta.values():
                if m.get("condition_id") == condition_id:
                    meta = m
                    break
            if meta is None:
                # Default to standard market — most accurate guess for 5m BTC.
                is_neg_risk = is_neg_risk if is_neg_risk is not None else False
                is_yield_bearing = is_yield_bearing if is_yield_bearing is not None else False
            else:
                if is_neg_risk is None:
                    is_neg_risk = meta["is_neg_risk"]
                if is_yield_bearing is None:
                    is_yield_bearing = meta["is_yield_bearing"]

        with self._tx_lock:
            tx_hashes: list[str] = []
            sets_to_try = [index_set] if index_set is not None else [1, 2]
            for idx in sets_to_try:
                try:
                    kwargs: dict[str, Any] = {
                        "condition_id": condition_id,
                        "index_set": idx,
                        "is_neg_risk": is_neg_risk,
                        "is_yield_bearing": is_yield_bearing,
                    }
                    if is_neg_risk:
                        # NegRisk requires an explicit redeem amount; default to
                        # the on-chain CTF balance for the winning index_set.
                        kwargs["amount"] = amount_wei or self._lookup_redeem_amount(
                            condition_id, idx,
                        )
                    result = self._builder.redeem_positions(**kwargs)
                    if result.success and result.receipt is not None:
                        raw_hash = result.receipt.get("transactionHash")
                        if raw_hash:
                            h = raw_hash.hex() if hasattr(raw_hash, "hex") else str(raw_hash)
                            tx_hashes.append(h if h.startswith("0x") else "0x" + h)
                except Exception:
                    # Redeeming the losing side reverts; that's fine, swallow it.
                    continue
            return tx_hashes[0] if tx_hashes else None

    def _lookup_redeem_amount(self, condition_id: str, index_set: int) -> int:
        """Find the CTF token balance (wei) for the outcome with this index_set
        under the given condition. Used to size NegRisk redeem calls."""
        for tid, meta in self._token_meta.items():
            if meta.get("condition_id") == condition_id and meta.get("index_set") == index_set:
                bal = self.get_conditional_balance(tid)
                if bal is None:
                    return 0
                return int(bal * 1e18)
        return 0
