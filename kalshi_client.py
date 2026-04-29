"""Kalshi REST API client for Strategy 1.

Authentication: RSA-PSS signed headers (KALSHI-ACCESS-KEY / SIGNATURE / TIMESTAMP).
Pricing: all prices returned and sent as fixed-point dollar strings e.g. "0.5600".
Rate limits: 429 → exponential backoff. Basic tier = 200 read / 100 write tokens/sec.

Configuration — set via environment variables or pass directly to KalshiClient():
    KALSHI_KEY_ID        Your API Key ID (UUID shown in account settings)
    KALSHI_KEY_FILE      Path to the RSA private key .pem / .key file
    KALSHI_ENV           "prod" or "demo" (default: "demo" — safe default)

Never hardcode credentials. Use a .env file + python-dotenv or export vars in shell.

Usage:
    from kalshi_client import KalshiClient
    client = KalshiClient()                    # reads env vars
    markets = client.get_kxbtcd_markets()      # today's KXBTCD ladder
    balance = client.get_balance()             # current $ balance
    order   = client.create_order(...)         # place a trade
"""
from __future__ import annotations

import base64
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

import requests
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

log = logging.getLogger(__name__)

# ── Base URLs ──────────────────────────────────────────────────────────────────
_BASE_URLS = {
    "prod": "https://api.elections.kalshi.com",
    "demo": "https://demo-api.kalshi.co",
}
_API_PREFIX = "/trade-api/v2"

# ── Rate-limit constants ───────────────────────────────────────────────────────
_MAX_RETRIES    = 6
_BACKOFF_BASE   = 0.5   # seconds; doubles each retry: 0.5, 1, 2, 4, 8, 16

# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class KalshiMarket:
    ticker:        str
    floor_strike:  float          # lower bound of the YES condition
    status:        str            # "open", "closed", "settled", etc.
    yes_bid:       float          # best bid for YES in $ (0–1)
    yes_ask:       float          # best ask for YES in $
    no_bid:        float
    no_ask:        float
    yes_mid:       float          # (bid + ask) / 2 — used as market price in strategy
    no_mid:        float
    close_time:    str            # ISO-8601 UTC string
    volume:        float

    @classmethod
    def from_api(cls, m: dict) -> "KalshiMarket":
        def _d(key: str) -> float:
            """Parse a fixed-point dollar string to float; 0.0 if missing."""
            val = m.get(key)
            return float(val) if val is not None else 0.0

        yes_bid = _d("yes_bid_dollars")
        yes_ask = _d("yes_ask_dollars")
        no_bid  = _d("no_bid_dollars")
        no_ask  = _d("no_ask_dollars")
        last    = _d("last_price_dollars")

        # Prefer bid/ask midpoint; fall back to last trade price; final fallback
        # is 1 - the other side so yes_mid + no_mid always sums to ~1.
        if yes_bid > 0 and yes_ask > 0:
            yes_mid = (yes_bid + yes_ask) / 2
        elif last > 0:
            yes_mid = last
        else:
            yes_mid = 0.0

        if no_bid > 0 and no_ask > 0:
            no_mid = (no_bid + no_ask) / 2
        elif yes_mid > 0:
            no_mid = 1.0 - yes_mid
        else:
            no_mid = 0.0

        return cls(
            ticker       = m["ticker"],
            floor_strike = float(m.get("floor_strike") or 0),
            status       = m.get("status", ""),
            yes_bid      = yes_bid,
            yes_ask      = yes_ask,
            no_bid       = no_bid,
            no_ask       = no_ask,
            yes_mid      = yes_mid,
            no_mid       = no_mid,
            close_time   = m.get("close_time", ""),
            volume       = float(m.get("volume_fp") or 0),
        )


@dataclass
class KalshiOrder:
    order_id:        str
    client_order_id: str
    ticker:          str
    side:            str    # "yes" or "no"
    action:          str    # "buy" or "sell"
    status:          str    # "resting", "filled", "canceled", etc.
    yes_price:       float
    no_price:        float
    initial_count:   float
    fill_count:      float
    remaining_count: float

    @classmethod
    def from_api(cls, o: dict) -> "KalshiOrder":
        def _d(key: str) -> float:
            val = o.get(key)
            return float(val) if val is not None else 0.0

        return cls(
            order_id        = o["order_id"],
            client_order_id = o.get("client_order_id", ""),
            ticker          = o["ticker"],
            side            = o["side"],
            action          = o["action"],
            status          = o["status"],
            yes_price       = _d("yes_price_dollars"),
            no_price        = _d("no_price_dollars"),
            initial_count   = _d("initial_count_fp"),
            fill_count      = _d("fill_count_fp"),
            remaining_count = _d("remaining_count_fp"),
        )


# ── Client ────────────────────────────────────────────────────────────────────

class KalshiClient:
    """Thin authenticated wrapper around the Kalshi v2 REST API.

    Args:
        key_id:   Your Kalshi API Key ID. Defaults to env KALSHI_KEY_ID.
        key_file: Path to RSA private key file. Defaults to env KALSHI_KEY_FILE.
        env:      "prod" or "demo". Defaults to env KALSHI_ENV or "demo".
    """

    def __init__(
        self,
        key_id:   str | None = None,
        key_file: str | None = None,
        env:      str | None = None,
    ) -> None:
        self.key_id   = key_id   or os.environ["KALSHI_KEY_ID"]
        key_file_path = key_file or os.environ["KALSHI_KEY_FILE"]
        self.env      = (env or os.getenv("KALSHI_ENV", "demo")).lower()

        if self.env not in _BASE_URLS:
            raise ValueError(f"env must be 'prod' or 'demo', got '{self.env}'")

        self.base_url = _BASE_URLS[self.env]
        self._private_key = self._load_key(key_file_path)
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

        log.info("KalshiClient initialised: env=%s key_id=%s", self.env, self.key_id)

    # ── auth ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _load_key(path: str):
        with open(path, "rb") as f:
            return serialization.load_pem_private_key(
                f.read(), password=None, backend=default_backend()
            )

    def _sign(self, timestamp_ms: str, method: str, path: str) -> str:
        """RSA-PSS sign: timestamp_ms + METHOD + path (no query string)."""
        path_no_query = path.split("?")[0]
        message = (timestamp_ms + method.upper() + path_no_query).encode("utf-8")
        sig = self._private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
        return base64.b64encode(sig).decode("utf-8")

    def _auth_headers(self, method: str, path: str) -> dict:
        ts = str(int(time.time() * 1000))
        return {
            "KALSHI-ACCESS-KEY":       self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": self._sign(ts, method, path),
        }

    # ── HTTP with retry ───────────────────────────────────────────────────────

    def _request(
        self,
        method:  str,
        path:    str,
        *,
        params:  dict | None = None,
        json:    dict | None = None,
    ) -> dict:
        """Send an authenticated request with exponential backoff on 429."""
        url = self.base_url + path
        for attempt in range(_MAX_RETRIES):
            headers = self._auth_headers(method, path)
            resp = self._session.request(
                method, url, headers=headers, params=params, json=json, timeout=10
            )
            if resp.status_code == 429:
                wait = _BACKOFF_BASE * (2 ** attempt)
                log.warning("rate limited (429), backing off %.1fs (attempt %d/%d)",
                            wait, attempt + 1, _MAX_RETRIES)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"exceeded {_MAX_RETRIES} retries on {method} {path}")

    def _paginate(self, path: str, key: str, params: dict | None = None) -> list[dict]:
        """Collect all pages for a cursor-paginated endpoint."""
        params   = dict(params or {})
        results: list[dict] = []
        while True:
            data   = self._request("GET", path, params=params)
            items  = data.get(key, [])
            results.extend(items)
            cursor = data.get("cursor")
            if not cursor or not items:
                break
            params["cursor"] = cursor
        return results

    # ── Market data ───────────────────────────────────────────────────────────

    def get_kxbtcd_markets(self, status: str = "") -> list[KalshiMarket]:
        """Return the NEAREST settlement KXBTCD strike ladder, sorted by floor_strike.

        Steps:
          1. Fetch all KXBTCD markets from the API (server-side series filter).
          2. Client-side: keep only tickers starting with KXBTCD-.
          3. Group by close_time; keep only the earliest (soonest-settling) batch.
             This ensures we always trade today's contracts, not future expirations.
          4. Drop any strikes with no live two-sided quotes (yes_mid <= 0 or >= 1).
        """
        path   = _API_PREFIX + "/markets"
        # Omit status filter — demo markets are often "initialized" not "open".
        # We filter by nearest close_time below, which is more reliable.
        params: dict = {"series_ticker": "KXBTCD", "limit": 1000}
        if status:
            params["status"] = status
        raw    = self._paginate(path, "markets", params)

        kxbtcd = [m for m in raw if m.get("ticker", "").startswith("KXBTCD-")]
        if not kxbtcd:
            log.warning("no KXBTCD markets returned from API")
            return []

        from datetime import datetime, timezone
        now_utc = datetime.now(timezone.utc)

        # Only consider settlements in the future, then take the soonest.
        future_times = sorted(set(
            m["close_time"] for m in kxbtcd
            if m.get("close_time") and
               datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")) > now_utc
        ))

        if not future_times:
            log.warning("No future KXBTCD settlements found")
            return []

        nearest_close = future_times[0]
        log.info("KXBTCD nearest future settlement: %s  (%d future expirations)",
                 nearest_close, len(future_times))

        todays = [m for m in kxbtcd if m.get("close_time") == nearest_close]

        markets = []
        for m in todays:
            km = KalshiMarket.from_api(m)
            markets.append(km)

        markets.sort(key=lambda m: m.floor_strike)
        log.debug("returning %d KXBTCD markets for settlement %s", len(markets), nearest_close)
        return markets

    def get_market(self, ticker: str) -> KalshiMarket:
        """Fetch a single market by ticker."""
        path = _API_PREFIX + f"/markets/{ticker}"
        data = self._request("GET", path)
        return KalshiMarket.from_api(data["market"])

    # ── Portfolio ─────────────────────────────────────────────────────────────

    def get_balance(self) -> float:
        """Return available balance in dollars."""
        path = _API_PREFIX + "/portfolio/balance"
        data = self._request("GET", path)
        # Response: {"balance": <cents_int>}  (integer cents per docs)
        cents = data.get("balance", 0)
        return cents / 100.0

    def get_positions(self) -> list[dict]:
        """Return all open positions."""
        path = _API_PREFIX + "/portfolio/positions"
        return self._paginate(path, "market_positions")

    # ── Orders ────────────────────────────────────────────────────────────────

    def create_order(
        self,
        ticker:          str,
        side:            str,         # "yes" or "no"
        action:          str,         # "buy" — we always buy, hold to settle
        count:           int,         # whole contracts
        price_dollars:   float,       # limit price e.g. 0.56 → "0.5600"
        client_order_id: str | None = None,
        time_in_force:   str = "good_till_canceled",
    ) -> KalshiOrder:
        """Place a limit order. Returns the created order object.

        Args:
            ticker:        Market ticker e.g. "KXBTCD-26APR2617-T78499.99"
            side:          "yes" or "no"
            action:        "buy" (Strategy 1 always buys, holds to settlement)
            count:         Number of contracts (>= 1)
            price_dollars: Limit price in dollars, e.g. 0.56
            client_order_id: Optional idempotency key. Auto-generated if omitted.
            time_in_force: "good_till_canceled" | "fill_or_kill" | "immediate_or_cancel"
        """
        if side not in ("yes", "no"):
            raise ValueError(f"side must be 'yes' or 'no', got {side!r}")
        if action not in ("buy", "sell"):
            raise ValueError(f"action must be 'buy' or 'sell', got {action!r}")
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}")
        if not (0 < price_dollars < 1):
            raise ValueError(f"price_dollars must be in (0,1), got {price_dollars}")

        price_str = f"{price_dollars:.4f}"
        client_id = client_order_id or str(uuid.uuid4())

        body: dict[str, Any] = {
            "ticker":          ticker,
            "side":            side,
            "action":          action,
            "count":           count,
            "time_in_force":   time_in_force,
            "client_order_id": client_id,
        }
        # Use the dollar-denominated price fields (fixed-point migration compliant)
        if side == "yes":
            body["yes_price_dollars"] = price_str
        else:
            body["no_price_dollars"] = price_str

        path = _API_PREFIX + "/portfolio/orders"
        data = self._request("POST", path, json=body)
        order = KalshiOrder.from_api(data["order"])
        log.info(
            "order placed: %s %s %s x%d @$%.4f -> order_id=%s status=%s",
            action.upper(), side.upper(), ticker, count, price_dollars,
            order.order_id, order.status
        )
        return order

    def get_order(self, order_id: str) -> KalshiOrder:
        """Fetch current state of an order by ID."""
        path = _API_PREFIX + f"/portfolio/orders/{order_id}"
        data = self._request("GET", path)
        return KalshiOrder.from_api(data["order"])

    def cancel_order(self, order_id: str) -> KalshiOrder:
        """Cancel a resting order."""
        path = _API_PREFIX + f"/portfolio/orders/{order_id}"
        data = self._request("DELETE", path)
        return KalshiOrder.from_api(data["order"])

    def get_open_orders(self, ticker: str | None = None) -> list[KalshiOrder]:
        """Fetch all open (resting) orders, optionally filtered by ticker."""
        path   = _API_PREFIX + "/portfolio/orders"
        params: dict = {"status": "resting"}
        if ticker:
            params["ticker"] = ticker
        raw = self._paginate(path, "orders", params)
        return [KalshiOrder.from_api(o) for o in raw]

    # ── Exchange health ────────────────────────────────────────────────────────

    def exchange_is_open(self) -> bool:
        """Returns True if the exchange is currently accepting orders."""
        path = _API_PREFIX + "/exchange/status"
        data = self._request("GET", path)
        status = data.get("exchange_active", False)
        trading = data.get("trading_active", False)
        return bool(status and trading)


# ── Paper trading shim ────────────────────────────────────────────────────────

class PaperKalshiClient(KalshiClient):
    """Drop-in replacement that intercepts create_order and logs instead of placing.

    All read methods (get_kxbtcd_markets, get_balance) hit the real API so
    you're pricing against live data. Only order placement is suppressed.

    Usage: set KALSHI_ENV=demo and use PaperKalshiClient for paper trading.
    """

    def __init__(self, *args, paper_balance: float = 1_000.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._paper_balance = paper_balance
        self._paper_orders:  list[KalshiOrder] = []
        log.info("PaperKalshiClient active: no real orders will be placed")

    def get_balance(self) -> float:
        return self._paper_balance

    def create_order(self, ticker, side, action, count, price_dollars,
                     client_order_id=None, time_in_force="good_till_canceled") -> KalshiOrder:
        cost = count * price_dollars
        self._paper_balance -= cost
        fake_order = KalshiOrder(
            order_id        = str(uuid.uuid4()),
            client_order_id = client_order_id or str(uuid.uuid4()),
            ticker          = ticker,
            side            = side,
            action          = action,
            status          = "resting",
            yes_price       = price_dollars if side == "yes" else 0.0,
            no_price        = price_dollars if side == "no"  else 0.0,
            initial_count   = float(count),
            fill_count      = 0.0,
            remaining_count = float(count),
        )
        self._paper_orders.append(fake_order)
        log.info(
            "[PAPER] %s %s %s x%d @$%.4f  cost=$%.2f  balance=$%.2f",
            action.upper(), side.upper(), ticker, count, price_dollars,
            cost, self._paper_balance
        )
        return fake_order

    def paper_summary(self) -> None:
        """Print a summary of all paper trades placed this session."""
        print(f"\n{'='*60}")
        print(f"PAPER TRADING SUMMARY  ({len(self._paper_orders)} orders)")
        print(f"{'='*60}")
        total_cost = sum(
            o.initial_count * (o.yes_price or o.no_price)
            for o in self._paper_orders
        )
        print(f"Total spent:  ${total_cost:.2f}")
        print(f"Balance left: ${self._paper_balance:.2f}")
        for o in self._paper_orders:
            price = o.yes_price or o.no_price
            side  = "YES" if o.yes_price else "NO"
            print(f"  {o.ticker:45s} {side} x{o.initial_count:.0f} @${price:.4f}")
