"""
src/kalshi/client.py
────────────────────
Async aiohttp-based HTTP client for the Kalshi v2 REST API.

All public methods:
  - inject auth headers automatically via KalshiAuth
  - retry on 429 / 503 (up to 3 times, 50 ms backoff)
  - parse responses into Pydantic models

Use as an async context manager:
    async with KalshiClient(auth, base_url) as client:
        market = await client.get_market("FED-RATE-MAR24")
"""
from __future__ import annotations

import asyncio
import logging
import ssl
from typing import Any, List, Optional
from urllib.parse import urlparse

import aiohttp
import certifi

from src.kalshi.auth import KalshiAuth
from src.kalshi.models import Fill, Market, OrderBook, OrderRequest, OrderResponse, Position

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_BACKOFF_MS = 50
_RETRYABLE_STATUS = {429, 503}


class KalshiAPIError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"[HTTP {status}] {message}")
        self.status = status


class KalshiClient:
    """
    Async wrapper for the Kalshi v2 REST API.

    Instantiate once, reuse across the bot lifetime.
    Must be used inside an async context (or call .open() / .close() manually).
    """

    def __init__(self, auth: KalshiAuth, base_url: str) -> None:
        self._auth = auth
        self._base_url = base_url.rstrip("/")
        # Extract just the URL path prefix for signing (strip scheme+host)
        parsed = urlparse(self._base_url)
        self._path_prefix = parsed.path  # e.g. "/trade-api/v2"
        self._session: Optional[aiohttp.ClientSession] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def open(self) -> None:
        """Create the underlying aiohttp session."""
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        connector = aiohttp.TCPConnector(limit=50, ttl_dns_cache=300, ssl=ssl_ctx)
        timeout = aiohttp.ClientTimeout(total=10, connect=3)
        self._session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )

    async def close(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def __aenter__(self) -> "KalshiClient":
        await self.open()
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    # ── Market Data ───────────────────────────────────────────────────────────

    async def get_market(self, ticker: str) -> Market:
        """Fetch current state of a single market."""
        data = await self._get(f"/markets/{ticker}")
        return Market.from_api(data["market"])

    async def get_markets(
        self,
        status: str = "open",
        limit: int = 100,
        cursor: str = "",
    ) -> List[Market]:
        """List markets (paginated). Returns up to `limit` open markets."""
        params: dict[str, Any] = {"status": status, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        data = await self._get("/markets", params=params)
        return [Market.from_api(m) for m in data.get("markets", [])]

    async def get_orderbook(self, ticker: str) -> OrderBook:
        """Fetch the full order book for a market."""
        data = await self._get(f"/markets/{ticker}/orderbook")
        return OrderBook.from_api(ticker, data)

    # ── Portfolio ─────────────────────────────────────────────────────────────

    async def get_positions(self) -> List[Position]:
        """Fetch all open positions in the authenticated account."""
        data = await self._get("/portfolio/positions")
        return [Position.from_api(p) for p in data.get("market_positions", [])]

    async def get_balance(self) -> int:
        """Return available balance in cents."""
        data = await self._get("/portfolio/balance")
        return int(data.get("balance", 0))

    # ── Order Management ──────────────────────────────────────────────────────

    async def place_order(self, req: OrderRequest) -> OrderResponse:
        """Submit an order to Kalshi. Raises KalshiAPIError on failure."""
        data = await self._post("/portfolio/orders", payload=req.to_api_payload())
        return OrderResponse.from_api(data)

    async def cancel_order(self, order_id: str) -> None:
        """Cancel an open (resting) order by ID."""
        await self._delete(f"/portfolio/orders/{order_id}")

    async def get_fills(self, ticker: Optional[str] = None) -> List[Fill]:
        """Fetch recent fills, optionally filtered by ticker."""
        params = {}
        if ticker:
            params["ticker"] = ticker
        data = await self._get("/portfolio/fills", params=params)
        return [Fill.from_api(f) for f in data.get("fills", [])]

    # ── Low-Level HTTP ────────────────────────────────────────────────────────

    async def _get(self, path: str, params: Optional[dict] = None) -> dict:
        return await self._request("GET", path, params=params)

    async def _post(self, path: str, payload: dict) -> dict:
        return await self._request("POST", path, json=payload)

    async def _delete(self, path: str) -> dict:
        return await self._request("DELETE", path)

    async def _request(
        self,
        method: str,
        path: str,
        params: Optional[dict] = None,
        json: Optional[dict] = None,
    ) -> dict:
        """
        Execute an authenticated HTTP request with retry logic.

        The path passed for signing is the full URL path (prefix + endpoint),
        without query string.
        """
        if self._session is None:
            raise RuntimeError("KalshiClient not opened. Use 'async with' or call .open()")

        sign_path = self._path_prefix + path
        url = self._base_url + path

        for attempt in range(1, _MAX_RETRIES + 1):
            headers = self._auth.sign_request(method, sign_path)

            try:
                async with self._session.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=json,
                ) as resp:
                    body = await resp.json(content_type=None)

                    if resp.status == 200:
                        return body

                    if resp.status in _RETRYABLE_STATUS and attempt < _MAX_RETRIES:
                        wait_s = _RETRY_BACKOFF_MS * attempt / 1_000
                        logger.warning(
                            "Kalshi %s %s → HTTP %d; retrying in %.0fms (attempt %d/%d)",
                            method, path, resp.status, wait_s * 1000, attempt, _MAX_RETRIES,
                        )
                        await asyncio.sleep(wait_s)
                        continue

                    error_msg = body.get("message", str(body)) if isinstance(body, dict) else str(body)
                    raise KalshiAPIError(resp.status, error_msg)

            except aiohttp.ClientError as exc:
                if attempt < _MAX_RETRIES:
                    wait_s = _RETRY_BACKOFF_MS * attempt / 1_000
                    logger.warning("Network error on %s %s: %s; retrying", method, path, exc)
                    await asyncio.sleep(wait_s)
                else:
                    raise

        raise KalshiAPIError(0, f"All {_MAX_RETRIES} retries exhausted for {method} {path}")
