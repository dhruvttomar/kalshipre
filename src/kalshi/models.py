"""
src/kalshi/models.py
────────────────────
Pydantic v2 models for all Kalshi API data structures.

All prices are in cents (1–99 for binary markets).
All timestamps from Kalshi are ISO-8601 strings; we parse them to datetime.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ── Market ────────────────────────────────────────────────────────────────────

class Market(BaseModel):
    """Represents a single Kalshi market (event contract)."""

    ticker: str = Field(..., description="Unique market identifier, e.g. 'FED-RATE-MAR24'")
    title: str = Field(..., description="Human-readable market question")
    # Kalshi API uses "active" for tradeable markets; we normalise to "open" internally
    status: Literal["open", "active", "closed", "settled", "finalized", "unopened"]
    yes_ask: int = Field(..., ge=0, le=100, description="Lowest ask price for YES (cents)")
    yes_bid: int = Field(..., ge=0, le=100, description="Highest bid price for YES (cents)")
    no_ask: int = Field(..., ge=0, le=100, description="Lowest ask price for NO (cents)")
    no_bid: int = Field(..., ge=0, le=100, description="Highest bid price for NO (cents)")
    volume: int = Field(..., ge=0, description="Total contracts traded")
    open_interest: int = Field(default=0, ge=0)
    close_time: datetime
    result: Optional[Literal["yes", "no"]] = None

    @field_validator("yes_ask", "yes_bid", "no_ask", "no_bid", mode="before")
    @classmethod
    def coerce_int(cls, v) -> int:
        return int(v)

    @field_validator("result", mode="before")
    @classmethod
    def empty_str_to_none(cls, v):
        """Kalshi returns "" for unsettled markets; treat as None."""
        if v == "" or v is None:
            return None
        return v

    @property
    def is_tradeable(self) -> bool:
        """True if the market is currently accepting orders."""
        return self.status in ("open", "active")

    @classmethod
    def from_api(cls, data: dict) -> "Market":
        """
        Parse raw Kalshi API response dict into a Market.

        Kalshi v2 GET /markets/{ticker} returns a "market" sub-dict.
        Field names map as below.
        """
        return cls(
            ticker=data["ticker"],
            title=data.get("title", data.get("subtitle", "")),
            status=data["status"],
            yes_ask=data.get("yes_ask", 0),
            yes_bid=data.get("yes_bid", 0),
            no_ask=data.get("no_ask", 0),
            no_bid=data.get("no_bid", 0),
            volume=data.get("volume", 0),
            open_interest=data.get("open_interest", 0),
            close_time=data["close_time"],
            result=data.get("result"),
        )

    @property
    def mid_yes(self) -> float:
        """Mid-price for YES side."""
        return (self.yes_ask + self.yes_bid) / 2

    @property
    def spread_yes(self) -> int:
        """Bid-ask spread for YES side in cents."""
        return self.yes_ask - self.yes_bid


# ── Order Book ────────────────────────────────────────────────────────────────

class OrderBookLevel(BaseModel):
    price: int = Field(..., ge=1, le=99)
    quantity: int = Field(..., ge=0)


class OrderBook(BaseModel):
    ticker: str
    yes: List[OrderBookLevel] = Field(default_factory=list)
    no: List[OrderBookLevel] = Field(default_factory=list)

    @classmethod
    def from_api(cls, ticker: str, data: dict) -> "OrderBook":
        ob = data.get("orderbook", data)
        return cls(
            ticker=ticker,
            yes=[OrderBookLevel(price=p, quantity=q) for p, q in (ob.get("yes") or [])],
            no=[OrderBookLevel(price=p, quantity=q) for p, q in (ob.get("no") or [])],
        )

    def best_ask(self, side: Literal["yes", "no"]) -> Optional[int]:
        levels = self.yes if side == "yes" else self.no
        asks = [lvl.price for lvl in levels if lvl.quantity > 0]
        return min(asks) if asks else None

    def best_bid(self, side: Literal["yes", "no"]) -> Optional[int]:
        levels = self.yes if side == "yes" else self.no
        bids = [lvl.price for lvl in levels if lvl.quantity > 0]
        return max(bids) if bids else None


# ── Orders ────────────────────────────────────────────────────────────────────

class OrderRequest(BaseModel):
    """
    Validated order request to send to Kalshi.
    count is capped at MAX_CONTRACTS_PER_TRADE by the risk manager before construction.
    """

    ticker: str
    action: Literal["buy", "sell"]
    side: Literal["yes", "no"]
    type: Literal["limit", "market"] = "limit"
    count: int = Field(..., ge=1)
    limit_price: int = Field(..., ge=1, le=99, description="Limit price in cents")
    time_in_force: Literal["gtc", "fok", "ioc"] = "gtc"
    expiration_ts: Optional[int] = None  # Unix ms; used for GTD orders

    def to_api_payload(self) -> dict:
        """Serialize to the Kalshi v2 POST /portfolio/orders body."""
        payload: dict = {
            "ticker": self.ticker,
            "action": self.action,
            "side": self.side,
            "type": self.type,
            "count": self.count,
            "limit_price": self.limit_price,
            "time_in_force": self.time_in_force,
        }
        if self.expiration_ts is not None:
            payload["expiration_ts"] = self.expiration_ts
        return payload


class OrderResponse(BaseModel):
    """Response returned by Kalshi after placing an order."""

    order_id: str
    ticker: str
    status: Literal["resting", "filled", "canceled", "pending"]
    action: Literal["buy", "sell"]
    side: Literal["yes", "no"]
    type: Literal["limit", "market"]
    count: int
    filled_count: int = 0
    limit_price: int
    created_time: datetime
    is_dry_run: bool = False  # set by our risk layer, not Kalshi

    @classmethod
    def from_api(cls, data: dict) -> "OrderResponse":
        order = data.get("order", data)
        return cls(
            order_id=order["order_id"],
            ticker=order["ticker"],
            status=order["status"],
            action=order["action"],
            side=order["side"],
            type=order["type"],
            count=order["count"],
            filled_count=order.get("filled_count", 0),
            limit_price=order["limit_price"],
            created_time=order["created_time"],
        )

    @classmethod
    def dry_run(cls, req: "OrderRequest") -> "OrderResponse":
        """Construct a mock response for dry-run mode."""
        from datetime import timezone
        return cls(
            order_id="DRY-RUN-" + req.ticker,
            ticker=req.ticker,
            status="filled",
            action=req.action,
            side=req.side,
            type=req.type,
            count=req.count,
            filled_count=req.count,
            limit_price=req.limit_price,
            created_time=datetime.now(timezone.utc),
            is_dry_run=True,
        )


# ── Positions ─────────────────────────────────────────────────────────────────

class Position(BaseModel):
    ticker: str
    side: Literal["yes", "no"]
    quantity: int
    avg_price: float  # cents
    realized_pnl: float = 0.0

    @classmethod
    def from_api(cls, data: dict) -> "Position":
        return cls(
            ticker=data["ticker"],
            side=data["side"],
            quantity=data["position"],
            avg_price=data.get("avg_price", 0.0),
            realized_pnl=data.get("realized_pnl", 0.0),
        )


# ── Fills ─────────────────────────────────────────────────────────────────────

class Fill(BaseModel):
    fill_id: str
    order_id: str
    ticker: str
    side: Literal["yes", "no"]
    action: Literal["buy", "sell"]
    count: int
    price: int  # cents
    created_time: datetime

    @classmethod
    def from_api(cls, data: dict) -> "Fill":
        return cls(
            fill_id=data["fill_id"],
            order_id=data["order_id"],
            ticker=data["ticker"],
            side=data["side"],
            action=data["action"],
            count=data["count"],
            price=data["price"],
            created_time=data["created_time"],
        )


# ── Signals (shared across modules) ──────────────────────────────────────────

class RawItem(BaseModel):
    """A piece of raw news from any ingestion source."""

    source: str = Field(..., description="Source name, e.g. 'reuters_rss', 'nitter'")
    url: str = ""
    headline: str = ""
    body: str = ""
    published_at: Optional[datetime] = None
    arrived_at_ns: int = Field(default_factory=lambda: __import__("time").time_ns())

    @property
    def full_text(self) -> str:
        parts = [self.headline, self.body]
        return " ".join(p for p in parts if p).strip()


class Signal(BaseModel):
    """Analyzed signal output from the LLM analyzer."""

    raw_item: RawItem
    ticker: str
    direction: Literal["yes", "no"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = ""
    analyzed_at_ns: int = Field(default_factory=lambda: __import__("time").time_ns())

    @property
    def is_actionable(self) -> bool:
        """True if confidence meets the threshold — checked externally via settings."""
        return self.confidence > 0.0

    @property
    def ingest_to_analyze_ms(self) -> float:
        return (self.analyzed_at_ns - self.raw_item.arrived_at_ns) / 1_000_000
