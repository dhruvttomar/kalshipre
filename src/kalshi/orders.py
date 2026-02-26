"""
src/kalshi/orders.py
────────────────────
Higher-level order construction helpers.

The RiskManager and ExecutionEngine call these helpers to build
OrderRequest objects from Signal data without knowing the raw API shape.
"""
from __future__ import annotations

import logging
from typing import Optional

from src.kalshi.models import Market, OrderRequest, Signal

logger = logging.getLogger(__name__)


def build_limit_order(
    signal: Signal,
    market: Market,
    count: int,
    *,
    time_in_force: str = "gtc",
    price_offset_cents: int = 0,
) -> OrderRequest:
    """
    Construct a limit order from a signal and the current market state.

    Price strategy:
      - BUY YES → hit the best ask price (+/- offset)
      - BUY NO  → hit the best no-ask price (+/- offset)
    A positive price_offset_cents is aggressive (pays more to guarantee fill).
    A negative offset is passive (may not fill immediately).

    Args:
        signal:             Analyzed signal with direction and ticker.
        market:             Current market snapshot.
        count:              Number of contracts (already risk-capped).
        time_in_force:      "gtc" | "fok" | "ioc"
        price_offset_cents: Aggressiveness offset (e.g. +1 to cross the spread).

    Returns:
        Validated OrderRequest ready for KalshiClient.place_order().

    Raises:
        ValueError: If the market has no liquidity on the target side.
    """
    side = signal.direction  # "yes" or "no"

    if side == "yes":
        raw_price = market.yes_ask
    else:
        raw_price = market.no_ask

    if raw_price == 0:
        raise ValueError(
            f"No ask available for {side} side of {market.ticker}. "
            "Market may be illiquid or closed."
        )

    # Clamp to valid Kalshi price range [1, 99]
    limit_price = max(1, min(99, raw_price + price_offset_cents))

    logger.debug(
        "Building limit order: %s BUY %s @ %d¢ ×%d [tif=%s]",
        market.ticker, side, limit_price, count, time_in_force,
    )

    return OrderRequest(
        ticker=signal.ticker,
        action="buy",
        side=side,
        type="limit",
        count=count,
        limit_price=limit_price,
        time_in_force=time_in_force,
    )


def build_fok_order(
    signal: Signal,
    market: Market,
    count: int,
    price_offset_cents: int = 1,
) -> OrderRequest:
    """
    Convenience wrapper for Fill-Or-Kill orders.
    Adds +1 cent offset by default to maximize fill probability.
    FOK orders are fully filled or immediately canceled — zero partial fills.
    """
    return build_limit_order(
        signal, market, count,
        time_in_force="fok",
        price_offset_cents=price_offset_cents,
    )


def estimate_cost(order: OrderRequest) -> float:
    """
    Estimate the total cost of the order in dollars.
    Kalshi contracts cost limit_price cents each; payout is $1.00 if correct.
    """
    return (order.count * order.limit_price) / 100.0


def estimate_max_profit(order: OrderRequest) -> float:
    """
    Max profit if the market resolves in our favor.
    = (100 - limit_price) cents per contract.
    """
    return order.count * (100 - order.limit_price) / 100.0


def log_order_summary(order: OrderRequest, label: str = "ORDER") -> None:
    cost = estimate_cost(order)
    profit = estimate_max_profit(order)
    logger.info(
        "[%s] %s | BUY %s | %d × %d¢ | cost=$%.2f | max_profit=$%.2f | tif=%s",
        label,
        order.ticker,
        order.side.upper(),
        order.count,
        order.limit_price,
        cost,
        profit,
        order.time_in_force.upper(),
    )
