"""
src/execution/engine.py
───────────────────────
The ExecutionEngine is the heart of the bot.

It sits between the ingestion/signal layer and the Kalshi API:

  RawItem (queue) → SignalAnalyzer → RiskManager.gate() → KalshiClient.place_order()

For each item pulled from the async queue:
  1. Run through LLM signal analyzer.
  2. Check confidence threshold — discard if below.
  3. Fetch current market state (for slippage check).
  4. Run full risk gate (kill switch, slippage, exposure).
  5. Build order request.
  6. Record pre-order latency marker.
  7. If dry run → intercept and return mock.
  8. Otherwise → place real order on Kalshi.
  9. Record post-order latency, persist to DB.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Callable, List, Optional

from src.kalshi.client import KalshiAPIError, KalshiClient
from src.kalshi.models import OrderRequest, OrderResponse, RawItem, Signal
from src.kalshi.orders import build_fok_order, build_limit_order, log_order_summary
from src.execution.risk import (
    ExposureLimitError,
    KillSwitchEngagedError,
    RiskManager,
    SlippageError,
)
from src.signal.analyzer import SignalAnalyzer
from src.utils.database import Database
from src.utils.latency import LatencyTracker

logger = logging.getLogger(__name__)


class ExecutionEngine:
    """
    Orchestrates the full signal-to-order pipeline.

    Args:
        kalshi:      Opened KalshiClient instance.
        risk:        RiskManager instance.
        analyzer:    SignalAnalyzer (Claude API wrapper).
        db:          Async database for persistence.
        settings:    Project settings.
        tickers:     List of market tickers to consider for trading.
                     The analyzer maps raw news to one of these tickers.
    """

    def __init__(
        self,
        kalshi: KalshiClient,
        risk: RiskManager,
        analyzer: SignalAnalyzer,
        db: Database,
        settings,
        on_signal: Optional[Callable[[Signal, OrderResponse | None], None]] = None,
    ) -> None:
        self._kalshi = kalshi
        self._risk = risk
        self._analyzer = analyzer
        self._db = db
        self._settings = settings
        self._on_signal = on_signal  # dashboard callback
        self._latency = LatencyTracker()

        # Track the most recent signal and response for dashboard display
        self.last_signal: Optional[Signal] = None
        self.last_response: Optional[OrderResponse] = None
        self.last_latency: Optional[LatencyTracker] = None

    # ── Main Consume Loop ─────────────────────────────────────────────────────

    async def consume(self, queue: asyncio.Queue) -> None:
        """
        Continuously drain the ingestion queue.
        Each item is processed concurrently (up to 10 in-flight).
        """
        semaphore = asyncio.Semaphore(10)

        async def guarded(item: RawItem) -> None:
            async with semaphore:
                await self._process_item(item)

        logger.info("ExecutionEngine consuming from queue...")
        while True:
            item: RawItem = await queue.get()
            asyncio.create_task(guarded(item))
            queue.task_done()

    # ── Signal Processing Pipeline ────────────────────────────────────────────

    async def _process_item(self, item: RawItem) -> None:
        """Full pipeline for a single raw news item."""
        tracker = LatencyTracker()
        tracker.mark("ingested", item.arrived_at_ns)

        # ── 1. Analyze signal via LLM ─────────────────────────────────────
        try:
            signals: List[Signal] = await self._analyzer.analyze(
                item, self._settings.watched_tickers
            )
        except Exception as exc:
            logger.error("Signal analysis failed for item from %s: %s", item.source, exc)
            return

        tracker.mark("analyzed")

        if not signals:
            logger.debug("No actionable signals from %s: %s", item.source, item.headline[:80])
            return

        # ── 2. Process each signal (usually just one) ─────────────────────
        for signal in signals:
            await self._db.save_signal(signal)

            if signal.confidence < self._settings.confidence_threshold:
                logger.info(
                    "Signal below threshold: %s %s %.2f < %.2f",
                    signal.ticker, signal.direction.upper(),
                    signal.confidence, self._settings.confidence_threshold,
                )
                self._notify(signal, None)
                continue

            logger.info(
                "Signal ACTIONABLE: [%s] %s %s | confidence=%.2f | reason=%s",
                item.source, signal.ticker, signal.direction.upper(),
                signal.confidence, signal.reason,
            )

            response = await self._execute_signal(signal, tracker)
            self._notify(signal, response)

    async def _execute_signal(
        self,
        signal: Signal,
        tracker: LatencyTracker,
    ) -> Optional[OrderResponse]:
        """Attempt to execute an order for a given signal."""
        # ── 3. Fetch live market state ─────────────────────────────────────
        try:
            market = await self._kalshi.get_market(signal.ticker)
        except KalshiAPIError as exc:
            logger.error("Cannot fetch market %s: %s", signal.ticker, exc)
            return None

        if not market.is_tradeable:
            logger.warning("Market %s is not tradeable (status=%s). Skipping.", signal.ticker, market.status)
            return None

        # ── 4. Risk gate ───────────────────────────────────────────────────
        count = min(self._settings.max_contracts_per_trade, 10)  # sane default
        try:
            self._risk.gate(signal, market, count)
        except KillSwitchEngagedError:
            logger.warning("Kill switch blocked order for %s.", signal.ticker)
            return None
        except SlippageError as exc:
            logger.warning("Slippage guard blocked order: %s", exc)
            return None
        except ExposureLimitError as exc:
            logger.warning("Exposure limit blocked order: %s", exc)
            return None

        # ── 5. Build order ─────────────────────────────────────────────────
        try:
            order = build_fok_order(signal, market, count)
        except ValueError as exc:
            logger.error("Cannot build order: %s", exc)
            return None

        log_order_summary(order)

        # ── 6. Pre-order latency marker ────────────────────────────────────
        tracker.mark("pre_order")

        # ── 7. Dry run intercept ───────────────────────────────────────────
        if self._risk.dry_run.enabled:
            response = self._risk.dry_run.intercept(order)
            tracker.mark("post_order")
            tracker.log_report(signal.ticker)
            await self._db.save_trade(signal, response, tracker)
            self.last_signal = signal
            self.last_response = response
            self.last_latency = tracker
            return response

        # ── 8. Live order placement ────────────────────────────────────────
        try:
            response = await self._kalshi.place_order(order)
        except KalshiAPIError as exc:
            logger.error("Order placement failed for %s: %s", signal.ticker, exc)
            return None

        tracker.mark("post_order")
        tracker.log_report(signal.ticker)

        # ── 9. Record exposure + persist ───────────────────────────────────
        if response.status == "filled":
            self._risk.exposure.record_fill(signal.ticker, response.filled_count)

        await self._db.save_trade(signal, response, tracker)
        self.last_signal = signal
        self.last_response = response
        self.last_latency = tracker

        logger.info(
            "Order %s: status=%s filled=%d/%d @ %d¢",
            response.order_id, response.status,
            response.filled_count, response.count, response.limit_price,
        )
        return response

    def _notify(self, signal: Signal, response: Optional[OrderResponse]) -> None:
        """Fire dashboard callback if registered."""
        if self._on_signal:
            try:
                self._on_signal(signal, response)
            except Exception as exc:
                logger.debug("Dashboard callback error: %s", exc)
