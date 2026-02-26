"""
src/ingestion/base.py
─────────────────────
Abstract base class for all news ingestion sources.

Every ingester:
  - Has a name and a configurable poll interval.
  - Implements _fetch() → list[RawItem].
  - Deduplicates items via a seen-IDs set (hash of URL or content).
  - Puts new items on an asyncio.Queue for the ExecutionEngine to consume.
  - Reports its own latency via LatencyTracker.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from abc import ABC, abstractmethod
from typing import List, Set

from src.kalshi.models import RawItem

logger = logging.getLogger(__name__)


class BaseIngester(ABC):
    """
    Poll-based async news ingester.

    Subclasses implement _fetch() only; the run loop and deduplication
    are handled here.
    """

    def __init__(self, name: str, poll_interval_seconds: float = 5.0) -> None:
        self.name = name
        self._interval = poll_interval_seconds
        self._seen: Set[str] = set()
        self._running = False

    # ── Must override ─────────────────────────────────────────────────────────

    @abstractmethod
    async def _fetch(self) -> List[RawItem]:
        """
        Poll the source and return all currently available items.
        Items that have already been seen will be filtered by the base class.
        """
        ...

    # ── Optional override ─────────────────────────────────────────────────────

    async def on_start(self) -> None:
        """Called once before the poll loop starts. Override to set up connections."""

    async def on_stop(self) -> None:
        """Called once after the poll loop stops. Override to tear down connections."""

    # ── Public API ────────────────────────────────────────────────────────────

    async def run(self, queue: asyncio.Queue) -> None:
        """
        Run the poll loop indefinitely, pushing new items to queue.
        Gracefully handles errors in _fetch() — logs and continues.
        """
        self._running = True
        await self.on_start()
        logger.info("[%s] Ingester started (poll_interval=%.1fs)", self.name, self._interval)

        try:
            while self._running:
                try:
                    items = await self._fetch()
                    new_items = self._deduplicate(items)
                    for item in new_items:
                        await queue.put(item)
                        logger.debug("[%s] Queued: %s", self.name, item.headline[:100])
                    if new_items:
                        logger.info("[%s] +%d new item(s) queued", self.name, len(new_items))
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error("[%s] Fetch error: %s", self.name, exc, exc_info=True)

                await asyncio.sleep(self._interval)
        except asyncio.CancelledError:
            logger.info("[%s] Ingester cancelled.", self.name)
        finally:
            self._running = False
            await self.on_stop()

    def stop(self) -> None:
        self._running = False

    # ── Deduplication ─────────────────────────────────────────────────────────

    def _deduplicate(self, items: List[RawItem]) -> List[RawItem]:
        """
        Filter to only items not seen before.
        Uses URL if available, otherwise SHA-256 of full_text.
        Caps the seen-set size at 10,000 to prevent unbounded growth.
        """
        new: List[RawItem] = []
        for item in items:
            uid = self._uid(item)
            if uid not in self._seen:
                self._seen.add(uid)
                new.append(item)

        # Evict oldest 1000 entries if we're getting large
        if len(self._seen) > 10_000:
            # Convert to list, drop the first 1000
            seen_list = list(self._seen)
            self._seen = set(seen_list[1000:])

        return new

    @staticmethod
    def _uid(item: RawItem) -> str:
        if item.url:
            return hashlib.sha256(item.url.encode()).hexdigest()
        return hashlib.sha256(item.full_text.encode()).hexdigest()
