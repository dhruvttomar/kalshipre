"""
src/ingestion/rss_scraper.py
─────────────────────────────
Async RSS feed ingester.

Polls a list of RSS/Atom feed URLs via aiohttp, parses with feedparser,
and emits RawItem objects for each new entry.

Default feeds monitored:
  - Reuters: Top News, Business News
  - BLS.gov: Economic news releases
  - SEC EDGAR: Latest company filings (8-K, S-1, etc.)
  - Federal Reserve: Press releases (see also fed_scraper.py for dedicate handling)
  - Additional feeds can be added via the feeds parameter.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional

import ssl

import aiohttp
import certifi
import feedparser

from src.ingestion.base import BaseIngester
from src.kalshi.models import RawItem

logger = logging.getLogger(__name__)

# Default feed list — extend as needed
DEFAULT_FEEDS: Dict[str, str] = {
    "reuters_top":       "https://feeds.reuters.com/reuters/topNews",
    "reuters_business":  "https://feeds.reuters.com/reuters/businessNews",
    "reuters_markets":   "https://feeds.reuters.com/reuters/financialMarketsNews",
    "bls_releases":      "https://www.bls.gov/feed/bls_latest.rss",
    "sec_edgar":         "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&dateb=&owner=include&count=40&search_text=&output=atom",
    "fed_reserve":       "https://www.federalreserve.gov/feeds/press_all.xml",
    "ap_economy":        "https://rsshub.app/apnews/topics/economy",
}


class RSSIngester(BaseIngester):
    """
    Polls multiple RSS/Atom feeds concurrently.

    Each feed is fetched with its own aiohttp request and parsed with feedparser.
    All feeds are polled together on each interval tick.
    """

    def __init__(
        self,
        feeds: Optional[Dict[str, str]] = None,
        poll_interval_seconds: float = 5.0,
        request_timeout_seconds: float = 8.0,
    ) -> None:
        super().__init__(name="rss", poll_interval_seconds=poll_interval_seconds)
        self._feeds = feeds or DEFAULT_FEEDS
        self._timeout = aiohttp.ClientTimeout(total=request_timeout_seconds)
        self._session: Optional[aiohttp.ClientSession] = None

    async def on_start(self) -> None:
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        self._session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=ssl_ctx),
            timeout=self._timeout,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (compatible; KalshiBot/1.0; "
                    "+https://github.com/your-repo)"
                )
            },
        )
        logger.info("RSS ingester: monitoring %d feeds", len(self._feeds))

    async def on_stop(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def _fetch(self) -> List[RawItem]:
        """Concurrently fetch all configured feeds and collect new items."""
        tasks = [
            self._fetch_feed(name, url)
            for name, url in self._feeds.items()
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        items: List[RawItem] = []
        for result in results:
            if isinstance(result, Exception):
                logger.debug("Feed fetch error: %s", result)
            else:
                items.extend(result)
        return items

    async def _fetch_feed(self, name: str, url: str) -> List[RawItem]:
        """Fetch a single feed URL and parse its entries."""
        assert self._session is not None

        try:
            async with self._session.get(url) as resp:
                if resp.status != 200:
                    logger.debug("Feed %s returned HTTP %d", name, resp.status)
                    return []
                raw_bytes = await resp.read()
        except aiohttp.ClientError as exc:
            logger.debug("Feed %s network error: %s", name, exc)
            return []

        # feedparser is synchronous — run in thread pool for non-blocking behavior
        loop = asyncio.get_running_loop()
        parsed = await loop.run_in_executor(None, feedparser.parse, raw_bytes)

        items: List[RawItem] = []
        for entry in parsed.entries:
            item = self._entry_to_raw_item(name, entry)
            if item:
                items.append(item)
        return items

    @staticmethod
    def _entry_to_raw_item(source_name: str, entry) -> Optional[RawItem]:
        """Convert a feedparser entry dict to a RawItem."""
        try:
            headline = entry.get("title", "").strip()
            body = entry.get("summary", entry.get("description", "")).strip()
            url = entry.get("link", "")

            # Parse publication datetime
            pub_dt: Optional[datetime] = None
            if hasattr(entry, "published"):
                try:
                    pub_dt = parsedate_to_datetime(entry.published)
                except Exception:
                    pass
            if pub_dt is None and hasattr(entry, "updated"):
                try:
                    pub_dt = parsedate_to_datetime(entry.updated)
                except Exception:
                    pass

            if not headline and not body:
                return None

            return RawItem(
                source=f"rss:{source_name}",
                url=url,
                headline=headline,
                body=body[:2000],  # cap body length
                published_at=pub_dt,
            )
        except Exception as exc:
            logger.debug("Could not parse RSS entry: %s", exc)
            return None
