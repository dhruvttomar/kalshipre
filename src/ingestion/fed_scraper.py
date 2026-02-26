"""
src/ingestion/fed_scraper.py
─────────────────────────────
Dedicated Federal Reserve news ingester.

Monitors two sources:
  1. Federal Reserve press release RSS feed (primary, fastest)
  2. federalreserve.gov/newsevents/pressreleases HTML page (backup)

Implements keyword-based pre-filter to surface rate decision, FOMC,
balance-sheet, and emergency action items immediately.

The pre-filter adds a `priority=True` flag to the RawItem metadata
(stored in body prefix) so the signal analyzer can fast-path these.
"""
from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import List, Optional

import ssl

import aiohttp
import certifi
import feedparser

from src.ingestion.base import BaseIngester
from src.kalshi.models import RawItem

logger = logging.getLogger(__name__)

FED_RSS_URL = "https://www.federalreserve.gov/feeds/press_all.xml"
FED_RELEASES_URL = "https://www.federalreserve.gov/newsevents/pressreleases.htm"

# Keywords that indicate a potentially market-moving Fed announcement
PRIORITY_KEYWORDS = [
    "federal funds rate",
    "interest rate",
    "fomc",
    "monetary policy",
    "basis points",
    "quantitative",
    "balance sheet",
    "emergency",
    "inflation",
    "unemployment",
    "employment",
    "economic outlook",
    "statement",
    "minutes",
    "powell",
    "chair",
]

_PRIORITY_RE = re.compile(
    "|".join(re.escape(kw) for kw in PRIORITY_KEYWORDS),
    re.IGNORECASE,
)

# Pattern for extracting press release links from the HTML page
_PR_LINK_RE = re.compile(
    r'href="(/newsevents/pressreleases/[a-z0-9]+\.htm)"'
)
_PR_TITLE_RE = re.compile(r'<title>(.*?)</title>', re.IGNORECASE)


class FedScraper(BaseIngester):
    """
    High-priority Fed news ingester.
    Polls faster than the generic RSS scraper (default: 3s interval).
    """

    def __init__(
        self,
        poll_interval_seconds: float = 3.0,
        request_timeout_seconds: float = 8.0,
    ) -> None:
        super().__init__(name="fed", poll_interval_seconds=poll_interval_seconds)
        self._timeout = aiohttp.ClientTimeout(total=request_timeout_seconds)
        self._session: Optional[aiohttp.ClientSession] = None

    async def on_start(self) -> None:
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        self._session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=ssl_ctx),
            timeout=self._timeout,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; FedWatcher/1.0)",
                "Accept": "application/xml,text/html,*/*",
            },
        )
        logger.info("Fed scraper started (poll=%.1fs)", self._interval)

    async def on_stop(self) -> None:
        if self._session:
            await self._session.close()

    async def _fetch(self) -> List[RawItem]:
        """Fetch from RSS (primary) and HTML fallback concurrently."""
        rss_task = self._fetch_rss()
        html_task = self._fetch_html_releases()
        rss_items, html_items = await asyncio.gather(
            rss_task, html_task, return_exceptions=True
        )

        combined: List[RawItem] = []
        if not isinstance(rss_items, Exception):
            combined.extend(rss_items)
        else:
            logger.debug("Fed RSS error: %s", rss_items)

        if not isinstance(html_items, Exception):
            combined.extend(html_items)
        else:
            logger.debug("Fed HTML error: %s", html_items)

        return combined

    async def _fetch_rss(self) -> List[RawItem]:
        """Parse the Fed's official RSS press release feed."""
        assert self._session is not None
        async with self._session.get(FED_RSS_URL) as resp:
            if resp.status != 200:
                return []
            raw = await resp.read()

        loop = asyncio.get_running_loop()
        parsed = await loop.run_in_executor(None, feedparser.parse, raw)

        items: List[RawItem] = []
        for entry in parsed.entries:
            headline = entry.get("title", "").strip()
            body = entry.get("summary", entry.get("description", "")).strip()
            url = entry.get("link", FED_RSS_URL)
            is_priority = bool(_PRIORITY_RE.search(headline + " " + body))

            item = RawItem(
                source="fed:rss",
                url=url,
                headline=headline,
                body=("[PRIORITY] " if is_priority else "") + body[:1500],
                published_at=self._parse_entry_date(entry),
            )
            items.append(item)

            if is_priority:
                logger.warning(
                    "FED PRIORITY ITEM: %s", headline[:120]
                )

        return items

    async def _fetch_html_releases(self) -> List[RawItem]:
        """
        Scrape the Fed press releases listing page as a backup source.
        Extracts the 10 most recent release links and their titles.
        """
        assert self._session is not None
        try:
            async with self._session.get(FED_RELEASES_URL) as resp:
                if resp.status != 200:
                    return []
                html = await resp.text(errors="replace")
        except aiohttp.ClientError:
            return []

        links = _PR_LINK_RE.findall(html)[:10]
        items: List[RawItem] = []

        for path in links:
            url = "https://www.federalreserve.gov" + path
            # Use the path as a lightweight synthetic headline
            release_name = path.split("/")[-1].replace(".htm", "")
            headline = f"Fed Press Release: {release_name}"
            is_priority = bool(_PRIORITY_RE.search(headline))

            items.append(RawItem(
                source="fed:html",
                url=url,
                headline=headline,
                body=("[PRIORITY] " if is_priority else ""),
            ))

        return items

    @staticmethod
    def _parse_entry_date(entry) -> Optional[datetime]:
        from email.utils import parsedate_to_datetime
        for attr in ("published", "updated"):
            val = getattr(entry, attr, None)
            if val:
                try:
                    return parsedate_to_datetime(val)
                except Exception:
                    pass
        return None
