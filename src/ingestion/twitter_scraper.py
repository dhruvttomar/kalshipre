"""
src/ingestion/twitter_scraper.py
─────────────────────────────────
X/Twitter ingester via Nitter (privacy-preserving Twitter front-end).

Nitter renders tweets as plain HTML with no JavaScript required.
We scrape using aiohttp + simple HTML parsing (no heavy browser).

Target accounts (configurable via settings):
  - federalreserve  — official Fed announcements
  - SecYellen / SecBessent — Treasury statements
  - WSJmarkets, ReutersBiz — market-moving headlines
  - Any account list the user configures

NOTE: Nitter availability is variable. The scraper handles instance
      downtime gracefully and logs errors without crashing.
"""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import List, Optional

import ssl

import aiohttp
import certifi
from html.parser import HTMLParser

from src.ingestion.base import BaseIngester
from src.kalshi.models import RawItem

logger = logging.getLogger(__name__)

# Regex patterns for extracting tweet data from Nitter HTML
_TWEET_TEXT_RE = re.compile(r'<div class="tweet-content[^"]*"[^>]*>(.*?)</div>', re.DOTALL)
_HTML_TAG_RE   = re.compile(r'<[^>]+>')
_TIMESTAMP_RE  = re.compile(r'<span class="tweet-date"[^>]*><a[^>]*title="([^"]+)"')
_HTML_ENTITY_RE = re.compile(r'&#(\d+);')


def _strip_html(text: str) -> str:
    """Remove HTML tags and decode common entities."""
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&quot;", '"').replace("&#39;", "'").replace("&nbsp;", " ")
    text = _HTML_ENTITY_RE.sub(lambda m: chr(int(m.group(1))), text)
    return " ".join(text.split()).strip()


class NitterIngester(BaseIngester):
    """
    Polls a list of Twitter accounts via a Nitter instance.

    Each poll fetches the timeline HTML for each account and extracts
    new tweets as RawItem objects.
    """

    def __init__(
        self,
        accounts: List[str],
        nitter_instance: str = "https://nitter.net",
        poll_interval_seconds: float = 10.0,
        request_timeout_seconds: float = 10.0,
    ) -> None:
        super().__init__(name="nitter", poll_interval_seconds=poll_interval_seconds)
        self._accounts = accounts
        # Ensure no trailing slash
        self._nitter = nitter_instance.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=request_timeout_seconds)
        self._session: Optional[aiohttp.ClientSession] = None

    async def on_start(self) -> None:
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        self._session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=ssl_ctx),
            timeout=self._timeout,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0",
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-US,en;q=0.5",
            },
        )
        logger.info(
            "Nitter ingester: monitoring %d accounts via %s",
            len(self._accounts), self._nitter,
        )

    async def on_stop(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def _fetch(self) -> List[RawItem]:
        import asyncio
        tasks = [self._fetch_account(acct) for acct in self._accounts]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        items: List[RawItem] = []
        for acct, result in zip(self._accounts, results):
            if isinstance(result, Exception):
                logger.debug("Nitter @%s error: %s", acct, result)
            else:
                items.extend(result)
        return items

    async def _fetch_account(self, account: str) -> List[RawItem]:
        """Fetch and parse the Nitter timeline page for one account."""
        assert self._session is not None
        url = f"{self._nitter}/{account}"

        try:
            async with self._session.get(url) as resp:
                if resp.status == 404:
                    logger.warning("Nitter: @%s not found (404)", account)
                    return []
                if resp.status != 200:
                    logger.debug("Nitter @%s HTTP %d", account, resp.status)
                    return []
                html = await resp.text(encoding="utf-8", errors="replace")
        except aiohttp.ClientError as exc:
            logger.debug("Nitter @%s connection error: %s", account, exc)
            return []

        return self._parse_timeline(account, html)

    def _parse_timeline(self, account: str, html: str) -> List[RawItem]:
        """Extract tweets from Nitter timeline HTML."""
        items: List[RawItem] = []

        # Find all tweet text blocks
        tweet_texts = _TWEET_TEXT_RE.findall(html)
        # Find all timestamps
        timestamps = _TIMESTAMP_RE.findall(html)

        for i, raw_text in enumerate(tweet_texts):
            text = _strip_html(raw_text)
            if not text or len(text) < 10:
                continue

            # Try to pair with a timestamp
            pub_dt: Optional[datetime] = None
            if i < len(timestamps):
                pub_dt = self._parse_nitter_timestamp(timestamps[i])

            items.append(RawItem(
                source=f"twitter:@{account}",
                url=f"{self._nitter}/{account}",
                headline=text[:280],  # Twitter char limit
                body="",
                published_at=pub_dt,
            ))

        return items

    @staticmethod
    def _parse_nitter_timestamp(ts_str: str) -> Optional[datetime]:
        """
        Parse Nitter's title attribute timestamp.
        Format examples: "Feb 24, 2024 · 2:30 PM UTC"
        """
        try:
            # Strip middot and normalize
            cleaned = ts_str.replace("·", "").strip()
            return datetime.strptime(cleaned, "%b %d, %Y  %I:%M %p UTC").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            pass
        try:
            # Alternative format
            return datetime.strptime(ts_str.strip(), "%b %d, %Y %I:%M %p UTC").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            return None
