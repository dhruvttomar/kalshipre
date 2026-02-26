"""
src/signal/analyzer.py
───────────────────────
LLM-powered signal analyzer using Claude via the Anthropic API.

Architecture for minimum latency:
  1. System prompt is SHORT and sent with `cache_control` so Anthropic
     caches it on the server — saves ~200ms on repeated calls.
  2. User prompt is just: snippet text + list of market tickers/titles.
  3. Response is ONLY JSON — no markdown, no explanation prose.
  4. We use `max_tokens=128` (more than enough for one JSON object).
  5. AsyncAnthropic client is reused across calls (connection pooling).

Output contract (always valid JSON):
  {
    "ticker":     "FED-RATE-MAR24",   // one of the watched tickers
    "direction":  "yes" | "no",
    "confidence": 0.0–1.0,
    "reason":     "≤10 words"
  }

If the LLM returns no match or an unparseable response,
we return an empty list (no signal fired).
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import List, Optional

import anthropic

from src.kalshi.models import RawItem, Signal

logger = logging.getLogger(__name__)

# ── Latency-optimized system prompt ──────────────────────────────────────────
# Keep this MINIMAL — every token adds latency.
# The cache_control block tells Anthropic to cache this on their side.

_SYSTEM_PROMPT = (
    "You are a prediction market signal analyzer. "
    "Given a news snippet and a list of Kalshi markets (ticker: question), "
    "identify if the news is relevant to any market and output ONLY valid JSON:\n"
    '{"ticker":"TICKER","direction":"yes"|"no","confidence":0.00-1.00,"reason":"<10 words"}\n'
    "Rules:\n"
    "- Match to the SINGLE most relevant market only.\n"
    "- If no market is clearly affected, output: "
    '{"ticker":"","direction":"no","confidence":0.0,"reason":"no match"}\n'
    "- confidence=1.0 means near-certain. confidence<0.5 means weak signal.\n"
    "- Output ONLY the JSON object. No markdown. No explanation."
)

# Regex to extract JSON from the response (handles any surrounding whitespace)
_JSON_RE = re.compile(r'\{.*?\}', re.DOTALL)


class SignalAnalyzer:
    """
    Wraps the Anthropic AsyncAnthropic client for low-latency signal analysis.

    Usage:
        analyzer = SignalAnalyzer(api_key="sk-ant-...")
        signals = await analyzer.analyze(raw_item, ["FED-RATE-MAR24", "CPI-ABOVE-3"])
    """

    MODEL = "claude-haiku-4-5-20251001"
    MAX_TOKENS = 150  # one JSON object is well under this
    TEMPERATURE = 0.0  # deterministic — we want the same answer for same input

    def __init__(self, api_key: str) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key)

    async def analyze(
        self,
        item: RawItem,
        tickers: List[str],
        market_titles: Optional[dict[str, str]] = None,
    ) -> List[Signal]:
        """
        Analyze a single raw news item against a list of Kalshi market tickers.

        Args:
            item:          The raw news item from any ingestion source.
            tickers:       List of Kalshi market tickers to consider.
            market_titles: Optional dict of ticker → title for better context.
                           If None, only tickers are sent.

        Returns:
            List of Signal objects (zero or one element currently).
        """
        if not tickers:
            return []

        text = item.full_text[:1200]  # cap at ~300 tokens for speed
        if not text:
            return []

        user_prompt = self._build_user_prompt(text, tickers, market_titles)

        try:
            t0 = time.time_ns()
            response = await self._client.messages.create(
                model=self.MODEL,
                max_tokens=self.MAX_TOKENS,
                temperature=self.TEMPERATURE,
                system=[
                    {
                        "type": "text",
                        "text": _SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},  # server-side cache
                    }
                ],
                messages=[{"role": "user", "content": user_prompt}],
            )
            latency_ms = (time.time_ns() - t0) / 1_000_000
            logger.debug("Claude API latency: %.1fms", latency_ms)

        except anthropic.APIError as exc:
            logger.error("Claude API error: %s", exc)
            return []

        return self._parse_response(response, item, tickers)

    # ── Prompt Construction ───────────────────────────────────────────────────

    @staticmethod
    def _build_user_prompt(
        text: str,
        tickers: List[str],
        market_titles: Optional[dict[str, str]],
    ) -> str:
        """
        Build the compact user prompt.
        Format:
            MARKETS:
            FED-RATE-MAR24: Will the Fed raise rates in March 2024?
            CPI-ABOVE-3: Will CPI be above 3% in February?

            NEWS: <snippet>
        """
        lines = ["MARKETS:"]
        for ticker in tickers:
            title = (market_titles or {}).get(ticker, ticker)
            lines.append(f"{ticker}: {title}")
        lines.append("")
        lines.append(f"NEWS: {text}")
        return "\n".join(lines)

    # ── Response Parsing ──────────────────────────────────────────────────────

    def _parse_response(
        self,
        response,
        item: RawItem,
        tickers: List[str],
    ) -> List[Signal]:
        """Extract and validate JSON from the model response."""
        raw_text = ""
        for block in response.content:
            if hasattr(block, "text"):
                raw_text += block.text

        raw_text = raw_text.strip()
        logger.debug("Claude raw response: %s", raw_text[:300])

        # Extract JSON object
        match = _JSON_RE.search(raw_text)
        if not match:
            logger.warning("No JSON in Claude response: %s", raw_text[:200])
            return []

        try:
            data = json.loads(match.group())
        except json.JSONDecodeError as exc:
            logger.warning("JSON parse error: %s | raw=%s", exc, raw_text[:200])
            return []

        ticker = data.get("ticker", "").strip()
        confidence = float(data.get("confidence", 0.0))
        direction = data.get("direction", "no")
        reason = data.get("reason", "")

        # Validate extracted fields
        if not ticker or ticker not in tickers:
            logger.debug("No matching ticker in response (got '%s')", ticker)
            return []

        if direction not in ("yes", "no"):
            direction = "no"
            confidence = 0.0

        confidence = max(0.0, min(1.0, confidence))

        signal = Signal(
            raw_item=item,
            ticker=ticker,
            direction=direction,
            confidence=confidence,
            reason=reason,
        )
        return [signal]

    async def analyze_batch(
        self,
        items: List[RawItem],
        tickers: List[str],
        market_titles: Optional[dict[str, str]] = None,
    ) -> List[Signal]:
        """
        Analyze multiple items concurrently (up to 5 in parallel to avoid rate limits).
        """
        import asyncio
        semaphore = asyncio.Semaphore(5)

        async def bounded(item: RawItem) -> List[Signal]:
            async with semaphore:
                return await self.analyze(item, tickers, market_titles)

        results = await asyncio.gather(*[bounded(i) for i in items])
        return [sig for batch in results for sig in batch]
