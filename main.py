"""
main.py
────────
Async entry point for the Kalshi News-Trading Bot.

Wires all components together and runs them concurrently:
  - Ingestion ingesters (RSS, Nitter, Fed) → shared asyncio.Queue
  - ExecutionEngine consuming from the queue
  - Market price refresh loop (keeps dashboard current)
  - Rich CLI dashboard

Usage:
    # Always starts in DRY RUN mode — confirm your config before going live.
    python main.py

    # To use a specific .env file:
    ENV_FILE=config/.env.prod python main.py
"""
from __future__ import annotations

import asyncio
import logging
import signal as os_signal
import sys
from pathlib import Path
from typing import List

# ── Load settings FIRST (raises on missing required vars) ─────────────────────
try:
    from config.settings import settings
except Exception as exc:
    print(f"\n[ERROR] Failed to load config: {exc}")
    print("Copy config/.env.example → .env and fill in your credentials.\n")
    sys.exit(1)

settings.configure_logging()
logger = logging.getLogger(__name__)

# ── Component imports ──────────────────────────────────────────────────────────
from src.kalshi.auth import KalshiAuth
from src.kalshi.client import KalshiClient
from src.execution.risk import RiskManager
from src.execution.engine import ExecutionEngine
from src.ingestion.rss_scraper import RSSIngester
from src.ingestion.twitter_scraper import NitterIngester
from src.ingestion.fed_scraper import FedScraper
from src.signal.analyzer import SignalAnalyzer
from src.utils.database import Database
from src.dashboard.cli import Dashboard


async def market_refresh_loop(
    kalshi: KalshiClient,
    dashboard: Dashboard,
    tickers: List[str],
    interval: float = 2.0,
) -> None:
    """
    Periodically fetch live market prices and push to the dashboard.
    This keeps the Bid/Ask columns current without blocking the main pipeline.
    """
    while True:
        for ticker in tickers:
            try:
                market = await kalshi.get_market(ticker)
                dashboard.update_market(ticker, market)
            except Exception as exc:
                logger.debug("Market refresh error for %s: %s", ticker, exc)
        await asyncio.sleep(interval)


async def main() -> None:
    logger.info("=" * 60)
    logger.info("Kalshi News-Trading Bot starting up")
    logger.info("Mode: %s", "DRY RUN" if settings.dry_run else "*** LIVE TRADING ***")
    logger.info("Confidence threshold: %.2f", settings.confidence_threshold)
    logger.info("Max contracts per trade: %d", settings.max_contracts_per_trade)
    logger.info("=" * 60)

    if not settings.dry_run:
        logger.warning(
            "LIVE TRADING IS ENABLED. Real orders will be placed. "
            "Ensure DRY_RUN=False is intentional."
        )

    # ── Initialize components ────────────────────────────────────────────────
    db = await Database.create(settings.database_path)

    auth = KalshiAuth(
        api_key_id=settings.kalshi_api_key_id,
        private_key_path=settings.kalshi_private_key_path,
    )
    kalshi = KalshiClient(auth=auth, base_url=settings.kalshi_base_url)
    await kalshi.open()

    risk = RiskManager.from_settings(settings)
    analyzer = SignalAnalyzer(api_key=settings.anthropic_api_key)
    dashboard = Dashboard(risk_manager=risk, settings=settings)

    # Sync initial positions (for exposure tracking)
    try:
        positions = await kalshi.get_positions()
        risk.exposure.update_from_positions(positions)
        logger.info("Loaded %d existing positions.", len(positions))
    except Exception as exc:
        logger.warning("Could not load positions: %s", exc)

    # Wire execution engine → dashboard callback
    engine = ExecutionEngine(
        kalshi=kalshi,
        risk=risk,
        analyzer=analyzer,
        db=db,
        settings=settings,
        on_signal=lambda sig, resp: (
            dashboard.update_signal(sig, resp),
            dashboard.update_latency(
                engine.last_latency.summary_line() if engine.last_latency else ""
            ),
        )[0],
    )

    # ── Ingestion setup ────────────────────────────────────────────────────────
    queue: asyncio.Queue = asyncio.Queue(maxsize=500)

    ingesters = [
        RSSIngester(poll_interval_seconds=settings.rss_poll_interval_seconds),
        NitterIngester(
            accounts=settings.twitter_accounts,
            nitter_instance=settings.nitter_instance,
            poll_interval_seconds=10.0,
        ),
        FedScraper(poll_interval_seconds=3.0),
    ]

    # ── Graceful shutdown handler ──────────────────────────────────────────────
    shutdown_event = asyncio.Event()

    def _handle_signal(sig) -> None:
        logger.warning("Signal %s received — initiating graceful shutdown.", sig)
        dashboard.request_quit()
        shutdown_event.set()

    loop = asyncio.get_running_loop()
    for sig in (os_signal.SIGINT, os_signal.SIGTERM):
        loop.add_signal_handler(sig, lambda s=sig: _handle_signal(s))

    # ── Launch all tasks ───────────────────────────────────────────────────────
    tasks = [
        asyncio.create_task(ingester.run(queue), name=f"ingester:{ingester.name}")
        for ingester in ingesters
    ]
    tasks.append(asyncio.create_task(engine.consume(queue), name="engine"))
    tasks.append(asyncio.create_task(dashboard.run(), name="dashboard"))

    if settings.watched_tickers:
        tasks.append(
            asyncio.create_task(
                market_refresh_loop(kalshi, dashboard, settings.watched_tickers),
                name="market_refresh",
            )
        )

    logger.info("All tasks running. Press [K] to toggle kill switch, [Q] to quit.")

    # Wait until dashboard quits or shutdown signal received
    await shutdown_event.wait()

    # ── Teardown ──────────────────────────────────────────────────────────────
    logger.info("Shutting down...")
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    await kalshi.close()
    await db.close()
    logger.info("Shutdown complete.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
