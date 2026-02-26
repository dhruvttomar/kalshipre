"""
src/utils/database.py
──────────────────────
Async SQLite store using aiosqlite.

Tables:
  signals  — every analyzed signal (whether traded or not)
  trades   — every order attempt (including dry runs)

Both tables support efficient backtesting queries:
  - Filter by ticker, direction, confidence band, time window
  - Join signals → trades on signal_id to measure P&L vs signal quality
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List, Optional

import aiosqlite

from src.kalshi.models import OrderResponse, Signal
from src.utils.latency import LatencyTracker

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS signals (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              INTEGER NOT NULL,          -- Unix ms
    source          TEXT    NOT NULL,
    ticker          TEXT    NOT NULL,
    direction       TEXT    NOT NULL,
    confidence      REAL    NOT NULL,
    reason          TEXT,
    headline        TEXT,
    url             TEXT,
    arrived_ns      INTEGER,
    analyzed_ns     INTEGER,
    ingest_ms       REAL,                      -- ingest→analyze latency
    raw_json        TEXT                       -- full RawItem JSON
);

CREATE TABLE IF NOT EXISTS trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              INTEGER NOT NULL,          -- Unix ms
    signal_id       INTEGER REFERENCES signals(id),
    ticker          TEXT    NOT NULL,
    side            TEXT    NOT NULL,
    action          TEXT    NOT NULL,
    count           INTEGER NOT NULL,
    limit_price     INTEGER NOT NULL,
    order_id        TEXT,
    order_status    TEXT,
    filled_count    INTEGER DEFAULT 0,
    dry_run         INTEGER NOT NULL DEFAULT 1,
    latency_json    TEXT,                      -- full latency report
    total_latency_ms REAL
);

CREATE INDEX IF NOT EXISTS idx_signals_ticker ON signals(ticker);
CREATE INDEX IF NOT EXISTS idx_signals_ts     ON signals(ts);
CREATE INDEX IF NOT EXISTS idx_trades_ticker  ON trades(ticker);
CREATE INDEX IF NOT EXISTS idx_trades_ts      ON trades(ts);
"""


class Database:
    """
    Async SQLite interface for signal and trade persistence.

    Usage:
        db = await Database.create(Path("data/trades.db"))
        await db.save_signal(signal)
        await db.save_trade(signal, response, tracker)
        await db.close()
    """

    def __init__(self, conn: aiosqlite.Connection, path: Path) -> None:
        self._conn = conn
        self.path = path

    @classmethod
    async def create(cls, path: Path = Path("data/trades.db")) -> "Database":
        """Open (or create) the database and initialize schema."""
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(path))
        conn.row_factory = aiosqlite.Row
        await conn.executescript(_SCHEMA_SQL)
        await conn.commit()
        logger.info("Database initialized at %s", path)
        return cls(conn, path)

    async def close(self) -> None:
        await self._conn.close()

    # ── Write ─────────────────────────────────────────────────────────────────

    async def save_signal(self, signal: Signal) -> int:
        """
        Persist a signal. Returns the new row ID.
        Called for every analyzed signal, regardless of whether we trade.
        """
        now_ms = int(time.time() * 1000)
        raw_json = signal.raw_item.model_dump_json()

        cursor = await self._conn.execute(
            """
            INSERT INTO signals
              (ts, source, ticker, direction, confidence, reason,
               headline, url, arrived_ns, analyzed_ns, ingest_ms, raw_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                now_ms,
                signal.raw_item.source,
                signal.ticker,
                signal.direction,
                signal.confidence,
                signal.reason,
                signal.raw_item.headline,
                signal.raw_item.url,
                signal.raw_item.arrived_at_ns,
                signal.analyzed_at_ns,
                signal.ingest_to_analyze_ms,
                raw_json,
            ),
        )
        await self._conn.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_trade(
        self,
        signal: Signal,
        response: OrderResponse,
        tracker: LatencyTracker,
        signal_id: Optional[int] = None,
    ) -> int:
        """Persist a trade (real or dry-run) linked to its originating signal."""
        now_ms = int(time.time() * 1000)
        latency_report = tracker.report()

        cursor = await self._conn.execute(
            """
            INSERT INTO trades
              (ts, signal_id, ticker, side, action, count, limit_price,
               order_id, order_status, filled_count, dry_run,
               latency_json, total_latency_ms)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                now_ms,
                signal_id,
                response.ticker,
                response.side,
                response.action,
                response.count,
                response.limit_price,
                response.order_id,
                response.status,
                response.filled_count,
                int(response.is_dry_run),
                json.dumps(latency_report),
                latency_report.get("total_ms"),
            ),
        )
        await self._conn.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    # ── Read (backtesting queries) ────────────────────────────────────────────

    async def get_signals(
        self,
        ticker: Optional[str] = None,
        min_confidence: float = 0.0,
        limit: int = 100,
    ) -> List[dict]:
        """Fetch signals for backtesting / dashboard review."""
        query = "SELECT * FROM signals WHERE confidence >= ?"
        params: list = [min_confidence]
        if ticker:
            query += " AND ticker = ?"
            params.append(ticker)
        query += " ORDER BY ts DESC LIMIT ?"
        params.append(limit)

        async with self._conn.execute(query, params) as cur:
            rows = await cur.fetchall()
        return [dict(row) for row in rows]

    async def get_trades(
        self,
        ticker: Optional[str] = None,
        dry_run_only: bool = False,
        limit: int = 100,
    ) -> List[dict]:
        """Fetch trade records for review or backtesting."""
        query = "SELECT * FROM trades WHERE 1=1"
        params: list = []
        if ticker:
            query += " AND ticker = ?"
            params.append(ticker)
        if dry_run_only:
            query += " AND dry_run = 1"
        query += " ORDER BY ts DESC LIMIT ?"
        params.append(limit)

        async with self._conn.execute(query, params) as cur:
            rows = await cur.fetchall()
        return [dict(row) for row in rows]

    async def signal_stats(self, ticker: Optional[str] = None) -> dict:
        """Aggregate signal statistics for the dashboard."""
        filter_clause = f"WHERE ticker = '{ticker}'" if ticker else ""
        async with self._conn.execute(
            f"""
            SELECT
                COUNT(*)           AS total,
                SUM(CASE WHEN direction='yes' THEN 1 ELSE 0 END) AS yes_count,
                SUM(CASE WHEN direction='no'  THEN 1 ELSE 0 END) AS no_count,
                AVG(confidence)    AS avg_confidence,
                AVG(ingest_ms)     AS avg_ingest_ms
            FROM signals {filter_clause}
            """
        ) as cur:
            row = await cur.fetchone()
        return dict(row) if row else {}
