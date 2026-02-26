"""
src/utils/latency.py
─────────────────────
Nanosecond-precision latency tracker for the full signal pipeline.

Tracks timestamps at each stage:
  ingested   → when RawItem was created by the ingester
  analyzed   → after LLM response received
  pre_order  → immediately before placing the order
  post_order → immediately after order response received

Computes deltas in microseconds for sub-millisecond visibility.
"""
from __future__ import annotations

import logging
import time
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Pipeline stage names in order — used for delta computation
STAGES = ["ingested", "analyzed", "pre_order", "post_order"]


class LatencyTracker:
    """
    Tracks ns-precision timestamps across the trading pipeline.

    Usage:
        tracker = LatencyTracker()
        tracker.mark("ingested", item.arrived_at_ns)
        # ... LLM call ...
        tracker.mark("analyzed")
        # ... order logic ...
        tracker.mark("pre_order")
        response = await client.place_order(...)
        tracker.mark("post_order")
        tracker.log_report("FED-RATE-MAR24")
    """

    def __init__(self) -> None:
        self._marks: Dict[str, int] = {}

    def mark(self, stage: str, ns: Optional[int] = None) -> None:
        """
        Record a timestamp for a pipeline stage.

        Args:
            stage: Stage name (e.g. "ingested", "analyzed", "pre_order", "post_order").
            ns:    Override timestamp in nanoseconds. Defaults to time.time_ns().
        """
        self._marks[stage] = ns if ns is not None else time.time_ns()

    def delta_ms(self, from_stage: str, to_stage: str) -> Optional[float]:
        """
        Compute milliseconds elapsed between two stages.
        Returns None if either stage was not recorded.
        """
        t0 = self._marks.get(from_stage)
        t1 = self._marks.get(to_stage)
        if t0 is None or t1 is None:
            return None
        return (t1 - t0) / 1_000_000

    def delta_us(self, from_stage: str, to_stage: str) -> Optional[float]:
        """Microsecond delta between two stages."""
        ms = self.delta_ms(from_stage, to_stage)
        return ms * 1000 if ms is not None else None

    def total_ms(self) -> Optional[float]:
        """Total pipeline time from first to last recorded stage."""
        if len(self._marks) < 2:
            return None
        return (max(self._marks.values()) - min(self._marks.values())) / 1_000_000

    def report(self) -> dict:
        """Return a dict of stage → delta_ms pairs for all consecutive stages."""
        result: dict = {}
        ordered = [s for s in STAGES if s in self._marks]
        for i in range(len(ordered) - 1):
            key = f"{ordered[i]}→{ordered[i+1]}"
            result[key] = self.delta_ms(ordered[i], ordered[i + 1])
        result["total_ms"] = self.total_ms()
        return result

    def log_report(self, ticker: str = "") -> None:
        """Log the full latency breakdown at INFO level."""
        rep = self.report()
        parts = [f"{k}={v:.2f}ms" for k, v in rep.items() if v is not None]
        label = f"[{ticker}] " if ticker else ""
        logger.info("%sLatency: %s", label, " | ".join(parts))

    def summary_line(self) -> str:
        """One-line summary for dashboard display."""
        rep = self.report()
        parts = []
        if "ingested→analyzed" in rep and rep["ingested→analyzed"] is not None:
            parts.append(f"ingest→analyze {rep['ingested→analyzed']:.0f}ms")
        if "pre_order→post_order" in rep and rep["pre_order→post_order"] is not None:
            parts.append(f"order_rtt {rep['pre_order→post_order']:.0f}ms")
        total = rep.get("total_ms")
        if total is not None:
            parts.append(f"total {total:.0f}ms")
        return " | ".join(parts) if parts else "no data"
