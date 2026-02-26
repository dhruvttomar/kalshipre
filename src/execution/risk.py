"""
src/execution/risk.py
─────────────────────
All risk management logic, executed before every order attempt:

  KillSwitch     — asyncio.Event; when set, all orders are blocked.
  MaxExposure    — cap on total open contracts across all positions.
  SlippageGuard  — abort if market has moved past our acceptable entry.
  DryRunGuard    — intercepts orders in dry-run mode and returns mock fills.

RiskManager composes all of the above into a single pre-order gate.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List

from src.kalshi.models import Market, OrderRequest, OrderResponse, Position, Signal

logger = logging.getLogger(__name__)


# ── Kill Switch ───────────────────────────────────────────────────────────────

class KillSwitch:
    """
    Thread/task-safe kill switch using asyncio.Event.
    When engaged, all order placement is blocked immediately.

    Toggle via dashboard 'K' key or programmatically.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()

    @property
    def is_engaged(self) -> bool:
        return self._event.is_set()

    def engage(self) -> None:
        logger.critical("KILL SWITCH ENGAGED — all order placement halted.")
        self._event.set()

    def disengage(self) -> None:
        logger.warning("Kill switch disengaged — order placement resumed.")
        self._event.clear()

    def toggle(self) -> bool:
        """Toggle and return new state (True = engaged)."""
        if self.is_engaged:
            self.disengage()
        else:
            self.engage()
        return self.is_engaged

    def assert_not_engaged(self) -> None:
        """Raise if kill switch is active."""
        if self.is_engaged:
            raise KillSwitchEngagedError("Kill switch is engaged. No orders allowed.")


class KillSwitchEngagedError(RuntimeError):
    pass


# ── Max Exposure ──────────────────────────────────────────────────────────────

class MaxExposureGuard:
    """
    Tracks total open contracts across all markets.
    Blocks new orders when the total would exceed the configured cap.
    """

    def __init__(self, max_total_contracts: int) -> None:
        self._cap = max_total_contracts
        self._open_contracts: Dict[str, int] = {}  # ticker → open qty

    def update_from_positions(self, positions: List[Position]) -> None:
        """Sync in-memory state from the Kalshi positions endpoint."""
        self._open_contracts = {p.ticker: p.quantity for p in positions}

    def record_fill(self, ticker: str, count: int) -> None:
        self._open_contracts[ticker] = self._open_contracts.get(ticker, 0) + count

    @property
    def total_open(self) -> int:
        return sum(self._open_contracts.values())

    def check(self, proposed_count: int) -> None:
        """Raise ExposureLimitError if adding proposed_count would breach cap."""
        new_total = self.total_open + proposed_count
        if new_total > self._cap:
            raise ExposureLimitError(
                f"Order of {proposed_count} contracts would bring total to "
                f"{new_total} (cap={self._cap}). Rejected."
            )
        logger.debug("Exposure check passed: %d + %d = %d ≤ %d", self.total_open, proposed_count, new_total, self._cap)


class ExposureLimitError(RuntimeError):
    pass


# ── Slippage Guard ────────────────────────────────────────────────────────────

class SlippageGuard:
    """
    Rejects the order if the market has already moved past our acceptable range.

    Logic:
      For a BUY YES signal, we compute the 'expected entry' from the signal
      confidence (confidence × 100 cents). If the current ask is more than
      `slippage_max_cents` above that, we abort.
    """

    def __init__(self, slippage_max_cents: int) -> None:
        self._max = slippage_max_cents

    def check(self, signal: Signal, market: Market) -> None:
        """Raise SlippageError if slippage exceeds the configured cap."""
        side = signal.direction
        implied_fair = round(signal.confidence * 100)  # cents

        if side == "yes":
            current_ask = market.yes_ask
        else:
            current_ask = market.no_ask

        if current_ask == 0:
            raise SlippageError(f"No ask price available for {side} side of {market.ticker}.")

        slippage = current_ask - implied_fair
        logger.debug(
            "Slippage check %s: implied=%d¢ current_ask=%d¢ slippage=%d¢ max=%d¢",
            market.ticker, implied_fair, current_ask, slippage, self._max,
        )

        if slippage > self._max:
            raise SlippageError(
                f"Slippage on {market.ticker} {side.upper()}: "
                f"implied_fair={implied_fair}¢, current_ask={current_ask}¢, "
                f"slippage={slippage}¢ > max={self._max}¢. Order aborted."
            )


class SlippageError(RuntimeError):
    pass


# ── Dry Run Guard ─────────────────────────────────────────────────────────────

class DryRunGuard:
    """
    When dry_run=True, intercepts place_order() calls and returns mock fills.
    Logs everything as if the trade happened.
    """

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def intercept(self, req: OrderRequest) -> OrderResponse:
        """Return a mock OrderResponse without touching the Kalshi API."""
        from src.kalshi.orders import log_order_summary
        log_order_summary(req, label="DRY RUN")
        return OrderResponse.dry_run(req)


# ── Composed Risk Manager ─────────────────────────────────────────────────────

@dataclass
class RiskManager:
    """
    Single entry point for all pre-order risk checks.

    Usage in ExecutionEngine:
        risk.gate(signal, market, count)  → raises on any violation
        response = risk.dry_run.intercept(order)  # if dry_run enabled
    """
    kill_switch: KillSwitch = field(default_factory=KillSwitch)
    exposure: MaxExposureGuard = field(default_factory=lambda: MaxExposureGuard(500))
    slippage: SlippageGuard = field(default_factory=lambda: SlippageGuard(3))
    dry_run: DryRunGuard = field(default_factory=lambda: DryRunGuard(True))

    @classmethod
    def from_settings(cls, settings) -> "RiskManager":
        return cls(
            kill_switch=KillSwitch(),
            exposure=MaxExposureGuard(settings.max_contracts_per_trade * 50),
            slippage=SlippageGuard(settings.slippage_max_cents),
            dry_run=DryRunGuard(settings.dry_run),
        )

    def gate(self, signal: Signal, market: Market, proposed_count: int) -> None:
        """
        Run all pre-order checks in sequence.
        Raises the first violation encountered; calling code catches specific errors.
        """
        self.kill_switch.assert_not_engaged()
        self.slippage.check(signal, market)
        self.exposure.check(proposed_count)

    @property
    def status_line(self) -> str:
        ks = "ON" if self.kill_switch.is_engaged else "OFF"
        mode = "DRY RUN" if self.dry_run.enabled else "LIVE"
        return f"[{mode}] | Kill Switch: {ks} | Open Contracts: {self.exposure.total_open}"
