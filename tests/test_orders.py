"""
tests/test_orders.py
─────────────────────
Unit tests for order construction, risk management, and models.
No live network calls — all Kalshi API interactions are mocked.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.kalshi.models import Market, OrderRequest, OrderResponse, RawItem, Signal
from src.kalshi.orders import build_fok_order, build_limit_order, estimate_cost, estimate_max_profit
from src.execution.risk import (
    DryRunGuard,
    ExposureLimitError,
    KillSwitch,
    KillSwitchEngagedError,
    MaxExposureGuard,
    RiskManager,
    SlippageError,
    SlippageGuard,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture()
def sample_market() -> Market:
    return Market(
        ticker="FED-RATE-MAR24",
        title="Will the Fed raise rates in March 2024?",
        status="open",
        yes_ask=45,
        yes_bid=42,
        no_ask=56,
        no_bid=53,
        volume=10_000,
        open_interest=500,
        close_time=datetime(2024, 3, 20, 18, 0, tzinfo=timezone.utc),
    )


@pytest.fixture()
def sample_signal() -> Signal:
    item = RawItem(
        source="rss:reuters_top",
        url="https://reuters.com/article/123",
        headline="Fed signals pause in rate hike cycle",
        body="Federal Reserve Chair Powell indicated the central bank may pause.",
        arrived_at_ns=time.time_ns(),
    )
    return Signal(
        raw_item=item,
        ticker="FED-RATE-MAR24",
        direction="yes",
        confidence=0.82,
        reason="Fed signals pause indicating rate hike",
    )


# ── Order Construction ────────────────────────────────────────────────────────

class TestOrderConstruction:
    def test_build_limit_order_yes(self, sample_signal, sample_market) -> None:
        order = build_limit_order(sample_signal, sample_market, count=5)
        assert order.ticker == "FED-RATE-MAR24"
        assert order.side == "yes"
        assert order.action == "buy"
        assert order.type == "limit"
        assert order.count == 5
        assert order.limit_price == 45  # yes_ask, no offset
        assert order.time_in_force == "gtc"

    def test_build_limit_order_no(self, sample_market) -> None:
        item = RawItem(source="rss:test", headline="Test")
        signal = Signal(
            raw_item=item, ticker="FED-RATE-MAR24",
            direction="no", confidence=0.7, reason="test"
        )
        order = build_limit_order(signal, sample_market, count=3)
        assert order.side == "no"
        assert order.limit_price == 56  # no_ask

    def test_price_offset_positive(self, sample_signal, sample_market) -> None:
        order = build_limit_order(sample_signal, sample_market, count=1, price_offset_cents=2)
        assert order.limit_price == 47  # 45 + 2

    def test_price_offset_clamps_to_99(self, sample_signal, sample_market) -> None:
        order = build_limit_order(sample_signal, sample_market, count=1, price_offset_cents=60)
        assert order.limit_price == 99

    def test_price_offset_clamps_to_1(self, sample_signal, sample_market) -> None:
        order = build_limit_order(sample_signal, sample_market, count=1, price_offset_cents=-50)
        assert order.limit_price == 1

    def test_build_fok_order(self, sample_signal, sample_market) -> None:
        order = build_fok_order(sample_signal, sample_market, count=2)
        assert order.time_in_force == "fok"
        assert order.limit_price == 46  # yes_ask(45) + default_offset(1)

    def test_no_ask_raises_on_zero_price(self, sample_signal) -> None:
        market = Market(
            ticker="FED-RATE-MAR24", title="Test", status="open",
            yes_ask=0, yes_bid=0, no_ask=0, no_bid=0,
            volume=0, close_time=datetime(2024, 12, 31, tzinfo=timezone.utc),
        )
        with pytest.raises(ValueError, match="No ask available"):
            build_limit_order(sample_signal, market, count=1)

    def test_estimate_cost(self) -> None:
        item = RawItem(source="test", headline="test")
        signal = Signal(raw_item=item, ticker="X", direction="yes", confidence=0.8, reason="")
        market = Market(
            ticker="X", title="X", status="open",
            yes_ask=60, yes_bid=58, no_ask=41, no_bid=39,
            volume=100, close_time=datetime(2024, 12, 31, tzinfo=timezone.utc),
        )
        order = build_limit_order(signal, market, count=10)
        assert estimate_cost(order) == pytest.approx(6.0)  # 10 × 60¢ = $6.00

    def test_estimate_max_profit(self) -> None:
        item = RawItem(source="test", headline="test")
        signal = Signal(raw_item=item, ticker="X", direction="yes", confidence=0.8, reason="")
        market = Market(
            ticker="X", title="X", status="open",
            yes_ask=60, yes_bid=58, no_ask=41, no_bid=39,
            volume=100, close_time=datetime(2024, 12, 31, tzinfo=timezone.utc),
        )
        order = build_limit_order(signal, market, count=10)
        assert estimate_max_profit(order) == pytest.approx(4.0)  # 10 × 40¢


# ── Risk Management ───────────────────────────────────────────────────────────

class TestKillSwitch:
    def test_initially_disengaged(self) -> None:
        ks = KillSwitch()
        assert not ks.is_engaged

    def test_engage_disengages(self) -> None:
        ks = KillSwitch()
        ks.engage()
        assert ks.is_engaged
        ks.disengage()
        assert not ks.is_engaged

    def test_assert_raises_when_engaged(self) -> None:
        ks = KillSwitch()
        ks.engage()
        with pytest.raises(KillSwitchEngagedError):
            ks.assert_not_engaged()

    def test_toggle(self) -> None:
        ks = KillSwitch()
        assert ks.toggle() is True   # engaged
        assert ks.toggle() is False  # disengaged


class TestMaxExposureGuard:
    def test_passes_under_cap(self) -> None:
        guard = MaxExposureGuard(max_total_contracts=100)
        guard.check(50)  # should not raise

    def test_raises_at_cap(self) -> None:
        guard = MaxExposureGuard(max_total_contracts=10)
        guard.record_fill("FED-RATE-MAR24", 8)
        with pytest.raises(ExposureLimitError):
            guard.check(5)  # 8 + 5 = 13 > 10

    def test_record_fill_increments(self) -> None:
        guard = MaxExposureGuard(100)
        guard.record_fill("A", 5)
        guard.record_fill("A", 3)
        guard.record_fill("B", 10)
        assert guard.total_open == 18


class TestSlippageGuard:
    def test_passes_within_threshold(self, sample_signal, sample_market) -> None:
        # signal confidence=0.82 → implied=82¢; yes_ask=45 → slippage = 45-82 = -37 (negative, good)
        guard = SlippageGuard(slippage_max_cents=3)
        guard.check(sample_signal, sample_market)  # should not raise

    def test_raises_when_market_moved(self, sample_market) -> None:
        item = RawItem(source="test", headline="test")
        signal = Signal(
            raw_item=item, ticker="FED-RATE-MAR24",
            direction="yes", confidence=0.40,  # implied=40¢
            reason="test"
        )
        # yes_ask=45; slippage = 45-40 = 5 > max=3
        guard = SlippageGuard(slippage_max_cents=3)
        with pytest.raises(SlippageError):
            guard.check(signal, sample_market)

    def test_zero_ask_raises(self, sample_signal) -> None:
        market = Market(
            ticker="FED-RATE-MAR24", title="Test", status="open",
            yes_ask=0, yes_bid=0, no_ask=0, no_bid=0,
            volume=0, close_time=datetime(2024, 12, 31, tzinfo=timezone.utc),
        )
        guard = SlippageGuard(slippage_max_cents=3)
        with pytest.raises(SlippageError):
            guard.check(sample_signal, market)


class TestDryRunGuard:
    def test_intercept_returns_mock_response(self, sample_signal, sample_market) -> None:
        item = RawItem(source="test", headline="test")
        signal = Signal(raw_item=item, ticker="FED-RATE-MAR24", direction="yes", confidence=0.9, reason="")
        order = build_limit_order(signal, sample_market, count=5)
        guard = DryRunGuard(enabled=True)
        response = guard.intercept(order)
        assert response.is_dry_run is True
        assert response.order_id.startswith("DRY-RUN")
        assert response.filled_count == 5


# ── Pydantic Models ───────────────────────────────────────────────────────────

class TestModels:
    def test_order_request_validation(self) -> None:
        req = OrderRequest(
            ticker="FED-RATE-MAR24",
            action="buy",
            side="yes",
            count=5,
            limit_price=45,
        )
        payload = req.to_api_payload()
        assert payload["ticker"] == "FED-RATE-MAR24"
        assert payload["limit_price"] == 45
        assert payload["time_in_force"] == "gtc"

    def test_order_request_price_bounds(self) -> None:
        with pytest.raises(Exception):
            OrderRequest(
                ticker="X", action="buy", side="yes",
                count=1, limit_price=100  # must be ≤ 99
            )
        with pytest.raises(Exception):
            OrderRequest(
                ticker="X", action="buy", side="yes",
                count=1, limit_price=0  # must be ≥ 1
            )

    def test_raw_item_full_text(self) -> None:
        item = RawItem(source="test", headline="Hello", body="World")
        assert item.full_text == "Hello World"

    def test_raw_item_full_text_empty_body(self) -> None:
        item = RawItem(source="test", headline="Hello", body="")
        assert item.full_text == "Hello"

    def test_signal_ingest_to_analyze_ms(self) -> None:
        t0 = time.time_ns()
        item = RawItem(source="test", headline="test", arrived_at_ns=t0)
        sig = Signal(
            raw_item=item,
            ticker="X",
            direction="yes",
            confidence=0.9,
            reason="test",
            analyzed_at_ns=t0 + 150_000_000,  # +150ms
        )
        assert sig.ingest_to_analyze_ms == pytest.approx(150.0, rel=1e-3)
