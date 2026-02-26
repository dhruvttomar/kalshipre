"""
src/dashboard/cli.py
─────────────────────
Rich-based live CLI dashboard.

Layout:
┌──────────────────────────────────────────────────────────────────────┐
│         KALSHI NEWS-TRADING BOT  ·  [DRY RUN]  ·  Kill Switch: OFF  │
├──────────────────────────────────────────────────────────────────────┤
│  WATCHED MARKETS                                                      │
│  Ticker            │ Yes Bid  │ Yes Ask │ Signal    │ Confidence     │
│  FED-RATE-MAR24    │   42¢    │   45¢   │ YES ↑    │ ████████░░ 82% │
│  CPI-ABOVE-3-FEB   │   68¢    │   71¢   │  —       │ ░░░░░░░░░░  0% │
├──────────────────────────────────────────────────────────────────────┤
│  LATEST SIGNAL                                                        │
│  [reuters:rss] "Fed chair signals pause as inflation cools..."        │
│  Ticker: FED-RATE-MAR24 · Direction: YES · Confidence: 0.82          │
│  Latency: ingest→analyze 142ms | order_rtt 8ms | total 150ms         │
├──────────────────────────────────────────────────────────────────────┤
│  LAST TRADE                                                           │
│  [DRY RUN] BUY YES 10×  @  44¢  |  FED-RATE-MAR24  |  ORDER FILLED  │
├──────────────────────────────────────────────────────────────────────┤
│  [K] Toggle Kill Switch    [Q] Quit                                   │
└──────────────────────────────────────────────────────────────────────┘

Keyboard controls are handled via a background thread reading stdin.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from typing import Dict, List, Optional

from rich import box
from rich.align import Align
from rich.columns import Columns
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

logger = logging.getLogger(__name__)

_BAR_WIDTH = 10


def _confidence_bar(confidence: float, direction: str) -> Text:
    """Render a simple block-char confidence bar."""
    filled = round(confidence * _BAR_WIDTH)
    empty = _BAR_WIDTH - filled
    bar = "█" * filled + "░" * empty
    pct = f"{confidence * 100:.0f}%"
    label = direction.upper() if confidence > 0 else "—"

    color = "green" if direction == "yes" else "red" if direction == "no" else "dim"
    t = Text()
    t.append(bar, style=color)
    t.append(f"  {pct}  {label}", style=f"bold {color}")
    return t


class Dashboard:
    """
    Async-friendly Rich live dashboard.

    Signal and trade data are pushed from the ExecutionEngine via
    update_signal() and update_market_prices().

    run() starts the live display coroutine; keyboard input is
    handled in a daemon thread.
    """

    REFRESH_RATE = 1.0  # seconds

    def __init__(self, risk_manager, settings) -> None:
        self._risk = risk_manager
        self._settings = settings
        self._console = Console()
        self._quit = asyncio.Event()

        # Live state
        self._market_prices: Dict[str, dict] = {}   # ticker → {yes_bid, yes_ask, ...}
        self._latest_signal: Optional[object] = None
        self._latest_response: Optional[object] = None
        self._latest_latency: Optional[str] = None
        self._signal_history: List[dict] = []       # last 5 signals for history panel
        self._lock = threading.Lock()

        # Start keyboard listener thread
        self._kb_thread = threading.Thread(
            target=self._keyboard_listener, daemon=True
        )
        self._kb_thread.start()

    # ── Public update methods (called from ExecutionEngine callbacks) ──────────

    def update_signal(self, signal, response) -> None:
        """Called by ExecutionEngine after processing a signal."""
        with self._lock:
            self._latest_signal = signal
            self._latest_response = response
            # Keep rolling history
            entry = {
                "source": signal.raw_item.source,
                "headline": signal.raw_item.headline[:80],
                "ticker": signal.ticker,
                "direction": signal.direction,
                "confidence": signal.confidence,
                "reason": signal.reason,
                "ts": time.strftime("%H:%M:%S"),
            }
            self._signal_history.insert(0, entry)
            self._signal_history = self._signal_history[:5]

    def update_market(self, ticker: str, market) -> None:
        """Update live market price data for a ticker."""
        with self._lock:
            self._market_prices[ticker] = {
                "yes_bid": market.yes_bid,
                "yes_ask": market.yes_ask,
                "no_bid": market.no_bid,
                "no_ask": market.no_ask,
                "status": market.status,
            }

    def update_latency(self, latency_summary: str) -> None:
        with self._lock:
            self._latest_latency = latency_summary

    # ── Async run loop ─────────────────────────────────────────────────────────

    async def run(self) -> None:
        """Start the Rich live display. Runs until quit event is set."""
        with Live(
            self._render(),
            console=self._console,
            refresh_per_second=int(1 / self.REFRESH_RATE),
            screen=False,
        ) as live:
            while not self._quit.is_set():
                with self._lock:
                    renderable = self._render()
                live.update(renderable)
                await asyncio.sleep(self.REFRESH_RATE)

        self._console.print("\n[bold red]Dashboard stopped.[/bold red]")

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _render(self) -> Panel:
        """Build the full dashboard renderable."""
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="markets", size=max(4, len(self._settings.watched_tickers) + 3)),
            Layout(name="signal",  size=6),
            Layout(name="trade",   size=4),
            Layout(name="footer",  size=3),
        )

        layout["header"].update(self._render_header())
        layout["markets"].update(self._render_markets())
        layout["signal"].update(self._render_signal())
        layout["trade"].update(self._render_trade())
        layout["footer"].update(self._render_footer())

        return Panel(layout, border_style="blue", padding=(0, 1))

    def _render_header(self) -> Text:
        mode = "[bold red]LIVE[/bold red]" if not self._settings.dry_run else "[bold yellow]DRY RUN[/bold yellow]"
        ks_state = "[bold red]ON ⚠[/bold red]" if self._risk.kill_switch.is_engaged else "[green]OFF[/green]"
        exposure = self._risk.exposure.total_open
        ts = time.strftime("%H:%M:%S")
        t = Text.from_markup(
            f"  KALSHI NEWS-TRADING BOT  ·  {mode}  ·  Kill Switch: {ks_state}  "
            f"·  Open Contracts: {exposure}  ·  {ts}",
            justify="center",
        )
        return t

    def _render_markets(self) -> Panel:
        table = Table(
            box=box.SIMPLE_HEAD,
            expand=True,
            header_style="bold cyan",
            show_edge=False,
        )
        table.add_column("Ticker", style="bold white", min_width=20)
        table.add_column("Yes Bid", justify="right", min_width=8)
        table.add_column("Yes Ask", justify="right", min_width=8)
        table.add_column("No Ask", justify="right", min_width=8)
        table.add_column("Spread", justify="right", min_width=7)
        table.add_column("Signal Confidence", min_width=24)

        # Find latest signal ticker
        sig = self._latest_signal
        sig_ticker = sig.ticker if sig else None
        sig_confidence = sig.confidence if sig else 0.0
        sig_direction = sig.direction if sig else "no"

        tickers = self._settings.watched_tickers or list(self._market_prices.keys())
        if not tickers:
            table.add_row("[dim]No markets configured.[/dim]", *["—"] * 5)
        else:
            for ticker in tickers:
                prices = self._market_prices.get(ticker, {})
                yes_bid = f"{prices.get('yes_bid', '?')}¢"
                yes_ask = f"{prices.get('yes_ask', '?')}¢"
                no_ask = f"{prices.get('no_ask', '?')}¢"
                yb = prices.get("yes_bid", 0)
                ya = prices.get("yes_ask", 0)
                spread = f"{ya - yb}¢" if isinstance(yb, int) and isinstance(ya, int) else "—"

                if ticker == sig_ticker:
                    bar = _confidence_bar(sig_confidence, sig_direction)
                else:
                    bar = Text("░" * _BAR_WIDTH + "   0%  —", style="dim")

                table.add_row(ticker, yes_bid, yes_ask, no_ask, spread, bar)

        return Panel(table, title="[bold]WATCHED MARKETS[/bold]", border_style="cyan", padding=(0, 1))

    def _render_signal(self) -> Panel:
        sig = self._latest_signal
        if sig is None:
            content = Text("Waiting for signals...", style="dim italic")
        else:
            confidence_bar = _confidence_bar(sig.confidence, sig.direction)
            t = Text()
            t.append(f"[{sig.raw_item.source}] ", style="bold dim")
            t.append(f'"{sig.raw_item.headline[:100]}"\n', style="white")
            t.append(f"Ticker: ", style="dim")
            t.append(f"{sig.ticker}", style="bold yellow")
            t.append(f"  ·  Direction: ", style="dim")
            direction_style = "bold green" if sig.direction == "yes" else "bold red"
            t.append(f"{sig.direction.upper()}", style=direction_style)
            t.append(f"  ·  Confidence: ", style="dim")
            t.append(f"{sig.confidence:.2f}", style="bold")
            t.append(f"\nReason: {sig.reason}\n", style="italic dim")
            if self._latest_latency:
                t.append(f"Latency: {self._latest_latency}", style="dim cyan")
            content = t

        return Panel(content, title="[bold]LATEST SIGNAL[/bold]", border_style="green", padding=(0, 1))

    def _render_trade(self) -> Panel:
        resp = self._latest_response
        sig = self._latest_signal

        if resp is None:
            content = Text("No trades yet.", style="dim italic")
        else:
            mode = "[DRY RUN] " if resp.is_dry_run else "[LIVE] "
            status_style = "bold green" if resp.status == "filled" else "bold yellow"
            t = Text()
            t.append(mode, style="bold yellow" if resp.is_dry_run else "bold red")
            t.append(f"BUY {resp.side.upper()} ", style="bold white")
            t.append(f"{resp.filled_count}/{resp.count}× ", style="bold")
            t.append(f"@  {resp.limit_price}¢  |  ", style="cyan")
            t.append(f"{resp.ticker}  |  ", style="bold yellow")
            t.append(f"ORDER {resp.status.upper()}", style=status_style)
            if sig and sig.reason:
                t.append(f"\nReason: {sig.reason}", style="dim")
            content = t

        return Panel(content, title="[bold]LAST TRADE[/bold]", border_style="yellow", padding=(0, 1))

    def _render_footer(self) -> Text:
        return Text.from_markup(
            "  [bold][K][/bold] Toggle Kill Switch    "
            "[bold][Q][/bold] Quit",
            justify="center",
            style="dim",
        )

    # ── Keyboard Listener (daemon thread) ─────────────────────────────────────

    def _keyboard_listener(self) -> None:
        """
        Read single keystrokes from stdin (works on Unix/macOS).
        On Windows this requires a different approach (msvcrt).
        """
        import os
        import sys
        import termios
        import tty

        if not sys.stdin.isatty():
            return  # not an interactive terminal — skip

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while True:
                ch = sys.stdin.read(1).lower()
                if ch == 'k':
                    new_state = self._risk.kill_switch.toggle()
                    logger.warning("Kill switch toggled via keyboard: %s", "ON" if new_state else "OFF")
                elif ch == 'q':
                    logger.info("Quit key pressed.")
                    asyncio.get_event_loop().call_soon_threadsafe(self._quit.set)
                    break
        except Exception:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    def request_quit(self) -> None:
        """Programmatic quit (e.g. from signal handler)."""
        self._quit.set()
