"""
config/settings.py
──────────────────
Central configuration via Pydantic BaseSettings.
All values can be overridden via environment variables or a .env file.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Kalshi API ────────────────────────────────────────────────────────────
    kalshi_api_key_id: str = Field(..., description="Kalshi API key ID")
    kalshi_private_key_path: Path = Field(..., description="Path to RSA private key PEM")
    kalshi_base_url: str = Field(
        default="https://trading-api.kalshi.com/trade-api/v2",
        description="Kalshi REST API base URL",
    )

    # ── Anthropic ─────────────────────────────────────────────────────────────
    anthropic_api_key: str = Field(..., description="Anthropic API key")

    # ── Safety Controls ───────────────────────────────────────────────────────
    dry_run: bool = Field(
        default=True,
        description="If True, log orders but never place them. ALWAYS start here.",
    )
    max_contracts_per_trade: int = Field(
        default=10,
        ge=1,
        le=500,
        description="Hard cap on contracts per single order",
    )
    confidence_threshold: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Minimum LLM confidence to trigger execution",
    )
    slippage_max_cents: int = Field(
        default=3,
        ge=0,
        le=50,
        description="Max cents market can have moved vs our target before abort",
    )

    # ── News Ingestion ────────────────────────────────────────────────────────
    nitter_instance: str = Field(
        default="https://nitter.net",
        description="Nitter instance for X/Twitter scraping",
    )
    rss_poll_interval_seconds: float = Field(
        default=5.0,
        ge=1.0,
        description="How often to poll RSS feeds",
    )
    twitter_accounts: List[str] = Field(
        default=["federalreserve", "SecYellen", "WSJmarkets", "ReutersBiz"],
        description="Twitter handles to monitor via Nitter",
    )

    # ── Live Transcription ────────────────────────────────────────────────────
    assemblyai_api_key: str = Field(
        default="",
        description="AssemblyAI API key for live Fed speech transcription",
    )

    # ── Persistence ───────────────────────────────────────────────────────────
    database_path: Path = Field(
        default=Path("data/trades.db"),
        description="SQLite database file path",
    )

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO", description="Python logging level")
    log_file: Path = Field(default=Path("logs/bot.log"), description="Log file path")

    # ── Kalshi Markets to Watch ───────────────────────────────────────────────
    # These are the market tickers the bot will attempt to trade.
    # Populate this in your .env as a JSON array string.
    watched_tickers: List[str] = Field(
        default=[],
        description="Kalshi market tickers to monitor and potentially trade",
    )

    @field_validator("kalshi_private_key_path", mode="after")
    @classmethod
    def key_must_exist(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(
                f"RSA private key not found at {v}. "
                "Generate one with: openssl genrsa -out kalshi_private_key.pem 2048"
            )
        return v

    @field_validator("log_level", mode="before")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        level = v.upper()
        if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(f"Invalid log level: {v}")
        return level

    def configure_logging(self) -> None:
        """Configure root logger based on settings."""
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers: list[logging.Handler] = [
            logging.StreamHandler(),
            logging.FileHandler(self.log_file),
        ]
        logging.basicConfig(
            level=getattr(logging, self.log_level),
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
            handlers=handlers,
        )


# Module-level singleton — import this everywhere:
#   from config.settings import settings
settings = Settings()  # type: ignore[call-arg]
