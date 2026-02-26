"""
src/kalshi/auth.py
──────────────────
Kalshi v2 RSA-SHA256 request signing.

Kalshi requires every authenticated request to carry three headers:
  - KALSHI-ACCESS-KEY        : your API key ID
  - KALSHI-ACCESS-TIMESTAMP  : current UTC time as milliseconds since epoch
  - KALSHI-ACCESS-SIGNATURE  : base64(RSA-SHA256(timestamp_ms + METHOD + /path))

The path used for signing is the URL path only (no query string, no body).
Reference: https://trading-api.kalshi.com/trade-api/v2/docs
"""
from __future__ import annotations

import base64
import time
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding as asym_padding


class KalshiAuth:
    """
    Loads an RSA private key once and exposes sign_request() for header generation.

    Usage:
        auth = KalshiAuth(api_key_id="abc123", private_key_path=Path("key.pem"))
        headers = auth.sign_request("GET", "/trade-api/v2/markets")
    """

    def __init__(self, api_key_id: str, private_key_path: Path) -> None:
        self._api_key_id = api_key_id
        self._private_key = self._load_key(private_key_path)

    # ── Public API ────────────────────────────────────────────────────────────

    def sign_request(self, method: str, path: str) -> dict[str, str]:
        """
        Build and return the three Kalshi auth headers for a single request.

        Args:
            method: HTTP verb, e.g. "GET" or "POST"
            path:   URL path including leading slash, e.g. "/trade-api/v2/markets"
                    Do NOT include query string or base URL.

        Returns:
            dict with KALSHI-ACCESS-KEY, KALSHI-ACCESS-TIMESTAMP,
            and KALSHI-ACCESS-SIGNATURE.
        """
        timestamp_ms = self._timestamp_ms()
        signature = self._sign(timestamp_ms, method.upper(), path)
        return {
            "KALSHI-ACCESS-KEY": self._api_key_id,
            "KALSHI-ACCESS-TIMESTAMP": str(timestamp_ms),
            "KALSHI-ACCESS-SIGNATURE": signature,
        }

    # ── Private Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _load_key(path: Path):
        """Load RSA private key from PEM file. Fails fast at startup."""
        with path.open("rb") as f:
            pem_bytes = f.read()
        return serialization.load_pem_private_key(pem_bytes, password=None)

    @staticmethod
    def _timestamp_ms() -> int:
        """Current UTC time in milliseconds."""
        return int(time.time() * 1_000)

    def _sign(self, timestamp_ms: int, method: str, path: str) -> str:
        """
        Construct the message and produce a base64-encoded RSA-SHA256 signature.

        Signing message format: "{timestamp_ms}{METHOD}{path}"
        e.g. "1712345678901GET/trade-api/v2/markets"
        """
        message = f"{timestamp_ms}{method}{path}".encode("utf-8")
        raw_sig = self._private_key.sign(
            message,
            asym_padding.PSS(
                mgf=asym_padding.MGF1(hashes.SHA256()),
                salt_length=asym_padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
        return base64.b64encode(raw_sig).decode("utf-8")
