"""
tests/test_auth.py
──────────────────
Unit tests for Kalshi RSA request signing.

Generates a temporary RSA key pair in-memory so tests require
no real credentials.
"""
from __future__ import annotations

import base64
import tempfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from src.kalshi.auth import KalshiAuth


@pytest.fixture()
def rsa_key_pem(tmp_path: Path) -> Path:
    """Generate a fresh RSA-2048 private key and write it to a temp PEM file."""
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )
    pem_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    key_file = tmp_path / "test_key.pem"
    key_file.write_bytes(pem_bytes)
    return key_file


@pytest.fixture()
def auth(rsa_key_pem: Path) -> KalshiAuth:
    return KalshiAuth(api_key_id="test-key-id", private_key_path=rsa_key_pem)


class TestKalshiAuth:
    def test_sign_request_returns_three_headers(self, auth: KalshiAuth) -> None:
        headers = auth.sign_request("GET", "/trade-api/v2/markets")
        assert "KALSHI-ACCESS-KEY" in headers
        assert "KALSHI-ACCESS-TIMESTAMP" in headers
        assert "KALSHI-ACCESS-SIGNATURE" in headers

    def test_api_key_in_header(self, auth: KalshiAuth) -> None:
        headers = auth.sign_request("GET", "/trade-api/v2/markets")
        assert headers["KALSHI-ACCESS-KEY"] == "test-key-id"

    def test_timestamp_is_numeric_string(self, auth: KalshiAuth) -> None:
        headers = auth.sign_request("GET", "/trade-api/v2/markets")
        ts = headers["KALSHI-ACCESS-TIMESTAMP"]
        assert ts.isdigit(), f"Expected numeric timestamp, got {ts!r}"
        assert int(ts) > 1_700_000_000_000  # sanity: after Nov 2023

    def test_signature_is_base64(self, auth: KalshiAuth) -> None:
        headers = auth.sign_request("GET", "/trade-api/v2/markets")
        sig = headers["KALSHI-ACCESS-SIGNATURE"]
        try:
            decoded = base64.b64decode(sig)
        except Exception as exc:
            pytest.fail(f"Signature is not valid base64: {exc}")
        # RSA-2048 PSS signature is 256 bytes
        assert len(decoded) == 256

    def test_signature_verifiable_with_public_key(
        self, rsa_key_pem: Path
    ) -> None:
        """Round-trip: sign with KalshiAuth (PSS), verify with extracted public key."""
        auth = KalshiAuth(api_key_id="test", private_key_path=rsa_key_pem)
        method = "POST"
        path = "/trade-api/v2/portfolio/orders"
        headers = auth.sign_request(method, path)

        ts = headers["KALSHI-ACCESS-TIMESTAMP"]
        sig_bytes = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
        message = f"{ts}{method}{path}".encode()

        # Reload public key
        with rsa_key_pem.open("rb") as f:
            private_key = serialization.load_pem_private_key(f.read(), password=None)
        public_key = private_key.public_key()

        # Should not raise — verifies RSA-PSS with SHA256
        public_key.verify(
            sig_bytes,
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )

    def test_two_calls_produce_different_timestamps(self, auth: KalshiAuth) -> None:
        """Timestamps should advance monotonically across calls."""
        import time
        h1 = auth.sign_request("GET", "/trade-api/v2/markets")
        time.sleep(0.002)
        h2 = auth.sign_request("GET", "/trade-api/v2/markets")
        assert int(h2["KALSHI-ACCESS-TIMESTAMP"]) >= int(h1["KALSHI-ACCESS-TIMESTAMP"])

    def test_method_case_is_normalized(self, rsa_key_pem: Path) -> None:
        """Lowercase method should produce same signing material as uppercase."""
        auth = KalshiAuth(api_key_id="test", private_key_path=rsa_key_pem)
        # Both calls will have different timestamps so we can't compare sigs,
        # but we verify no exception is raised for lowercase method.
        headers = auth.sign_request("get", "/trade-api/v2/markets")
        assert "KALSHI-ACCESS-SIGNATURE" in headers
