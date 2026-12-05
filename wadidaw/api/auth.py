"""Standard-library PBKDF2 password hashing and HMAC-SHA256 bearer token authentication."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from wadidaw.data.musdb import ROOT

PBKDF2_ITERATIONS = 260_000
TOKEN_TTL_SECONDS = 60 * 60 * 24  # 24 hours
DEFAULT_SECRET_PATH = ROOT / "data" / "cache" / ".auth_secret"


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def load_or_create_secret(secret_path: Path = DEFAULT_SECRET_PATH) -> bytes:
    """Resolve signing secret from WADIDAW_AUTH_SECRET env or local 0600 keyfile."""
    env_secret = os.environ.get("WADIDAW_AUTH_SECRET")
    if env_secret and len(env_secret.strip()) >= 16:
        return env_secret.strip().encode("utf-8")

    if secret_path.is_file():
        stored = secret_path.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored.encode("utf-8")

    secret_path.parent.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_urlsafe(48)
    secret_path.write_text(generated, encoding="utf-8")
    try:
        os.chmod(secret_path, 0o600)
    except OSError:
        pass
    return generated.encode("utf-8")


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a 16-byte random salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash in constant time."""
    try:
        algo, iter_str, salt_hex, dk_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
    except (ValueError, TypeError):
        return False

    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def create_access_token(
    *,
    user_id: int,
    email: str,
    role: str,
    secret: bytes,
    ttl_seconds: int = TOKEN_TTL_SECONDS,
) -> str:
    """Issue a signed HS256 JWT-compatible bearer token."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "iat": now,
        "exp": now + int(ttl_seconds),
    }
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str, secret: bytes) -> dict[str, Any]:
    """Verify signature and expiry of an HS256 bearer token and return its payload."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Format token tidak valid.")
    h_b64, p_b64, s_b64 = parts
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    expected_sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(s_b64)
    except Exception as exc:
        raise ValueError("Signature token rusak.") from exc

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise ValueError("Signature token tidak cocok.")

    try:
        payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("Payload token tidak valid.") from exc

    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("Sesi login telah kedaluwarsa. Silakan login kembali.")
    return payload
