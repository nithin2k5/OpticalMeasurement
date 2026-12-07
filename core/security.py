"""Configuration access PIN (simple station-level authorisation).

The PIN is stored as a salted PBKDF2 hash in ``settings.json``. When no PIN is
set, configuration is open and the GUI warns about it. This keeps casual
operators away from tolerances; it does not replace plant user management.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

_ITERATIONS = 200_000


def hash_pin(pin: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Return (salt_hex, hash_hex) for ``pin``."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, _ITERATIONS)
    return salt.hex(), digest.hex()


def pin_is_set(security: dict) -> bool:
    return bool(security.get("config_pin_hash"))


def verify_pin(pin: str, security: dict) -> bool:
    if not pin_is_set(security):
        return True
    _, digest = hash_pin(pin, security.get("config_pin_salt", ""))
    return hmac.compare_digest(digest, security["config_pin_hash"])
