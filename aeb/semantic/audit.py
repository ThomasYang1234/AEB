from __future__ import annotations

from typing import Any, Mapping

SENSITIVE = ("api_key", "authorization", "token", "secret", "password")


def redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: "[REDACTED]" if any(x in key.lower() for x in SENSITIVE)
            else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value
