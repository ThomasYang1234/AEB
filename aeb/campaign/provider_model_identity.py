"""Narrow provider-returned model-identity normalization (operational only).

Correction id: DEEPSEEK_PROVIDER_RETURNED_IDENTITY_ALIAS_NORMALIZATION

The DeepSeek endpoint began returning the provider metadata string
``deepseek-flash`` for calls that still request the authorized campaign model
``deepseek-v4-flash``.  This module canonicalizes only that exact tuple back to
the authorized identity for routing-integrity validation.

It never changes the outbound request, never rewrites another returned model,
and never accepts prefixes, substrings, wildcards or family-level names.
"""

from __future__ import annotations

import os


CORRECTION_ID = "DEEPSEEK_PROVIDER_RETURNED_IDENTITY_ALIAS_NORMALIZATION"
DEEPSEEK_PROVIDER = "deepseek"
REQUESTED_MODEL_PREFIX = "deepseek/"
AUTHORIZED_REQUESTED_API_MODEL = "deepseek-v4-flash"
AUTHORIZED_CANONICAL_RETURNED_MODEL = "deepseek-v4-flash"
HISTORICAL_ACCEPTED_RETURNED_MODELS = frozenset({
    "deepseek-v4-flash",
    "deepseek/deepseek-v4-flash",
})
PROVIDER_ALIAS_RETURNED_MODEL = "deepseek-flash"
AUTHORIZED_DEEPSEEK_BASE_URLS = frozenset({
    "https://api.deepseek.com",
    "https://api.deepseek.com/v1",
})
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"


def configured_deepseek_base_url() -> str:
    raw = str(os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_DEEPSEEK_BASE_URL)
    return raw.strip().rstrip("/")


def requested_api_model(requested_model: object) -> str:
    text = str(requested_model or "").strip()
    if text.startswith(REQUESTED_MODEL_PREFIX):
        text = text[len(REQUESTED_MODEL_PREFIX):]
    return text


def canonicalize_returned_model(
    *, provider: object, requested_model: object,
    returned_model: object, base_url: object,
) -> str | None:
    """Return the canonical authorized identity, or None when not normalized."""

    if str(provider or "").strip().lower() != DEEPSEEK_PROVIDER:
        return None
    if requested_api_model(requested_model) != AUTHORIZED_REQUESTED_API_MODEL:
        return None
    if str(base_url or "").strip().rstrip("/") not in AUTHORIZED_DEEPSEEK_BASE_URLS:
        return None
    if returned_model is None:
        return None
    returned = str(returned_model).strip()
    if returned in HISTORICAL_ACCEPTED_RETURNED_MODELS:
        return AUTHORIZED_CANONICAL_RETURNED_MODEL
    if returned == PROVIDER_ALIAS_RETURNED_MODEL:
        return AUTHORIZED_CANONICAL_RETURNED_MODEL
    return None
