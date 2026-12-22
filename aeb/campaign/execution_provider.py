"""Auditable role-local model transport configuration.

This module never mutates process-wide OpenAI configuration, so acting,
learning, and official-evaluator clients remain independent roles.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit


DEEPSEEK_MODEL_PREFIX = "deepseek/"
DEEPSEEK_API_KEY_ENV = "DEEPSEEK_API_KEY"
DEEPSEEK_BASE_URL_ENV = "DEEPSEEK_BASE_URL"
DEEPSEEK_DEFAULT_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_SDK_MAX_RETRIES = 0

# Official aliases documented at https://api-docs.deepseek.com/ on 2026-08-24.
DEEPSEEK_API_MODELS = (
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "deepseek-v4-flash-vision-exp",
)
DEEPSEEK_THINKING_MODE_BY_API_MODEL = {
    "deepseek-v4-flash": "disabled",
    "deepseek-v4-pro": "enabled",
    "deepseek-v4-flash-vision-exp": "disabled",
}


@dataclass(frozen=True)
class ExecutionModelIdentity:
    requested_model: str
    provider: str
    api_model: str
    api_key_environment: str | None = None
    base_url: str | None = None
    sdk_max_retries: int | None = None
    thinking_mode: str | None = None


def _validated_deepseek_base_url(environ: Mapping[str, str]) -> str:
    value = str(
        environ.get(DEEPSEEK_BASE_URL_ENV) or DEEPSEEK_DEFAULT_BASE_URL
    ).strip().rstrip("/")
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            f"{DEEPSEEK_BASE_URL_ENV} must be an HTTPS origin without "
            "credentials, query, or fragment"
        )
    return value


def resolve_execution_model(
    model_name: str,
    *,
    environ: Mapping[str, str] | None = None,
    require_credentials: bool = False,
) -> ExecutionModelIdentity:
    """Resolve an explicit transport identity without silently aliasing models."""

    requested = str(model_name or "").strip()
    if not requested:
        raise ValueError("execution model must be non-empty")
    env = os.environ if environ is None else environ
    if requested.startswith(DEEPSEEK_MODEL_PREFIX):
        api_model = requested[len(DEEPSEEK_MODEL_PREFIX):]
        if api_model not in DEEPSEEK_API_MODELS:
            raise ValueError(
                "unsupported DeepSeek API model; expected one of: "
                + ", ".join(DEEPSEEK_API_MODELS)
            )
        if require_credentials and not str(
            env.get(DEEPSEEK_API_KEY_ENV) or ""
        ).strip():
            raise RuntimeError(
                f"provider=deepseek requires non-empty {DEEPSEEK_API_KEY_ENV}"
            )
        return ExecutionModelIdentity(
            requested_model=requested,
            provider="deepseek",
            api_model=api_model,
            api_key_environment=DEEPSEEK_API_KEY_ENV,
            base_url=_validated_deepseek_base_url(env),
            sdk_max_retries=DEEPSEEK_SDK_MAX_RETRIES,
            thinking_mode=DEEPSEEK_THINKING_MODE_BY_API_MODEL[api_model],
        )
    if requested.startswith("openai/"):
        api_model = requested.split("/", 1)[1]
        if not api_model:
            raise ValueError("openai/ execution model prefix requires a model")
        return ExecutionModelIdentity(requested, "openai", api_model)
    if requested.startswith(("gpt-", "o1", "o3", "o4")):
        return ExecutionModelIdentity(requested, "openai", requested)
    return ExecutionModelIdentity(requested, "configured", requested)


def create_openai_compatible_execution_client(
    identity: ExecutionModelIdentity,
    *,
    environ: Mapping[str, str] | None = None,
    client_class=None,
):
    """Create a role-local client; never alter global OpenAI SDK settings."""

    env = os.environ if environ is None else environ
    if client_class is None:
        from openai import OpenAI

        client_class = OpenAI
    if identity.provider == "openai":
        return client_class()
    if identity.provider != "deepseek":
        raise ValueError(
            f"provider={identity.provider} is not OpenAI-compatible here"
        )
    resolved = resolve_execution_model(
        identity.requested_model,
        environ=env,
        require_credentials=True,
    )
    return client_class(
        api_key=str(env[DEEPSEEK_API_KEY_ENV]),
        base_url=resolved.base_url,
        max_retries=DEEPSEEK_SDK_MAX_RETRIES,
    )
