"""Provider-neutral semantic backend interfaces; no silent fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
from time import monotonic
from typing import Any, Mapping


_PROVIDER_LENGTH_REASONS = {
    "length", "max_tokens", "max_output_tokens", "token_limit",
}


def _response_audit_metadata(
    response: Any, *, raw_output: str, configured_output_cap_tokens: int,
) -> dict[str, Any]:
    """Capture provider completion facts without retaining hidden reasoning.

    The v1.7.4 DeepSeek adapter retained the answer body and usage only.  That
    made an output-limit hit observable but left the provider stop signal
    unknowable.  This function records the future response metadata needed to
    distinguish a provider length stop from malformed structured output.  It
    never stores reasoning content itself.
    """
    choices = getattr(response, "choices", ()) or ()
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None) if choice is not None else None
    finish_reason = (
        getattr(choice, "finish_reason", None) if choice is not None else None
    )
    stop_reason = (
        getattr(choice, "stop_reason", None) if choice is not None else None
    )
    if stop_reason is None and message is not None:
        stop_reason = getattr(message, "stop_reason", None)
    reasoning = (
        getattr(message, "reasoning_content", None)
        if message is not None else None
    )
    reasoning_text = reasoning if isinstance(reasoning, str) else ""
    normalized_reasons = {
        str(item).strip().lower()
        for item in (finish_reason, stop_reason)
        if item is not None
    }
    raw_bytes = raw_output.encode("utf-8")
    reasoning_bytes = reasoning_text.encode("utf-8")
    return {
        "response_id": getattr(response, "id", None),
        "provider_request_id": (
            getattr(response, "_request_id", None)
            or getattr(response, "request_id", None)
        ),
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "provider_truncation_signal": bool(
            normalized_reasons & _PROVIDER_LENGTH_REASONS
        ),
        "configured_output_cap_tokens": configured_output_cap_tokens,
        "raw_structured_output_characters": len(raw_output),
        "raw_structured_output_bytes": len(raw_bytes),
        "raw_structured_output_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "reasoning_content_present": bool(reasoning_text),
        "reasoning_content_characters": len(reasoning_text),
        "reasoning_content_bytes": len(reasoning_bytes),
        "reasoning_content_sha256": (
            hashlib.sha256(reasoning_bytes).hexdigest()
            if reasoning_text else None
        ),
    }


class SemanticBackend(ABC):
    @abstractmethod
    def call(self, request: Mapping[str, Any]) -> str:
        raise NotImplementedError


class DeterministicSemanticBackend(SemanticBackend):
    def __init__(self, response: str = '{"status":"abstain","items":[]}'):
        self.response = response
        self.calls = 0

    def call(self, request: Mapping[str, Any]) -> str:
        self.calls += 1
        return self.response


class DisabledProductionBackend(SemanticBackend):
    def call(self, request: Mapping[str, Any]) -> str:
        raise RuntimeError("production semantic backend is not configured")


class OpenAISemanticBackend(SemanticBackend):
    """Fail-closed production backend with no provider/model substitution."""

    def __init__(self, model: str, *, timeout_seconds: float = 30.0,
                 max_output_tokens: int = 800):
        if not model:
            raise ValueError("OpenAI model is required")
        from openai import OpenAI

        self.model = model
        self.max_output_tokens = max_output_tokens
        self.client = OpenAI(timeout=timeout_seconds)
        self.calls = 0
        self.audit: list[dict[str, Any]] = []

    def call(self, request: Mapping[str, Any]) -> str:
        import json

        started = monotonic()
        request_payload = dict(request)
        per_call_output_cap = int(request_payload.pop(
            "_provider_output_cap_tokens", self.max_output_tokens
        ))
        if per_call_output_cap < 1 or per_call_output_cap > self.max_output_tokens:
            raise ValueError(
                "per-call provider output cap must be within the configured "
                f"backend envelope: {per_call_output_cap}>{self.max_output_tokens}"
            )
        response_schema = request_payload.pop("_response_json_schema", None)
        response_format: dict[str, Any]
        if response_schema is not None:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "aeb_semantic_response",
                    "strict": True,
                    "schema": response_schema,
                },
            }
        else:
            response_format = {"type": "json_object"}
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Return exactly one JSON object matching the requested "
                            "schema. Do not use markdown fences."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            request_payload, ensure_ascii=False, sort_keys=True
                        ),
                    },
                ],
                temperature=0,
                max_tokens=per_call_output_cap,
                response_format=response_format,
            )
        except Exception as exc:
            self.audit.append({
                "call": self.calls + 1,
                "requested_model": self.model,
                "latency_seconds": monotonic() - started,
                "status": "provider_error",
                "error_type": type(exc).__name__,
            })
            raise
        self.calls += 1
        returned_model = str(response.model)
        if returned_model != self.model and not returned_model.startswith(
            self.model + "-"
        ):
            raise RuntimeError(
                f"model identity mismatch: requested={self.model} "
                f"returned={returned_model}"
            )
        usage = response.usage
        raw_output = response.choices[0].message.content or ""
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        self.audit.append({
            "call": self.calls,
            "requested_model": self.model,
            "returned_model": returned_model,
            "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output_tokens": output_tokens,
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            "latency_seconds": monotonic() - started,
            "status": "ok",
            "raw_structured_output": raw_output,
            "configured_output_cap_reached": (
                output_tokens == per_call_output_cap
            ),
            **_response_audit_metadata(
                response, raw_output=raw_output,
                configured_output_cap_tokens=per_call_output_cap,
            ),
        })
        return raw_output


class OpenAICompatibleSemanticBackend(SemanticBackend):
    """Role-local OpenAI-compatible backend with explicit provider identity.

    Unlike :class:`OpenAISemanticBackend`, this backend does not inherit the
    OpenAI endpoint.  DeepSeek credentials, URL, API model, and thinking mode
    are resolved and checked independently for the learner role.
    """

    def __init__(
        self, config: Mapping[str, Any], *, timeout_seconds: float = 30.0,
        max_output_tokens: int = 800, client_class=None,
    ):
        from aeb.campaign.execution_provider import (
            create_openai_compatible_execution_client,
            resolve_execution_model,
        )

        self.provider = str(config.get("provider") or "")
        requested = str(
            config.get("requested_model") or config.get("model") or ""
        )
        identity = resolve_execution_model(requested, require_credentials=True)
        if self.provider != identity.provider:
            raise ValueError("semantic learner provider identity mismatch")
        if str(config.get("api_model") or identity.api_model) != identity.api_model:
            raise ValueError("semantic learner API model identity mismatch")
        if config.get("thinking_mode") != identity.thinking_mode:
            raise ValueError("semantic learner thinking-mode mismatch")
        self.requested_model = requested
        self.model = identity.api_model
        self.thinking_mode = identity.thinking_mode
        self.max_output_tokens = int(max_output_tokens)
        self.client = create_openai_compatible_execution_client(
            identity, client_class=client_class,
        )
        # The OpenAI SDK client exposes a mutable timeout property; assigning
        # it here keeps the learner timeout role-local without changing the
        # execution model client or WebArena transport.
        if hasattr(self.client, "timeout"):
            self.client.timeout = float(timeout_seconds)
        self.calls = 0
        self.audit: list[dict[str, Any]] = []

    def call(self, request: Mapping[str, Any]) -> str:
        import json

        started = monotonic()
        request_payload = dict(request)
        per_call_output_cap = int(request_payload.pop(
            "_provider_output_cap_tokens", self.max_output_tokens
        ))
        if per_call_output_cap < 1 or per_call_output_cap > self.max_output_tokens:
            raise ValueError(
                "per-call provider output cap must be within the configured "
                f"backend envelope: {per_call_output_cap}>{self.max_output_tokens}"
            )
        response_schema = request_payload.pop("_response_json_schema", None)
        if self.provider == "deepseek" and response_schema is not None:
            request_payload["response_json_schema"] = response_schema
        response_format = (
            {"type": "json_object"}
            if self.provider == "deepseek"
            else {
                "type": "json_schema",
                "json_schema": {
                    "name": "aeb_semantic_response",
                    "strict": True,
                    "schema": response_schema,
                },
            }
            if response_schema is not None
            else {"type": "json_object"}
        )
        call = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Return exactly one JSON object matching the requested "
                        "schema. Do not use markdown fences."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        request_payload, ensure_ascii=False, sort_keys=True
                    ),
                },
            ],
            "temperature": 0.0,
            "max_tokens": per_call_output_cap,
            "response_format": response_format,
        }
        if self.provider == "deepseek":
            call["extra_body"] = {
                "thinking": {"type": self.thinking_mode}
            }
        try:
            response = self.client.chat.completions.create(**call)
        except Exception as exc:
            self.audit.append({
                "call": self.calls + 1,
                "provider": self.provider,
                "requested_model": self.requested_model,
                "api_model": self.model,
                "latency_seconds": monotonic() - started,
                "status": "provider_error",
                "error_type": type(exc).__name__,
            })
            raise
        self.calls += 1
        returned_model = str(response.model)
        from aeb.campaign.provider_model_identity import (
            canonicalize_returned_model,
            configured_deepseek_base_url,
        )

        canonical_returned_model = canonicalize_returned_model(
            provider=self.provider,
            requested_model=self.requested_model,
            returned_model=returned_model,
            base_url=configured_deepseek_base_url(),
        )
        if canonical_returned_model is None:
            raise RuntimeError(
                f"model identity mismatch: requested={self.model} "
                f"returned={returned_model}"
            )
        usage = response.usage
        raw_output = response.choices[0].message.content or ""
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        self.audit.append({
            "call": self.calls,
            "provider": self.provider,
            "requested_model": self.requested_model,
            "api_model": self.model,
            "returned_model": canonical_returned_model,
            "provider_returned_model": returned_model,
            "thinking_mode": self.thinking_mode,
            "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output_tokens": output_tokens,
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            "latency_seconds": monotonic() - started,
            "status": "ok",
            "raw_structured_output": raw_output,
            "configured_output_cap_reached": (
                output_tokens == per_call_output_cap
            ),
            **_response_audit_metadata(
                response, raw_output=raw_output,
                configured_output_cap_tokens=per_call_output_cap,
            ),
        })
        return raw_output
