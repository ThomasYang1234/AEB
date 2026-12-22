from __future__ import annotations

from typing import Any, Mapping

from aeb.core.schemas import stable_hash


class SemanticCache:
    OPERATIONAL_KEYS = {
        "estimated_tokens", "process_timestamp", "output_path",
        "retry_counter", "budget_state", "batch_index", "batch_count",
        "full_payload_reference", "task_result_reference",
        "official_result_reference",
    }

    def __init__(self):
        self._values: dict[str, dict[str, Any]] = {}

    @classmethod
    def canonical_semantic_request(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): cls.canonical_semantic_request(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
                if str(key) not in cls.OPERATIONAL_KEYS
            }
        if isinstance(value, (list, tuple)):
            return [cls.canonical_semantic_request(item) for item in value]
        return value

    @staticmethod
    def key(*, provider: str, model: str, prompt_version: str,
            schema_version: str, request: Mapping[str, Any]) -> str:
        return stable_hash({
            "provider": provider, "model": model,
            "prompt_version": prompt_version,
            "schema_version": schema_version,
            "request": SemanticCache.canonical_semantic_request(request),
        })

    def get(self, key: str) -> dict[str, Any] | None:
        value = self._values.get(key)
        return dict(value) if value is not None else None

    def put(self, key: str, value: Mapping[str, Any]) -> None:
        self._values[key] = dict(value)
