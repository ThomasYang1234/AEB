"""Optional provider-neutral semantic attribution backend; disabled by default."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Mapping


ATTRIBUTION_PROMPT_VERSION = "aeb-attribution-semantic-prompt-v1"


class AttributionSemanticBackend(ABC):
    backend_id: str
    token_count: int = 0
    cost: float = 0.0

    @abstractmethod
    def analyze(self, structured_input: Mapping[str, Any]) -> Mapping[str, Any]: ...


class DeterministicAttributionBackend(AttributionSemanticBackend):
    backend_id = "deterministic-no-semantic-inference"
    def analyze(self, structured_input):
        return {"inferred_claims": [], "ambiguity_explanation": None}


class MockAttributionBackend(AttributionSemanticBackend):
    backend_id = "mock-attribution-backend"
    def __init__(self, output): self.output = output
    def analyze(self, structured_input): return strict_output(self.output)


class ProductionAttributionBackend(AttributionSemanticBackend):
    backend_id = "production-interface-disabled"
    def analyze(self, structured_input):
        raise RuntimeError("production semantic attribution backend is not configured")


def strict_output(raw):
    if isinstance(raw, str):
        try: raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("invalid semantic backend JSON") from exc
    if not isinstance(raw, Mapping):
        raise ValueError("semantic backend output must be an object")
    allowed = {"inferred_claims", "ambiguity_explanation"}
    if set(raw) - allowed:
        raise ValueError("semantic backend output has unknown fields")
    claims = raw.get("inferred_claims", [])
    if not isinstance(claims, list):
        raise ValueError("inferred_claims must be a list")
    return {"inferred_claims": claims,
            "ambiguity_explanation": raw.get("ambiguity_explanation")}
