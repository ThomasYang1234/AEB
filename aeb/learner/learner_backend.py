"""Provider-neutral structured learner backends."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping

from .learner_schemas import CandidateBindingExperience


class LearnerBackend(ABC):
    backend_id: str
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0

    @abstractmethod
    def induce(self, prepared: Mapping[str, Any]) -> CandidateBindingExperience: ...


class DeterministicLearnerBackend(LearnerBackend):
    backend_id = "deterministic-structured-learner-v1"

    def induce(self, prepared: Mapping[str, Any]) -> CandidateBindingExperience:
        from .experience_induction import deterministic_candidate
        return deterministic_candidate(prepared)


class MockLearnerBackend(LearnerBackend):
    backend_id = "mock-structured-learner-v1"

    def __init__(self, response: Mapping[str, Any]):
        self.response = dict(response)
        self.call_count = 0

    def induce(self, prepared: Mapping[str, Any]) -> CandidateBindingExperience:
        self.call_count += 1
        return CandidateBindingExperience.from_dict(self.response)


class ExternalLearnerBackend(LearnerBackend):
    backend_id = "external-explicit-learner-v1"

    def __init__(
        self, *, provider: str, model: str, configured: bool = False,
        invoke: Callable[[Mapping[str, Any]], Any] | None = None,
        invalid_json_retries: int = 1,
        usage_hook: Callable[[dict[str, int]], None] | None = None,
    ):
        self.provider, self.model = provider, model
        self.configured, self.invoke = configured, invoke
        self.invalid_json_retries = invalid_json_retries
        self.usage_hook = usage_hook
        self.last_audit: dict[str, Any] = {}

    def induce(self, prepared: Mapping[str, Any]) -> CandidateBindingExperience:
        if not self.configured or self.invoke is None:
            raise RuntimeError("production learner backend requires explicit configuration")
        last: Exception | None = None
        for _ in range(self.invalid_json_retries + 1):
            try:
                raw = self.invoke(prepared)
                usage: dict[str, int] = {}
                if (
                    isinstance(raw, tuple) and len(raw) == 2
                    and isinstance(raw[1], Mapping)
                ):
                    raw, provided_usage = raw
                    usage = {
                        "input_tokens": int(provided_usage.get("input_tokens", 0)),
                        "output_tokens": int(provided_usage.get("output_tokens", 0)),
                    }
                    self.input_tokens += usage["input_tokens"]
                    self.output_tokens += usage["output_tokens"]
                    if self.usage_hook:
                        self.usage_hook(usage)
                value = json.loads(raw) if isinstance(raw, str) else dict(raw)
                result = CandidateBindingExperience.from_dict(value)
                from .learner_prompts import LEARNER_PROMPT_VERSION
                self.last_audit = {
                    "backend_id": self.backend_id, "provider": self.provider,
                    "model": self.model, "prompt_version": LEARNER_PROMPT_VERSION,
                    **usage,
                }
                return result
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                last = exc
        raise ValueError("production learner returned invalid structured JSON") from last
