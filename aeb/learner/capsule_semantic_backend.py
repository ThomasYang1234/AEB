"""Provider-neutral semantic backends. No external backend runs implicitly."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping


class CapsuleSemanticBackend(ABC):
    backend_id: str
    model: str | None = None

    @abstractmethod
    def extract(self, prepared_episode: Mapping[str, Any]) -> dict[str, Any]: ...


class DeterministicCapsuleBackend(CapsuleSemanticBackend):
    backend_id = "deterministic-observed-only-v1"

    def extract(self, prepared_episode: Mapping[str, Any]) -> dict[str, Any]:
        events = prepared_episode["events"]
        observed = []
        inferred = []
        causes = []
        for event in events:
            claim = {
                "claim_id": f"claim_{event['event_id']}",
                "claim_type": "event_observed",
                "claim": f"{event['event_type']} occurred.",
                "event_ids": [event["event_id"]],
            }
            observed.append(claim)
            if event.get("failure_signal") is True:
                cause = {
                    "claim_id": f"cause_{event['event_id']}",
                    "claim_type": "possible_failure_cause",
                    "claim": "The observed failure may relate to the event payload.",
                    "event_ids": [event["event_id"]],
                    "inferred": True,
                    "confidence": 0.25,
                }
                inferred.append(cause)
                causes.append(cause)
        return {
            "summary": {"text": "Deterministic observed-event summary."},
            "observed_violations": [],
            "satisfied_obligations": [],
            "intervention_effects": [],
            "possible_failure_causes": causes,
            "observed_recoveries": [],
            "grounded_claims": observed,
            "inferred_claims": inferred,
            "ambiguity_flags": [],
            "confidence": 1.0 if not inferred else 0.75,
        }


class MockCapsuleBackend(CapsuleSemanticBackend):
    backend_id = "mock-structured-v1"

    def __init__(self, response: Mapping[str, Any]):
        self.response = dict(response)
        self.call_count = 0

    def extract(self, prepared_episode: Mapping[str, Any]) -> dict[str, Any]:
        self.call_count += 1
        return dict(self.response)


class ExternalCapsuleBackend(CapsuleSemanticBackend):
    backend_id = "external-explicit-only-v1"

    def __init__(
        self, *, provider: str, model: str, configured: bool = False,
        invoke: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ):
        self.provider = provider
        self.model = model
        self.configured = configured
        self.invoke = invoke

    def extract(self, prepared_episode: Mapping[str, Any]) -> dict[str, Any]:
        if not self.configured or self.invoke is None:
            raise RuntimeError(
                "external semantic extraction requires explicit provider, "
                "credentials, configuration, and invocation adapter"
            )
        return dict(self.invoke(prepared_episode))
