"""Immutable normalized Binding Events linked to the runtime event ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from aeb.core.schemas import BindingAction, canonical_json, stable_hash


BINDING_EVENT_SCHEMA_VERSION = "aeb.binding_event.v1"
BINDING_EVENT_PRODUCER_VERSION = "aeb-dynamic-binder-v1"


_LEARNING_FORBIDDEN_KEY_PARTS = (
    "official", "evaluator", "reward", "ground_truth", "answer_key",
    "resolved", "resolution_status", "benchmark_success",
    "benchmark_label", "hidden_benchmark_label", "reference_answer",
    "reference_patch", "gold_patch", "expected_result",
)


def _learning_visible_payload(value: Any) -> Any:
    """Remove reporting-only fields from task-local learning evidence."""
    if isinstance(value, Mapping):
        return {
            str(key): _learning_visible_payload(item)
            for key, item in value.items()
            if not any(
                token in str(key).lower()
                for token in _LEARNING_FORBIDDEN_KEY_PARTS
            )
        }
    if isinstance(value, (list, tuple)):
        return [_learning_visible_payload(item) for item in value]
    return value


class BindingEventType(str, Enum):
    PRE_ACTION_PHASE_STARTED = "PRE_ACTION_PHASE_STARTED"
    PRE_ACTION_PHASE_COMPLETED = "PRE_ACTION_PHASE_COMPLETED"
    BINDING_CONSIDERED = "BINDING_CONSIDERED"
    BINDING_NOOP_SELECTED = "BINDING_NOOP_SELECTED"
    ADVICE_PREPARED = "ADVICE_PREPARED"
    ADVICE_DELIVERED = "ADVICE_DELIVERED"
    ADVICE_CONSUMED_BY_MODEL_CALL = "ADVICE_CONSUMED_BY_MODEL_CALL"
    ADVICE_DROPPED_NOT_DELIVERED = "ADVICE_DROPPED_NOT_DELIVERED"
    ADVICE_RECONSIDERATION_REQUESTED = "ADVICE_RECONSIDERATION_REQUESTED"
    ADVICE_FOLLOWED = "ADVICE_FOLLOWED"
    ADVICE_IGNORED = "ADVICE_IGNORED"
    ENFORCEMENT_PREPARED = "ENFORCEMENT_PREPARED"
    ENFORCEMENT_BLOCKED_ACTION = "ENFORCEMENT_BLOCKED_ACTION"
    ENFORCEMENT_REPLAN_REQUESTED = "ENFORCEMENT_REPLAN_REQUESTED"
    ENFORCEMENT_REDIRECTED_ACTION = "ENFORCEMENT_REDIRECTED_ACTION"
    ENFORCEMENT_FALLBACK = "ENFORCEMENT_FALLBACK"
    BINDING_DOWNGRADED = "BINDING_DOWNGRADED"
    BINDING_RELEASED = "BINDING_RELEASED"
    BINDING_CONFLICT_DETECTED = "BINDING_CONFLICT_DETECTED"
    BINDING_CONFLICT_RESOLVED = "BINDING_CONFLICT_RESOLVED"
    BINDING_BUDGET_EXHAUSTED = "BINDING_BUDGET_EXHAUSTED"
    POST_PROPOSAL_PHASE_STARTED = "POST_PROPOSAL_PHASE_STARTED"
    POST_PROPOSAL_PHASE_COMPLETED = "POST_PROPOSAL_PHASE_COMPLETED"
    DECISION_CYCLE_ABORTED = "DECISION_CYCLE_ABORTED"
    FINAL_ACTION_SELECTED = "FINAL_ACTION_SELECTED"
    ENVIRONMENT_ACTION_EXECUTED = "ENVIRONMENT_ACTION_EXECUTED"
    POST_BINDING_OBSERVATION_LINKED = "POST_BINDING_OBSERVATION_LINKED"


@dataclass(frozen=True)
class BindingEvent:
    binding_event_id: str
    event_type: BindingEventType
    task_id: str
    decision_id: str
    sequence_index: int
    experience_id: str | None
    experience_version: int | None
    obligation_instance_id: str | None
    binding_decision_id: str | None
    global_binding_plan_id: str | None
    proposed_action_id: str | None
    revised_action_id: str | None
    executed_action_id: str | None
    binding_action: BindingAction | None
    state_before_reference: str | None
    state_after_reference: str | None
    observation_reference: str | None
    utility_snapshot_hash: str | None
    control_budget_before: float
    control_budget_after: float
    payload: dict[str, Any]
    payload_hash: str
    ambiguity_flags: tuple[str, ...]
    created_at: str
    producer_version: str = BINDING_EVENT_PRODUCER_VERSION
    schema_version: str = BINDING_EVENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != BINDING_EVENT_SCHEMA_VERSION:
            raise ValueError("invalid BindingEvent schema")
        if not all((self.binding_event_id, self.task_id, self.decision_id,
                    self.created_at, self.producer_version)):
            raise ValueError("BindingEvent identity is incomplete")
        if self.sequence_index < 0:
            raise ValueError("BindingEvent sequence cannot be negative")
        if self.payload_hash != stable_hash(self.payload):
            raise ValueError("BindingEvent payload hash mismatch")
        ledger_ref = self.payload.get("immutable_runtime_event_references", ())
        if not ledger_ref and self.event_type not in {
            BindingEventType.BINDING_CONSIDERED,
            BindingEventType.BINDING_NOOP_SELECTED,
        }:
            raise ValueError("BindingEvent must link to immutable runtime ledger")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["event_type"] = self.event_type.value
        value["binding_action"] = self.binding_action.value if self.binding_action else None
        value["ambiguity_flags"] = list(self.ambiguity_flags)
        return value

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BindingEvent":
        unknown = set(raw) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"unknown BindingEvent fields: {sorted(unknown)}")
        value = dict(raw)
        value["event_type"] = BindingEventType(value["event_type"])
        value["binding_action"] = (
            BindingAction(value["binding_action"]) if value.get("binding_action") else None
        )
        value["ambiguity_flags"] = tuple(value["ambiguity_flags"])
        return cls(**value)

    @classmethod
    def build(cls, *, event_type: BindingEventType, task_id: str,
              decision_id: str, sequence_index: int, payload: Mapping[str, Any],
              created_at: str | None = None, **raw: Any) -> "BindingEvent":
        event_type = BindingEventType(event_type)
        normalized = dict(payload)
        identity = {
            "type": event_type.value, "task": task_id, "decision": decision_id,
            "sequence": sequence_index, "payload": normalized,
            "experience": raw.get("experience_id"),
            "plan": raw.get("global_binding_plan_id"),
        }
        return cls(
            binding_event_id="bevt_" + stable_hash(identity)[:24],
            event_type=event_type, task_id=task_id, decision_id=decision_id,
            sequence_index=sequence_index, payload=normalized,
            payload_hash=stable_hash(normalized),
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
            **raw,
        )


class BindingEventLedger:
    """Append-only task-local ledger; append failure aborts action execution."""

    def __init__(self, task_id: str, path: str | Path | None = None) -> None:
        self.task_id = task_id
        self.path = Path(path) if path else None
        self._events: list[BindingEvent] = []
        self._ids: set[str] = set()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def events(self) -> tuple[BindingEvent, ...]:
        return tuple(self._events)

    def append(self, event: BindingEvent) -> None:
        if event.task_id != self.task_id:
            raise RuntimeError("BindingEvent ledger cannot cross tasks")
        if event.binding_event_id in self._ids:
            raise RuntimeError("duplicate BindingEvent")
        if self._events and event.sequence_index < self._events[-1].sequence_index:
            raise RuntimeError("BindingEvent ordering regression")
        if self.path:
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(event.canonical_json() + "\n")
                    handle.flush()
            except OSError as exc:
                raise RuntimeError("BindingEvent ledger persistence failed") from exc
        self._events.append(event)
        self._ids.add(event.binding_event_id)

    def emit(self, **kwargs: Any) -> BindingEvent:
        event = BindingEvent.build(**kwargs)
        self.append(event)
        return event

    def references(self, decision_id: str | None = None) -> tuple[str, ...]:
        return tuple(
            item.binding_event_id for item in self._events
            if decision_id is None or item.decision_id == decision_id
        )

    def evidence_capsule_inputs(self) -> tuple[dict[str, Any], ...]:
        """Expose immediate facts only; delayed causal attribution is deferred."""
        output = []
        for item in self._events:
            runtime_facts = _learning_visible_payload(item.payload)
            output.append({
                "binding_event_id": item.binding_event_id,
                "event_type": item.event_type.value,
                "task_id": item.task_id,
                "decision_id": item.decision_id,
                "decision_cycle_id": item.decision_id,
                "sequence_index": item.sequence_index,
                "experience_id": item.experience_id,
                "experience_version": item.experience_version,
                "obligation_instance_id": item.obligation_instance_id,
                "binding_decision_id": item.binding_decision_id,
                "global_binding_plan_id": item.global_binding_plan_id,
                "binding_action": (
                    item.binding_action.value if item.binding_action else None
                ),
                "proposed_action_id": item.proposed_action_id,
                "revised_action_id": item.revised_action_id,
                "executed_action_id": item.executed_action_id,
                "observation_reference": item.observation_reference,
                "state_before_reference": item.state_before_reference,
                "state_after_reference": item.state_after_reference,
                "utility_snapshot_hash": item.utility_snapshot_hash,
                "control_budget_before": item.control_budget_before,
                "control_budget_after": item.control_budget_after,
                "ambiguity_flags": list(item.ambiguity_flags),
                "source_payload_hash": item.payload_hash,
                "learning_payload_hash": stable_hash(runtime_facts),
                "immediate_runtime_facts": runtime_facts,
                "causal_utility_claim": False,
            })
        return tuple(output)
