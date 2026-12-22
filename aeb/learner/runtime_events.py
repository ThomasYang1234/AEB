"""Benchmark-neutral immutable runtime events and trajectory evidence views."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, ClassVar, Mapping

from aeb.core.schemas import BindingAction, canonical_json, stable_hash


RUNTIME_EVENT_SCHEMA_VERSION = "aeb.normalized_runtime_event.v1"
RUNTIME_EVENT_PRODUCER_VERSION = "aeb-1.6-evidence-capsule-v1"


class RuntimeEventType(str, Enum):
    TASK_START = "TASK_START"
    STATE_OBSERVED = "STATE_OBSERVED"
    ACTION_PROPOSED = "ACTION_PROPOSED"
    ACTION_EXECUTED = "ACTION_EXECUTED"
    OBSERVATION_RECEIVED = "OBSERVATION_RECEIVED"
    TOOL_OR_ENVIRONMENT_FAILURE = "TOOL_OR_ENVIRONMENT_FAILURE"
    MATERIAL_STATE_CHANGE = "MATERIAL_STATE_CHANGE"
    VALIDATION_ATTEMPT = "VALIDATION_ATTEMPT"
    VALIDATION_RESULT = "VALIDATION_RESULT"
    FINALIZATION_ATTEMPT = "FINALIZATION_ATTEMPT"
    FINALIZATION_RESULT = "FINALIZATION_RESULT"
    EXPERIENCE_RETRIEVED = "EXPERIENCE_RETRIEVED"
    PREDICATE_EVALUATED = "PREDICATE_EVALUATED"
    OBSERVABLE_RESOLVED = "OBSERVABLE_RESOLVED"
    EXPERIENCE_APPLICABILITY_ASSESSED = "EXPERIENCE_APPLICABILITY_ASSESSED"
    EXPERIENCE_ACTIVATED = "EXPERIENCE_ACTIVATED"
    ACTIVATION_CONFLICT = "ACTIVATION_CONFLICT"
    BINDING_DECISION = "BINDING_DECISION"
    BINDING_EVENT_OBSERVED = "BINDING_EVENT_OBSERVED"
    ADVICE_FOLLOWED = "ADVICE_FOLLOWED"
    ADVICE_IGNORED = "ADVICE_IGNORED"
    ENFORCEMENT_APPLIED = "ENFORCEMENT_APPLIED"
    ENFORCEMENT_BLOCKAGE = "ENFORCEMENT_BLOCKAGE"
    BINDING_DOWNGRADED = "BINDING_DOWNGRADED"
    BINDING_RELEASED = "BINDING_RELEASED"
    INTERVENTION_EXECUTED = "INTERVENTION_EXECUTED"
    OBLIGATION_SATISFIED = "OBLIGATION_SATISFIED"
    OBLIGATION_NO_LONGER_APPLICABLE = "OBLIGATION_NO_LONGER_APPLICABLE"
    OBLIGATION_VIOLATED = "OBLIGATION_VIOLATED"
    RECOVERY_OBSERVED = "RECOVERY_OBSERVED"
    TASK_COMPLETED = "TASK_COMPLETED"
    TASK_FAILED = "TASK_FAILED"
    TASK_LIMIT_REACHED = "TASK_LIMIT_REACHED"
    TASK_TERMINATED = "TASK_TERMINATED"


class GroundingStatus(str, Enum):
    GROUNDED = "GROUNDED"
    PARTIAL = "PARTIAL"
    AMBIGUOUS = "AMBIGUOUS"
    UNGROUNDED = "UNGROUNDED"
    CORRUPTED = "CORRUPTED"


@dataclass(frozen=True)
class NormalizedRuntimeEvent:
    SCHEMA_VERSION: ClassVar[str] = RUNTIME_EVENT_SCHEMA_VERSION
    event_id: str
    schema_version: str
    benchmark: str
    campaign_id: str
    run_id: str
    attempt_id: str
    task_id: str
    trajectory_id: str
    decision_id: str | None
    sequence_index: int
    timestamp: str | None
    producer_version: str
    event_type: RuntimeEventType
    event_subtype: str | None
    actor: str
    action_role: str | None
    target_identity: str | None
    task_phase: str
    normalized_payload: dict[str, Any]
    raw_payload_reference: str
    payload_hash: str
    preceding_event_ids: tuple[str, ...]
    producing_action_event_id: str | None
    resulting_observation_event_id: str | None
    state_before_reference: str | None
    state_after_reference: str | None
    material_state_change: bool | None
    progress_signal: bool | None
    failure_signal: bool | None
    validation_signal: str | None
    finalization_signal: str | None
    store_snapshot_id: str
    retrieved_experience_ids: tuple[str, ...]
    activated_experience_ids: tuple[str, ...]
    binding_decision_id: str | None
    binding_action: BindingAction | None
    intervention_applied: bool
    grounding_status: GroundingStatus
    ambiguity_flags: tuple[str, ...]
    context_compaction_generation: int
    immutable_ledger_reference: str

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("invalid normalized runtime event schema")
        if not all((
            self.event_id, self.benchmark, self.campaign_id, self.run_id,
            self.attempt_id, self.task_id, self.trajectory_id,
            self.producer_version, self.actor, self.task_phase,
            self.raw_payload_reference, self.store_snapshot_id,
            self.immutable_ledger_reference,
        )):
            raise ValueError("runtime event identity/provenance is incomplete")
        if self.sequence_index < 0 or self.context_compaction_generation < 0:
            raise ValueError("event ordering values cannot be negative")
        if self.payload_hash != stable_hash(self.normalized_payload):
            raise ValueError("runtime event payload hash mismatch")
        if self.event_id in self.preceding_event_ids:
            raise ValueError("event cannot precede itself")
        if self.intervention_applied and self.binding_action is None:
            raise ValueError("intervention requires a binding action")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["event_type"] = self.event_type.value
        value["grounding_status"] = self.grounding_status.value
        value["binding_action"] = (
            self.binding_action.value if self.binding_action else None
        )
        for key in (
            "preceding_event_ids", "retrieved_experience_ids",
            "activated_experience_ids", "ambiguity_flags",
        ):
            value[key] = list(value[key])
        return value

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "NormalizedRuntimeEvent":
        allowed = {item.name for item in fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown runtime event fields: {sorted(unknown)}")
        value = dict(raw)
        value["event_type"] = RuntimeEventType(value["event_type"])
        value["grounding_status"] = GroundingStatus(value["grounding_status"])
        value["binding_action"] = (
            BindingAction(value["binding_action"])
            if value.get("binding_action") else None
        )
        for key in (
            "preceding_event_ids", "retrieved_experience_ids",
            "activated_experience_ids", "ambiguity_flags",
        ):
            value[key] = tuple(value[key])
        return cls(**value)


def derive_event_id(
    *, attempt_id: str, task_id: str, sequence_index: int,
    event_type: RuntimeEventType, payload_hash: str,
) -> str:
    return "evt_" + stable_hash({
        "attempt_id": attempt_id, "task_id": task_id,
        "sequence_index": sequence_index, "event_type": event_type.value,
        "payload_hash": payload_hash,
    })[:24]


class TrajectoryEvidenceView:
    """Read-only, verified events independent of model context compaction."""

    def __init__(
        self,
        events: tuple[NormalizedRuntimeEvent, ...],
        *,
        task_result_reference: str,
        task_outcome: Mapping[str, Any],
        task_context: Mapping[str, Any] | None = None,
    ):
        self.events = tuple(sorted(events, key=lambda item: item.sequence_index))
        self.task_result_reference = task_result_reference
        self.task_outcome = dict(task_outcome)
        self.task_context = dict(task_context or {})
        self._verify()
        self._by_id = {item.event_id: item for item in self.events}

    def _verify(self) -> None:
        if not self.events:
            raise ValueError("trajectory evidence view requires events")
        ids = [item.event_id for item in self.events]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate event IDs")
        indices = [item.sequence_index for item in self.events]
        if indices != sorted(indices) or len(indices) != len(set(indices)):
            raise ValueError("event ordering is duplicated or non-monotonic")
        task_ids = {item.task_id for item in self.events}
        trajectories = {item.trajectory_id for item in self.events}
        snapshots = {item.store_snapshot_id for item in self.events}
        if len(task_ids) != 1 or len(trajectories) != 1 or len(snapshots) != 1:
            raise ValueError("cross-task, trajectory, or Store-snapshot leakage")
        seen: set[str] = set()
        for event in self.events:
            if not set(event.preceding_event_ids) <= seen:
                raise ValueError(f"invalid preceding event linkage: {event.event_id}")
            if event.producing_action_event_id:
                action = next(
                    (item for item in self.events
                     if item.event_id == event.producing_action_event_id), None
                )
                if action is None or action.sequence_index >= event.sequence_index:
                    raise ValueError("observation before or without producing action")
            seen.add(event.event_id)

    def get_event(self, event_id: str) -> NormalizedRuntimeEvent:
        try:
            return self._by_id[event_id]
        except KeyError as exc:
            raise ValueError(f"event not in trajectory: {event_id}") from exc

    @property
    def proposed_actions(self) -> tuple[NormalizedRuntimeEvent, ...]:
        return tuple(x for x in self.events if x.event_type is RuntimeEventType.ACTION_PROPOSED)

    @property
    def executed_actions(self) -> tuple[NormalizedRuntimeEvent, ...]:
        return tuple(x for x in self.events if x.event_type is RuntimeEventType.ACTION_EXECUTED)

    @property
    def observations(self) -> tuple[NormalizedRuntimeEvent, ...]:
        return tuple(x for x in self.events if x.event_type is RuntimeEventType.OBSERVATION_RECEIVED)

    @property
    def binding_decisions(self) -> tuple[NormalizedRuntimeEvent, ...]:
        return tuple(x for x in self.events if x.event_type is RuntimeEventType.BINDING_DECISION)
