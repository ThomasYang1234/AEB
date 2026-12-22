"""Immutable, benchmark-neutral pre-decision runtime context."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

from aeb.core.schemas import canonical_json, stable_hash


CONTEXT_SCHEMA_VERSION = "aeb.binding_runtime_context.v1"


@dataclass(frozen=True)
class BindingRuntimeContext:
    benchmark: str; campaign_id: str; run_id: str; attempt_id: str
    task_id: str; trajectory_id: str; decision_id: str
    sequence_index: int; store_snapshot_id: str; adapter_version: str
    task_description_features: dict[str, Any]; task_scope: dict[str, Any]
    task_phase: str; environment_capabilities: tuple[str, ...]
    official_result_state: dict[str, Any]
    normalized_state: dict[str, Any]; target_identity: str | None
    target_type: str | None; material_state_generation: int
    repository_or_page_state_identity: str | None
    progress_state: dict[str, Any]; failure_state: dict[str, Any]
    validation_state: dict[str, Any]; finalization_state: dict[str, Any]
    proposed_action_id: str | None; proposed_action_type: str | None
    proposed_action_target: str | None; proposed_action_features: dict[str, Any]
    reversibility: str; finalizing_or_irreversible: bool
    recent_action_event_ids: tuple[str, ...]
    recent_observation_event_ids: tuple[str, ...]
    recent_state_changes: tuple[dict[str, Any], ...]
    recent_failures: tuple[dict[str, Any], ...]
    recent_validations: tuple[dict[str, Any], ...]
    recent_progress: tuple[dict[str, Any], ...]
    recent_binding_events: tuple[dict[str, Any], ...]
    previously_retrieved_experience_ids: tuple[str, ...]
    currently_activated_experience_ids: tuple[str, ...]
    active_obligation_instances: tuple[dict[str, Any], ...]
    deferred_or_conflicted_experience_ids: tuple[str, ...]
    immutable_event_references: tuple[str, ...]
    payload_hashes: dict[str, str]
    missing_observable_flags: tuple[str, ...]
    ambiguity_flags: tuple[str, ...]
    context_hash: str
    schema_version: str = CONTEXT_SCHEMA_VERSION

    def __post_init__(self):
        if self.schema_version != CONTEXT_SCHEMA_VERSION:
            raise ValueError("invalid BindingRuntimeContext schema")
        if self.sequence_index < 0 or self.material_state_generation < 0:
            raise ValueError("runtime ordering values cannot be negative")
        if not all((self.task_id, self.decision_id, self.store_snapshot_id)):
            raise ValueError("runtime context identity is incomplete")
        if self.proposed_action_id is None and (
            self.proposed_action_type is not None
            or self.proposed_action_target is not None
            or self.proposed_action_features
            or self.finalizing_or_irreversible
        ):
            raise ValueError(
                "pre-action context cannot contain proposal-dependent features"
            )
        if self.official_result_state.get("available") is True:
            raise ValueError("future official result cannot enter pre-decision context")
        if self.context_hash != self.compute_hash():
            raise ValueError("runtime context hash mismatch")

    def payload(self) -> dict[str, Any]:
        raw = asdict(self)
        raw.pop("context_hash")
        return raw

    def compute_hash(self) -> str:
        return stable_hash(self.payload())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    def feature_map(self) -> dict[str, Any]:
        raw = self.to_dict()
        output = dict(raw)
        for group in (
            "task_description_features", "task_scope", "progress_state",
            "failure_state", "validation_state", "finalization_state",
            "proposed_action_features", "normalized_state",
        ):
            output.update(raw[group])
            output[group] = raw[group]
        output["recent_actions"] = self.recent_action_event_ids
        output["recent_observations"] = self.recent_observation_event_ids
        return output

    @property
    def proposal_available(self) -> bool:
        """Whether this context was built from a real acting-model proposal."""

        return self.proposed_action_id is not None

    @classmethod
    def build(cls, **raw: Any) -> "BindingRuntimeContext":
        raw.setdefault("schema_version", CONTEXT_SCHEMA_VERSION)
        raw["context_hash"] = ""
        temporary = object.__new__(cls)
        for item in fields(cls):
            object.__setattr__(temporary, item.name, raw[item.name])
        raw["context_hash"] = temporary.compute_hash()
        return cls(**raw)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BindingRuntimeContext":
        unknown = set(raw) - {x.name for x in fields(cls)}
        if unknown:
            raise ValueError(f"unknown runtime context fields:{sorted(unknown)}")
        value = dict(raw)
        tuple_fields = (
            "environment_capabilities", "recent_action_event_ids",
            "recent_observation_event_ids", "recent_state_changes",
            "recent_failures", "recent_validations", "recent_progress",
            "recent_binding_events", "previously_retrieved_experience_ids",
            "currently_activated_experience_ids", "active_obligation_instances",
            "deferred_or_conflicted_experience_ids", "immutable_event_references",
            "missing_observable_flags", "ambiguity_flags",
        )
        for key in tuple_fields:
            value[key] = tuple(value[key])
        return cls(**value)
