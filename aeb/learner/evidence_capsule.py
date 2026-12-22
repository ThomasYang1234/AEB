"""Immutable Evidence Capsule records; capsules are not Binding Experiences."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, ClassVar, Mapping

from aeb.core.schemas import BindingAction, canonical_json, stable_hash
from .claim_types import validate_capsule_claim_types


CAPSULE_SCHEMA_VERSION = "aeb.evidence_capsule.v1"
INTERVENTION_EFFECT_SCHEMA_VERSION = "aeb.intervention_effect.v1"
CAPSULE_PRODUCER_VERSION = "aeb-1.6-evidence-capsule-v2"


class CapsuleQualityStatus(str, Enum):
    GROUNDED = "GROUNDED"
    GROUNDED_WITH_AMBIGUITY = "GROUNDED_WITH_AMBIGUITY"
    INCOMPLETE = "INCOMPLETE"
    CONFLICTING = "CONFLICTING"
    CORRUPTED = "CORRUPTED"
    REJECTED = "REJECTED"


class ObligationSource(str, Enum):
    ENVIRONMENT_OR_TASK_CONTRACT = "ENVIRONMENT_OR_TASK_CONTRACT"
    ACTIVE_BINDING_EXPERIENCE = "ACTIVE_BINDING_EXPERIENCE"
    EXECUTION_PRECONDITION = "EXECUTION_PRECONDITION"
    INFERRED_CANDIDATE_OBLIGATION = "INFERRED_CANDIDATE_OBLIGATION"


@dataclass(frozen=True)
class InterventionEffect:
    SCHEMA_VERSION: ClassVar[str] = INTERVENTION_EFFECT_SCHEMA_VERSION
    schema_version: str
    binding_decision_id: str
    experience_id: str | None
    binding_action: BindingAction
    proposed_action_event_id: str
    executed_action_event_id: str
    pre_intervention_state_event_ids: tuple[str, ...]
    post_intervention_event_ids: tuple[str, ...]
    immediate_effect: str | None
    delayed_effect: str | None
    progress_after_intervention: bool | None
    failure_after_intervention: bool | None
    blocking_loop_detected: bool | None
    recovery_observed: bool | None
    obligation_satisfied: bool | None
    false_positive_signal: bool | None
    effect_confidence: float
    ambiguity_flags: tuple[str, ...]
    # Optional v1-compatible linkage to the separately persisted task-local
    # BindingEvent evidence.  These are observation associations, not causal
    # or evaluator-derived labels.
    advice_followed: bool | None = None
    binding_event_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("invalid intervention effect schema")
        if not all((
            self.binding_decision_id, self.proposed_action_event_id,
            self.executed_action_event_id,
        )):
            raise ValueError("intervention effect linkage is incomplete")
        if not 0 <= self.effect_confidence <= 1:
            raise ValueError("effect confidence must be in [0,1]")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["binding_action"] = self.binding_action.value
        for key in (
            "pre_intervention_state_event_ids", "post_intervention_event_ids",
            "ambiguity_flags", "binding_event_ids",
        ):
            value[key] = list(value[key])
        return value

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "InterventionEffect":
        allowed = {item.name for item in fields(cls)}
        if set(raw) - allowed:
            raise ValueError("unknown intervention effect fields")
        value = dict(raw)
        value["binding_action"] = BindingAction(value["binding_action"])
        for key in (
            "pre_intervention_state_event_ids", "post_intervention_event_ids",
            "ambiguity_flags",
        ):
            value[key] = tuple(value[key])
        value["binding_event_ids"] = tuple(value.get("binding_event_ids", ()))
        value.setdefault("advice_followed", None)
        return cls(**value)

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())


@dataclass(frozen=True)
class EvidenceCapsule:
    SCHEMA_VERSION: ClassVar[str] = CAPSULE_SCHEMA_VERSION
    capsule_id: str
    capsule_version: int
    schema_version: str
    benchmark: str
    campaign_id: str
    run_id: str
    attempt_id: str
    task_id: str
    trajectory_id: str
    input_store_snapshot_id: str
    created_at: str
    producer_version: str
    extraction_config_hash: str
    episode_id: str
    episode_type: str
    start_event_id: str
    end_event_id: str
    event_ids: tuple[str, ...]
    event_window_hash: str
    task_phase: str
    target_identity: str | None
    task_outcome_summary: dict[str, Any]
    environment_exit_status: str | None
    official_result_reference: str | None
    official_success: bool | None
    reward: float | None
    completion_state: str
    outcome_ambiguity: tuple[str, ...]
    key_runtime_event_ids: tuple[str, ...]
    action_event_ids: tuple[str, ...]
    observation_event_ids: tuple[str, ...]
    state_change_event_ids: tuple[str, ...]
    validation_event_ids: tuple[str, ...]
    finalization_event_ids: tuple[str, ...]
    observed_violations: tuple[dict[str, Any], ...]
    satisfied_obligations: tuple[dict[str, Any], ...]
    intervention_effects: tuple[InterventionEffect, ...]
    possible_failure_causes: tuple[dict[str, Any], ...]
    observed_recoveries: tuple[dict[str, Any], ...]
    material_progress_events: tuple[str, ...]
    regression_events: tuple[str, ...]
    grounded_claims: tuple[dict[str, Any], ...]
    inferred_claims: tuple[dict[str, Any], ...]
    claim_to_event_map: dict[str, tuple[str, ...]]
    payload_hashes: dict[str, str]
    missing_evidence_flags: tuple[str, ...]
    contradictory_evidence_flags: tuple[str, ...]
    ambiguity_flags: tuple[str, ...]
    extraction_method: str
    deterministic_segmenter_version: str
    semantic_extractor_version: str
    semantic_model: str | None
    semantic_prompt_version: str
    extraction_confidence: float
    capsule_quality_status: CapsuleQualityStatus
    binding_outcome_attribution_ids: tuple[str, ...] = ()
    calibration_archive_reference: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION or self.capsule_version < 1:
            raise ValueError("invalid EvidenceCapsule schema/version")
        if not self.event_ids or self.start_event_id != self.event_ids[0] or self.end_event_id != self.event_ids[-1]:
            raise ValueError("capsule event boundaries are invalid")
        if self.event_window_hash != stable_hash(list(self.event_ids)):
            raise ValueError("capsule event window hash mismatch")
        if not 0 <= self.extraction_confidence <= 1:
            raise ValueError("extraction confidence must be in [0,1]")
        validate_capsule_claim_types(
            self.grounded_claims, self.inferred_claims,
            possible_failure_causes=self.possible_failure_causes,
            observed_recoveries=self.observed_recoveries,
        )
        for violation in self.observed_violations:
            required = {
                "violation_claim", "obligation_source", "target_identity",
                "violating_action_event_id", "supporting_observation_event_ids",
                "imminence_or_occurrence", "confidence", "ambiguity_flags",
            }
            if not required <= set(violation):
                raise ValueError("observed violation is structurally incomplete")
            ObligationSource(violation["obligation_source"])
        for obligation in self.satisfied_obligations:
            required = {
                "obligation_claim", "obligation_source", "satisfying_event_ids",
                "target_identity", "satisfaction_scope", "confidence",
            }
            if not required <= set(obligation):
                raise ValueError("satisfied obligation is structurally incomplete")
            ObligationSource(obligation["obligation_source"])

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["capsule_quality_status"] = self.capsule_quality_status.value
        value["intervention_effects"] = [
            item.to_dict() for item in self.intervention_effects
        ]
        for key, item in tuple(value.items()):
            if isinstance(item, tuple):
                value[key] = list(item)
        value["claim_to_event_map"] = {
            key: list(ids) for key, ids in self.claim_to_event_map.items()
        }
        return value

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EvidenceCapsule":
        allowed = {item.name for item in fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown capsule fields: {sorted(unknown)}")
        value = dict(raw)
        tuple_fields = (
            "event_ids", "outcome_ambiguity", "key_runtime_event_ids",
            "action_event_ids", "observation_event_ids",
            "state_change_event_ids", "validation_event_ids",
            "finalization_event_ids", "observed_violations",
            "satisfied_obligations", "possible_failure_causes",
            "observed_recoveries", "material_progress_events",
            "regression_events", "grounded_claims", "inferred_claims",
            "missing_evidence_flags", "contradictory_evidence_flags",
            "ambiguity_flags",
            "binding_outcome_attribution_ids",
        )
        for key in tuple_fields:
            value[key] = tuple(value[key])
        value["intervention_effects"] = tuple(
            InterventionEffect.from_dict(item)
            for item in value["intervention_effects"]
        )
        value["claim_to_event_map"] = {
            key: tuple(ids) for key, ids in value["claim_to_event_map"].items()
        }
        value["capsule_quality_status"] = CapsuleQualityStatus(
            value["capsule_quality_status"]
        )
        return cls(**value)

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())


def derive_capsule_id(
    *, task_id: str, trajectory_id: str, episode_id: str,
    event_window_hash: str, extraction_config_hash: str,
) -> str:
    return "cap_" + stable_hash({
        "task_id": task_id, "trajectory_id": trajectory_id,
        "episode_id": episode_id, "event_window_hash": event_window_hash,
        "extraction_config_hash": extraction_config_hash,
    })[:24]
