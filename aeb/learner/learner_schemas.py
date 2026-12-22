"""Typed records for the generic Binding Experience Learner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, ClassVar, Mapping

from aeb.core.schemas import canonical_json, stable_hash


LEARNABLE_VIEW_SCHEMA = "aeb.learnable_capsule_view.v1"
CANDIDATE_SCHEMA = "aeb.candidate_binding_experience.v1"
MATCH_SCHEMA = "aeb.experience_match_result.v1"
DECISION_SCHEMA = "aeb.learner_decision.v1"
TASK_RESULT_SCHEMA = "aeb.learner_task_result.v1"
LEARNER_VERSION = "aeb-binding-experience-learner-v1"


class MatchType(str, Enum):
    EXACT_SAME_CONCEPT = "EXACT_SAME_CONCEPT"
    SUPPORTS_EXISTING = "SUPPORTS_EXISTING"
    CONTRADICTS_EXISTING = "CONTRADICTS_EXISTING"
    CANDIDATE_GENERALIZES_EXISTING = "CANDIDATE_GENERALIZES_EXISTING"
    CANDIDATE_SPECIALIZES_EXISTING = "CANDIDATE_SPECIALIZES_EXISTING"
    RELATED_BUT_DISTINCT = "RELATED_BUT_DISTINCT"
    CONFLICTING = "CONFLICTING"
    NO_MATCH = "NO_MATCH"
    AMBIGUOUS = "AMBIGUOUS"


class LearnerAction(str, Enum):
    CREATE_CANDIDATE = "CREATE_CANDIDATE"
    ACTIVATE_CANDIDATE = "ACTIVATE_CANDIDATE"
    ADD_SUPPORT = "ADD_SUPPORT"
    ADD_CONTRADICTION = "ADD_CONTRADICTION"
    ADD_COUNTEREXAMPLE = "ADD_COUNTEREXAMPLE"
    MERGE = "MERGE"
    GENERALIZE = "GENERALIZE"
    SPECIALIZE = "SPECIALIZE"
    STRENGTHEN = "STRENGTHEN"
    WEAKEN = "WEAKEN"
    REVISE_BINDING_POLICY = "REVISE_BINDING_POLICY"
    UPDATE_UTILITY = "UPDATE_UTILITY"
    RETIRE = "RETIRE"
    RETAIN_EVIDENCE_ONLY = "RETAIN_EVIDENCE_ONLY"
    ABSTAIN = "ABSTAIN"


class AdjudicationOutcome(str, Enum):
    ACCEPT = "ACCEPT"
    ACCEPT_WITH_WEAKENED_SCOPE = "ACCEPT_WITH_WEAKENED_SCOPE"
    RETAIN_EVIDENCE_ONLY = "RETAIN_EVIDENCE_ONLY"
    REJECT_INSUFFICIENT_EVIDENCE = "REJECT_INSUFFICIENT_EVIDENCE"
    REJECT_CONFLICT = "REJECT_CONFLICT"
    REJECT_DUPLICATE = "REJECT_DUPLICATE"
    REJECT_GROUNDING_FAILURE = "REJECT_GROUNDING_FAILURE"
    REJECT_INVALID_TRANSITION = "REJECT_INVALID_TRANSITION"
    REJECT_UNSAFE_BINDING_POLICY = "REJECT_UNSAFE_BINDING_POLICY"


class Record:
    SCHEMA_VERSION: ClassVar[str]
    schema_version: str

    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, tuple):
                return [convert(item) for item in value]
            if isinstance(value, list):
                return [convert(item) for item in value]
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            return value
        return convert(asdict(self))

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def strict(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        unknown = set(raw) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
        if raw.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError(f"invalid {cls.__name__} schema")
        return dict(raw)


@dataclass(frozen=True)
class LearnableCapsuleView(Record):
    SCHEMA_VERSION: ClassVar[str] = LEARNABLE_VIEW_SCHEMA
    schema_version: str
    capsule_id: str
    task_id: str
    benchmark: str
    episode_type: str
    target_identity: str | None
    task_outcome: dict[str, Any]
    grounded_facts: tuple[dict[str, Any], ...]
    inferred_claims: tuple[dict[str, Any], ...]
    violations: tuple[dict[str, Any], ...]
    satisfied_obligations: tuple[dict[str, Any], ...]
    intervention_effects: tuple[dict[str, Any], ...]
    failure_or_success_causes: tuple[dict[str, Any], ...]
    ambiguity_flags: tuple[str, ...]
    capsule_quality: str
    input_snapshot_id: str
    event_references: tuple[str, ...]
    payload_hashes: dict[str, str]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LearnableCapsuleView":
        value = cls.strict(raw)
        for key in (
            "grounded_facts", "inferred_claims", "violations",
            "satisfied_obligations", "intervention_effects",
            "failure_or_success_causes", "ambiguity_flags", "event_references",
        ):
            value[key] = tuple(value[key])
        return cls(**value)


@dataclass(frozen=True)
class CandidateBindingExperience(Record):
    SCHEMA_VERSION: ClassVar[str] = CANDIDATE_SCHEMA
    schema_version: str
    candidate_id: str
    scope: dict[str, Any]
    condition: dict[str, Any]
    obligation: dict[str, Any]
    observables: dict[str, tuple[str, ...]]
    satisfaction: dict[str, Any]
    violation: dict[str, Any]
    recovery_policy: dict[str, Any]
    binding_policy: dict[str, Any]
    utility_statistics: dict[str, Any]
    experience_statement: str
    rationale: str
    supporting_capsule_ids: tuple[str, ...]
    supporting_event_ids: tuple[str, ...]
    negative_example_ids: tuple[str, ...]
    ambiguity_conditions: tuple[dict[str, Any], ...]
    proposed_confidence: float
    proposed_lifecycle: str
    semantic_identity_key: str
    induction_reason: str
    inferred_fields: tuple[str, ...]
    directly_grounded_fields: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("invalid candidate schema")
        for value in (
            self.scope, self.condition, self.obligation, self.observables,
            self.satisfaction, self.violation, self.recovery_policy,
            self.binding_policy, self.utility_statistics,
        ):
            if not value:
                raise ValueError("all nine paper fields must be structured and non-empty")
        if not self.experience_statement or not self.semantic_identity_key:
            raise ValueError("plain-text-only or identity-free candidate rejected")
        if self.proposed_lifecycle not in {"candidate", "active"}:
            raise ValueError("invalid proposed lifecycle")
        if not 0 <= self.proposed_confidence <= 1:
            raise ValueError("candidate confidence must be in [0,1]")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CandidateBindingExperience":
        value = cls.strict(raw)
        for key in (
            "supporting_capsule_ids", "supporting_event_ids",
            "negative_example_ids", "ambiguity_conditions",
            "inferred_fields", "directly_grounded_fields",
        ):
            value[key] = tuple(value[key])
        value["observables"] = {
            key: tuple(items) for key, items in value["observables"].items()
        }
        return cls(**value)


@dataclass(frozen=True)
class ExperienceMatchResult(Record):
    SCHEMA_VERSION: ClassVar[str] = MATCH_SCHEMA
    schema_version: str
    candidate_id: str
    existing_experience_id: str | None
    existing_version: int | None
    match_type: MatchType
    semantic_similarity: float
    scope_overlap: float
    condition_overlap: float
    obligation_overlap: float
    observable_compatibility: float
    binding_policy_compatibility: float
    contradiction_detected: bool
    relation_candidates: tuple[str, ...]
    matched_evidence: tuple[str, ...]
    mismatch_reasons: tuple[str, ...]
    confidence: float

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExperienceMatchResult":
        value = cls.strict(raw)
        value["match_type"] = MatchType(value["match_type"])
        for key in ("relation_candidates", "matched_evidence", "mismatch_reasons"):
            value[key] = tuple(value[key])
        return cls(**value)


@dataclass(frozen=True)
class LearnerDecision(Record):
    SCHEMA_VERSION: ClassVar[str] = DECISION_SCHEMA
    schema_version: str
    decision_id: str
    capsule_ids: tuple[str, ...]
    target_experience_ids: tuple[str, ...]
    selected_action: LearnerAction
    rationale: str
    confidence: float
    evidence_sufficiency: dict[str, Any]
    ambiguity_flags: tuple[str, ...]
    proposed_mutation_ids: tuple[str, ...]
    rejected_alternatives: tuple[str, ...]
    adjudicator_version: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LearnerDecision":
        value = cls.strict(raw)
        value["selected_action"] = LearnerAction(value["selected_action"])
        for key in (
            "capsule_ids", "target_experience_ids", "ambiguity_flags",
            "proposed_mutation_ids", "rejected_alternatives",
        ):
            value[key] = tuple(value[key])
        return cls(**value)


@dataclass(frozen=True)
class LearnerTaskResult(Record):
    SCHEMA_VERSION: ClassVar[str] = TASK_RESULT_SCHEMA
    schema_version: str
    task_id: str
    input_snapshot_id: str
    capsule_manifest_id: str
    capsules_seen: tuple[str, ...]
    capsules_rejected: dict[str, str]
    candidate_experiences_induced: tuple[str, ...]
    existing_experiences_considered: tuple[str, ...]
    learner_decisions: tuple[dict[str, Any], ...]
    mutation_proposals: tuple[dict[str, Any], ...]
    retained_unassigned_evidence: tuple[str, ...]
    rejected_proposals: dict[str, str]
    output_transaction_id: str | None
    audit_hash: str
    status: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LearnerTaskResult":
        value = cls.strict(raw)
        for key in (
            "capsules_seen", "candidate_experiences_induced",
            "existing_experiences_considered", "learner_decisions",
            "mutation_proposals", "retained_unassigned_evidence",
        ):
            value[key] = tuple(value[key])
        return cls(**value)


def record_id(prefix: str, payload: Mapping[str, Any]) -> str:
    return f"{prefix}_{stable_hash(payload)[:24]}"
