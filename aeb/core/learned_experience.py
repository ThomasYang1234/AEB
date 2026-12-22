"""Typed persistent records for the production AEB evolving store.

The Store validates records and proposals; it never invents semantic content or
decides whether evidence is sufficient.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, ClassVar, Mapping, TypeVar

from .schemas import BindingAction, canonical_json, stable_hash


LEARNED_EXPERIENCE_SCHEMA_VERSION = "aeb.binding_experience_record.v2"
LEARNED_EXPERIENCE_PRODUCER_VERSION = "aeb-1.6-evolving-store-v2"
EVIDENCE_SCHEMA_VERSION = "aeb.experience_evidence_record.v1"
BINDING_OUTCOME_SCHEMA_VERSION = "aeb.binding_outcome_record.v1"
MUTATION_SCHEMA_VERSION = "aeb.experience_mutation_proposal.v1"
SNAPSHOT_MANIFEST_SCHEMA_VERSION = "aeb.store_snapshot_manifest.v1"
TASK_COMMIT_SCHEMA_VERSION = "aeb.task_commit_manifest.v1"


class LearnedExperienceLifecycle(str, Enum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    WEAKENED = "weakened"
    RETIRED = "retired"


class MutationOperation(str, Enum):
    CREATE = "CREATE"
    MERGE = "MERGE"
    GENERALIZE = "GENERALIZE"
    SPECIALIZE = "SPECIALIZE"
    STRENGTHEN = "STRENGTHEN"
    WEAKEN = "WEAKEN"
    UPDATE_BINDING_SEMANTICS = "UPDATE_BINDING_SEMANTICS"
    ADD_SUPPORT = "ADD_SUPPORT"
    ADD_CONTRADICTION = "ADD_CONTRADICTION"
    ADD_BINDING_OUTCOME = "ADD_BINDING_OUTCOME"
    ADD_RELATION = "ADD_RELATION"
    REMOVE_RELATION = "REMOVE_RELATION"
    RETIRE = "RETIRE"


T = TypeVar("T", bound="StrictRecord")


class StrictRecord:
    schema_version: str
    SCHEMA_VERSION: ClassVar[str]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key, value in tuple(data.items()):
            if isinstance(value, Enum):
                data[key] = value.value
            elif isinstance(value, (tuple, list)):
                data[key] = [
                    item.value if isinstance(item, Enum) else item for item in value
                ]
        return data

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def _strict_data(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        allowed = {item.name for item in fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown fields for {cls.__name__}: {sorted(unknown)}")
        data = dict(raw)
        if data.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError(f"invalid {cls.__name__} schema_version")
        return data


def derive_experience_id(semantic_identity_key: str) -> str:
    if not semantic_identity_key:
        raise ValueError("semantic_identity_key is required")
    return f"be_{stable_hash({'semantic_identity_key': semantic_identity_key})[:24]}"


def derive_record_id(prefix: str, payload: Mapping[str, Any]) -> str:
    return f"{prefix}_{stable_hash(payload)[:24]}"


def binding_experience_semantic_content(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: raw[key] for key in (
            "experience_statement", "rationale", "failure_or_success_pattern",
            "reusable_guidance", "obligation", "satisfaction_conditions",
            "violation_conditions", "recovery_policy", "trigger_conditions",
            "state_features", "action_features", "observation_features",
            "target_scope", "benchmark_scope", "supported_binding_actions",
            "preferred_initial_action", "escalation_conditions",
            "downgrade_conditions", "release_conditions",
            "enforcement_constraint", "advice_template", "control_cost",
        )
    }


def compute_binding_experience_content_hash(raw: Mapping[str, Any]) -> str:
    content = binding_experience_semantic_content(raw)
    normalized = dict(content)
    normalized["supported_binding_actions"] = [
        item.value if isinstance(item, BindingAction) else item
        for item in content["supported_binding_actions"]
    ]
    preferred = content["preferred_initial_action"]
    normalized["preferred_initial_action"] = (
        preferred.value if isinstance(preferred, BindingAction) else preferred
    )
    return stable_hash(normalized)


@dataclass(frozen=True)
class BindingExperienceRecord(StrictRecord):
    SCHEMA_VERSION: ClassVar[str] = LEARNED_EXPERIENCE_SCHEMA_VERSION

    # Identity
    experience_id: str
    experience_version: int
    schema_version: str
    content_hash: str
    semantic_identity_key: str
    created_at: str
    updated_at: str
    producer_version: str

    # Lineage and provenance
    parent_experience_ids: tuple[str, ...]
    source_task_ids: tuple[str, ...]
    source_episode_ids: tuple[str, ...]
    source_trajectory_ids: tuple[str, ...]
    originating_snapshot_id: str
    latest_update_task_id: str
    lineage_depth: int
    mutation_history_ids: tuple[str, ...]

    # Learned content
    experience_statement: str
    rationale: str
    failure_or_success_pattern: dict[str, Any]
    reusable_guidance: str
    obligation: dict[str, Any]
    satisfaction_conditions: dict[str, Any]
    violation_conditions: dict[str, Any]
    recovery_policy: dict[str, Any]

    # Applicability
    trigger_conditions: dict[str, Any]
    state_features: tuple[str, ...]
    action_features: tuple[str, ...]
    observation_features: tuple[str, ...]
    target_scope: dict[str, Any]
    benchmark_scope: tuple[str, ...]
    positive_applicability_examples: tuple[dict[str, Any], ...]
    negative_applicability_examples: tuple[dict[str, Any], ...]
    ambiguity_conditions: tuple[dict[str, Any], ...]

    # Binding semantics
    supported_binding_actions: tuple[BindingAction, ...]
    preferred_initial_action: BindingAction
    escalation_conditions: dict[str, Any]
    downgrade_conditions: dict[str, Any]
    release_conditions: dict[str, Any]
    enforcement_constraint: dict[str, Any]
    advice_template: str
    control_cost: float

    # Evidence state
    support_count: int
    contradiction_count: int
    successful_use_count: int
    failed_use_count: int
    false_positive_count: int
    advice_followed_count: int
    advice_ignored_count: int
    enforcement_helped_count: int
    enforcement_blocked_count: int
    downgrade_helped_count: int
    release_correct_count: int
    confidence: float
    applicability_precision_estimate: float | None
    binding_effect_estimate: float | None
    evidence_record_ids: tuple[str, ...]
    binding_outcome_record_ids: tuple[str, ...]

    # Relations
    duplicate_of: str | None
    generalizes: tuple[str, ...]
    specializes: tuple[str, ...]
    conflicts_with: tuple[str, ...]
    compatible_with: tuple[str, ...]
    supersedes: tuple[str, ...]

    # Lifecycle / retirement
    lifecycle_status: LearnedExperienceLifecycle
    retirement_reason: str | None
    retired_at: str | None
    retired_by_task_id: str | None

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("invalid BindingExperienceRecord schema")
        if not self.experience_id or self.experience_version < 1:
            raise ValueError("stable experience identity and positive version required")
        if not self.semantic_identity_key:
            raise ValueError("semantic_identity_key is required")
        if not self.source_task_ids or not self.source_episode_ids or not self.source_trajectory_ids:
            raise ValueError("task, episode, and trajectory provenance are required")
        if not self.experience_statement or not self.reusable_guidance:
            raise ValueError("learned content is required")
        if not all((
            self.obligation, self.satisfaction_conditions,
            self.violation_conditions, self.recovery_policy,
        )):
            raise ValueError(
                "paper-authoritative obligation, satisfaction, violation, and "
                "recovery policy must be explicit"
            )
        if not self.benchmark_scope:
            raise ValueError("benchmark_scope is required")
        if self.preferred_initial_action not in self.supported_binding_actions:
            raise ValueError("preferred action must be supported")
        if min(
            self.support_count, self.contradiction_count, self.successful_use_count,
            self.failed_use_count, self.false_positive_count, self.lineage_depth,
            self.advice_followed_count, self.advice_ignored_count,
            self.enforcement_helped_count, self.enforcement_blocked_count,
            self.downgrade_helped_count, self.release_correct_count,
        ) < 0:
            raise ValueError("counts and lineage depth cannot be negative")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")
        if self.lifecycle_status is LearnedExperienceLifecycle.RETIRED:
            if not self.retirement_reason or not self.retired_at or not self.retired_by_task_id:
                raise ValueError("retired records require complete retirement provenance")
        elif self.retirement_reason or self.retired_at or self.retired_by_task_id:
            raise ValueError("non-retired records cannot carry retirement fields")
        expected = self.compute_content_hash()
        if self.content_hash != expected:
            raise ValueError("content_hash does not match persisted semantic content")

    def semantic_content(self) -> dict[str, Any]:
        return binding_experience_semantic_content(self.to_dict())

    def compute_content_hash(self) -> str:
        return stable_hash(self.semantic_content())

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BindingExperienceRecord":
        data = cls._strict_data(raw)
        tuple_fields = (
            "parent_experience_ids", "source_task_ids", "source_episode_ids",
            "source_trajectory_ids", "mutation_history_ids", "state_features",
            "action_features", "observation_features", "benchmark_scope",
            "positive_applicability_examples", "negative_applicability_examples",
            "ambiguity_conditions", "evidence_record_ids",
            "binding_outcome_record_ids", "generalizes", "specializes",
            "conflicts_with", "compatible_with", "supersedes",
        )
        for key in tuple_fields:
            data[key] = tuple(data[key])
        data["supported_binding_actions"] = tuple(
            BindingAction(item) for item in data["supported_binding_actions"]
        )
        data["preferred_initial_action"] = BindingAction(data["preferred_initial_action"])
        data["lifecycle_status"] = LearnedExperienceLifecycle(data["lifecycle_status"])
        return cls(**data)


LearnedBindingExperience = BindingExperienceRecord


@dataclass(frozen=True)
class ExperienceEvidenceRecord(StrictRecord):
    SCHEMA_VERSION: ClassVar[str] = EVIDENCE_SCHEMA_VERSION
    evidence_id: str
    schema_version: str
    experience_id: str
    task_id: str
    trajectory_id: str
    episode_id: str
    benchmark: str
    evidence_type: str
    support_or_contradiction: str
    action_event_ids: tuple[str, ...]
    observation_event_ids: tuple[str, ...]
    task_outcome_reference: str
    binding_decision_reference: str | None
    binding_outcome_reference: str | None
    grounding_hashes: tuple[str, ...]
    confidence: float
    ambiguity_flags: tuple[str, ...]
    created_at: str
    producer_version: str

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("invalid evidence schema")
        if self.support_or_contradiction not in {"support", "contradiction"}:
            raise ValueError("evidence polarity must be support or contradiction")
        if not all((self.evidence_id, self.experience_id, self.task_id, self.trajectory_id, self.episode_id)):
            raise ValueError("evidence provenance is incomplete")
        if not self.action_event_ids or not self.observation_event_ids or not self.grounding_hashes:
            raise ValueError("evidence requires event linkage and grounding hashes")
        if not self.task_outcome_reference:
            raise ValueError("evidence requires a task outcome reference")
        if not 0 <= self.confidence <= 1:
            raise ValueError("evidence confidence must be in [0,1]")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExperienceEvidenceRecord":
        data = cls._strict_data(raw)
        for key in ("action_event_ids", "observation_event_ids", "grounding_hashes", "ambiguity_flags"):
            data[key] = tuple(data[key])
        return cls(**data)


@dataclass(frozen=True)
class BindingOutcomeRecord(StrictRecord):
    SCHEMA_VERSION: ClassVar[str] = BINDING_OUTCOME_SCHEMA_VERSION
    binding_outcome_id: str
    schema_version: str
    experience_id: str
    task_id: str
    decision_id: str
    proposed_action_id: str
    executed_action_id: str
    binding_action: BindingAction
    applicability_confidence: float
    advice_followed: bool | None
    enforcement_applied: bool
    subsequent_progress: bool | None
    subsequent_failure: bool | None
    obligation_satisfied: bool | None
    false_positive_intervention: bool | None
    recovery_observed: bool | None
    outcome_window: dict[str, Any]
    environment_result_reference: str
    created_at: str
    experience_version: int | None = None
    attribution_confidence: float | None = None
    grounding_references: tuple[str, ...] = ()
    attribution_version: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("invalid binding outcome schema")
        if not all((self.binding_outcome_id, self.experience_id, self.task_id, self.decision_id)):
            raise ValueError("binding outcome linkage is incomplete")
        if not self.proposed_action_id or not self.executed_action_id:
            raise ValueError("proposed and executed action references are required")
        if not self.environment_result_reference:
            raise ValueError("binding outcome requires an environment result reference")
        if not 0 <= self.applicability_confidence <= 1:
            raise ValueError("applicability confidence must be in [0,1]")
        if self.experience_version is not None and self.experience_version < 1:
            raise ValueError("experience_version must be positive")
        if (
            self.attribution_confidence is not None
            and not 0 <= self.attribution_confidence <= 1
        ):
            raise ValueError("attribution confidence must be in [0,1]")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BindingOutcomeRecord":
        data = cls._strict_data(raw)
        data["binding_action"] = BindingAction(data["binding_action"])
        data["grounding_references"] = tuple(data.get("grounding_references", ()))
        return cls(**data)


@dataclass(frozen=True)
class ExperienceMutationProposal(StrictRecord):
    SCHEMA_VERSION: ClassVar[str] = MUTATION_SCHEMA_VERSION
    mutation_id: str
    schema_version: str
    operation: MutationOperation
    target_experience_ids: tuple[str, ...]
    proposed_record: dict[str, Any] | None
    evidence_record_ids: tuple[str, ...]
    binding_outcome_record_ids: tuple[str, ...]
    reason: str
    proposer_version: str
    task_id: str
    expected_parent_versions: dict[str, int]
    preconditions: dict[str, Any]
    created_at: str

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("invalid mutation proposal schema")
        if not self.mutation_id or not self.task_id or not self.reason:
            raise ValueError("mutation identity, task and reason are required")
        if self.operation is MutationOperation.CREATE and self.target_experience_ids:
            raise ValueError("CREATE cannot target an existing experience")
        if self.operation is not MutationOperation.CREATE and not self.target_experience_ids:
            raise ValueError(f"{self.operation.value} requires target experience IDs")
        if self.operation in {
            MutationOperation.CREATE, MutationOperation.MERGE,
            MutationOperation.GENERALIZE, MutationOperation.SPECIALIZE,
            MutationOperation.STRENGTHEN, MutationOperation.WEAKEN,
            MutationOperation.UPDATE_BINDING_SEMANTICS, MutationOperation.RETIRE,
        } and self.proposed_record is None:
            raise ValueError(f"{self.operation.value} requires proposed_record")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExperienceMutationProposal":
        data = cls._strict_data(raw)
        data["operation"] = MutationOperation(data["operation"])
        data["target_experience_ids"] = tuple(data["target_experience_ids"])
        data["evidence_record_ids"] = tuple(data["evidence_record_ids"])
        data["binding_outcome_record_ids"] = tuple(data["binding_outcome_record_ids"])
        return cls(**data)


@dataclass(frozen=True)
class StoreSnapshotManifest(StrictRecord):
    SCHEMA_VERSION: ClassVar[str] = SNAPSHOT_MANIFEST_SCHEMA_VERSION
    snapshot_id: str
    schema_version: str
    snapshot_sequence: int
    parent_snapshot_id: str | None
    parent_snapshot_hash: str | None
    snapshot_hash: str
    task_id: str | None
    task_stream_position: int
    benchmark: str
    campaign_id: str
    run_id: str
    store_schema_version: str
    learner_version: str
    policy_version: str
    config_hash: str
    code_hash: str
    experience_versions: dict[str, int]
    mutation_ids: tuple[str, ...]
    record_count_by_lifecycle: dict[str, int]
    evidence_record_count: int
    binding_outcome_record_count: int
    mutation_count: int
    created_at: str
    clean_commit: bool
    integrity_status: str

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("invalid snapshot manifest schema")
        if self.snapshot_sequence < 0 or self.task_stream_position < 0:
            raise ValueError("snapshot sequence and stream position cannot be negative")
        if self.clean_commit and self.integrity_status != "verified":
            raise ValueError("clean snapshots must be verified")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "StoreSnapshotManifest":
        data = cls._strict_data(raw)
        data["mutation_ids"] = tuple(data["mutation_ids"])
        return cls(**data)


@dataclass(frozen=True)
class TaskCommitManifest(StrictRecord):
    SCHEMA_VERSION: ClassVar[str] = TASK_COMMIT_SCHEMA_VERSION
    transaction_id: str
    schema_version: str
    input_snapshot_id: str
    output_snapshot_id: str | None
    task_id: str
    task_stream_position: int
    staged_mutation_ids: tuple[str, ...]
    accepted_mutation_ids: tuple[str, ...]
    rejected_mutation_ids: tuple[str, ...]
    rejection_reasons: dict[str, str]
    task_outcome_reference: str
    trajectory_hash: str
    binding_audit_hash: str
    started_at: str
    committed_at: str | None
    commit_status: str
    resume_of_transaction_id: str | None

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("invalid task commit manifest schema")
        if self.task_stream_position < 1:
            raise ValueError("task_stream_position must be positive")
        if self.commit_status not in {
            "pending", "committed", "aborted", "failed", "quarantined"
        }:
            raise ValueError("invalid commit_status")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TaskCommitManifest":
        data = cls._strict_data(raw)
        for key in ("staged_mutation_ids", "accepted_mutation_ids", "rejected_mutation_ids"):
            data[key] = tuple(data[key])
        return cls(**data)


PERSISTENT_LIFECYCLE_TRANSITIONS = {
    LearnedExperienceLifecycle.CANDIDATE: {
        LearnedExperienceLifecycle.CANDIDATE,
        LearnedExperienceLifecycle.ACTIVE,
        LearnedExperienceLifecycle.WEAKENED,
        LearnedExperienceLifecycle.RETIRED,
    },
    LearnedExperienceLifecycle.ACTIVE: {
        LearnedExperienceLifecycle.ACTIVE,
        LearnedExperienceLifecycle.WEAKENED,
        LearnedExperienceLifecycle.RETIRED,
    },
    LearnedExperienceLifecycle.WEAKENED: {
        LearnedExperienceLifecycle.WEAKENED,
        LearnedExperienceLifecycle.ACTIVE,
        LearnedExperienceLifecycle.RETIRED,
    },
    LearnedExperienceLifecycle.RETIRED: {
        LearnedExperienceLifecycle.RETIRED,
    },
}


def validate_persistent_transition(
    previous: BindingExperienceRecord,
    proposed: BindingExperienceRecord,
) -> None:
    if previous.experience_id != proposed.experience_id:
        raise ValueError("updates must preserve experience_id")
    if proposed.experience_version != previous.experience_version + 1:
        raise ValueError("experience_version must increase exactly by one")
    if proposed.lifecycle_status not in PERSISTENT_LIFECYCLE_TRANSITIONS[previous.lifecycle_status]:
        raise ValueError(
            f"prohibited persistent lifecycle transition "
            f"{previous.lifecycle_status.value}->{proposed.lifecycle_status.value}"
        )
    if previous.lifecycle_status is LearnedExperienceLifecycle.RETIRED:
        if proposed.lifecycle_status is not LearnedExperienceLifecycle.RETIRED:
            raise ValueError("retired experience cannot reactivate")
        if proposed.content_hash != previous.content_hash:
            raise ValueError("retired experience content cannot be modified")
