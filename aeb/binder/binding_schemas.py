"""Authoritative task-local Dynamic Experience Binder schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, ClassVar, Mapping

from aeb.core.schemas import BindingAction, canonical_json, stable_hash


POLICY_VERSION = "aeb-dynamic-policy-v1"
ARBITRATION_VERSION = "aeb-binding-arbitration-v1"
EXECUTOR_VERSION = "aeb-binding-executor-v1"


class BindingControlLevel(str, Enum):
    NONE = "NONE"
    ADVISORY = "ADVISORY"
    ENFORCING = "ENFORCING"
    RELAXED = "RELAXED"
    RELEASED = "RELEASED"


class ReconsiderationResponseType(str, Enum):
    KEEP_ORIGINAL = "KEEP_ORIGINAL"
    REVISE_ACTION = "REVISE_ACTION"
    ABSTAIN = "ABSTAIN"
    INVALID_RESPONSE = "INVALID_RESPONSE"
    MODEL_OR_AGENT_ERROR = "MODEL_OR_AGENT_ERROR"


class ExecutionStatus(str, Enum):
    EXECUTABLE = "EXECUTABLE"
    FALLBACK = "FALLBACK"
    FAILED_CLOSED = "FAILED_CLOSED"


def derive_id(prefix: str, payload: Mapping[str, Any]) -> str:
    return f"{prefix}_{stable_hash(dict(payload))[:24]}"


class StrictBinderRecord:
    """Strict, round-trippable record with enum-aware JSON conversion."""

    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, tuple):
                return [convert(item) for item in value]
            if isinstance(value, dict):
                return {str(key): convert(item) for key, item in value.items()}
            return value
        return convert(asdict(self))

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def _strict(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        expected = {item.name for item in fields(cls)}
        unknown = set(raw) - expected
        if unknown:
            raise ValueError(f"unknown fields for {cls.__name__}: {sorted(unknown)}")
        missing = expected - set(raw)
        if missing:
            raise ValueError(f"missing fields for {cls.__name__}: {sorted(missing)}")
        return dict(raw)


@dataclass(frozen=True)
class ExperienceBindingDecision(StrictBinderRecord):
    binding_decision_id: str
    experience_id: str
    experience_version: int
    obligation_instance_id: str
    task_id: str
    decision_id: str
    snapshot_id: str
    runtime_context_hash: str
    policy_version: str
    applicability_assessment_id: str
    activation_decision_id: str
    current_obligation_status: str
    current_binding_state: BindingControlLevel
    permitted_binding_actions: tuple[BindingAction, ...]
    maximum_permitted_binding_strength: str
    applicability_confidence: float
    violation_result: str
    violation_imminence: str
    satisfaction_result: str
    contradiction_flags: tuple[str, ...]
    ambiguity_flags: tuple[str, ...]
    utility_statistics_snapshot: dict[str, Any]
    recent_binding_event_ids: tuple[str, ...]
    adapter_capabilities: tuple[str, ...]
    selected_binding_action: BindingAction
    decision_confidence: float
    decision_reason: str
    matched_binding_policy_conditions: tuple[str, ...]
    rejected_binding_actions: tuple[BindingAction, ...]
    rejection_reasons: dict[str, str]
    expected_control_cost: float
    expected_risk: float
    required_execution_capability: str | None
    fallback_action: BindingAction

    def __post_init__(self) -> None:
        if not all((self.binding_decision_id, self.experience_id,
                    self.obligation_instance_id, self.task_id, self.decision_id,
                    self.snapshot_id, self.runtime_context_hash)):
            raise ValueError("binding decision identity is incomplete")
        if self.experience_version < 1:
            raise ValueError("experience_version must be positive")
        if not 0 <= self.applicability_confidence <= 1:
            raise ValueError("applicability confidence must be in [0,1]")
        if not 0 <= self.decision_confidence <= 1:
            raise ValueError("decision confidence must be in [0,1]")
        if self.selected_binding_action not in self.permitted_binding_actions:
            if self.selected_binding_action not in {BindingAction.NOOP, BindingAction.RELEASE}:
                raise ValueError("selected action is not permitted")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExperienceBindingDecision":
        value = cls._strict(raw)
        value["current_binding_state"] = BindingControlLevel(value["current_binding_state"])
        value["permitted_binding_actions"] = tuple(
            BindingAction(item) for item in value["permitted_binding_actions"]
        )
        value["selected_binding_action"] = BindingAction(value["selected_binding_action"])
        value["fallback_action"] = BindingAction(value["fallback_action"])
        value["rejected_binding_actions"] = tuple(
            BindingAction(item) for item in value["rejected_binding_actions"]
        )
        for key in (
            "contradiction_flags", "ambiguity_flags",
            "recent_binding_event_ids", "adapter_capabilities",
            "matched_binding_policy_conditions",
        ):
            value[key] = tuple(value[key])
        return cls(**value)


@dataclass(frozen=True)
class GlobalBindingPlan(StrictBinderRecord):
    global_binding_plan_id: str
    task_id: str
    decision_id: str
    snapshot_id: str
    proposed_action_id: str
    proposed_action_hash: str
    per_experience_decision_ids: tuple[str, ...]
    primary_binding_action: BindingAction
    primary_experience_id: str | None
    combined_advice_items: tuple[str, ...]
    enforcement_plan: dict[str, Any] | None
    downgrade_transition_ids: tuple[str, ...]
    release_transition_ids: tuple[str, ...]
    deferred_experience_ids: tuple[str, ...]
    rejected_experience_ids: tuple[str, ...]
    conflict_resolution: dict[str, Any]
    control_budget_used: float
    selected_execution_path: str
    fallback_path: str
    plan_confidence: float
    audit_hash: str
    policy_version: str
    arbitration_version: str

    def __post_init__(self) -> None:
        if not all((self.global_binding_plan_id, self.task_id, self.decision_id,
                    self.snapshot_id, self.proposed_action_id,
                    self.proposed_action_hash, self.audit_hash)):
            raise ValueError("global binding plan identity is incomplete")
        if not 0 <= self.plan_confidence <= 1 or self.control_budget_used < 0:
            raise ValueError("invalid plan confidence or control cost")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "GlobalBindingPlan":
        value = cls._strict(raw)
        value["primary_binding_action"] = BindingAction(value["primary_binding_action"])
        for key in (
            "per_experience_decision_ids", "combined_advice_items",
            "downgrade_transition_ids", "release_transition_ids",
            "deferred_experience_ids", "rejected_experience_ids",
        ):
            value[key] = tuple(value[key])
        return cls(**value)


@dataclass(frozen=True)
class TaskLocalBindingState(StrictBinderRecord):
    binding_state_id: str
    experience_id: str
    experience_version: int
    obligation_instance_id: str
    task_id: str
    target_identity: str | None
    activation_sequence_index: int
    current_control_level: BindingControlLevel
    previous_binding_actions: tuple[BindingAction, ...]
    advice_count: int
    enforcement_count: int
    downgrade_count: int
    release_count: int
    consecutive_block_count: int
    advice_ignored_count: int
    progress_after_binding_count: int
    failure_after_binding_count: int
    last_binding_decision_id: str | None
    last_binding_event_id: str | None
    current_status: str
    control_budget_remaining: float
    created_at_sequence: int
    updated_at_sequence: int

    def __post_init__(self) -> None:
        counts = (
            self.advice_count, self.enforcement_count, self.downgrade_count,
            self.release_count, self.consecutive_block_count,
            self.advice_ignored_count, self.progress_after_binding_count,
            self.failure_after_binding_count, self.activation_sequence_index,
            self.created_at_sequence, self.updated_at_sequence,
        )
        if min(counts) < 0 or self.control_budget_remaining < 0:
            raise ValueError("task-local binding state has negative values")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TaskLocalBindingState":
        value = cls._strict(raw)
        value["current_control_level"] = BindingControlLevel(value["current_control_level"])
        value["previous_binding_actions"] = tuple(
            BindingAction(item) for item in value["previous_binding_actions"]
        )
        return cls(**value)


@dataclass(frozen=True)
class BindingExecutionResult(StrictBinderRecord):
    execution_result_id: str
    global_binding_plan_id: str
    proposed_action_id: str
    proposed_action_payload_hash: str
    final_agent_action_id: str
    final_agent_action_payload_hash: str
    environment_action_id: str
    environment_action_payload_hash: str
    binding_action_executed: BindingAction
    advice_delivered: bool
    agent_reconsideration_requested: bool
    agent_reconsidered: bool
    enforcement_blocked_original: bool
    enforcement_redirected: bool
    fallback_used: bool
    execution_capability: str
    execution_status: ExecutionStatus
    failure_reason: str | None
    created_event_ids: tuple[str, ...]
    executor_version: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BindingExecutionResult":
        value = cls._strict(raw)
        value["binding_action_executed"] = BindingAction(value["binding_action_executed"])
        value["execution_status"] = ExecutionStatus(value["execution_status"])
        value["created_event_ids"] = tuple(value["created_event_ids"])
        return cls(**value)


@dataclass(frozen=True)
class ReconsiderationRequest(StrictBinderRecord):
    request_id: str
    task_id: str
    decision_id: str
    binding_action: BindingAction
    original_proposed_action: dict[str, Any]
    activated_experience_ids: tuple[str, ...]
    obligation_summary: str
    advisory_or_mandatory_message: str
    prohibited_action_constraints: tuple[dict[str, Any], ...]
    permitted_recovery_options: tuple[dict[str, Any], ...]
    reconsideration_budget: int
    previous_reconsideration_count: int
    context_references: tuple[str, ...]
    request_hash: str

    @classmethod
    def build(cls, **raw: Any) -> "ReconsiderationRequest":
        raw["request_hash"] = stable_hash({k: v for k, v in raw.items() if k != "request_hash"})
        return cls(**raw)


@dataclass(frozen=True)
class ReconsiderationResponse(StrictBinderRecord):
    request_id: str
    response_type: ReconsiderationResponseType
    revised_action: dict[str, Any] | None
    reason: str


@dataclass(frozen=True)
class InterventionBudgetConfig:
    maximum_advice_deliveries: int = 4
    maximum_enforcement_blocks: int = 3
    maximum_reconsiderations: int = 1
    maximum_consecutive_blocks: int = 2
    maximum_redirects: int = 2
    enforce_redirect_budget: bool = False
    maximum_combined_control_cost: float = 8.0
    per_experience_intervention_budget: int = 4
    per_target_intervention_budget: int = 5


@dataclass(frozen=True)
class DynamicPolicyConfig:
    policy_version: str = POLICY_VERSION
    advise_confidence_threshold: float = 0.45
    enforce_confidence_threshold: float = 0.80
    near_exhaustion_fraction: float = 0.20
    advice_cost: float = 1.0
    enforce_cost: float = 3.0
    downgrade_cost: float = 0.25
    release_cost: float = 0.0
