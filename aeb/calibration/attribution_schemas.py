"""Strict schemas for post-task binding outcome attribution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, Mapping

from aeb.core.schemas import BindingAction, canonical_json, stable_hash


ATTRIBUTION_VERSION = "aeb-binding-outcome-attribution-v1"
CALIBRATOR_VERSION = "aeb-binding-calibrator-v1"


class LocalOutcomeClass(str, Enum):
    NO_OBSERVABLE_EFFECT = "NO_OBSERVABLE_EFFECT"
    ADVICE_FOLLOWED_WITH_PROGRESS = "ADVICE_FOLLOWED_WITH_PROGRESS"
    ADVICE_FOLLOWED_WITHOUT_PROGRESS = "ADVICE_FOLLOWED_WITHOUT_PROGRESS"
    ADVICE_IGNORED_WITH_PROGRESS = "ADVICE_IGNORED_WITH_PROGRESS"
    ADVICE_IGNORED_BEFORE_RELATED_FAILURE = "ADVICE_IGNORED_BEFORE_RELATED_FAILURE"
    ENFORCEMENT_ENABLED_PROGRESS = "ENFORCEMENT_ENABLED_PROGRESS"
    ENFORCEMENT_PREVENTED_OBSERVED_VIOLATION = "ENFORCEMENT_PREVENTED_OBSERVED_VIOLATION"
    ENFORCEMENT_CAUSED_BLOCKING = "ENFORCEMENT_CAUSED_BLOCKING"
    ENFORCEMENT_FAILED_TO_RECOVER = "ENFORCEMENT_FAILED_TO_RECOVER"
    ENFORCEMENT_FALLBACK_USED = "ENFORCEMENT_FALLBACK_USED"
    DOWNGRADE_RESTORED_PROGRESS = "DOWNGRADE_RESTORED_PROGRESS"
    DOWNGRADE_DID_NOT_HELP = "DOWNGRADE_DID_NOT_HELP"
    DOWNGRADE_EXPOSED_VIOLATION = "DOWNGRADE_EXPOSED_VIOLATION"
    RELEASE_AFTER_SATISFACTION = "RELEASE_AFTER_SATISFACTION"
    RELEASE_AFTER_LOSS_OF_APPLICABILITY = "RELEASE_AFTER_LOSS_OF_APPLICABILITY"
    RELEASE_TOO_EARLY = "RELEASE_TOO_EARLY"
    RELEASE_TOO_LATE = "RELEASE_TOO_LATE"
    FALSE_POSITIVE_INTERVENTION = "FALSE_POSITIVE_INTERVENTION"
    CONFLICT_PREVENTED_RELIABLE_ATTRIBUTION = "CONFLICT_PREVENTED_RELIABLE_ATTRIBUTION"
    MULTIPLE_BINDINGS_SHARED_OUTCOME = "MULTIPLE_BINDINGS_SHARED_OUTCOME"
    INCONCLUSIVE = "INCONCLUSIVE"
    CORRUPTED_OR_UNGROUNDABLE = "CORRUPTED_OR_UNGROUNDABLE"


class FalsePositiveStatus(str, Enum):
    CONFIRMED = "CONFIRMED"
    PROBABLE = "PROBABLE"
    POSSIBLE = "POSSIBLE"
    NOT_OBSERVED = "NOT_OBSERVED"
    INCONCLUSIVE = "INCONCLUSIVE"


class CalibrationAction(str, Enum):
    ADD_POSITIVE_USE = "ADD_POSITIVE_USE"
    ADD_FAILED_USE = "ADD_FAILED_USE"
    ADD_FALSE_POSITIVE = "ADD_FALSE_POSITIVE"
    ADD_ADVICE_FOLLOWED = "ADD_ADVICE_FOLLOWED"
    ADD_ADVICE_IGNORED = "ADD_ADVICE_IGNORED"
    ADD_ENFORCEMENT_HELPED = "ADD_ENFORCEMENT_HELPED"
    ADD_ENFORCEMENT_BLOCKED = "ADD_ENFORCEMENT_BLOCKED"
    ADD_DOWNGRADE_HELPED = "ADD_DOWNGRADE_HELPED"
    ADD_DOWNGRADE_HARMED = "ADD_DOWNGRADE_HARMED"
    ADD_RELEASE_CORRECT = "ADD_RELEASE_CORRECT"
    ADD_RELEASE_TOO_EARLY = "ADD_RELEASE_TOO_EARLY"
    ADD_RELEASE_TOO_LATE = "ADD_RELEASE_TOO_LATE"
    STRENGTHEN_APPLICABILITY = "STRENGTHEN_APPLICABILITY"
    NARROW_SCOPE = "NARROW_SCOPE"
    ADD_NEGATIVE_EXAMPLE = "ADD_NEGATIVE_EXAMPLE"
    INCREASE_ADVICE_PREFERENCE = "INCREASE_ADVICE_PREFERENCE"
    INCREASE_ESCALATION_EVIDENCE = "INCREASE_ESCALATION_EVIDENCE"
    DECREASE_ENFORCEMENT_PREFERENCE = "DECREASE_ENFORCEMENT_PREFERENCE"
    ADD_DOWNGRADE_CONDITION = "ADD_DOWNGRADE_CONDITION"
    ADD_RELEASE_CONDITION = "ADD_RELEASE_CONDITION"
    WEAKEN_EXPERIENCE = "WEAKEN_EXPERIENCE"
    RETIRE_EXPERIENCE = "RETIRE_EXPERIENCE"
    RETAIN_INCONCLUSIVE = "RETAIN_INCONCLUSIVE"
    ABSTAIN = "ABSTAIN"


class Strict:
    def to_dict(self):
        def cv(value):
            if isinstance(value, Enum): return value.value
            if isinstance(value, tuple): return [cv(x) for x in value]
            if isinstance(value, dict): return {k: cv(v) for k, v in value.items()}
            return value
        return cv(asdict(self))

    def canonical_json(self): return canonical_json(self.to_dict())

    @classmethod
    def _raw(cls, raw: Mapping[str, Any]):
        names = {x.name for x in fields(cls)}
        if set(raw) != names:
            raise ValueError(
                f"{cls.__name__} fields mismatch: "
                f"missing={sorted(names-set(raw))}, unknown={sorted(set(raw)-names)}"
            )
        return dict(raw)


@dataclass(frozen=True)
class AttributionHorizonConfig:
    immediate_observations: int = 1
    local_decisions: int = 4
    local_events: int = 20
    stop_on_task_completion: bool = True
    stop_on_obligation_satisfaction: bool = True
    version: str = "aeb-attribution-horizons-v1"


@dataclass(frozen=True)
class BindingOutcomeWindow(Strict):
    outcome_window_id: str
    task_id: str
    decision_id: str
    experience_id: str
    experience_version: int
    obligation_instance_id: str
    binding_decision_id: str
    global_binding_plan_id: str
    binding_action: BindingAction
    proposed_action_event_id: str
    revised_action_event_id: str | None
    executed_action_event_id: str
    immediate_observation_event_id: str
    local_window_event_ids: tuple[str, ...]
    task_completion_event_id: str
    start_sequence_index: int
    end_sequence_index: int
    stopping_reason: str
    attribution_horizon_config: dict[str, Any]
    event_window_hash: str
    input_snapshot_id: str

    def __post_init__(self):
        if not all((self.outcome_window_id, self.task_id, self.experience_id,
                    self.binding_decision_id, self.executed_action_event_id,
                    self.immediate_observation_event_id,
                    self.task_completion_event_id, self.input_snapshot_id)):
            raise ValueError("outcome window linkage incomplete")
        if self.end_sequence_index < self.start_sequence_index:
            raise ValueError("outcome window ordering invalid")
        if self.event_window_hash != stable_hash(list(self.local_window_event_ids)):
            raise ValueError("outcome window hash mismatch")

    @classmethod
    def from_dict(cls, raw):
        value=cls._raw(raw); value["binding_action"]=BindingAction(value["binding_action"])
        value["local_window_event_ids"]=tuple(value["local_window_event_ids"])
        return cls(**value)


@dataclass(frozen=True)
class BindingOutcomeAttribution(Strict):
    attribution_id: str
    outcome_window_id: str
    task_id: str
    experience_id: str
    experience_version: int
    binding_action: BindingAction
    local_outcome_class: LocalOutcomeClass
    task_outcome_context: dict[str, Any]
    advice_compliance: str
    enforcement_effect: str
    progress_after_binding: bool | None
    failure_after_binding: bool | None
    blocking_loop: bool | None
    recovery_observed: bool | None
    obligation_satisfied: bool | None
    obligation_violated: bool | None
    false_positive_signal: FalsePositiveStatus
    downgrade_effect: str
    release_effect: str
    scope_evidence: tuple[dict[str, Any], ...]
    applicability_evidence: tuple[dict[str, Any], ...]
    binding_policy_evidence: tuple[dict[str, Any], ...]
    utility_evidence: tuple[dict[str, Any], ...]
    directly_observed_claims: tuple[dict[str, Any], ...]
    inferred_claims: tuple[dict[str, Any], ...]
    ambiguity_flags: tuple[str, ...]
    primary_credit_experience_id: str | None
    supporting_credit_experience_ids: tuple[str, ...]
    competing_experience_ids: tuple[str, ...]
    attribution_share: float
    ambiguity_reason: str | None
    shared_credit_or_blame: bool
    attribution_confidence: float
    grounding_references: tuple[str, ...]
    payload_hashes: dict[str, str]
    attribution_version: str

    def __post_init__(self):
        if not 0 <= self.attribution_confidence <= 1:
            raise ValueError("attribution confidence outside [0,1]")
        if not 0 <= self.attribution_share <= 1:
            raise ValueError("attribution share outside [0,1]")
        if not self.grounding_references:
            raise ValueError("attribution requires grounding")
        if any("caused task success" in str(x).lower()
               for x in self.directly_observed_claims):
            raise ValueError("unsupported causal overclaim")

    @classmethod
    def from_dict(cls, raw):
        value=cls._raw(raw)
        value["binding_action"]=BindingAction(value["binding_action"])
        value["local_outcome_class"]=LocalOutcomeClass(value["local_outcome_class"])
        value["false_positive_signal"]=FalsePositiveStatus(value["false_positive_signal"])
        for key in ("scope_evidence","applicability_evidence","binding_policy_evidence",
                    "utility_evidence","directly_observed_claims","inferred_claims",
                    "ambiguity_flags","supporting_credit_experience_ids",
                    "competing_experience_ids","grounding_references"):
            value[key]=tuple(value[key])
        return cls(**value)


@dataclass(frozen=True)
class CalibrationDecision(Strict):
    calibration_decision_id: str
    attribution_ids: tuple[str, ...]
    target_experience_id: str
    target_experience_version: int
    selected_calibration_action: CalibrationAction
    evidence_strength: float
    rationale: str
    proposed_mutation_ids: tuple[str, ...]
    ambiguity_flags: tuple[str, ...]
    rejected_alternatives: tuple[str, ...]
    calibrator_version: str

    @classmethod
    def from_dict(cls, raw):
        value=cls._raw(raw)
        value["selected_calibration_action"]=CalibrationAction(value["selected_calibration_action"])
        for k in ("attribution_ids","proposed_mutation_ids","ambiguity_flags","rejected_alternatives"):
            value[k]=tuple(value[k])
        return cls(**value)


@dataclass(frozen=True)
class BindingCalibrationTaskResult(Strict):
    task_id: str
    input_snapshot_id: str
    binding_events_seen: int
    outcome_windows_created: int
    attributions_created: int
    attributions_rejected: int
    calibration_decisions: tuple[str, ...]
    mutation_proposals: tuple[str, ...]
    retained_inconclusive_attributions: tuple[str, ...]
    audit_hash: str
    status: str

    @classmethod
    def from_dict(cls, raw):
        value=cls._raw(raw)
        for k in ("calibration_decisions","mutation_proposals",
                  "retained_inconclusive_attributions"): value[k]=tuple(value[k])
        return cls(**value)
