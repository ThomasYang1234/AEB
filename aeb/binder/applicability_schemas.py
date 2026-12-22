"""Typed applicability assessment separate from retrieval and binding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

from .predicates import TriState


class ApplicabilityStatus(str, Enum):
    APPLICABLE = "APPLICABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    AMBIGUOUS = "AMBIGUOUS"
    INSUFFICIENT_OBSERVABLES = "INSUFFICIENT_OBSERVABLES"
    ALREADY_SATISFIED = "ALREADY_SATISFIED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED_BY_ADAPTER = "UNSUPPORTED_BY_ADAPTER"
    INELIGIBLE_LIFECYCLE = "INELIGIBLE_LIFECYCLE"


@dataclass(frozen=True)
class ApplicabilityAssessment:
    experience_id: str
    experience_version: int
    decision_id: str
    scope_result: TriState
    target_result: TriState
    condition_result: TriState
    observable_coverage: float
    missing_required_observables: tuple[str, ...]
    obligation_status: str
    satisfaction_result: TriState
    violation_result: TriState
    violation_imminence: str
    contradiction_flags: tuple[str, ...]
    ambiguity_flags: tuple[str, ...]
    runtime_capability_result: TriState
    utility_reliability: float
    persistent_lifecycle: str
    maximum_permitted_binding_strength: str
    applicability_confidence: float
    applicability_status: ApplicabilityStatus
    evidence_references: tuple[str, ...]
    assessment_reason: str
    evaluator_version: str = "aeb-applicability-evaluator-v1"

    def to_dict(self):
        raw = asdict(self)
        for key in ("scope_result", "target_result", "condition_result",
                    "satisfaction_result", "violation_result",
                    "runtime_capability_result", "applicability_status"):
            raw[key] = getattr(self, key).value
        return raw
