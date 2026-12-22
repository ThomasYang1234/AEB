"""Fail-closed runtime applicability assessment."""

from __future__ import annotations

from typing import Iterable

from aeb.core.learned_experience import (
    BindingExperienceRecord, LearnedExperienceLifecycle,
)
from .applicability_schemas import ApplicabilityAssessment, ApplicabilityStatus
from .observable_registry import ObservableRegistry
from .predicate_evaluator import evaluate_predicate
from .predicates import ExecutablePredicate, PredicateOperator, TriState, predicate_from_mapping
from .retrieval_schemas import RetrievalResult
from .runtime_context import BindingRuntimeContext


def _safe_eval(raw, values):
    try:
        return evaluate_predicate(raw, values)[0]
    except ValueError:
        return TriState.UNKNOWN


def _requires_true(condition, field):
    try:
        leaf = predicate_from_mapping(condition)
    except ValueError:
        return False
    return (
        isinstance(leaf, ExecutablePredicate) and leaf.feature_key == field
        and leaf.target_binding is None
        and (leaf.operator is PredicateOperator.TRUE
             or (leaf.operator is PredicateOperator.EQ and leaf.expected_value is True))
    )


def uses_retry_evidence(experience, context):
    """Local SWE extension. Never infer global progress or affect other rules."""
    return (
        context.benchmark == "swebench" and context.proposal_available
        and context.normalized_state.get("unchanged_failed_retry") is True
        and experience.enforcement_constraint.get("kind") == "replace_repeated_failure"
        and _requires_true(experience.satisfaction_conditions, "progress_signal")
        and _requires_true(experience.violation_conditions, "failure_signal")
    )


def assess_applicability(
    experience: BindingExperienceRecord, retrieval: RetrievalResult,
    context: BindingRuntimeContext, *,
    supported_observables: Iterable[str] = (),
    include_action_features: bool = True,
) -> ApplicabilityAssessment:
    if (
        retrieval.experience_id != experience.experience_id
        or retrieval.experience_version != experience.experience_version
        or retrieval.snapshot_id != context.store_snapshot_id
    ):
        raise ValueError("retrieval/experience/context identity mismatch")
    values = context.feature_map()
    scope = (
        TriState.TRUE if context.benchmark in experience.benchmark_scope
        else TriState.FALSE
    )
    identities = set(experience.target_scope.get("identities", ()))
    target = (
        TriState.TRUE if not identities or "generic" in identities
        or context.target_identity in identities
        else TriState.FALSE
    )
    condition = _safe_eval(experience.trigger_conditions, values)
    violation = _safe_eval(experience.violation_conditions, values)
    if uses_retry_evidence(experience, context):
        # A local estimate for satisfaction and its coverage only. Never rewrite
        # the raw context or use it to establish the trigger or violation.
        values = {**values, "progress_signal": False}
    satisfaction = _safe_eval(experience.satisfaction_conditions, values)
    required = tuple(sorted(set(
        experience.state_features
        + (experience.action_features if include_action_features else ())
        + experience.observation_features
    )))
    registry = ObservableRegistry(values, supported_observables)
    coverage, missing = registry.coverage(required)
    declared = set(supported_observables)
    unsupported = tuple(sorted(x for x in required if declared and x not in declared))
    capability = TriState.FALSE if unsupported else TriState.TRUE
    contradictions = tuple(
        flag for flag in context.ambiguity_flags
        if "contradict" in flag.lower()
    )
    lifecycle_ok = experience.lifecycle_status in {
        LearnedExperienceLifecycle.ACTIVE, LearnedExperienceLifecycle.WEAKENED,
    }
    ambiguity = tuple(context.ambiguity_flags) + tuple(
        str(item) for item in experience.ambiguity_conditions
    )
    if not lifecycle_ok:
        status, reason = ApplicabilityStatus.INELIGIBLE_LIFECYCLE, "persistent_lifecycle_ineligible"
    elif scope is TriState.FALSE or target is TriState.FALSE:
        status, reason = ApplicabilityStatus.NOT_APPLICABLE, "scope_or_target_mismatch"
    elif contradictions:
        status, reason = ApplicabilityStatus.CONTRADICTED, "runtime_contradiction"
    elif unsupported:
        status, reason = ApplicabilityStatus.UNSUPPORTED_BY_ADAPTER, "adapter_missing_capability"
    elif missing:
        status, reason = ApplicabilityStatus.INSUFFICIENT_OBSERVABLES, "required_observables_missing"
    elif satisfaction is TriState.TRUE:
        status, reason = ApplicabilityStatus.ALREADY_SATISFIED, "satisfaction_observed"
    elif satisfaction is TriState.UNKNOWN:
        status, reason = ApplicabilityStatus.AMBIGUOUS, "satisfaction_unknown"
    elif condition is TriState.FALSE:
        status, reason = ApplicabilityStatus.NOT_APPLICABLE, "condition_false"
    elif condition is TriState.UNKNOWN:
        status, reason = ApplicabilityStatus.AMBIGUOUS, "condition_unknown"
    elif ambiguity:
        status, reason = ApplicabilityStatus.AMBIGUOUS, "runtime_or_experience_ambiguity"
    else:
        status, reason = ApplicabilityStatus.APPLICABLE, "scope_target_condition_supported"
    confidence = (
        max(0.0, min(1.0, experience.confidence * coverage))
        if status is ApplicabilityStatus.APPLICABLE else 0.0
    )
    obligation_status = (
        "SATISFIED" if satisfaction is TriState.TRUE else
        "VIOLATED" if violation is TriState.TRUE else
        "OPEN" if status is ApplicabilityStatus.APPLICABLE else "UNRESOLVED"
    )
    return ApplicabilityAssessment(
        experience_id=experience.experience_id,
        experience_version=experience.experience_version,
        decision_id=context.decision_id, scope_result=scope,
        target_result=target, condition_result=condition,
        observable_coverage=coverage,
        missing_required_observables=tuple(sorted(set(missing + unsupported))),
        obligation_status=obligation_status,
        satisfaction_result=satisfaction, violation_result=violation,
        violation_imminence=(
            "IMMINENT" if violation is TriState.TRUE
            and context.finalizing_or_irreversible else
            "OCCURRED" if violation is TriState.TRUE else "NONE"
        ),
        contradiction_flags=contradictions, ambiguity_flags=ambiguity,
        runtime_capability_result=capability,
        utility_reliability=max(0.0, min(1.0, experience.confidence)),
        persistent_lifecycle=experience.lifecycle_status.value,
        maximum_permitted_binding_strength=(
            retrieval.permitted_maximum_binding_strength
        ),
        applicability_confidence=confidence,
        applicability_status=status,
        evidence_references=context.immutable_event_references,
        assessment_reason=reason,
    )
