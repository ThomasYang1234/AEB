"""Post-task calibration decisions and Store-valid mutation proposals."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Mapping

from aeb.core.learned_experience import (
    BINDING_OUTCOME_SCHEMA_VERSION, MUTATION_SCHEMA_VERSION,
    BindingExperienceRecord, BindingOutcomeRecord, ExperienceMutationProposal,
    MutationOperation, compute_binding_experience_content_hash,
)
from aeb.core.schemas import BindingAction, stable_hash
from aeb.learner.experience_revision import revised_record
from .attribution_schemas import (
    CALIBRATOR_VERSION, BindingOutcomeAttribution, BindingOutcomeWindow,
    CalibrationAction, CalibrationDecision, FalsePositiveStatus,
    LocalOutcomeClass,
)


UTILITY_CALIBRATION_VERSION = "aeb-post-task-utility-calibration-v1"
POSITIVE = {
    LocalOutcomeClass.ADVICE_FOLLOWED_WITH_PROGRESS,
    LocalOutcomeClass.ENFORCEMENT_ENABLED_PROGRESS,
    LocalOutcomeClass.ENFORCEMENT_PREVENTED_OBSERVED_VIOLATION,
    LocalOutcomeClass.DOWNGRADE_RESTORED_PROGRESS,
    LocalOutcomeClass.RELEASE_AFTER_SATISFACTION,
    LocalOutcomeClass.RELEASE_AFTER_LOSS_OF_APPLICABILITY,
}


def to_binding_outcome_record(
    attribution: BindingOutcomeAttribution, window: BindingOutcomeWindow,
    *, applicability_confidence: float,
) -> BindingOutcomeRecord:
    payload = {
        "attribution": attribution.attribution_id,
        "experience": attribution.experience_id,
        "decision": window.decision_id,
    }
    return BindingOutcomeRecord(
        binding_outcome_id="bout_" + stable_hash(payload)[:24],
        schema_version=BINDING_OUTCOME_SCHEMA_VERSION,
        experience_id=attribution.experience_id, task_id=attribution.task_id,
        decision_id=window.decision_id,
        proposed_action_id=window.proposed_action_event_id,
        executed_action_id=window.executed_action_event_id,
        binding_action=attribution.binding_action,
        applicability_confidence=applicability_confidence,
        advice_followed=(
            True if attribution.advice_compliance == "FOLLOWED"
            else False if attribution.advice_compliance == "IGNORED" else None
        ),
        enforcement_applied=(
            attribution.binding_action is BindingAction.ENFORCE
            and attribution.enforcement_effect not in {"FALLBACK", "NOT_APPLICABLE"}
        ),
        subsequent_progress=attribution.progress_after_binding,
        subsequent_failure=attribution.failure_after_binding,
        obligation_satisfied=attribution.obligation_satisfied,
        false_positive_intervention=(
            True if attribution.false_positive_signal is FalsePositiveStatus.CONFIRMED
            else None
        ),
        recovery_observed=attribution.recovery_observed,
        outcome_window={
            **window.to_dict(),
            "local_outcome_class": attribution.local_outcome_class.value,
            "blocking_loop_detected": attribution.blocking_loop,
            "task_outcome_context_only": True,
        },
        environment_result_reference=window.task_completion_event_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        experience_version=attribution.experience_version,
        attribution_confidence=attribution.attribution_confidence,
        grounding_references=attribution.grounding_references,
        attribution_version=attribution.attribution_version,
    )


def select_calibration_action(
    attribution: BindingOutcomeAttribution,
) -> CalibrationAction:
    kind = attribution.local_outcome_class
    if kind in {
        LocalOutcomeClass.INCONCLUSIVE,
        LocalOutcomeClass.NO_OBSERVABLE_EFFECT,
        LocalOutcomeClass.CONFLICT_PREVENTED_RELIABLE_ATTRIBUTION,
        LocalOutcomeClass.MULTIPLE_BINDINGS_SHARED_OUTCOME,
    } or attribution.attribution_confidence < 0.5 or attribution.attribution_share < 0.75:
        return CalibrationAction.RETAIN_INCONCLUSIVE
    if attribution.false_positive_signal is FalsePositiveStatus.CONFIRMED:
        return CalibrationAction.ADD_FALSE_POSITIVE
    return {
        LocalOutcomeClass.ADVICE_FOLLOWED_WITH_PROGRESS:
            CalibrationAction.ADD_ADVICE_FOLLOWED,
        LocalOutcomeClass.ADVICE_FOLLOWED_WITHOUT_PROGRESS:
            CalibrationAction.ADD_ADVICE_FOLLOWED,
        LocalOutcomeClass.ADVICE_IGNORED_BEFORE_RELATED_FAILURE:
            CalibrationAction.INCREASE_ESCALATION_EVIDENCE,
        LocalOutcomeClass.ADVICE_IGNORED_WITH_PROGRESS:
            CalibrationAction.NARROW_SCOPE,
        LocalOutcomeClass.ENFORCEMENT_ENABLED_PROGRESS:
            CalibrationAction.ADD_ENFORCEMENT_HELPED,
        LocalOutcomeClass.ENFORCEMENT_PREVENTED_OBSERVED_VIOLATION:
            CalibrationAction.ADD_ENFORCEMENT_HELPED,
        LocalOutcomeClass.ENFORCEMENT_CAUSED_BLOCKING:
            CalibrationAction.ADD_DOWNGRADE_CONDITION,
        LocalOutcomeClass.ENFORCEMENT_FAILED_TO_RECOVER:
            CalibrationAction.DECREASE_ENFORCEMENT_PREFERENCE,
        LocalOutcomeClass.ENFORCEMENT_FALLBACK_USED:
            CalibrationAction.RETAIN_INCONCLUSIVE,
        LocalOutcomeClass.DOWNGRADE_RESTORED_PROGRESS:
            CalibrationAction.ADD_DOWNGRADE_HELPED,
        LocalOutcomeClass.DOWNGRADE_DID_NOT_HELP:
            CalibrationAction.ADD_DOWNGRADE_HARMED,
        LocalOutcomeClass.DOWNGRADE_EXPOSED_VIOLATION:
            CalibrationAction.ADD_DOWNGRADE_HARMED,
        LocalOutcomeClass.RELEASE_AFTER_SATISFACTION:
            CalibrationAction.ADD_RELEASE_CORRECT,
        LocalOutcomeClass.RELEASE_AFTER_LOSS_OF_APPLICABILITY:
            CalibrationAction.ADD_RELEASE_CONDITION,
        LocalOutcomeClass.RELEASE_TOO_EARLY:
            CalibrationAction.ADD_RELEASE_TOO_EARLY,
        LocalOutcomeClass.RELEASE_TOO_LATE:
            CalibrationAction.ADD_RELEASE_TOO_LATE,
        LocalOutcomeClass.FALSE_POSITIVE_INTERVENTION:
            CalibrationAction.ADD_FALSE_POSITIVE,
    }.get(kind, CalibrationAction.RETAIN_INCONCLUSIVE)


def build_calibration_decision(
    attribution: BindingOutcomeAttribution,
) -> CalibrationDecision:
    action = select_calibration_action(attribution)
    mutation_id = (
        "mutcal_" + stable_hash({
            "attribution": attribution.attribution_id, "action": action.value,
        })[:24]
        if action not in {
            CalibrationAction.RETAIN_INCONCLUSIVE, CalibrationAction.ABSTAIN
        } else None
    )
    return CalibrationDecision(
        calibration_decision_id="caldec_" + stable_hash({
            "attribution": attribution.attribution_id, "action": action.value,
        })[:24],
        attribution_ids=(attribution.attribution_id,),
        target_experience_id=attribution.experience_id,
        target_experience_version=attribution.experience_version,
        selected_calibration_action=action,
        evidence_strength=(
            attribution.attribution_confidence * attribution.attribution_share
        ),
        rationale=(
            f"grounded bounded local outcome:{attribution.local_outcome_class.value}; "
            "task outcome is contextual only"
        ),
        proposed_mutation_ids=(mutation_id,) if mutation_id else (),
        ambiguity_flags=attribution.ambiguity_flags,
        rejected_alternatives=("task_success_as_causal_proof", "unbounded_credit"),
        calibrator_version=CALIBRATOR_VERSION,
    )


def _signals(action: CalibrationAction) -> tuple[dict[str, int], str | None]:
    return {
        CalibrationAction.ADD_ADVICE_FOLLOWED:
            ({"successful_use_count": 1, "advice_followed_count": 1}, None),
        CalibrationAction.INCREASE_ESCALATION_EVIDENCE:
            ({"failed_use_count": 1, "advice_ignored_count": 1},
             "advice_ignored_before_failure"),
        CalibrationAction.ADD_ENFORCEMENT_HELPED:
            ({"successful_use_count": 1, "enforcement_helped_count": 1}, None),
        CalibrationAction.ADD_DOWNGRADE_CONDITION:
            ({"failed_use_count": 1, "enforcement_blocked_count": 1},
             "enforcement_blocking_loop"),
        CalibrationAction.DECREASE_ENFORCEMENT_PREFERENCE:
            ({"failed_use_count": 1, "enforcement_blocked_count": 1},
             "enforcement_blocking_loop"),
        CalibrationAction.ADD_DOWNGRADE_HELPED:
            ({"successful_use_count": 1, "downgrade_helped_count": 1}, None),
        CalibrationAction.ADD_DOWNGRADE_HARMED:
            ({"failed_use_count": 1}, None),
        CalibrationAction.ADD_RELEASE_CORRECT:
            ({"successful_use_count": 1, "release_correct_count": 1}, None),
        CalibrationAction.ADD_RELEASE_CONDITION:
            ({"release_correct_count": 1}, None),
        CalibrationAction.ADD_RELEASE_TOO_EARLY:
            ({"failed_use_count": 1}, None),
        CalibrationAction.ADD_RELEASE_TOO_LATE:
            ({"failed_use_count": 1}, None),
        CalibrationAction.ADD_FALSE_POSITIVE:
            ({"false_positive_count": 1, "failed_use_count": 1}, "regression"),
        CalibrationAction.NARROW_SCOPE:
            ({"false_positive_count": 1}, "regression"),
    }.get(action, ({}, None))


def propose_calibration_mutation(
    decision: CalibrationDecision, attribution: BindingOutcomeAttribution,
    record: BindingExperienceRecord, outcome: BindingOutcomeRecord,
) -> ExperienceMutationProposal | None:
    if not decision.proposed_mutation_ids:
        return None
    if record.experience_version != decision.target_experience_version:
        raise ValueError("calibration target version mismatch")
    signals, policy = _signals(decision.selected_calibration_action)
    # One attribution may contribute at most one unit per counter; analytical
    # share/confidence gates whether a signed mutation exists, not fractional
    # persistent counters.
    retire = (
        decision.selected_calibration_action is CalibrationAction.ADD_FALSE_POSITIVE
        and attribution.false_positive_signal is FalsePositiveStatus.CONFIRMED
        and record.false_positive_count >= 2
        and len(set(record.source_task_ids + (attribution.task_id,))) >= 2
    )
    updated = revised_record(
        record, task_id=attribution.task_id,
        mutation_id=decision.proposed_mutation_ids[0],
        signals=signals, policy_update=policy,
        negative_example=(
            {"attribution_id": attribution.attribution_id,
             "reason": attribution.local_outcome_class.value,
             "grounding_references": list(attribution.grounding_references)}
            if decision.selected_calibration_action in {
                CalibrationAction.ADD_FALSE_POSITIVE,
                CalibrationAction.NARROW_SCOPE,
            } else None
        ), retire=retire,
    )
    raw = updated.to_dict()
    applicability_total = (
        raw["support_count"] + raw["contradiction_count"]
        + raw["false_positive_count"]
    )
    raw["applicability_precision_estimate"] = (
        (raw["support_count"] + 1) / (applicability_total + 2)
    )
    positive_effect = (
        raw["advice_followed_count"] + raw["enforcement_helped_count"]
        + raw["downgrade_helped_count"] + raw["release_correct_count"]
    )
    negative_effect = (
        raw["failed_use_count"] + raw["false_positive_count"]
        + raw["enforcement_blocked_count"]
    )
    raw["binding_effect_estimate"] = (
        (positive_effect - negative_effect)
        / (positive_effect + negative_effect + 2)
    )
    diversity = len(set(raw["source_task_ids"]))
    raw["confidence"] = max(0.05, min(
        0.95,
        0.35 + 0.05 * min(raw["support_count"], 6)
        + 0.02 * min(diversity, 5)
        - 0.08 * raw["contradiction_count"]
        - 0.10 * raw["false_positive_count"],
    ))
    if decision.selected_calibration_action is CalibrationAction.ADD_RELEASE_CONDITION:
        raw["release_conditions"] = {
            **raw["release_conditions"], "grounded_loss_of_applicability": True,
        }
    elif decision.selected_calibration_action is CalibrationAction.ADD_RELEASE_TOO_EARLY:
        raw["release_conditions"] = {
            **raw["release_conditions"], "require_unresolved_obligation_false": True,
        }
    raw["content_hash"] = compute_binding_experience_content_hash(raw)
    updated = BindingExperienceRecord.from_dict(raw)
    operation = (
        MutationOperation.RETIRE if retire else
        MutationOperation.WEAKEN
        if decision.selected_calibration_action in {
            CalibrationAction.ADD_FALSE_POSITIVE,
            CalibrationAction.DECREASE_ENFORCEMENT_PREFERENCE,
            CalibrationAction.NARROW_SCOPE,
        }
        else MutationOperation.UPDATE_BINDING_SEMANTICS
    )
    return ExperienceMutationProposal(
        mutation_id=decision.proposed_mutation_ids[0],
        schema_version=MUTATION_SCHEMA_VERSION, operation=operation,
        target_experience_ids=(record.experience_id,),
        proposed_record=updated.to_dict(), evidence_record_ids=(),
        binding_outcome_record_ids=(outcome.binding_outcome_id,),
        reason=decision.rationale, proposer_version=CALIBRATOR_VERSION,
        task_id=attribution.task_id,
        expected_parent_versions={record.experience_id: record.experience_version},
        preconditions={
            "task_completed": True,
            "input_snapshot_id": attribution.task_outcome_context.get(
                "input_snapshot_id"
            ),
            "attribution_version": attribution.attribution_version,
            "utility_formula_version": UTILITY_CALIBRATION_VERSION,
            "independent_adjudication_required": True,
        },
        created_at=datetime.now(timezone.utc).isoformat(),
    )
