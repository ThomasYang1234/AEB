"""Activation policy, deterministic utility formulas, and experience revisions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from aeb.core.learned_experience import (
    BindingExperienceRecord, BindingOutcomeRecord, LearnedExperienceLifecycle,
    compute_binding_experience_content_hash,
)
from aeb.core.schemas import BindingAction
from .learner_schemas import (
    CandidateBindingExperience, LearnableCapsuleView, LearnerAction,
)


ACTIVATION_POLICY_VERSION = "aeb-candidate-activation-policy-v2-guarded-five-mode"
UTILITY_FORMULA_VERSION = "aeb-utility-formula-v1"


@dataclass(frozen=True)
class ActivationAssessment:
    activate: bool
    reason: str
    dimensions: dict[str, Any]
    allowed_actions: tuple[str, ...]


class CandidateActivationPolicy:
    def __init__(self, *, min_independent_tasks: int = 2):
        self.min_independent_tasks = min_independent_tasks

    def assess(
        self, candidate: CandidateBindingExperience,
        views: tuple[LearnableCapsuleView, ...],
        *, positive_later_binding_outcomes: int = 0,
    ) -> ActivationAssessment:
        grounded = [x for x in views if x.capsule_quality == "GROUNDED"]
        ambiguous = [x for x in views if x.capsule_quality != "GROUNDED"]
        tasks = {x.task_id for x in grounded}
        contradictions = int(candidate.utility_statistics.get("contradiction_count", 0))
        direct_contract = candidate.obligation.get("source") == "ENVIRONMENT_OR_TASK_CONTRACT"
        actions = tuple(candidate.binding_policy["supported_binding_actions"])
        enforce = "ENFORCE" in actions
        route = None
        if len(tasks) >= self.min_independent_tasks and contradictions == 0:
            route = "independent_grounded_task_support"
        elif (
            len(grounded) == 1 and direct_contract and not enforce
            and set(actions) <= {"NOOP", "ADVISE"}
        ):
            route = "explicit_contract_soft_activation"
        elif len(grounded) >= 1 and positive_later_binding_outcomes >= 1:
            route = "grounded_support_plus_positive_later_binding_outcome"
        if enforce and len(tasks) < 2:
            route = None
        return ActivationAssessment(
            activate=route is not None,
            reason=route or "insufficient_non_vacuous_activation_evidence",
            dimensions={
                "policy_version": ACTIVATION_POLICY_VERSION,
                "grounded_capsules": len(grounded),
                "ambiguous_capsules": len(ambiguous),
                "task_diversity": len(tasks),
                "episode_diversity": len({x.episode_type for x in grounded}),
                "contradictions": contradictions,
                "direct_environment_contract": direct_contract,
                "enforce_proposed": enforce,
                "positive_later_binding_outcomes": positive_later_binding_outcomes,
            },
            allowed_actions=actions,
        )


def utility_updates(
    record: BindingExperienceRecord, signals: Mapping[str, int | bool]
) -> dict[str, Any]:
    counts = {
        key: getattr(record, key) + int(signals.get(key, 0))
        for key in (
            "support_count", "contradiction_count", "successful_use_count",
            "failed_use_count", "false_positive_count",
            "advice_followed_count", "advice_ignored_count",
            "enforcement_helped_count", "enforcement_blocked_count",
            "downgrade_helped_count", "release_correct_count",
        )
    }

    evidence = counts["support_count"] + counts["contradiction_count"]
    precision = (
        (counts["support_count"] + 1) / (evidence + 2) if evidence else None
    )
    observed_help = (
        counts["enforcement_helped_count"] + counts["downgrade_helped_count"]
        + counts["release_correct_count"] + counts["advice_followed_count"]
    )
    observed_harm = (
        counts["enforcement_blocked_count"] + counts["false_positive_count"]
        + counts["failed_use_count"]
    )
    effect = (
        (observed_help - observed_harm) / (observed_help + observed_harm)
        if observed_help + observed_harm else None
    )
    confidence = max(0.0, min(
        0.95,
        0.35 + 0.08 * counts["support_count"]
        - 0.12 * counts["contradiction_count"]
        - 0.08 * counts["false_positive_count"],
    ))
    return {
        **counts,
        "applicability_precision_estimate": precision,
        "binding_effect_estimate": effect,
        "confidence": confidence,
        "formula_version": UTILITY_FORMULA_VERSION,
        "causal_claim": False,
    }


def signals_from_binding_outcomes(
    outcomes: tuple[BindingOutcomeRecord, ...],
) -> dict[str, int]:
    """Convert linked outcome observations to counts without causal attribution."""
    signals = {
        "successful_use_count": 0, "failed_use_count": 0,
        "false_positive_count": 0, "advice_followed_count": 0,
        "advice_ignored_count": 0, "enforcement_helped_count": 0,
        "enforcement_blocked_count": 0, "downgrade_helped_count": 0,
        "release_correct_count": 0,
    }
    for item in outcomes:
        signals["successful_use_count"] += int(
            item.obligation_satisfied is True
            or (
                item.subsequent_progress is True
                and item.subsequent_failure is not True
            )
        )
        signals["failed_use_count"] += int(item.subsequent_failure is True)
        signals["false_positive_count"] += int(
            item.false_positive_intervention is True
        )
        if item.binding_action is BindingAction.ADVISE:
            signals["advice_followed_count"] += int(item.advice_followed is True)
            signals["advice_ignored_count"] += int(
                item.advice_followed is False
                and item.subsequent_failure is True
            )
        elif item.binding_action is BindingAction.ENFORCE:
            signals["enforcement_helped_count"] += int(
                item.subsequent_progress is True
                and item.subsequent_failure is not True
            )
            signals["enforcement_blocked_count"] += int(
                item.outcome_window.get("blocking_loop_detected") is True
            )
        elif item.binding_action is BindingAction.DOWNGRADE:
            signals["downgrade_helped_count"] += int(
                item.recovery_observed is True
                or item.subsequent_progress is True
            )
        elif item.binding_action is BindingAction.RELEASE:
            signals["release_correct_count"] += int(
                item.obligation_satisfied is True
            )
    return signals


def revised_record(
    record: BindingExperienceRecord, *, task_id: str, mutation_id: str,
    signals: Mapping[str, int | bool], policy_update: str | None = None,
    negative_example: Mapping[str, Any] | None = None,
    retire: bool = False, activate: bool = False,
    scope_update: Mapping[str, Any] | None = None,
    relation_operation: str | None = None,
    extra_parent_ids: tuple[str, ...] = (),
    evidence_record_ids: tuple[str, ...] = (),
) -> BindingExperienceRecord:
    raw = record.to_dict()
    updates = utility_updates(record, signals)
    for key in updates:
        if key in raw:
            raw[key] = updates[key]
    raw["experience_version"] += 1
    raw["updated_at"] = datetime.now(timezone.utc).isoformat()
    raw["latest_update_task_id"] = task_id
    raw["source_task_ids"] = sorted(set(raw["source_task_ids"] + [task_id]))
    raw["mutation_history_ids"] = raw["mutation_history_ids"] + [mutation_id]
    raw["evidence_record_ids"] = sorted(set(
        raw["evidence_record_ids"] + list(evidence_record_ids)
    ))
    if negative_example:
        raw["negative_applicability_examples"] = (
            raw["negative_applicability_examples"] + [dict(negative_example)]
        )
    if scope_update:
        raw["target_scope"] = dict(scope_update)
    if relation_operation in {"GENERALIZE", "SPECIALIZE", "MERGE"}:
        raw["parent_experience_ids"] = sorted(set(
            raw["parent_experience_ids"] + [record.experience_id]
            + list(extra_parent_ids)
        ))
        raw["lineage_depth"] += 1
    if policy_update == "advice_ignored_before_failure":
        raw["escalation_conditions"] = {
            **raw["escalation_conditions"],
            "ignored_advice_followed_by_failure_count":
                updates["advice_ignored_count"],
            "universal_enforcement_justified": False,
        }
    elif policy_update == "enforcement_blocking_loop":
        raw["escalation_conditions"] = {
            **raw["escalation_conditions"],
            "blocking_loop_detected": True,
            "enforcement_blocked_count": updates["enforcement_blocked_count"],
        }
        raw["preferred_initial_action"] = "ADVISE"
    elif policy_update == "regression":
        raw["target_scope"] = {
            **raw["target_scope"], "excluded_counterexample_present": True
        }
        raw["preferred_initial_action"] = "ADVISE"
    if (
        policy_update in {"enforcement_blocking_loop", "regression"}
        and raw["lifecycle_status"] != LearnedExperienceLifecycle.RETIRED.value
    ):
        # Persistent WEAKENED is a cross-task eligibility/ceiling revision. It
        # is intentionally distinct from task-local DOWNGRADE.
        raw["lifecycle_status"] = LearnedExperienceLifecycle.WEAKENED.value
    if retire:
        raw.update({
            "lifecycle_status": LearnedExperienceLifecycle.RETIRED.value,
            "retirement_reason": "repeated_grounded_contradictions",
            "retired_at": raw["updated_at"], "retired_by_task_id": task_id,
        })
    elif activate:
        raw["lifecycle_status"] = LearnedExperienceLifecycle.ACTIVE.value
    raw["content_hash"] = compute_binding_experience_content_hash(raw)
    return BindingExperienceRecord.from_dict(raw)


def apply_revision_action(
    record: BindingExperienceRecord, action: LearnerAction, *,
    task_id: str, mutation_id: str,
    scope_update: Mapping[str, Any] | None = None,
    negative_example: Mapping[str, Any] | None = None,
    extra_parent_ids: tuple[str, ...] = (),
) -> BindingExperienceRecord:
    """Generic, deterministic implementation of paper revision operations."""
    if action is LearnerAction.ADD_SUPPORT:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"support_count": 1},
        )
    if action is LearnerAction.ADD_CONTRADICTION:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"contradiction_count": 1},
        )
    if action in {LearnerAction.ADD_COUNTEREXAMPLE, LearnerAction.SPECIALIZE}:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"false_positive_count": 1},
            negative_example=negative_example or {"reason": "scope_counterexample"},
            scope_update=scope_update,
            relation_operation=(
                "SPECIALIZE" if action is LearnerAction.SPECIALIZE else None
            ),
        )
    if action is LearnerAction.GENERALIZE:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"support_count": 1}, scope_update=scope_update,
            relation_operation="GENERALIZE",
        )
    if action is LearnerAction.MERGE:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"support_count": 1}, relation_operation="MERGE",
            extra_parent_ids=extra_parent_ids,
        )
    if action is LearnerAction.STRENGTHEN:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"support_count": 1},
        )
    if action is LearnerAction.WEAKEN:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"false_positive_count": 1}, policy_update="regression",
            negative_example=negative_example,
        )
    if action is LearnerAction.REVISE_BINDING_POLICY:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"advice_ignored_count": 1},
            policy_update="advice_ignored_before_failure",
        )
    if action is LearnerAction.UPDATE_UTILITY:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"successful_use_count": 1},
        )
    if action is LearnerAction.RETIRE:
        return revised_record(
            record, task_id=task_id, mutation_id=mutation_id,
            signals={"contradiction_count": 2}, retire=True,
        )
    raise ValueError(f"{action.value} is not a record revision action")
