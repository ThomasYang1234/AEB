"""Bounded selective activation. This module never chooses binding actions."""

from __future__ import annotations

from collections import defaultdict

from aeb.core.evolving_store import StoreReadView
from aeb.core.schemas import stable_hash
from .activation_schemas import ActivationConfig, RuntimeActivationRecord
from .applicability_schemas import ApplicabilityAssessment, ApplicabilityStatus
from .obligations import ObligationInstance, instantiate_obligation
from .retrieval_schemas import RetrievalResult
from .runtime_context import BindingRuntimeContext


def detect_conflicts(experience_ids, view: StoreReadView):
    ids = set(experience_ids)
    edges = set()
    for left_id in sorted(ids):
        left = view.get_experience(left_id)
        if left is None: continue
        explicit = set(left.conflicts_with + left.supersedes)
        for right_id in sorted(ids - {left_id}):
            right = view.get_experience(right_id)
            if right is None: continue
            contradictory = (
                (left.obligation.get("claim") and left.obligation["claim"] == right.violation_conditions.get("claim"))
                or (right.obligation.get("claim") and right.obligation["claim"] == left.violation_conditions.get("claim"))
            )
            incompatible_recovery = (
                left.recovery_policy.get("exclusive") is True
                and right.recovery_policy.get("exclusive") is True
                and left.recovery_policy != right.recovery_policy
            )
            if right_id in explicit or contradictory or incompatible_recovery:
                edges.add(tuple(sorted((left_id, right_id))))
    return tuple(sorted(edges))


def activate_for_decision(
    retrieval_results: tuple[RetrievalResult, ...],
    applicability_assessments: tuple[ApplicabilityAssessment, ...],
    binding_runtime_context: BindingRuntimeContext,
    activation_config: ActivationConfig | None = None,
    *, store_read_view: StoreReadView,
    existing_instances: tuple[ObligationInstance, ...] = (),
):
    config = activation_config or ActivationConfig()
    by_assessment = {x.experience_id: x for x in applicability_assessments}
    activation_id = "activation_" + stable_hash({
        "decision": binding_runtime_context.decision_id,
        "context": binding_runtime_context.context_hash,
    })[:24]
    scores = {}
    eligible = []
    deferred, inactive = [], []
    missing = {}
    for result in retrieval_results[:config.maximum_assessed_experiences]:
        assessment = by_assessment.get(result.experience_id)
        if assessment is None:
            inactive.append(result.experience_id); continue
        missing[result.experience_id] = assessment.missing_required_observables
        if assessment.applicability_status is ApplicabilityStatus.AMBIGUOUS:
            deferred.append(result.experience_id); continue
        if assessment.applicability_status is not ApplicabilityStatus.APPLICABLE:
            inactive.append(result.experience_id); continue
        record = store_read_view.get_experience(result.experience_id)
        obligation_clarity = 1.0 if record and record.obligation.get("claim") else 0.0
        target_specificity = 1.0 if (
            record and record.target_scope.get("identities")
            and "generic" not in record.target_scope.get("identities", ())
        ) else 0.5
        score = (
            0.30 * assessment.applicability_confidence
            + 0.15 * assessment.observable_coverage
            + 0.15 * obligation_clarity + 0.10 * target_specificity
            + 0.10 * result.factor_scores.get("task_phase_relevance", 0)
            + 0.10 * assessment.utility_reliability
            + 0.10 * (1.0 if assessment.violation_result.value == "TRUE" else 0.5)
        )
        scores[result.experience_id] = score
        if assessment.applicability_confidence >= config.minimum_applicability_confidence:
            eligible.append((score, result.experience_id))
        else:
            inactive.append(result.experience_id)
    eligible.sort(key=lambda x: (-x[0], x[1]))
    conflict_groups = detect_conflicts([x[1] for x in eligible], store_read_view)
    conflicted = {item for group in conflict_groups for item in group}
    budget_conflicts = []
    selected, risk, per_target = [], 0.0, defaultdict(int)
    for _, experience_id in eligible:
        if experience_id in conflicted:
            continue
        record = store_read_view.get_experience(experience_id)
        if record is None: continue
        target = binding_runtime_context.target_identity or "task"
        if len(selected) >= config.maximum_simultaneously_activated_experiences:
            inactive.append(experience_id); continue
        if per_target[target] >= config.maximum_activated_experiences_per_target:
            inactive.append(experience_id); continue
        if risk + record.control_cost > config.maximum_total_estimated_control_risk:
            budget_conflicts.append((experience_id, "CONTROL_RISK_BUDGET"))
            conflicted.add(experience_id)
            continue
        selected.append(experience_id); per_target[target] += 1
        risk += record.control_cost
    instances = []
    existing_keys = {(x.experience_id, x.target_identity): x for x in existing_instances}
    created, continued = [], []
    for experience_id in selected:
        key = (experience_id, binding_runtime_context.target_identity)
        # A generic obligation created before a browser proposal has no
        # element id. Reuse that same instance for the proposal and receipt.
        experience = store_read_view.get_experience(experience_id)
        if ("generic" in experience.target_scope.get("identities", ())
                and (experience_id, None) in existing_keys):
            key = (experience_id, None)
        if key in existing_keys:
            instance = existing_keys[key]; continued.append(instance.obligation_instance_id)
        else:
            record = store_read_view.get_experience(experience_id)
            instance = instantiate_obligation(
                record, by_assessment[experience_id],
                binding_runtime_context, activation_id,
            )
            created.append(instance.obligation_instance_id)
        instances.append(instance)
    record = RuntimeActivationRecord.build(
        activation_decision_id=activation_id,
        task_id=binding_runtime_context.task_id,
        decision_id=binding_runtime_context.decision_id,
        snapshot_id=binding_runtime_context.store_snapshot_id,
        context_hash=binding_runtime_context.context_hash,
        retrieved_experience_ids=tuple(x.experience_id for x in retrieval_results),
        assessed_experience_ids=tuple(x.experience_id for x in applicability_assessments),
        activated_experience_ids=tuple(selected),
        inactive_experience_ids=tuple(sorted(set(inactive))),
        deferred_experience_ids=tuple(sorted(set(deferred))),
        conflicted_experience_ids=tuple(sorted(conflicted)),
        created_obligation_instance_ids=tuple(created),
        continued_obligation_instance_ids=tuple(continued),
        satisfied_obligation_instance_ids=(),
        no_longer_applicable_instance_ids=(),
        selected_subset_reason="bounded_applicability_not_binding_action",
        activation_budget={
            "maximum_activated": config.maximum_simultaneously_activated_experiences,
            "maximum_per_target": config.maximum_activated_experiences_per_target,
            "maximum_control_risk": config.maximum_total_estimated_control_risk,
            "used_control_risk": risk,
        },
        activation_scores=scores,
        conflict_groups=tuple(conflict_groups) + tuple(budget_conflicts),
        missing_observable_summary=missing,
        activation_version=config.version,
    )
    return record, tuple(instances)
