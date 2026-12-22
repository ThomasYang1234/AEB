"""Capsule eligibility, deterministic grouping, and candidate induction."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping

from aeb.core.schemas import stable_hash
from .claim_types import validate_capsule_claim_types
from .evidence_capsule import CapsuleQualityStatus, EvidenceCapsule
from .learner_schemas import (
    CANDIDATE_SCHEMA, LEARNABLE_VIEW_SCHEMA,
    CandidateBindingExperience, LearnableCapsuleView, record_id,
)


ELIGIBLE = {
    CapsuleQualityStatus.GROUNDED,
    CapsuleQualityStatus.GROUNDED_WITH_AMBIGUITY,
}


def learnable_view(capsule: EvidenceCapsule, *, expected_snapshot: str) -> LearnableCapsuleView:
    if capsule.capsule_quality_status not in ELIGIBLE:
        raise ValueError(f"ineligible capsule quality:{capsule.capsule_quality_status.value}")
    if capsule.input_store_snapshot_id != expected_snapshot:
        raise ValueError("capsule input snapshot lineage mismatch")
    validate_capsule_claim_types(
        capsule.grounded_claims, capsule.inferred_claims,
        possible_failure_causes=capsule.possible_failure_causes,
        observed_recoveries=capsule.observed_recoveries,
    )
    return LearnableCapsuleView(
        schema_version=LEARNABLE_VIEW_SCHEMA,
        capsule_id=capsule.capsule_id, task_id=capsule.task_id,
        benchmark=capsule.benchmark, episode_type=capsule.episode_type,
        target_identity=capsule.target_identity,
        task_outcome=capsule.task_outcome_summary,
        grounded_facts=capsule.grounded_claims,
        inferred_claims=capsule.inferred_claims,
        violations=capsule.observed_violations,
        satisfied_obligations=capsule.satisfied_obligations,
        intervention_effects=tuple(x.to_dict() for x in capsule.intervention_effects),
        failure_or_success_causes=capsule.possible_failure_causes,
        ambiguity_flags=capsule.ambiguity_flags,
        capsule_quality=capsule.capsule_quality_status.value,
        input_snapshot_id=capsule.input_store_snapshot_id,
        event_references=capsule.event_ids,
        payload_hashes=capsule.payload_hashes,
    )


def group_capsules(
    views: Iterable[LearnableCapsuleView], *, max_group: int = 12
) -> tuple[dict[str, Any], ...]:
    groups: dict[str, list[LearnableCapsuleView]] = defaultdict(list)
    for view in {item.capsule_id: item for item in views}.values():
        obligation = (
            view.violations[0].get("violation_claim")
            if view.violations else
            view.satisfied_obligations[0].get("obligation_claim")
            if view.satisfied_obligations else view.episode_type
        )
        key = stable_hash({
            "benchmark": view.benchmark,
            "target": view.target_identity or "generic",
            "pattern": obligation,
        })
        groups[key].append(view)
    output = []
    for key, values in sorted(groups.items()):
        values = sorted(values, key=lambda x: (x.task_id, x.capsule_id))[:max_group]
        output.append({
            "group_id": key, "views": [item.to_dict() for item in values],
            "task_diversity": len({item.task_id for item in values}),
            "episode_diversity": len({item.episode_type for item in values}),
        })
    return tuple(output)


def deterministic_candidate(prepared: Mapping[str, Any]) -> CandidateBindingExperience:
    views = [LearnableCapsuleView.from_dict(item) for item in prepared["views"]]
    if not views:
        raise ValueError("candidate induction requires evidence")
    benchmark = sorted({item.benchmark for item in views})
    targets = sorted({item.target_identity for item in views if item.target_identity})
    events = sorted({event for item in views for event in item.event_references})
    capsules = tuple(sorted(item.capsule_id for item in views))
    violations = [v for item in views for v in item.violations]
    satisfactions = [v for item in views for v in item.satisfied_obligations]
    direct_contract = any(
        item.get("obligation_source") == "ENVIRONMENT_OR_TASK_CONTRACT"
        for item in violations + satisfactions
    )
    pattern = (
        violations[0]["violation_claim"] if violations
        else satisfactions[0]["obligation_claim"] if satisfactions
        else f"Respond safely to {views[0].episode_type.lower()} evidence"
    )
    semantic_key = canonical_identity = stable_hash({
        "benchmark": benchmark, "targets": targets or ["generic"],
        "obligation": pattern.lower(),
    })
    predicate_common = {
        "target_binding": None,
        "required": True,
        "confidence": 0.8,
        "source_capsule_ids": list(capsules),
        "ambiguity_behavior": "UNKNOWN",
        "schema_version": "aeb.executable_predicate.v1",
    }
    policy = {
        # The candidate represents the complete future policy surface, but it
        # remains non-executable while in CANDIDATE lifecycle.  Activation,
        # confidence, explicit-violation, ambiguity, capability, and budget
        # gates below prevent bootstrap-time hard enforcement.
        "supported_binding_actions": [
            "NOOP", "ADVISE", "ENFORCE", "DOWNGRADE", "RELEASE",
        ],
        "preferred_initial_action": "ADVISE",
        "escalation_conditions": {
            "requires_additional_grounded_evidence": True,
            "minimum_support_count_for_enforcement": 6,
            "minimum_independent_tasks_for_enforcement": 2,
            "requires_explicit_violation": True,
            "requires_no_ambiguity": True,
            "requires_adapter_safe_constraint": True,
        },
        "downgrade_conditions": {
            "predicate_id": f"downgrade_{semantic_key[:12]}",
            "feature_key": "failure_signal", "operator": "TRUE",
            "expected_value": True,
            "temporal_scope": {"kind": "after_prior_binding"},
            **predicate_common,
        },
        "release_conditions": {
            "predicate_id": f"release_{semantic_key[:12]}",
            "feature_key": "progress_signal", "operator": "TRUE",
            "expected_value": True,
            "temporal_scope": {"kind": "since_activation"},
            **predicate_common,
        },
        "enforcement_constraint": {
            "kind": "replace_repeated_failure",
            "replacement_action": "noop()",
            "requires_explicit_violation": True,
        },
        "advice_template": pattern,
        "control_cost": 0.25,
    }
    inferred = ("scope", "condition", "recovery_policy", "binding_policy")
    return CandidateBindingExperience(
        schema_version=CANDIDATE_SCHEMA,
        candidate_id=record_id("candidate", {
            "identity": semantic_key, "capsules": capsules
        }),
        scope={
            "benchmark_scope": benchmark,
            "target_scope": {"identities": targets or ["generic"]},
        },
        condition={"ALL": [{
            "predicate_id": f"condition_{semantic_key[:12]}",
            "feature_key": "task_phase", "operator": "EXISTS",
            "expected_value": None, "target_binding": None,
            "temporal_scope": {"kind": "current_decision"}, "required": True,
            "confidence": 0.8, "source_capsule_ids": list(capsules),
            "ambiguity_behavior": "UNKNOWN",
            "schema_version": "aeb.executable_predicate.v1",
        }]},
        obligation={"claim": pattern, "source": (
            "ENVIRONMENT_OR_TASK_CONTRACT" if direct_contract
            else "INFERRED_CANDIDATE_OBLIGATION"
        )},
        observables={
            "state_features": ("task_phase",),
            "action_features": ("action_role", "target_identity"),
            "observation_features": ("failure_signal", "progress_signal"),
        },
        satisfaction={
            "predicate_id": f"satisfaction_{semantic_key[:12]}",
            "feature_key": "progress_signal", "operator": "TRUE",
            "expected_value": True, "target_binding": None,
            "temporal_scope": {"kind": "since_activation"}, "required": True,
            "confidence": 0.8, "source_capsule_ids": list(capsules),
            "ambiguity_behavior": "UNKNOWN",
            "schema_version": "aeb.executable_predicate.v1",
        },
        violation={
            "predicate_id": f"violation_{semantic_key[:12]}",
            "feature_key": "failure_signal", "operator": "TRUE",
            "expected_value": True, "target_binding": None,
            "temporal_scope": {"kind": "current_or_recent"}, "required": True,
            "confidence": 0.8, "source_capsule_ids": list(capsules),
            "ambiguity_behavior": "UNKNOWN",
            "schema_version": "aeb.executable_predicate.v1",
        },
        recovery_policy={"action": "inspect evidence and change relevant precondition"},
        binding_policy=policy,
        utility_statistics={
            "support_count": len(capsules), "contradiction_count": 0,
            "successful_use_count": 0, "failed_use_count": 0,
            "false_positive_count": 0, "confidence": min(0.8, 0.35 + 0.15 * len(capsules)),
        },
        experience_statement=pattern,
        rationale="Structured induction from verified capsule events.",
        supporting_capsule_ids=capsules,
        supporting_event_ids=tuple(events),
        negative_example_ids=(),
        ambiguity_conditions=tuple(
            {"capsule_id": item.capsule_id, "flags": list(item.ambiguity_flags)}
            for item in views if item.ambiguity_flags
        ),
        proposed_confidence=min(0.8, 0.35 + 0.15 * len(capsules)),
        proposed_lifecycle="candidate",
        semantic_identity_key=canonical_identity,
        induction_reason="generic_structured_capsule_pattern_guarded_five_mode",
        inferred_fields=inferred,
        directly_grounded_fields=(
            "supporting_capsule_ids", "supporting_event_ids", "obligation"
        ),
    )
