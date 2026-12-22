"""Deterministic conservative arbitration into one GlobalBindingPlan."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping

from aeb.core.learned_experience import BindingExperienceRecord
from aeb.core.schemas import BindingAction, NormalizedAction, stable_hash
from .binding_schemas import (
    ARBITRATION_VERSION, POLICY_VERSION, ExperienceBindingDecision,
    GlobalBindingPlan, derive_id,
)


SEVERITY = {
    BindingAction.NOOP: 0, BindingAction.ADVISE: 1,
    BindingAction.DOWNGRADE: 1, BindingAction.RELEASE: 0,
    BindingAction.ENFORCE: 2,
}


def _specificity(experience: BindingExperienceRecord) -> int:
    scope = experience.target_scope
    return int(bool(scope.get("identities"))) * 3 + len(experience.state_features)


def _rank(
    decision: ExperienceBindingDecision,
    experience: BindingExperienceRecord,
) -> tuple[Any, ...]:
    utility = decision.utility_statistics_snapshot
    uses = int(utility.get("successful_use_count", 0))
    failures = int(utility.get("failed_use_count", 0))
    reliability = (uses + 1) / (uses + failures + 2)
    return (
        SEVERITY[decision.selected_binding_action],
        decision.violation_imminence == "IMMINENT",
        _specificity(experience),
        decision.applicability_confidence,
        experience.confidence,
        reliability,
        -decision.expected_control_cost,
        # deterministic final tie break (ascending ID through reverse=False below)
        decision.experience_id,
    )


def _dedupe_advice(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for text in items:
        normalized = " ".join(str(text).split())
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return tuple(result)


def arbitrate_binding_decisions(
    decisions: Iterable[ExperienceBindingDecision],
    experiences: Mapping[str, BindingExperienceRecord],
    proposed_action: NormalizedAction,
    *, task_id: str, decision_id: str, snapshot_id: str,
    conflict_groups: tuple[tuple[str, ...], ...] = (),
    remaining_control_budget: float,
    proposed_action_id: str | None = None,
    policy_version: str = POLICY_VERSION,
    arbitration_version: str = ARBITRATION_VERSION,
) -> GlobalBindingPlan:
    items = tuple(decisions)
    if any(item.task_id != task_id or item.decision_id != decision_id for item in items):
        raise ValueError("arbitration inputs cross task or decision")
    missing = [item.experience_id for item in items if item.experience_id not in experiences]
    if missing:
        raise ValueError(f"arbitration experience references missing: {missing}")

    downgrades = tuple(
        item.binding_decision_id for item in items
        if item.selected_binding_action is BindingAction.DOWNGRADE
    )
    release_set = {
        item.binding_decision_id for item in items
        if item.selected_binding_action is BindingAction.RELEASE
    }
    by_experience = {item.experience_id: item for item in items}
    for experience_id, experience in experiences.items():
        if experience_id not in by_experience:
            continue
        for superseded_id in experience.supersedes:
            if superseded_id in by_experience:
                release_set.add(by_experience[superseded_id].binding_decision_id)
    releases = tuple(sorted(release_set))
    controlling = [
        item for item in items
        if item.selected_binding_action in {BindingAction.ADVISE, BindingAction.ENFORCE}
        and item.binding_decision_id not in release_set
    ]
    advice = _dedupe_advice(
        experiences[item.experience_id].advice_template
        or experiences[item.experience_id].reusable_guidance
        for item in controlling
        if item.selected_binding_action is BindingAction.ADVISE
    )
    enforcements = [
        item for item in controlling
        if item.selected_binding_action is BindingAction.ENFORCE
    ]

    conflict_ids: set[str] = set()
    for group in conflict_groups:
        if len(set(group) & {item.experience_id for item in enforcements}) > 1:
            conflict_ids.update(group)
    constraints: dict[str, list[ExperienceBindingDecision]] = defaultdict(list)
    for item in enforcements:
        constraint = experiences[item.experience_id].enforcement_constraint
        constraints[stable_hash(constraint)].append(item)
    jointly_executable = len(constraints) <= 1
    unresolved = bool(conflict_ids) or (len(enforcements) > 1 and not jointly_executable)

    conflict_resolution: dict[str, Any] = {
        "conflict_detected": unresolved,
        "conflicted_experience_ids": sorted(conflict_ids),
        "jointly_executable_constraints": jointly_executable,
        "resolution": "none",
    }
    rejected: set[str] = set()
    primary_action = BindingAction.NOOP
    primary_id: str | None = None
    enforcement_plan = None
    selected_path = "proceed_original"
    fallback_path = "proceed_original"
    confidence = 1.0

    if unresolved:
        # Preserve compatible advice, but never select an arbitrary enforcement.
        primary_action = BindingAction.ADVISE if advice else BindingAction.NOOP
        conflict_resolution["resolution"] = "safe_fallback_advice" if advice else "safe_fallback_noop"
        rejected.update(item.experience_id for item in enforcements)
        selected_path = "voluntary_reconsideration" if advice else "proceed_original"
    elif enforcements:
        ordered = sorted(
            enforcements,
            key=lambda item: _rank(item, experiences[item.experience_id]),
            reverse=True,
        )
        selected = ordered[0]
        primary_action, primary_id = BindingAction.ENFORCE, selected.experience_id
        confidence = selected.decision_confidence
        enforcement_plan = {
            "experience_ids": [
                item.experience_id for item in enforcements
                if stable_hash(experiences[item.experience_id].enforcement_constraint)
                == stable_hash(experiences[selected.experience_id].enforcement_constraint)
            ],
            "constraint": experiences[selected.experience_id].enforcement_constraint,
            "strategy_order": [
                "mandatory_replan", "adapter_validated_safe_redirect",
                "fail_closed_fallback",
            ],
        }
        rejected.update(item.experience_id for item in ordered[1:])
        selected_path, fallback_path = "mandatory_replan", "adapter_safe_fallback"
        conflict_resolution["resolution"] = (
            "combined_compatible_enforcement" if len(enforcements) > 1
            else "single_enforcement"
        )
    elif advice:
        advisers = [
            item for item in controlling
            if item.selected_binding_action is BindingAction.ADVISE
        ]
        selected = max(
            advisers, key=lambda item: _rank(item, experiences[item.experience_id])
        )
        primary_action, primary_id = BindingAction.ADVISE, selected.experience_id
        confidence = max(item.decision_confidence for item in advisers)
        selected_path = "voluntary_reconsideration"
        conflict_resolution["resolution"] = "combined_compatible_advice"

    used = sum(
        item.expected_control_cost for item in items
        if item.selected_binding_action in {
            primary_action, BindingAction.DOWNGRADE, BindingAction.RELEASE
        }
    )
    if used > remaining_control_budget:
        rejected.update(item.experience_id for item in controlling)
        primary_action, primary_id = BindingAction.NOOP, None
        enforcement_plan = None
        selected_path = fallback_path = "budget_exhausted_proceed_original"
        used = sum(
            item.expected_control_cost for item in items
            if item.selected_binding_action in {
                BindingAction.DOWNGRADE, BindingAction.RELEASE
            }
        )
        conflict_resolution["budget_exhausted"] = True

    proposed_hash = stable_hash({
        "action_type": proposed_action.action_type, "text": proposed_action.text,
        "target_id": proposed_action.target_id,
        "irreversible": proposed_action.irreversible,
    })
    payload = {
        "task": task_id, "decision": decision_id, "snapshot": snapshot_id,
        "proposed_action": proposed_hash,
        "decisions": [item.binding_decision_id for item in items],
        "primary": primary_action.value, "primary_experience": primary_id,
        "advice": advice, "enforcement": enforcement_plan,
        "downgrades": downgrades, "releases": releases,
        "conflict": conflict_resolution, "budget": used,
        "policy": policy_version, "arbitration": arbitration_version,
    }
    plan_id = derive_id("gplan", payload)
    audit_hash = stable_hash({**payload, "global_binding_plan_id": plan_id})
    selected_ids = {primary_id} if primary_id else set()
    transition_ids = {
        item.experience_id for item in items
        if item.binding_decision_id in set(downgrades + releases)
    }
    deferred = tuple(sorted(
        item.experience_id for item in items
        if item.selected_binding_action is BindingAction.NOOP
    ))
    rejected.update(
        item.experience_id for item in controlling
        if item.experience_id not in selected_ids
        and primary_action is not BindingAction.ADVISE
    )
    return GlobalBindingPlan(
        global_binding_plan_id=plan_id, task_id=task_id,
        decision_id=decision_id, snapshot_id=snapshot_id,
        proposed_action_id=proposed_action_id or (
            proposed_action.raw.get("action_id")
            if isinstance(proposed_action.raw, dict)
            and proposed_action.raw.get("action_id")
            else "action_" + proposed_hash[:24]
        ),
        proposed_action_hash=proposed_hash,
        per_experience_decision_ids=tuple(item.binding_decision_id for item in items),
        primary_binding_action=primary_action,
        primary_experience_id=primary_id,
        combined_advice_items=advice,
        enforcement_plan=enforcement_plan,
        downgrade_transition_ids=downgrades,
        release_transition_ids=releases,
        deferred_experience_ids=deferred,
        rejected_experience_ids=tuple(sorted(rejected - transition_ids)),
        conflict_resolution=conflict_resolution,
        control_budget_used=used,
        selected_execution_path=selected_path,
        fallback_path=fallback_path,
        plan_confidence=confidence, audit_hash=audit_hash,
        policy_version=policy_version, arbitration_version=arbitration_version,
    )
