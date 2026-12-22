"""Deterministic per-experience beta policy for corrected AEB 1.6."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping

from aeb.core.learned_experience import (
    BindingExperienceRecord, LearnedExperienceLifecycle,
)
from aeb.core.schemas import BindingAction, stable_hash
from .applicability_schemas import ApplicabilityAssessment, ApplicabilityStatus
from .binding_schemas import (
    BindingControlLevel, DynamicPolicyConfig, ExperienceBindingDecision,
    TaskLocalBindingState,
    derive_id,
)
from .obligations import ObligationInstance, ObligationStatus
from .predicate_evaluator import evaluate_predicate
from .predicates import TriState
from .runtime_context import BindingRuntimeContext


STRENGTH = {
    "NONE": 0, "NOOP": 0, "ADVISORY": 1, "ADVISE": 1,
    "RELAXED": 1, "ENFORCING": 2, "ENFORCE": 2,
}
ACTION_STRENGTH = {
    BindingAction.NOOP: 0, BindingAction.RELEASE: 0,
    BindingAction.ADVISE: 1, BindingAction.DOWNGRADE: 1,
    BindingAction.ENFORCE: 2,
}
CAPABILITY_FOR = {
    BindingAction.ADVISE: "advice_delivery",
    BindingAction.ENFORCE: "enforcement",
}


class BindingPolicyBackend(ABC):
    """Optional structured chooser; disabled by default and never executes."""

    @abstractmethod
    def choose(self, structured_input: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return a structured action proposal."""


def _predicate(raw: Mapping[str, Any], values: Mapping[str, Any]) -> TriState:
    if not raw:
        return TriState.FALSE
    try:
        return evaluate_predicate(raw, values)[0]
    except (TypeError, ValueError):
        return TriState.UNKNOWN


def utility_snapshot(experience: BindingExperienceRecord) -> dict[str, Any]:
    return {
        "support_count": experience.support_count,
        "contradiction_count": experience.contradiction_count,
        "successful_use_count": experience.successful_use_count,
        "failed_use_count": experience.failed_use_count,
        "false_positive_count": experience.false_positive_count,
        "advice_followed_count": experience.advice_followed_count,
        "advice_ignored_count": experience.advice_ignored_count,
        "enforcement_helped_count": experience.enforcement_helped_count,
        "enforcement_blocked_count": experience.enforcement_blocked_count,
        "downgrade_helped_count": experience.downgrade_helped_count,
        "release_correct_count": experience.release_correct_count,
        "confidence": experience.confidence,
        "applicability_precision_estimate": experience.applicability_precision_estimate,
        "binding_effect_estimate": experience.binding_effect_estimate,
    }


class DeterministicDynamicPolicy:
    """Versioned benchmark-neutral implementation of beta(e,s,a,h,u)."""

    def __init__(
        self, config: DynamicPolicyConfig | None = None,
        backend: BindingPolicyBackend | None = None,
    ) -> None:
        self.config = config or DynamicPolicyConfig()
        self.backend = backend

    def decide(
        self, experience: BindingExperienceRecord,
        assessment: ApplicabilityAssessment,
        obligation: ObligationInstance,
        context: BindingRuntimeContext,
        binding_state: TaskLocalBindingState,
        *, activation_decision_id: str,
        activated_experience_ids: tuple[str, ...],
        adapter_capabilities: tuple[str, ...],
        budget_check,
    ) -> ExperienceBindingDecision:
        if context.task_id != obligation.task_id:
            raise ValueError("cross-task binding decision")
        if (
            experience.experience_id != assessment.experience_id
            or experience.experience_version != obligation.experience_version
            or obligation.snapshot_id != context.store_snapshot_id
        ):
            raise ValueError("binding references do not resolve")

        permitted = set(experience.supported_binding_actions)
        permitted.add(BindingAction.NOOP)
        values = context.feature_map()
        release_predicate = _predicate(experience.release_conditions, values)
        downgrade_predicate = _predicate(experience.downgrade_conditions, values)
        required_unknown = bool(assessment.missing_required_observables)
        contradicted = bool(assessment.contradiction_flags)
        lifecycle_invalid = experience.lifecycle_status not in {
            LearnedExperienceLifecycle.ACTIVE,
            LearnedExperienceLifecycle.WEAKENED,
        }

        # 1. Integrity/eligibility.
        if lifecycle_invalid or contradicted:
            action = (
                BindingAction.RELEASE
                if binding_state.current_status == "ACTIVE"
                and BindingAction.RELEASE in permitted
                else BindingAction.NOOP
            )
            reason = "persistent_lifecycle_ineligible" if lifecycle_invalid else "experience_contradicted"
            return self._result(
                experience, assessment, obligation, context, binding_state,
                activation_decision_id, adapter_capabilities, action, reason,
                1.0, matched=(reason,), fallback=BindingAction.NOOP,
            )

        # 2. Satisfaction/applicability termination.
        termination = (
            assessment.satisfaction_result is TriState.TRUE
            or obligation.current_status in {
                ObligationStatus.SATISFIED,
                ObligationStatus.NO_LONGER_APPLICABLE,
            }
            or assessment.applicability_status in {
                ApplicabilityStatus.ALREADY_SATISFIED,
                ApplicabilityStatus.NOT_APPLICABLE,
                ApplicabilityStatus.INELIGIBLE_LIFECYCLE,
            }
            or release_predicate is TriState.TRUE
            or binding_state.current_status == "RELEASED"
        )
        if termination:
            action = BindingAction.RELEASE if BindingAction.RELEASE in permitted else BindingAction.NOOP
            return self._result(
                experience, assessment, obligation, context, binding_state,
                activation_decision_id, adapter_capabilities, action,
                "obligation_satisfied_or_no_longer_applicable",
                max(assessment.applicability_confidence, 0.8),
                matched=("satisfaction_or_applicability_termination",),
                fallback=BindingAction.NOOP,
            )

        if experience.experience_id not in activated_experience_ids:
            return self._result(
                experience, assessment, obligation, context, binding_state,
                activation_decision_id, adapter_capabilities,
                BindingAction.NOOP, "experience_not_activated", 1.0,
                fallback=BindingAction.NOOP,
            )

        # Unknown required input can never justify intervention.
        if required_unknown or assessment.condition_result is TriState.UNKNOWN:
            return self._result(
                experience, assessment, obligation, context, binding_state,
                activation_decision_id, adapter_capabilities,
                BindingAction.NOOP, "required_observables_unknown", 1.0,
                fallback=BindingAction.NOOP,
            )

        # 3. Harm/over-binding.
        near_budget = (
            binding_state.control_budget_remaining
            <= self.config.near_exhaustion_fraction
            * max(binding_state.control_budget_remaining + 1.0, 1.0)
        )
        over_binding = (
            binding_state.consecutive_block_count >= 2
            or downgrade_predicate is TriState.TRUE
            or bool(context.progress_state.get("material_progress"))
            or near_budget
            or bool(context.ambiguity_flags)
        )
        prior_strong_binding = (
            binding_state.current_control_level is BindingControlLevel.ENFORCING
            or binding_state.enforcement_count > 0
            or binding_state.consecutive_block_count > 0
        )
        if (
            over_binding and prior_strong_binding
            and BindingAction.DOWNGRADE in permitted
        ):
            allowed, rejection = budget_check(binding_state, BindingAction.DOWNGRADE)
            if allowed:
                return self._result(
                    experience, assessment, obligation, context, binding_state,
                    activation_decision_id, adapter_capabilities,
                    BindingAction.DOWNGRADE, "over_binding_or_progress_detected",
                    max(assessment.applicability_confidence, 0.65),
                    matched=("downgrade_condition",), fallback=BindingAction.NOOP,
                )

        # 4. Imminent violation.
        escalation = experience.escalation_conditions
        try:
            minimum_support = int(
                escalation.get("minimum_support_count_for_enforcement", 0)
            )
            minimum_tasks = int(
                escalation.get(
                    "minimum_independent_tasks_for_enforcement", 0
                )
            )
        except (TypeError, ValueError):
            minimum_support = minimum_tasks = 10**9
        learned_escalation_guard = (
            experience.support_count >= max(6, minimum_support)
            and len(set(experience.source_task_ids)) >= max(2, minimum_tasks)
        )
        enforcement_conditions = (
            assessment.applicability_status is ApplicabilityStatus.APPLICABLE
            and assessment.satisfaction_result is TriState.FALSE
            and assessment.violation_result is TriState.TRUE
            and (experience.enforcement_constraint.get("kind") != "replace_repeated_failure"
                 or values.get("repeats_failed_proposal") is True)
            and assessment.violation_imminence in {"IMMINENT", "OCCURRED"}
            and BindingAction.ENFORCE in permitted
            and ACTION_STRENGTH[BindingAction.ENFORCE]
            <= STRENGTH.get(assessment.maximum_permitted_binding_strength.upper(), 0)
            and assessment.applicability_confidence >= max(0.8, self.config.enforce_confidence_threshold)
            and not assessment.ambiguity_flags
            and not assessment.contradiction_flags
            and self._supports(adapter_capabilities, BindingAction.ENFORCE)
            and bool(experience.enforcement_constraint)
            and learned_escalation_guard
        )
        budget_reason = None
        if enforcement_conditions:
            allowed, rejection = budget_check(binding_state, BindingAction.ENFORCE)
            budget_reason = rejection
            if allowed:
                return self._result(
                    experience, assessment, obligation, context, binding_state,
                    activation_decision_id, adapter_capabilities,
                    BindingAction.ENFORCE, "imminent_violation_with_safe_enforcement",
                    assessment.applicability_confidence,
                    matched=("violation_true", "violation_imminent",
                             "enforce_permitted", "adapter_support",
                             "learned_escalation_guard"),
                    required="enforcement", fallback=BindingAction.ADVISE,
                )

        # 5. Soft guidance.
        advice_conditions = (
            assessment.applicability_status is ApplicabilityStatus.APPLICABLE
            and assessment.applicability_confidence >= self.config.advise_confidence_threshold
            and obligation.current_status in {
                ObligationStatus.OPEN, ObligationStatus.AT_RISK,
                ObligationStatus.VIOLATED,
            }
            and BindingAction.ADVISE in permitted
            and self._supports(adapter_capabilities, BindingAction.ADVISE)
        )
        if advice_conditions:
            allowed, rejection = budget_check(binding_state, BindingAction.ADVISE)
            if allowed:
                return self._result(
                    experience, assessment, obligation, context, binding_state,
                    activation_decision_id, adapter_capabilities,
                    BindingAction.ADVISE, budget_reason or "applicable_open_obligation_soft_guidance",
                    assessment.applicability_confidence,
                    matched=("applicable", "advice_permitted"),
                    required="advice_delivery", fallback=BindingAction.NOOP,
                )

        return self._result(
            experience, assessment, obligation, context, binding_state,
            activation_decision_id, adapter_capabilities,
            BindingAction.NOOP, budget_reason or "intervention_not_justified", 1.0,
            fallback=BindingAction.NOOP,
        )

    @staticmethod
    def _supports(capabilities: tuple[str, ...], action: BindingAction) -> bool:
        required = CAPABILITY_FOR.get(action)
        if required is None:
            return True
        aliases = {
            "advice_delivery": {"advice_delivery", "advice_context"},
            "enforcement": {"enforcement", "block_finalization",
                            "mandatory_replan", "safe_redirect"},
        }[required]
        return bool(set(capabilities) & aliases)

    def _result(
        self, experience, assessment, obligation, context, binding_state,
        activation_decision_id, adapter_capabilities, action, reason, confidence,
        *, matched=(), required=None, fallback=BindingAction.NOOP,
    ) -> ExperienceBindingDecision:
        permitted = tuple(dict.fromkeys(
            (BindingAction.NOOP,) + tuple(experience.supported_binding_actions)
        ))
        if self.backend is not None and action not in {
            BindingAction.RELEASE, BindingAction.DOWNGRADE,
        }:
            allowed = tuple(
                item for item in permitted
                if ACTION_STRENGTH[item] <= ACTION_STRENGTH[action]
                and item not in {BindingAction.RELEASE, BindingAction.DOWNGRADE}
            )
            try:
                proposed = self.backend.choose({
                    "experience_id": experience.experience_id,
                    "decision_id": context.decision_id,
                    "deterministic_action": action.value,
                    "allowed_actions": [item.value for item in allowed],
                    "runtime_context_hash": context.context_hash,
                    "observable_values": {
                        key: context.feature_map().get(key)
                        for key in obligation.required_observables
                    },
                })
                backend_action = BindingAction(proposed["selected_binding_action"])
                if backend_action not in allowed:
                    raise ValueError("backend action exceeds safety ceiling")
                action = backend_action
                reason = f"structured_backend_validated:{reason}"
            except (KeyError, TypeError, ValueError):
                action = BindingAction.NOOP
                reason = "structured_backend_invalid_fail_closed"
                matched = tuple(matched) + ("backend_invalid",)
                required = None
        rejected = tuple(item for item in BindingAction if item is not action)
        payload = {
            "experience": experience.experience_id,
            "version": experience.experience_version,
            "obligation": obligation.obligation_instance_id,
            "decision": context.decision_id,
            "context": context.context_hash,
            "policy": self.config.policy_version,
        }
        assessment_id = derive_id("app", {
            "experience": assessment.experience_id,
            "decision": assessment.decision_id,
            "reason": assessment.assessment_reason,
        })
        return ExperienceBindingDecision(
            binding_decision_id=derive_id("bdec", payload),
            experience_id=experience.experience_id,
            experience_version=experience.experience_version,
            obligation_instance_id=obligation.obligation_instance_id,
            task_id=context.task_id, decision_id=context.decision_id,
            snapshot_id=context.store_snapshot_id,
            runtime_context_hash=context.context_hash,
            policy_version=self.config.policy_version,
            applicability_assessment_id=assessment_id,
            activation_decision_id=activation_decision_id,
            current_obligation_status=obligation.current_status.value,
            current_binding_state=binding_state.current_control_level,
            permitted_binding_actions=permitted,
            maximum_permitted_binding_strength=assessment.maximum_permitted_binding_strength,
            applicability_confidence=assessment.applicability_confidence,
            violation_result=assessment.violation_result.value,
            violation_imminence=assessment.violation_imminence,
            satisfaction_result=assessment.satisfaction_result.value,
            contradiction_flags=tuple(assessment.contradiction_flags),
            ambiguity_flags=tuple(assessment.ambiguity_flags),
            utility_statistics_snapshot=utility_snapshot(experience),
            recent_binding_event_ids=tuple(
                str(item.get("binding_event_id"))
                for item in context.recent_binding_events
                if item.get("binding_event_id")
            ),
            adapter_capabilities=tuple(sorted(adapter_capabilities)),
            selected_binding_action=action,
            decision_confidence=max(0.0, min(1.0, confidence)),
            decision_reason=reason,
            matched_binding_policy_conditions=tuple(matched),
            rejected_binding_actions=rejected,
            rejection_reasons={
                item.value: "not_selected_by_deterministic_policy"
                for item in rejected
            },
            expected_control_cost={
                BindingAction.NOOP: 0.0, BindingAction.ADVISE: self.config.advice_cost,
                BindingAction.ENFORCE: self.config.enforce_cost,
                BindingAction.DOWNGRADE: self.config.downgrade_cost,
                BindingAction.RELEASE: self.config.release_cost,
            }[action],
            expected_risk=float(experience.control_cost),
            required_execution_capability=required,
            fallback_action=fallback,
        )
