"""Adapter-mediated execution of a GlobalBindingPlan."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from aeb.adapters.base import BenchmarkAdapter
from aeb.core.learned_experience import BindingExperienceRecord
from aeb.core.schemas import BindingAction, NormalizedAction, stable_hash
from .binding_events import BindingEventLedger, BindingEventType
from .binding_cycle import AdviceDeliveryStatus
from .binding_schemas import (
    BindingExecutionResult, EXECUTOR_VERSION, ExecutionStatus,
    ExperienceBindingDecision, GlobalBindingPlan, ReconsiderationRequest,
    ReconsiderationResponse, ReconsiderationResponseType, derive_id,
)
from .binding_state import TaskLocalBindingStateRegistry
from .runtime_context import BindingRuntimeContext


ReconsiderationAgent = Callable[[ReconsiderationRequest], ReconsiderationResponse]


def _action_dict(action: NormalizedAction) -> dict[str, Any]:
    return {
        "action_type": action.action_type, "text": action.text,
        "target_id": action.target_id, "irreversible": action.irreversible,
    }


def _action_hash(action: NormalizedAction) -> str:
    return stable_hash(_action_dict(action))


def _action_id(action: NormalizedAction, role: str) -> str:
    if isinstance(action.raw, dict) and action.raw.get("action_id"):
        return str(action.raw["action_id"])
    return f"{role}_" + _action_hash(action)[:24]


class DeterministicMockReconsiderationAgent:
    """Offline-only bounded agent with a predetermined response."""

    def __init__(
        self, response_type: ReconsiderationResponseType,
        revised_action: NormalizedAction | None = None,
    ) -> None:
        self.response_type = response_type
        self.revised_action = revised_action
        self.calls = 0

    def __call__(self, request: ReconsiderationRequest) -> ReconsiderationResponse:
        self.calls += 1
        return ReconsiderationResponse(
            request_id=request.request_id, response_type=self.response_type,
            revised_action=(
                _action_dict(self.revised_action) if self.revised_action else None
            ),
            reason="deterministic_mock_response",
        )


def _normalized_from_response(raw: Mapping[str, Any] | None) -> NormalizedAction | None:
    if not raw:
        return None
    return NormalizedAction(
        action_type=str(raw.get("action_type", "")),
        text=str(raw.get("text", "")),
        target_id=raw.get("target_id"),
        irreversible=bool(raw.get("irreversible", False)),
        raw=dict(raw),
    )


def execute_binding_plan(
    plan: GlobalBindingPlan,
    proposed_action: NormalizedAction,
    decisions: Mapping[str, ExperienceBindingDecision],
    experiences: Mapping[str, BindingExperienceRecord],
    context: BindingRuntimeContext,
    adapter: BenchmarkAdapter,
    state_registry: TaskLocalBindingStateRegistry,
    event_ledger: BindingEventLedger,
    *, reconsideration_agent: ReconsiderationAgent | None = None,
    advice_delivery_receipt: Mapping[str, Any] | None = None,
) -> tuple[BindingExecutionResult, NormalizedAction]:
    """Execute binder semantics only; caller sends returned action to environment."""
    if (
        plan.task_id != context.task_id
        or plan.decision_id != context.decision_id
        or plan.snapshot_id != context.store_snapshot_id
        or plan.proposed_action_hash != _action_hash(proposed_action)
        or plan.proposed_action_id != context.proposed_action_id
    ):
        raise RuntimeError("global binding plan integrity failure")
    if set(plan.per_experience_decision_ids) != set(decisions):
        raise RuntimeError("binding decision references do not resolve")

    refs = list(context.immutable_event_references)
    common = {
        "task_id": context.task_id, "decision_id": context.decision_id,
        "sequence_index": context.sequence_index,
        "global_binding_plan_id": plan.global_binding_plan_id,
        "proposed_action_id": plan.proposed_action_id,
        "state_before_reference": refs[-1] if refs else None,
        "state_after_reference": None, "observation_reference": None,
        "control_budget_before": max(
            (state.control_budget_remaining for state in state_registry.all()),
            default=state_registry.config.maximum_combined_control_cost,
        ),
        "ambiguity_flags": tuple(context.ambiguity_flags),
    }
    created: list[str] = []

    def emit(event_type, *, decision=None, action=None, payload=None,
             revised=None, executed=None):
        exp_id = decision.experience_id if decision else plan.primary_experience_id
        exp = experiences.get(exp_id or "")
        event = event_ledger.emit(
            event_type=event_type,
            experience_id=exp_id,
            experience_version=exp.experience_version if exp else None,
            obligation_instance_id=decision.obligation_instance_id if decision else None,
            binding_decision_id=decision.binding_decision_id if decision else None,
            revised_action_id=_action_id(revised, "revised") if revised else None,
            executed_action_id=_action_id(executed, "executed") if executed else None,
            binding_action=action,
            utility_snapshot_hash=(
                stable_hash(decision.utility_statistics_snapshot) if decision else None
            ),
            control_budget_after=max(
                0.0, common["control_budget_before"] - plan.control_budget_used
            ),
            payload={
                "immutable_runtime_event_references": refs,
                "decision_cycle_id": context.decision_id,
                **(payload or {}),
            },
            **common,
        )
        created.append(event.binding_event_id)
        return event

    # Apply per-instance lifecycle transitions before primary control.
    for decision in decisions.values():
        if decision.binding_decision_id in plan.release_transition_ids:
            action = BindingAction.RELEASE
        elif decision.binding_decision_id in plan.downgrade_transition_ids:
            action = BindingAction.DOWNGRADE
        else:
            action = decision.selected_binding_action
        if action not in {BindingAction.DOWNGRADE, BindingAction.RELEASE}:
            continue
        event_type = (
            BindingEventType.BINDING_DOWNGRADED
            if action is BindingAction.DOWNGRADE
            else BindingEventType.BINDING_RELEASED
        )
        event = emit(event_type, decision=decision, action=action, payload={
            "reason": decision.decision_reason,
            "new_control_level": "RELAXED" if action is BindingAction.DOWNGRADE else "RELEASED",
        })
        state_registry.record(
            decision.obligation_instance_id, action,
            sequence_index=context.sequence_index,
            binding_decision_id=decision.binding_decision_id,
            binding_event_id=event.binding_event_id,
            decision_cycle_id=context.decision_id,
        )

    primary = (
        next((item for item in decisions.values()
              if item.experience_id == plan.primary_experience_id), None)
        if plan.primary_experience_id else None
    )
    action = plan.primary_binding_action
    final_action = proposed_action
    effective_action = action
    advice_delivered = reconsideration_requested = reconsidered = False
    blocked = redirected = fallback = False
    failure_reason: str | None = None
    capability = "proceed_original"
    status = ExecutionStatus.EXECUTABLE

    if action is BindingAction.NOOP:
        emit(BindingEventType.BINDING_NOOP_SELECTED, action=action, payload={
            "reason": plan.conflict_resolution.get("resolution", "no_control"),
        })
    elif action is BindingAction.ADVISE:
        receipt = dict(advice_delivery_receipt or {})
        accepted = {
            AdviceDeliveryStatus.DELIVERED.value,
            AdviceDeliveryStatus.CONSUMED.value,
        }
        if receipt.get("status") not in accepted:
            effective_action, fallback = BindingAction.NOOP, True
            failure_reason = "advice_not_delivered_to_current_model_prompt"
            status = ExecutionStatus.FALLBACK
            emit(
                BindingEventType.ADVICE_DROPPED_NOT_DELIVERED,
                decision=primary, action=effective_action,
                payload={"reason": failure_reason},
            )
        else:
            advice_delivered = True
            capability = "current_action_prompt_advice"
    elif action is BindingAction.ENFORCE:
        constraint = dict((plan.enforcement_plan or {}).get("constraint", {}))
        valid, reason = adapter.validate_enforcement_constraint(
            proposed_action, constraint, context=context
        )
        if not valid or not adapter.supports_enforcement(context=context):
            effective_action = primary.fallback_action if primary else BindingAction.NOOP
            fallback, failure_reason = True, reason
            status = ExecutionStatus.FALLBACK
            emit(BindingEventType.ENFORCEMENT_FALLBACK, decision=primary,
                 action=effective_action, payload={"reason": reason})
        else:
            emit(BindingEventType.ENFORCEMENT_PREPARED, decision=primary,
                 action=action, payload={"constraint": constraint})
            revised = None
            if reconsideration_agent is not None:
                message = "\n".join(plan.combined_advice_items) or (
                    experiences[primary.experience_id].reusable_guidance if primary else ""
                )
                request = _request(
                    plan, proposed_action, context, experiences, action, message,
                    state_registry, constraint,
                )
                state_registry.record_reconsideration()
                reconsideration_requested = True
                emit(BindingEventType.ENFORCEMENT_REPLAN_REQUESTED,
                     decision=primary, action=action,
                     payload={"request_id": request.request_id})
                response = reconsideration_agent(request)
                if response.response_type is ReconsiderationResponseType.REVISE_ACTION:
                    candidate = _normalized_from_response(response.revised_action)
                    okay, validation_reason = adapter.validate_reconsidered_action(
                        proposed_action, candidate, constraint, context=context
                    ) if candidate else (False, "missing_revised_action")
                    if okay:
                        revised, reconsidered = candidate, True
            if revised is not None:
                final_action = revised
                capability = "mandatory_replan"
            else:
                redirect_budget_available = (
                    not state_registry.config.enforce_redirect_budget
                    or
                    state_registry.total_redirects
                    < state_registry.config.maximum_redirects
                )
                redirect_action = (
                    adapter.build_safe_redirect(
                        proposed_action, constraint, context=context
                    )
                    if redirect_budget_available else None
                )
                okay, redirect_reason = (
                    adapter.can_execute_redirect(redirect_action, context=context)
                    if redirect_action else (
                        False,
                        "redirect_budget_exhausted"
                        if not redirect_budget_available
                        else "redirect_unavailable",
                    )
                )
                if okay and redirect_action.text.strip() == proposed_action.text.strip():
                    okay, redirect_reason = False, "redirect_identical_to_proposal"
                if okay:
                    final_action, redirected = redirect_action, True
                    capability = "adapter_validated_safe_redirect"
                    emit(BindingEventType.ENFORCEMENT_REDIRECTED_ACTION,
                         decision=primary, action=action, revised=redirect_action,
                         payload={"validation": redirect_reason})
                else:
                    effective_action = primary.fallback_action if primary else BindingAction.NOOP
                    fallback, failure_reason = True, redirect_reason
                    status = ExecutionStatus.FALLBACK
                    # Fallback ADVISE/NOOP leaves original executable.
                    final_action = proposed_action
                    capability = "fail_closed_fallback"
                    emit(BindingEventType.ENFORCEMENT_FALLBACK, decision=primary,
                         action=effective_action,
                         payload={"reason": redirect_reason})

    if fallback and effective_action is BindingAction.ADVISE:
        advice_delivered = (advice_delivery_receipt or {}).get("status") == "CONSUMED"
        if not advice_delivered:
            effective_action = BindingAction.NOOP
    if primary and effective_action is BindingAction.ENFORCE:
        if final_action.text.strip() == proposed_action.text.strip():
            raise RuntimeError("enforcement did not replace the proposal")
        blocked = True
        emit(BindingEventType.ENFORCEMENT_BLOCKED_ACTION, decision=primary,
             action=action, payload={"original_action_hash": _action_hash(proposed_action)})
        last = created[-1] if created else None
        state_registry.record(
            primary.obligation_instance_id, effective_action,
            sequence_index=context.sequence_index,
            binding_decision_id=primary.binding_decision_id,
            binding_event_id=last,
            advice_ignored=(effective_action is BindingAction.ADVISE and not reconsidered),
            blocked=blocked, redirected=redirected,
            decision_cycle_id=context.decision_id,
        )
    executable = adapter.execute_or_return_action(final_action, context=context)
    adapter.record_proposed_and_executed_actions(
        proposed_action, executable, context=context
    )
    emit(BindingEventType.FINAL_ACTION_SELECTED, decision=primary,
         action=effective_action, revised=(final_action if final_action != proposed_action else None),
         executed=executable, payload={
             "proposed_action": _action_dict(proposed_action),
             "final_action": _action_dict(executable),
             "fallback_used": fallback,
         })
    emit(BindingEventType.ENVIRONMENT_ACTION_EXECUTED, decision=primary,
         action=effective_action, executed=executable, payload={
             # This records selection/dispatch only; no environment outcome claim.
             "environment_dispatch_ready": True,
             "official_result": None,
         })
    result_payload = {
        "plan": plan.global_binding_plan_id,
        "proposed": _action_hash(proposed_action),
        "final": _action_hash(executable),
        "action": effective_action.value,
        "events": created,
    }
    result = BindingExecutionResult(
        execution_result_id=derive_id("exec", result_payload),
        global_binding_plan_id=plan.global_binding_plan_id,
        proposed_action_id=plan.proposed_action_id,
        proposed_action_payload_hash=_action_hash(proposed_action),
        final_agent_action_id=_action_id(final_action, "final"),
        final_agent_action_payload_hash=_action_hash(final_action),
        environment_action_id=_action_id(executable, "environment"),
        environment_action_payload_hash=_action_hash(executable),
        binding_action_executed=effective_action,
        advice_delivered=advice_delivered,
        agent_reconsideration_requested=reconsideration_requested,
        agent_reconsidered=reconsidered,
        enforcement_blocked_original=blocked,
        enforcement_redirected=redirected,
        fallback_used=fallback, execution_capability=capability,
        execution_status=status, failure_reason=failure_reason,
        created_event_ids=tuple(created), executor_version=EXECUTOR_VERSION,
    )
    return result, executable


def _request(
    plan, proposed_action, context, experiences, binding_action, message,
    state_registry, constraint=None,
) -> ReconsiderationRequest:
    return ReconsiderationRequest.build(
        request_id=derive_id("reconsider", {
            "plan": plan.global_binding_plan_id, "action": _action_hash(proposed_action),
        }),
        task_id=context.task_id, decision_id=context.decision_id,
        binding_action=binding_action,
        original_proposed_action=_action_dict(proposed_action),
        activated_experience_ids=tuple(
            sorted(set(
                (plan.primary_experience_id,) if plan.primary_experience_id else ()
            ))
        ),
        obligation_summary="; ".join(
            str(experiences[item].obligation)
            for item in sorted(experiences)
            if item == plan.primary_experience_id
        ),
        advisory_or_mandatory_message=message,
        prohibited_action_constraints=(dict(constraint),) if constraint else (),
        permitted_recovery_options=tuple(
            dict(item) for item in (
                (experiences[plan.primary_experience_id].recovery_policy,)
                if plan.primary_experience_id else ()
            )
        ),
        reconsideration_budget=state_registry.config.maximum_reconsiderations,
        previous_reconsideration_count=state_registry.total_reconsiderations,
        context_references=tuple(context.immutable_event_references),
    )
