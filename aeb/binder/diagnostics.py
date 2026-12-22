"""Allowlisted, content-free control diagnostics. No model or evaluator calls."""
from .predicates import TriState
from .applicability import uses_retry_evidence
from aeb.core.schemas import stable_hash
from aeb.core.schemas import BindingAction


def diagnose(binder, result):
    a = result.activation
    record = a["activation_record"]
    plan, execution = result.global_plan, result.execution_result
    decisions = {d.experience_id: d for d in result.experience_decisions}
    rows = []
    for check in a["assessments"]:
        key = check.experience_id
        e = binder.view.get_experience(key)
        choice = decisions.get(key)
        codes = [check.assessment_reason]
        if uses_retry_evidence(e, result.context):
            codes.append("swe_unchanged_failed_retry")
        if key in record.conflicted_experience_ids:
            codes.append("activation_conflict")
        if key not in record.activated_experience_ids:
            codes.append("not_activated")
        if check.violation_result is not TriState.TRUE:
            codes.append("violation_" + check.violation_result.value.lower())
        if e.enforcement_constraint.get("kind") == "replace_repeated_failure":
            if result.context.normalized_state.get("repeats_failed_proposal") is not True:
                codes.append("repeat_not_confirmed")
        independent = len(set(e.source_task_ids))
        if e.support_count < 6 or independent < 2:
            codes.append("below_full_support")
        if check.applicability_status.value == "APPLICABLE" and check.applicability_confidence < binder.policy.config.enforce_confidence_threshold:
            codes.append("below_full_confidence")
        if check.maximum_permitted_binding_strength not in ("ENFORCE", "ENFORCING"):
            codes.append("strength_ceiling")
        if choice:
            codes.append(choice.decision_reason)
        if check.ambiguity_flags:
            codes.append("ambiguous")
        if check.contradiction_flags:
            codes.append("contradiction")
        rows.append(dict(ref=stable_hash([key, e.experience_version])[:16], lifecycle=e.lifecycle_status.value, support=e.support_count,
                         tasks=independent, confidence=e.confidence,
                         applicability=check.applicability_confidence,
                         ceiling=check.maximum_permitted_binding_strength,
                         violation=check.violation_result.value,
                         satisfaction=check.satisfaction_result.value,
                         missing=list(check.missing_required_observables), reasons=codes))
    if execution.enforcement_blocked_original:
        reason = "redirect_ready"
    elif plan.primary_binding_action is BindingAction.ENFORCE:
        reason = "selected_not_applied"
    elif not rows:
        reason = "nothing_retrieved"
    elif plan.conflict_resolution.get("budget_exhausted"):
        reason = "combined_budget_exhausted"
    elif plan.conflict_resolution.get("conflict_detected"):
        reason = "arbitration_conflict"
    else:
        reason = "retrieved_no_enforcement"
    cycle = binder.cycles[result.context.decision_id]
    return dict(step=result.context.sequence_index, reason=reason,
                mode=binder.mode.value, snapshot=binder.view.snapshot_id,
                retrieved=len(rows), activated=len(record.activated_experience_ids),
                pre=cycle.pre_action_state.value,
                transitions=[d.selected_binding_action.value for d in
                             (*cycle.pre_action_decisions, *result.experience_decisions)
                             if d.selected_binding_action in (BindingAction.DOWNGRADE, BindingAction.RELEASE)],
                eligible=a["retrieval_audit"].eligible_count, candidates=rows,
                selected=plan.primary_binding_action.value,
                effective=execution.binding_action_executed.value,
                fallback=execution.failure_reason,
                blocks=binder.binding_states.total_enforcement,
                cost=binder.binding_states.total_control_cost,
                linked=False)
