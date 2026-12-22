"""Conservative deterministic attribution from grounded Binding Events."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from aeb.binder.binding_events import BindingEvent, BindingEventType
from aeb.core.evolving_store import StoreReadView
from aeb.core.schemas import BindingAction, stable_hash
from .attribution_grounding import verify_attribution, verify_window
from .attribution_schemas import (
    ATTRIBUTION_VERSION, BindingOutcomeAttribution, BindingOutcomeWindow,
    FalsePositiveStatus, LocalOutcomeClass,
)
from .semantic_backend import (
    AttributionSemanticBackend, DeterministicAttributionBackend, strict_output,
)


class BindingOutcomeAttributor:
    def __init__(self, backend: AttributionSemanticBackend | None = None):
        self.backend = backend or DeterministicAttributionBackend()

    def attribute(
        self, window: BindingOutcomeWindow,
        binding_events: Iterable[BindingEvent],
        runtime_events: Iterable[Mapping[str, Any]],
        *, task_outcome: Mapping[str, Any], view: StoreReadView,
        credit_context: Mapping[str, Any] | None = None,
    ) -> BindingOutcomeAttribution:
        events = tuple(binding_events)
        valid, problems = verify_window(window, events, view)
        if not valid:
            raise ValueError("ungroundable outcome window:" + ",".join(problems))
        ids = set(window.local_window_event_ids)
        chain = [x for x in events if x.binding_event_id in ids]
        runtime = [dict(x) for x in runtime_events
                   if str(x.get("event_id")) in ids]
        types = {x.event_type for x in chain}
        considered = next(
            x for x in chain if x.event_type is BindingEventType.BINDING_CONSIDERED
        )
        post = next(
            x for x in chain
            if x.event_type is BindingEventType.POST_BINDING_OBSERVATION_LINKED
        )
        progress = (
            True if post.payload.get("progress") is True
            or any(x.get("progress_signal") is True or x.get("progress") is True
                   for x in runtime)
            else False if post.payload.get("progress") is False else None
        )
        failure = (
            True if post.payload.get("failure") is True
            or any(x.get("failure_signal") is True or x.get("failure") is True
                   for x in runtime)
            else False if post.payload.get("failure") is False else None
        )
        satisfied = any(
            x.payload.get("obligation_satisfied") is True for x in chain
        ) or any(x.get("obligation_satisfied") is True for x in runtime)
        violated = (
            considered.payload.get("violation_result") == "TRUE"
            or any(x.get("obligation_violated") is True for x in runtime)
        )
        blocked = BindingEventType.ENFORCEMENT_BLOCKED_ACTION in types
        fallback = BindingEventType.ENFORCEMENT_FALLBACK in types
        redirected = BindingEventType.ENFORCEMENT_REDIRECTED_ACTION in types
        blocking_loop = (
            sum(x.event_type is BindingEventType.ENFORCEMENT_BLOCKED_ACTION
                for x in chain) >= 2
            or any(x.get("blocking_loop") is True for x in runtime)
        )
        followed = BindingEventType.ADVICE_FOLLOWED in types
        ignored = BindingEventType.ADVICE_IGNORED in types
        advice_compliance = (
            "FOLLOWED" if followed else "IGNORED" if ignored else "NOT_APPLICABLE"
        )
        recovery = bool(progress and failure is not True)
        outcome = self._classify(
            window.binding_action, followed, ignored, blocked, fallback,
            redirected, progress, failure, blocking_loop, satisfied, violated,
            runtime,
        )
        false_positive = self._false_positive(
            considered, window.binding_action, ignored, progress, failure,
            blocked, violated, satisfied, runtime,
        )
        if false_positive is FalsePositiveStatus.CONFIRMED:
            outcome = LocalOutcomeClass.FALSE_POSITIVE_INTERVENTION
        credit = dict(credit_context or {})
        primary = credit.get("primary_credit_experience_id", window.experience_id)
        supporting = tuple(credit.get("supporting_credit_experience_ids", ()))
        competing = tuple(credit.get("competing_experience_ids", ()))
        shared = bool(supporting or competing)
        share = float(credit.get(
            "attribution_share",
            1.0 if primary == window.experience_id and not shared else 0.5,
        ))
        if competing:
            outcome = LocalOutcomeClass.CONFLICT_PREVENTED_RELIABLE_ATTRIBUTION
        elif supporting and outcome not in {
            LocalOutcomeClass.INCONCLUSIVE,
            LocalOutcomeClass.NO_OBSERVABLE_EFFECT,
        }:
            # Preserve the concrete class; shared-credit flag prevents duplicate
            # full updates.
            shared = True
        direct = tuple({
            "claim": key, "value": value, "event_ids": [post.binding_event_id]
        } for key, value in (
            ("progress_after_binding", progress),
            ("failure_after_binding", failure),
            ("obligation_satisfied", satisfied),
            ("original_action_blocked", blocked),
        ) if value is not None)
        try:
            semantic = strict_output(self.backend.analyze({
                "window": window.to_dict(),
                "direct_claims": direct,
                "task_outcome_context": dict(task_outcome),
            }))
            inferred = tuple(semantic["inferred_claims"])
            semantic_ambiguity = semantic["ambiguity_explanation"]
        except (ValueError, RuntimeError):
            inferred, semantic_ambiguity = (), "semantic_backend_invalid_fail_closed"
        ambiguity = tuple(filter(None, (
            semantic_ambiguity,
            "competing_experiences" if competing else None,
            "task_outcome_is_context_only",
        )))
        evidence = ({
            "kind": "local_outcome", "outcome_class": outcome.value,
            "event_ids": list(window.local_window_event_ids),
            "signed": outcome not in {
                LocalOutcomeClass.INCONCLUSIVE,
                LocalOutcomeClass.NO_OBSERVABLE_EFFECT,
                LocalOutcomeClass.CONFLICT_PREVENTED_RELIABLE_ATTRIBUTION,
            },
        },)
        payload = {
            "window": window.outcome_window_id, "experience": window.experience_id,
            "outcome": outcome.value, "grounding": window.local_window_event_ids,
            "version": ATTRIBUTION_VERSION,
        }
        attribution = BindingOutcomeAttribution(
            attribution_id="boa_" + stable_hash(payload)[:24],
            outcome_window_id=window.outcome_window_id, task_id=window.task_id,
            experience_id=window.experience_id,
            experience_version=window.experience_version,
            binding_action=window.binding_action, local_outcome_class=outcome,
            task_outcome_context={
                "input_snapshot_id": window.input_snapshot_id,
                "completion_state": task_outcome.get("completion_state"),
                "exit_status": task_outcome.get("exit_status"),
                "self_verification_result": task_outcome.get(
                    "self_verification_result"),
                "context_only": True,
            },
            advice_compliance=advice_compliance,
            enforcement_effect=(
                "FALLBACK" if fallback else "BLOCKED_AND_REDIRECTED" if redirected
                else "BLOCKED" if blocked else "NOT_APPLICABLE"
            ),
            progress_after_binding=progress, failure_after_binding=failure,
            blocking_loop=blocking_loop, recovery_observed=recovery,
            obligation_satisfied=satisfied, obligation_violated=violated,
            false_positive_signal=false_positive,
            downgrade_effect=(
                "PROGRESS_RESTORED" if window.binding_action is BindingAction.DOWNGRADE
                and progress else "NO_OBSERVED_HELP"
                if window.binding_action is BindingAction.DOWNGRADE else "NOT_APPLICABLE"
            ),
            release_effect=(
                "CORRECT_AFTER_SATISFACTION" if window.binding_action is BindingAction.RELEASE
                and satisfied else "TOO_EARLY" if window.binding_action is BindingAction.RELEASE
                and violated else "NOT_APPLICABLE"
            ),
            scope_evidence=evidence if false_positive in {
                FalsePositiveStatus.CONFIRMED, FalsePositiveStatus.PROBABLE
            } else (),
            applicability_evidence=evidence,
            binding_policy_evidence=evidence, utility_evidence=evidence,
            directly_observed_claims=direct, inferred_claims=inferred,
            ambiguity_flags=ambiguity,
            primary_credit_experience_id=primary,
            supporting_credit_experience_ids=supporting,
            competing_experience_ids=competing,
            attribution_share=share, ambiguity_reason=semantic_ambiguity,
            shared_credit_or_blame=shared,
            attribution_confidence=(
                0.25 if competing else 0.85 if direct else 0.35
            ),
            grounding_references=tuple(window.local_window_event_ids),
            payload_hashes={
                "event_window": window.event_window_hash,
                "task_outcome": stable_hash(dict(task_outcome)),
            },
            attribution_version=ATTRIBUTION_VERSION,
        )
        accepted, issues = verify_attribution(attribution, window)
        if not accepted:
            raise ValueError("attribution grounding failed:" + ",".join(issues))
        return attribution

    @staticmethod
    def _classify(action, followed, ignored, blocked, fallback, redirected,
                  progress, failure, loop, satisfied, violated, runtime):
        if action is BindingAction.ADVISE:
            if followed and progress: return LocalOutcomeClass.ADVICE_FOLLOWED_WITH_PROGRESS
            if followed: return LocalOutcomeClass.ADVICE_FOLLOWED_WITHOUT_PROGRESS
            if ignored and failure: return LocalOutcomeClass.ADVICE_IGNORED_BEFORE_RELATED_FAILURE
            if ignored and progress: return LocalOutcomeClass.ADVICE_IGNORED_WITH_PROGRESS
        if action is BindingAction.ENFORCE:
            if fallback: return LocalOutcomeClass.ENFORCEMENT_FALLBACK_USED
            if loop: return LocalOutcomeClass.ENFORCEMENT_CAUSED_BLOCKING
            if blocked and violated and failure is not True:
                return LocalOutcomeClass.ENFORCEMENT_PREVENTED_OBSERVED_VIOLATION
            if blocked and progress: return LocalOutcomeClass.ENFORCEMENT_ENABLED_PROGRESS
            if blocked and not progress: return LocalOutcomeClass.ENFORCEMENT_FAILED_TO_RECOVER
        if action is BindingAction.DOWNGRADE:
            if violated:
                return LocalOutcomeClass.DOWNGRADE_EXPOSED_VIOLATION
            return (LocalOutcomeClass.DOWNGRADE_RESTORED_PROGRESS if progress
                    else LocalOutcomeClass.DOWNGRADE_DID_NOT_HELP)
        if action is BindingAction.RELEASE:
            if any(x.get("release_too_late") is True
                   or x.get("satisfaction_preceded_release") is True
                   for x in runtime):
                return LocalOutcomeClass.RELEASE_TOO_LATE
            if satisfied: return LocalOutcomeClass.RELEASE_AFTER_SATISFACTION
            if any(x.get("applicability_ended") is True for x in runtime):
                return LocalOutcomeClass.RELEASE_AFTER_LOSS_OF_APPLICABILITY
            if violated: return LocalOutcomeClass.RELEASE_TOO_EARLY
        return (LocalOutcomeClass.NO_OBSERVABLE_EFFECT
                if progress is False and failure is False
                else LocalOutcomeClass.INCONCLUSIVE)

    @staticmethod
    def _false_positive(considered, action, ignored, progress, failure,
                        blocked, violated, satisfied, runtime):
        explicit = (
            bool(considered.payload.get("contradiction_flags"))
            or any(x.get("false_positive_confirmed") is True for x in runtime)
            or (satisfied and action in {BindingAction.ADVISE, BindingAction.ENFORCE})
        )
        if explicit: return FalsePositiveStatus.CONFIRMED
        if ignored and progress and failure is not True:
            return FalsePositiveStatus.PROBABLE
        if action is BindingAction.ENFORCE and blocked and not violated:
            return FalsePositiveStatus.POSSIBLE
        return FalsePositiveStatus.NOT_OBSERVED
