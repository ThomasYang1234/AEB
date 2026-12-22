"""Task-local activation/obligation registry; never mutates the Store."""

from __future__ import annotations

from dataclasses import replace

from .activation_schemas import RuntimeActivationRecord
from .applicability_schemas import ApplicabilityAssessment, ApplicabilityStatus
from .obligations import ObligationInstance, ObligationStatus
from .runtime_context import BindingRuntimeContext


class RuntimeActivationRegistry:
    SIGNALS = {
        "ACTIVATED_OBLIGATION", "VIOLATION_POSSIBLE", "VIOLATION_IMMINENT",
        "VIOLATION_OCCURRED", "OBLIGATION_SATISFIED",
        "EXPERIENCE_NO_LONGER_APPLICABLE", "ACTIVATION_AMBIGUOUS",
        "ACTIVATION_CONFLICTED", "OBSERVABLES_MISSING",
    }

    def __init__(self, task_id: str, *, obligation_expiry_steps: int = 12):
        self.task_id = task_id
        self.obligation_expiry_steps = obligation_expiry_steps
        self.instances: dict[str, ObligationInstance] = {}
        self.records: list[RuntimeActivationRecord] = []
        self.transitions: list[dict] = []

    def existing(self):
        return tuple(self.instances.values())

    def apply(
        self, record: RuntimeActivationRecord,
        instances: tuple[ObligationInstance, ...],
        assessments: tuple[ApplicabilityAssessment, ...],
        context: BindingRuntimeContext,
    ):
        if context.task_id != self.task_id:
            raise ValueError("activation registry cannot cross tasks")
        by_exp = {x.experience_id: x for x in assessments}
        satisfied, closed, signals = [], [], []
        for instance_id, instance in tuple(self.instances.items()):
            assessment = by_exp.get(instance.experience_id)
            status = instance.current_status
            if assessment and assessment.applicability_status is ApplicabilityStatus.ALREADY_SATISFIED:
                status = ObligationStatus.SATISFIED
                satisfied.append(instance_id); signals.append("OBLIGATION_SATISFIED")
            elif (
                assessment and assessment.applicability_status
                in {ApplicabilityStatus.NOT_APPLICABLE,
                    ApplicabilityStatus.INELIGIBLE_LIFECYCLE}
            ):
                status = ObligationStatus.NO_LONGER_APPLICABLE
                closed.append(instance_id)
                signals.append("EXPERIENCE_NO_LONGER_APPLICABLE")
            elif (
                instance.target_identity is not None
                and context.target_identity is not None
                and context.target_identity != instance.target_identity
            ):
                status = ObligationStatus.NO_LONGER_APPLICABLE
                closed.append(instance_id)
                signals.append("EXPERIENCE_NO_LONGER_APPLICABLE")
            elif (
                context.sequence_index - instance.activation_sequence_index
                > self.obligation_expiry_steps
            ):
                status = ObligationStatus.NO_LONGER_APPLICABLE
                closed.append(instance_id)
                signals.append("EXPERIENCE_NO_LONGER_APPLICABLE")
            self.instances[instance_id] = instance.transition(status, context.sequence_index)
        for instance in instances:
            if instance.obligation_instance_id in closed + satisfied:
                continue
            self.instances[instance.obligation_instance_id] = instance
            signals.append("ACTIVATED_OBLIGATION")
            assessment = by_exp.get(instance.experience_id)
            if assessment and assessment.violation_imminence == "IMMINENT":
                signals.append("VIOLATION_IMMINENT")
            elif assessment and assessment.violation_imminence == "OCCURRED":
                signals.append("VIOLATION_OCCURRED")
            else:
                signals.append("VIOLATION_POSSIBLE")
        if record.deferred_experience_ids: signals.append("ACTIVATION_AMBIGUOUS")
        if record.conflicted_experience_ids: signals.append("ACTIVATION_CONFLICTED")
        if any(record.missing_observable_summary.values()): signals.append("OBSERVABLES_MISSING")
        updated = replace(
            record,
            satisfied_obligation_instance_ids=tuple(sorted(satisfied)),
            no_longer_applicable_instance_ids=tuple(sorted(closed)),
        )
        # Recompute audit hash after transition summaries.
        raw = updated.to_dict(); raw.pop("audit_hash")
        from aeb.core.schemas import stable_hash
        updated = replace(updated, audit_hash=stable_hash(raw))
        self.records.append(updated)
        self.transitions.append({
            "decision_id": context.decision_id,
            "signals": sorted(set(signals)),
            "intervention_emitted": False,
        })
        return updated, tuple(sorted(set(signals)))
