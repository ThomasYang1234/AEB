"""Task-local obligation instances; creation has no control side effect."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
from typing import Any

from aeb.core.learned_experience import BindingExperienceRecord
from aeb.core.schemas import stable_hash
from .applicability_schemas import ApplicabilityAssessment
from .runtime_context import BindingRuntimeContext


class ObligationStatus(str, Enum):
    OPEN = "OPEN"; AT_RISK = "AT_RISK"; VIOLATED = "VIOLATED"
    SATISFIED = "SATISFIED"
    NO_LONGER_APPLICABLE = "NO_LONGER_APPLICABLE"
    AMBIGUOUS = "AMBIGUOUS"; CONFLICTED = "CONFLICTED"


@dataclass(frozen=True)
class ObligationInstance:
    obligation_instance_id: str
    experience_id: str
    experience_version: int
    snapshot_id: str
    task_id: str
    target_identity: str | None
    activation_decision_id: str
    instantiated_condition: dict[str, Any]
    instantiated_obligation: dict[str, Any]
    required_observables: tuple[str, ...]
    satisfaction_predicates: dict[str, Any]
    violation_predicates: dict[str, Any]
    recovery_policy: dict[str, Any]
    supported_binding_actions: tuple[str, ...]
    maximum_permitted_binding_strength: str
    activation_sequence_index: int
    source_context_hash: str
    current_status: ObligationStatus
    evidence_references: tuple[str, ...]
    last_evaluated_sequence_index: int

    def to_dict(self):
        raw = asdict(self); raw["current_status"] = self.current_status.value
        return raw

    def transition(self, status: ObligationStatus, sequence_index: int):
        return replace(
            self, current_status=status,
            last_evaluated_sequence_index=sequence_index,
        )


def instantiate_obligation(
    experience: BindingExperienceRecord,
    assessment: ApplicabilityAssessment,
    context: BindingRuntimeContext,
    activation_decision_id: str,
) -> ObligationInstance:
    identity = {
        "experience": experience.experience_id,
        "version": experience.experience_version,
        "snapshot": context.store_snapshot_id, "task": context.task_id,
        "target": context.target_identity,
    }
    status = (
        ObligationStatus.VIOLATED
        if assessment.obligation_status == "VIOLATED"
        else ObligationStatus.OPEN
    )
    return ObligationInstance(
        obligation_instance_id="obl_" + stable_hash(identity)[:24],
        experience_id=experience.experience_id,
        experience_version=experience.experience_version,
        snapshot_id=context.store_snapshot_id, task_id=context.task_id,
        target_identity=context.target_identity,
        activation_decision_id=activation_decision_id,
        instantiated_condition=dict(experience.trigger_conditions),
        instantiated_obligation=dict(experience.obligation),
        required_observables=tuple(sorted(set(
            experience.state_features + experience.action_features
            + experience.observation_features
        ))),
        satisfaction_predicates=dict(experience.satisfaction_conditions),
        violation_predicates=dict(experience.violation_conditions),
        recovery_policy=dict(experience.recovery_policy),
        supported_binding_actions=tuple(
            item.value for item in experience.supported_binding_actions
        ),
        maximum_permitted_binding_strength=(
            assessment.maximum_permitted_binding_strength
        ),
        activation_sequence_index=context.sequence_index,
        source_context_hash=context.context_hash, current_status=status,
        evidence_references=context.immutable_event_references,
        last_evaluated_sequence_index=context.sequence_index,
    )
