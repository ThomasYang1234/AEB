"""Independent mutation adjudication before Store staging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from aeb.core.evolving_store import EvolvingBindingExperienceStore, StoreReadView
from aeb.core.learned_experience import (
    BindingExperienceRecord, ExperienceMutationProposal, MutationOperation,
)
from .learner_schemas import AdjudicationOutcome, LearnableCapsuleView


ADJUDICATOR_VERSION = "aeb-mutation-adjudicator-v1"


@dataclass(frozen=True)
class AdjudicationResult:
    mutation_id: str
    outcome: AdjudicationOutcome
    accepted: bool
    reasons: tuple[str, ...]
    audit: dict[str, Any]


class MutationAdjudicator:
    def adjudicate(
        self, proposal: ExperienceMutationProposal, *,
        store: EvolvingBindingExperienceStore, view: StoreReadView,
        capsules: Mapping[str, LearnableCapsuleView],
    ) -> AdjudicationResult:
        reasons = []
        referenced = [
            capsules[item] for item in proposal.preconditions.get("capsule_ids", ())
            if item in capsules
        ]
        if proposal.preconditions.get("input_snapshot_id") != view.snapshot_id:
            reasons.append("invalid_input_snapshot")
        if len(referenced) != len(proposal.preconditions.get("capsule_ids", ())):
            reasons.append("unresolved_capsule_reference")
        if any(item.input_snapshot_id != view.snapshot_id for item in referenced):
            reasons.append("cross_task_or_snapshot_leakage")
        if any(item.task_id != proposal.task_id for item in referenced):
            reasons.append("cross_task_or_snapshot_leakage")
        if any(item.capsule_quality not in {"GROUNDED", "GROUNDED_WITH_AMBIGUITY"} for item in referenced):
            reasons.append("grounding_failure")
        proposed = None
        if proposal.proposed_record:
            try:
                proposed = BindingExperienceRecord.from_dict(proposal.proposed_record)
            except ValueError as exc:
                reasons.append(f"invalid_nine_field_record:{exc}")
        if proposed:
            actions = {item.value for item in proposed.supported_binding_actions}
            # A guarded full policy may be stored as a non-executable candidate
            # after one task.  Strong runtime permission is allowed only once
            # the record is ACTIVE and its accumulated immutable provenance
            # contains independent task support.
            if (
                "ENFORCE" in actions
                and proposed.lifecycle_status.value != "candidate"
                and len(set(proposed.source_task_ids)) < 2
            ):
                reasons.append("unsafe_enforce_without_independent_support")
            if proposal.operation is MutationOperation.RETIRE and (
                len(referenced) < 2
                or any(item.capsule_quality != "GROUNDED" for item in referenced)
            ):
                reasons.append("retirement_requires_repeated_grounded_evidence")
            duplicate = [
                item for item in view.experiences
                if item.semantic_identity_key == proposed.semantic_identity_key
                and item.experience_id != proposed.experience_id
            ]
            if duplicate and proposal.operation is not MutationOperation.MERGE:
                reasons.append("duplicate_semantic_identity")
        try:
            store.validate_mutation(proposal, view)
        except ValueError as exc:
            reasons.append(f"store_validation:{exc}")
        if reasons:
            if any("grounding" in item or "capsule" in item for item in reasons):
                outcome = AdjudicationOutcome.REJECT_GROUNDING_FAILURE
            elif any("duplicate" in item for item in reasons):
                outcome = AdjudicationOutcome.REJECT_DUPLICATE
            elif any("enforce" in item for item in reasons):
                outcome = AdjudicationOutcome.REJECT_UNSAFE_BINDING_POLICY
            elif any("transition" in item or "version" in item for item in reasons):
                outcome = AdjudicationOutcome.REJECT_INVALID_TRANSITION
            else:
                outcome = AdjudicationOutcome.REJECT_INSUFFICIENT_EVIDENCE
            return AdjudicationResult(
                proposal.mutation_id, outcome, False, tuple(reasons),
                {"adjudicator_version": ADJUDICATOR_VERSION},
            )
        return AdjudicationResult(
            proposal.mutation_id, AdjudicationOutcome.ACCEPT, True, (),
            {
                "adjudicator_version": ADJUDICATOR_VERSION,
                "capsule_count": len(referenced),
                "input_snapshot_id": view.snapshot_id,
                "all_nine_fields_present": proposed is not None,
            },
        )
