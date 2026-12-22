"""Independent fail-closed Evidence Capsule grounding verification."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .evidence_capsule import CapsuleQualityStatus, EvidenceCapsule, ObligationSource
from .claim_types import CANONICAL_CLAIM_TYPE_SET
from .runtime_events import TrajectoryEvidenceView


# Backward-compatible name; the authoritative set lives in claim_types.py.
PERMITTED_CLAIM_TYPES = CANONICAL_CLAIM_TYPE_SET


def verify_capsule(
    capsule: EvidenceCapsule, view: TrajectoryEvidenceView
) -> tuple[EvidenceCapsule, dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    ids = {item.event_id for item in view.events}
    binding_ids = set(view.task_context.get("binding_event_ids", ()))
    episode_ids = set(capsule.event_ids)
    if len(capsule.event_ids) != len(episode_ids):
        errors.append("duplicate_event_ids")
    if not episode_ids <= ids:
        errors.append("missing_or_cross_task_event_ids")
    if capsule.task_id != view.events[0].task_id:
        errors.append("cross_task_evidence_leakage")
    if capsule.input_store_snapshot_id != view.events[0].store_snapshot_id:
        errors.append("store_snapshot_leakage")
    for event_id, digest in capsule.payload_hashes.items():
        if event_id not in ids or view.get_event(event_id).payload_hash != digest:
            errors.append(f"payload_hash_mismatch:{event_id}")
    all_claims = capsule.grounded_claims + capsule.inferred_claims
    seen_claims: set[str] = set()
    for claim in all_claims:
        claim_id = claim.get("claim_id")
        if not claim_id or claim_id in seen_claims:
            errors.append("missing_or_duplicate_claim_id")
            continue
        seen_claims.add(claim_id)
        if claim.get("claim_type") not in PERMITTED_CLAIM_TYPES:
            errors.append(f"unsupported_claim_type:{claim_id}")
        linked = set(capsule.claim_to_event_map.get(claim_id, ()))
        if not linked or not linked <= episode_ids:
            errors.append(f"unsupported_claim_linkage:{claim_id}")
        if any(label in str(claim) for label in ("H1", "H4", "H5")):
            errors.append(f"retired_hypothesis_label_leakage:{claim_id}")
        if claim in capsule.grounded_claims and claim.get("inferred") is True:
            errors.append(f"inferred_cause_presented_as_fact:{claim_id}")
    for violation in capsule.observed_violations:
        try:
            source = ObligationSource(violation["obligation_source"])
        except (KeyError, ValueError):
            errors.append("unsupported_violation_obligation_source")
            continue
        linked = {violation["violating_action_event_id"], *violation["supporting_observation_event_ids"]}
        if not linked <= episode_ids:
            errors.append("unsupported_violation")
        if source is ObligationSource.INFERRED_CANDIDATE_OBLIGATION:
            warnings.append("inferred_candidate_obligation_not_activatable")
    for obligation in capsule.satisfied_obligations:
        if not set(obligation["satisfying_event_ids"]) <= episode_ids:
            errors.append("unsupported_satisfaction")
    for effect in capsule.intervention_effects:
        linked = {
            effect.proposed_action_event_id, effect.executed_action_event_id,
            *effect.pre_intervention_state_event_ids,
            *effect.post_intervention_event_ids,
        }
        if not linked <= episode_ids:
            errors.append("unsupported_intervention_effect")
        if effect.binding_event_ids and not set(
            effect.binding_event_ids
        ) <= binding_ids:
            errors.append("unsupported_binding_event_linkage")
    if capsule.official_success is not None:
        official = view.task_outcome.get("official_success")
        if official is None or bool(official) != capsule.official_success:
            errors.append("official_success_fabrication")
    quality = capsule.capsule_quality_status
    if errors:
        quality = (
            CapsuleQualityStatus.CORRUPTED
            if any("hash" in item or "event_ids" in item for item in errors)
            else CapsuleQualityStatus.REJECTED
        )
    elif warnings or capsule.ambiguity_flags:
        quality = CapsuleQualityStatus.GROUNDED_WITH_AMBIGUITY
    else:
        quality = CapsuleQualityStatus.GROUNDED
    verified = replace(capsule, capsule_quality_status=quality)
    return verified, {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "quality_status": quality.value,
    }
