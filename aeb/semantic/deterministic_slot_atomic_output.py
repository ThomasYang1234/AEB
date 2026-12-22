"""AEB v2.1 deterministic structural opportunities with atomic semantics.

The runtime enumerates mechanically possible, episode-owned opportunities.
It never asserts that a claim exists.  DeepSeek independently emits or
abstains for one fixed type and one fixed evidence opportunity per call.
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
import json
from typing import Any, Callable, Mapping, Sequence

from aeb.core.schemas import stable_hash
from aeb.learner.claim_types import CLAIM_TYPE_DEFINITIONS
from .atomic_staged_output import (
    CLAIM_SLOTS,
    STAGE_B_MAX_UTF8_BYTES,
    STAGE_B_OUTPUT_CAP_TOKENS,
    validate_stage_b_response,
    stage_b_response_schema,
)
from .envelope import SemanticResponseContractError


DETERMINISTIC_SLOT_SCHEMA_VERSION = "aeb.deterministic_slot_atomic_capsule.v1"
ATOMIC_OPPORTUNITY_SCHEMA_VERSION = "aeb.atomic_semantic_opportunity.v1"
ATOMIC_OPPORTUNITY_PROMPT_VERSION = (
    "aeb-v2.2.0-grounded-claim-atomic-opportunity-v1"
)
MAX_REPRESENTATIVE_GROUPS_PER_EPISODE = 2
MAX_STRUCTURAL_TYPES_PER_GROUP = len(CLAIM_SLOTS)
MAX_OPPORTUNITIES_PER_EPISODE = (
    MAX_REPRESENTATIVE_GROUPS_PER_EPISODE
    * MAX_STRUCTURAL_TYPES_PER_GROUP
)
MAX_EPISODES_PER_WEBARENA_TASK = 62
MAX_PHYSICAL_ATTEMPTS = 2
FINAL_INDUCTION_PHYSICAL_CALLS = 2

BASE_POSSIBLE_TYPES = frozenset({
    "event_observed", "task_outcome", "satisfaction",
    "possible_failure_cause", "recovery", "progress",
})
INTERVENTION_EVENT_TYPES = frozenset({
    "INTERVENTION_EXECUTED", "BINDING_EVENT_OBSERVED", "ADVICE_FOLLOWED",
    "ADVICE_IGNORED", "ENFORCEMENT_APPLIED", "ENFORCEMENT_BLOCKAGE",
    "BINDING_DOWNGRADED", "BINDING_RELEASED",
})


class DeterministicOpportunityContractError(SemanticResponseContractError):
    failure_family = "DETERMINISTIC_ATOMIC_OPPORTUNITY_CONTRACT_VIOLATION"


@dataclass(frozen=True)
class AtomicOpportunity:
    opportunity_id: str
    ordinal: int
    group_ordinal: int
    claim_type: str
    event_ids: tuple[str, ...]
    action_event_ids: tuple[str, ...]
    structural_basis: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ATOMIC_OPPORTUNITY_SCHEMA_VERSION,
            "opportunity_id": self.opportunity_id,
            "ordinal": self.ordinal,
            "group_ordinal": self.group_ordinal,
            "claim_type": self.claim_type,
            "event_ids": list(self.event_ids),
            "action_event_ids": list(self.action_event_ids),
            "structural_basis": self.structural_basis,
        }


def _domain_rows(
    request: Mapping[str, Any], domain_name: str,
) -> list[dict[str, Any]]:
    domain = dict(request["request_local_reference_domains"])[domain_name]
    rows = [dict(item) for item in domain["referents"]]
    if int(domain["cardinality"]) != len(rows):
        raise DeterministicOpportunityContractError(
            f"non-dense request-local {domain_name} domain"
        )
    return rows


def representative_evidence_groups(
    request: Mapping[str, Any],
) -> tuple[tuple[str, ...], ...]:
    """Return existing segmenter-owned representative occurrence groups.

    Recurrent episodes retain their first occurrence and one outcome-variation
    representative.  Non-recurrent episodes retain their sole owned group.
    No semantic claim judgment or event selection is performed here.
    """
    windows = request.get("windows")
    if not isinstance(windows, list) or len(windows) != 1:
        raise DeterministicOpportunityContractError(
            "deterministic opportunity enumeration requires one episode"
        )
    window = dict(windows[0])
    primary = tuple(str(item) for item in window.get("event_ids") or ())
    if not primary or len(primary) != len(set(primary)):
        raise DeterministicOpportunityContractError(
            "episode event ownership must be non-empty and unique"
        )
    primary_set = set(primary)
    representative = tuple(
        str(item) for item in window.get("representative_event_ids") or ()
    )
    occurrence_rows = tuple(
        tuple(str(item) for item in group)
        for group in window.get("occurrence_event_ids") or ()
    )
    groups: list[tuple[str, ...]] = []
    for group in occurrence_rows:
        if not group or not set(group) <= primary_set:
            raise DeterministicOpportunityContractError(
                "occurrence evidence escaped episode ownership"
            )
        if representative and not set(group).intersection(representative):
            continue
        canonical = tuple(item for item in primary if item in set(group))
        if canonical and canonical not in groups:
            groups.append(canonical)
    if not groups:
        groups = [primary]
    if len(groups) > MAX_REPRESENTATIVE_GROUPS_PER_EPISODE:
        raise DeterministicOpportunityContractError(
            "segmenter representative-group bound exceeded: "
            f"{len(groups)}>{MAX_REPRESENTATIVE_GROUPS_PER_EPISODE}"
        )
    return tuple(groups)


def structural_eligibility_matrix(
    request: Mapping[str, Any], *, event_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    events = dict(request.get("events") or {})
    event_set = set(event_ids)
    if not event_set or not event_set <= set(events):
        raise DeterministicOpportunityContractError(
            "opportunity evidence domain is empty or unknown"
        )
    action_rows = [
        row for row in _domain_rows(request, "violating_action")
        if str(row["event_id"]) in event_set
    ]
    event_types = {str(events[event_id]["event_type"]) for event_id in event_ids}
    intervention_possible = bool(event_types & INTERVENTION_EVENT_TYPES)
    output: dict[str, dict[str, Any]] = {}
    for _, claim_type in CLAIM_SLOTS:
        if claim_type in BASE_POSSIBLE_TYPES:
            possible, prerequisite = True, "NONEMPTY_OWNED_EVIDENCE_GROUP"
        elif claim_type == "violation":
            possible = bool(action_rows)
            prerequisite = "NONEMPTY_OWNED_LEGAL_ACTION_DOMAIN"
        elif claim_type == "intervention_effect":
            possible = intervention_possible
            prerequisite = "OWNED_INTERVENTION_OR_BINDING_EVENT"
        else:  # pragma: no cover - frozen vocabulary exhaustiveness
            raise DeterministicOpportunityContractError(
                f"unknown canonical claim type: {claim_type}"
            )
        output[claim_type] = {
            "structurally_possible": possible,
            "mechanical_prerequisite": prerequisite,
            "runtime_asserts_semantic_truth": False,
            "provider_must_emit_or_abstain": possible,
        }
    return output


def enumerate_structural_opportunities(
    request: Mapping[str, Any],
) -> tuple[AtomicOpportunity, ...]:
    actions = _domain_rows(request, "violating_action")
    action_ids = {str(item["event_id"]) for item in actions}
    opportunities: list[AtomicOpportunity] = []
    window = request["windows"][0]
    window_id = str(window["window_id"])
    for group_ordinal, group in enumerate(representative_evidence_groups(request)):
        eligibility = structural_eligibility_matrix(request, event_ids=group)
        group_actions = tuple(event_id for event_id in group if event_id in action_ids)
        for _, claim_type in CLAIM_SLOTS:
            if not eligibility[claim_type]["structurally_possible"]:
                continue
            opportunity_id = "opportunity_" + stable_hash({
                "schema_version": ATOMIC_OPPORTUNITY_SCHEMA_VERSION,
                "window_id": window_id,
                "group_ordinal": group_ordinal,
                "claim_type": claim_type,
                "event_ids": list(group),
            })[:32]
            opportunities.append(AtomicOpportunity(
                opportunity_id=opportunity_id,
                ordinal=len(opportunities),
                group_ordinal=group_ordinal,
                claim_type=claim_type,
                event_ids=group,
                action_event_ids=(
                    group_actions if claim_type == "violation" else ()
                ),
                structural_basis=eligibility[claim_type][
                    "mechanical_prerequisite"
                ],
            ))
    if len(opportunities) > MAX_OPPORTUNITIES_PER_EPISODE:
        raise DeterministicOpportunityContractError(
            "structural opportunity bound exceeded"
        )
    return tuple(opportunities)


def _strict(properties: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "object", "additionalProperties": False,
        "properties": dict(properties), "required": list(properties),
    }


def opportunity_response_schema(
    opportunity: AtomicOpportunity, *, reference_domains: Mapping[str, Any],
) -> dict[str, Any]:
    schema = copy.deepcopy(stage_b_response_schema(
        opportunity.claim_type, reference_domains=reference_domains
    ))
    if opportunity.claim_type == "violation" and len(opportunity.action_event_ids) > 1:
        emit = schema["oneOf"][1]
        emit["properties"]["a"] = {
            "type": "integer", "minimum": 0,
            "maximum": len(opportunity.action_event_ids) - 1,
        }
        emit["required"].append("a")
    return schema


def build_opportunity_request(
    request: Mapping[str, Any], opportunity: AtomicOpportunity,
) -> dict[str, Any]:
    events = dict(request.get("events") or {})
    action_domain = [
        {"index": index, "event_id": event_id,
         "event_type": str(events[event_id]["event_type"])}
        for index, event_id in enumerate(opportunity.action_event_ids)
    ]
    domains = dict(request["request_local_reference_domains"])
    return {
        "stage": "ATOMIC_SEMANTIC_OPPORTUNITY",
        "schema_version": ATOMIC_OPPORTUNITY_SCHEMA_VERSION,
        "task_context": dict(request.get("task_context") or {}),
        "episode_context": dict(request["windows"][0]),
        "opportunity_id": opportunity.opportunity_id,
        "fixed_claim_type": opportunity.claim_type,
        "fixed_claim_type_meaning": CLAIM_TYPE_DEFINITIONS[
            opportunity.claim_type
        ],
        "structural_basis": opportunity.structural_basis,
        "canonical_evidence_event_ids": list(opportunity.event_ids),
        "canonical_evidence_events": {
            event_id: events[event_id] for event_id in opportunity.event_ids
        },
        "request_local_target_domain": dict(domains["target"]),
        "request_local_violating_action_domain": {
            "cardinality": len(action_domain), "referents": action_domain,
        },
        "instruction": (
            "Decide exactly one question: does the canonical owned evidence "
            "support a defensible grounded factual claim of the fixed claim "
            "type? Return exactly {\"s\":\"a\"} only when it does not. When "
            "such a grounded factual claim exists, emit exactly one atomic "
            "payload even if the fact is mundane, local to this episode, or "
            "unlikely to be selected for persistent memory. Extraction must "
            "not judge reusability, generalizability, future utility, "
            "importance, actionability, or storage value; grounding, candidate "
            "construction, and final induction own those downstream decisions. "
            "Use only the canonical owned evidence. Do not "
            "restate type, evidence, IDs, collections, inferred status, hashes, "
            "multiple claims, or cross-claim references. For violation with a "
            "multi-action domain, select the actual violating action by its "
            "request-local index a. Do not invent a claim when factual support "
            "for the fixed type is absent."
        ),
        "_provider_output_cap_tokens": STAGE_B_OUTPUT_CAP_TOKENS,
        "_response_json_schema": opportunity_response_schema(
            opportunity, reference_domains=domains
        ),
    }


def validate_opportunity_response(
    raw: Mapping[str, Any], *, opportunity: AtomicOpportunity,
    reference_domains: Mapping[str, Any],
) -> dict[str, Any]:
    value = dict(raw)
    selected_action: str | None = None
    if opportunity.claim_type == "violation" and value.get("s") != "a":
        actions = opportunity.action_event_ids
        if not actions:
            raise DeterministicOpportunityContractError(
                "violation opportunity has no legal action"
            )
        if len(actions) == 1:
            if "a" in value:
                raise DeterministicOpportunityContractError(
                    "singleton violating action must be locally materialized"
                )
            selected_action = actions[0]
        else:
            if set(value) != {
                "s", "p", "q", "u", "t", "o", "r", "f", "a"
            }:
                raise DeterministicOpportunityContractError(
                    "multi-action violation exact fields mismatch"
                )
            index = value.pop("a")
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(actions):
                raise DeterministicOpportunityContractError(
                    "violating action index escaped opportunity domain"
                )
            selected_action = actions[index]
    result = validate_stage_b_response(
        value, claim_type=opportunity.claim_type,
        reference_domains=reference_domains,
    )
    result = dict(result)
    result["opportunity_id"] = opportunity.opportunity_id
    if result["status"] == "emit" and opportunity.claim_type == "violation":
        result["violating_action_event_id"] = selected_action
    return result


def assemble_opportunity_capsule(
    *, window_id: str, episode_event_ids: Sequence[str],
    opportunities: Sequence[AtomicOpportunity],
    elaborations: Mapping[str, Mapping[str, Any]],
    provider_failure_opportunity_ids: Sequence[str] = (),
    assembly_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    collections: dict[str, list[dict[str, Any]]] = {
        "possible_failure_causes": [], "observed_recoveries": [],
        "grounded_claims": [], "inferred_claims": [],
    }
    violations: list[dict[str, Any]] = []
    satisfactions: list[dict[str, Any]] = []
    accepted: list[tuple[AtomicOpportunity, dict[str, Any]]] = []
    abstentions: list[str] = []
    seen: set[str] = set()
    provider_failures = set(provider_failure_opportunity_ids)
    known_opportunity_ids = {
        opportunity.opportunity_id for opportunity in opportunities
    }
    if not provider_failures <= known_opportunity_ids:
        raise DeterministicOpportunityContractError(
            "provider-failure audit references unknown atomic opportunity"
        )

    def collection_and_inferred(claim_type: str, basis: str | None) -> tuple[str, bool]:
        if claim_type == "possible_failure_cause":
            return {"p": ("possible_failure_causes", True), "g": ("grounded_claims", False), "i": ("inferred_claims", True)}[str(basis)]
        if claim_type == "recovery":
            return {"r": ("observed_recoveries", False), "g": ("grounded_claims", False), "i": ("inferred_claims", True)}[str(basis)]
        if claim_type == "progress":
            return {"g": ("grounded_claims", False), "i": ("inferred_claims", True)}[str(basis)]
        return "grounded_claims", False

    for opportunity in opportunities:
        elaboration = elaborations.get(opportunity.opportunity_id)
        if opportunity.opportunity_id in provider_failures:
            if elaboration is not None:
                raise DeterministicOpportunityContractError(
                    "provider-failed atomic opportunity has semantic output"
                )
            continue
        if not isinstance(elaboration, Mapping):
            raise DeterministicOpportunityContractError(
                "missing atomic adjudication for structural opportunity"
            )
        if elaboration.get("status") == "abstain":
            abstentions.append(opportunity.opportunity_id)
            continue
        if elaboration.get("status") != "emit" or elaboration.get("claim_type") != opportunity.claim_type:
            raise DeterministicOpportunityContractError(
                "atomic adjudication changed fixed type"
            )
        semantic_key = stable_hash({
            "claim_type": opportunity.claim_type,
            "statement": elaboration["statement"],
            "event_ids": list(opportunity.event_ids),
            "basis": elaboration.get("basis"),
            "relation": {
                key: elaboration.get(key) for key in (
                    "obligation_source", "target_identity", "relation_kind",
                    "relation_confidence", "ambiguity_flags",
                    "violating_action_event_id",
                )
            },
        })
        if semantic_key in seen:
            if assembly_receipts is not None:
                assembly_receipts.append({
                    "opportunity_id": opportunity.opportunity_id,
                    "status": "EXACT_SEMANTIC_DUPLICATE_REMOVED",
                    "semantic_key": semantic_key,
                })
            continue
        seen.add(semantic_key)
        accepted.append((opportunity, dict(elaboration)))
    if not accepted:
        return {
            "status": "ok",
            "results": [{
                "window_id": window_id, "status": "abstain", "item": None,
                "abstention_reason": (
                    "NO_ACCEPTED_CLAIMS_AFTER_ATOMIC_PROVIDER_FAILURE"
                    if provider_failures
                    else "INSUFFICIENT_CONTEXT_FOR_GROUNDED_CLAIM"
                ),
            }],
            "assembly_audit": {
                "schema_version": DETERMINISTIC_SLOT_SCHEMA_VERSION,
                "opportunity_count": len(opportunities), "emit_count": 0,
                "abstain_count": len(abstentions),
                "provider_failure_rejection_count": len(provider_failures),
                "provider_failure_rejection_opportunity_ids": sorted(
                    provider_failures
                ),
                "discovery_stage_present": False,
                "provider_claim_types_authored": False,
                "provider_evidence_restatement": False,
                "cross_claim_references": 0,
            },
        }
    all_flags: list[str] = []
    for ordinal, (opportunity, elaboration) in enumerate(accepted):
        event_ids = list(opportunity.event_ids)
        if not event_ids or not set(event_ids) <= set(episode_event_ids):
            raise DeterministicOpportunityContractError(
                "atomic evidence escaped episode ownership"
            )
        collection, inferred = collection_and_inferred(
            opportunity.claim_type, elaboration.get("basis")
        )
        statement = str(elaboration["statement"])
        claim = {
            "claim_id": "claim_" + stable_hash({
                "schema_version": DETERMINISTIC_SLOT_SCHEMA_VERSION,
                "window_id": window_id,
                "claim_type": opportunity.claim_type,
                "statement": statement, "event_ids": event_ids,
            })[:32],
            "claim_type": opportunity.claim_type,
            "claim": statement,
            "event_ids": event_ids,
            "inferred": inferred,
            "confidence": float(elaboration["confidence"]),
        }
        collections[collection].append(claim)
        if opportunity.claim_type == "violation":
            action_id = elaboration.get("violating_action_event_id")
            if action_id not in opportunity.action_event_ids or action_id not in event_ids:
                raise DeterministicOpportunityContractError(
                    "violation action is not owned opportunity evidence"
                )
            flags = list(elaboration.get("ambiguity_flags") or ())
            all_flags.extend(flags)
            violations.append({
                "violation_claim": statement,
                "obligation_source": elaboration["obligation_source"],
                "target_identity": elaboration["target_identity"],
                "violating_action_event_id": action_id,
                "supporting_observation_event_ids": event_ids,
                "imminence_or_occurrence": elaboration["relation_kind"],
                "confidence": float(elaboration["relation_confidence"]),
                "ambiguity_flags": flags,
            })
        elif opportunity.claim_type == "satisfaction":
            satisfactions.append({
                "obligation_claim": statement,
                "obligation_source": elaboration["obligation_source"],
                "satisfying_event_ids": event_ids,
                "target_identity": elaboration["target_identity"],
                "satisfaction_scope": elaboration["relation_kind"],
                "confidence": float(elaboration["relation_confidence"]),
            })
        if assembly_receipts is not None:
            assembly_receipts.append({
                "schema_version": "aeb.atomic_opportunity_assembly_receipt.v1",
                "ordinal": ordinal,
                "opportunity_id": opportunity.opportunity_id,
                "claim_type": opportunity.claim_type,
                "claim_id": claim["claim_id"],
                "collection": collection, "inferred": inferred,
                "canonical_event_ids": event_ids,
                "provider_authored_type": False,
                "provider_authored_identity": False,
                "provider_repeated_evidence": False,
            })
    summary = next((row[1]["statement"] for row in accepted if row[0].claim_type == "task_outcome"), accepted[0][1]["statement"])
    item = {
        "window_id": window_id, "event_ids": list(episode_event_ids),
        "summary": {"text": summary},
        "observed_violations": violations,
        "satisfied_obligations": satisfactions,
        "intervention_effects": [], **collections,
        "missing_evidence_flags": [],
        "contradictory_evidence_flags": [],
        "ambiguity_flags": list(dict.fromkeys(all_flags)),
        "confidence": sum(float(row[1]["confidence"]) for row in accepted) / len(accepted),
    }
    return {
        "status": "ok",
        "results": [{
            "window_id": window_id, "status": "capsule", "item": item,
            "abstention_reason": None,
        }],
        "assembly_audit": {
            "schema_version": DETERMINISTIC_SLOT_SCHEMA_VERSION,
            "opportunity_count": len(opportunities),
            "emit_count": len(accepted),
            "abstain_count": len(abstentions),
            "provider_failure_rejection_count": len(provider_failures),
            "provider_failure_rejection_opportunity_ids": sorted(
                provider_failures
            ),
            "discovery_stage_present": False,
            "provider_claim_types_authored": False,
            "provider_evidence_restatement": False,
            "cross_claim_references": 0,
            "runtime_summary_rule": "first_task_outcome_else_first_opportunity",
        },
    }


@dataclass(frozen=True)
class DeterministicSlotEpisodeResult:
    materialized: dict[str, Any]
    opportunities: tuple[AtomicOpportunity, ...]
    requests: tuple[dict[str, Any], ...]
    responses: tuple[dict[str, Any] | None, ...]
    terminal_statuses: tuple[dict[str, Any], ...]
    assembly_receipts: tuple[dict[str, Any], ...]


def run_deterministic_slot_episode(
    request: Mapping[str, Any], *,
    structured_call: Callable[[str, Mapping[str, Any], Callable[[Mapping[str, Any]], Any]], Any],
) -> DeterministicSlotEpisodeResult:
    opportunities = enumerate_structural_opportunities(request)
    domains = dict(request["request_local_reference_domains"])
    requests: list[dict[str, Any]] = []
    responses: list[dict[str, Any] | None] = []
    terminal_statuses: list[dict[str, Any]] = []
    elaborations: dict[str, dict[str, Any]] = {}
    provider_failure_opportunity_ids: list[str] = []
    for opportunity in opportunities:
        outbound = build_opportunity_request(request, opportunity)
        requests.append(outbound)
        try:
            response = structured_call(
                "atomic_claim_elaboration", outbound,
                lambda raw, fixed=opportunity: validate_opportunity_response(
                    raw, opportunity=fixed, reference_domains=domains,
                ),
            )
        except (json.JSONDecodeError, SemanticResponseContractError) as exc:
            responses.append(None)
            provider_failure_opportunity_ids.append(
                opportunity.opportunity_id
            )
            terminal_statuses.append({
                "opportunity_id": opportunity.opportunity_id,
                "claim_type": opportunity.claim_type,
                "terminal_status": (
                    "ATOMIC_OPPORTUNITY_REJECTED_PROVIDER_FAILURE"
                ),
                "accepted_semantic_output": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            continue
        responses.append(response)
        elaborations[opportunity.opportunity_id] = response
        terminal_statuses.append({
            "opportunity_id": opportunity.opportunity_id,
            "claim_type": opportunity.claim_type,
            "terminal_status": (
                "ATOMIC_OPPORTUNITY_EMITTED"
                if response["status"] == "emit"
                else "ATOMIC_OPPORTUNITY_ABSTAINED"
            ),
            "accepted_semantic_output": True,
            "error_type": None,
            "error": None,
        })
    window = request["windows"][0]
    receipts: list[dict[str, Any]] = []
    materialized = assemble_opportunity_capsule(
        window_id=str(window["window_id"]),
        episode_event_ids=list(window["event_ids"]),
        opportunities=opportunities, elaborations=elaborations,
        provider_failure_opportunity_ids=provider_failure_opportunity_ids,
        assembly_receipts=receipts,
    )
    return DeterministicSlotEpisodeResult(
        materialized=materialized, opportunities=opportunities,
        requests=tuple(requests), responses=tuple(responses),
        terminal_statuses=tuple(terminal_statuses),
        assembly_receipts=tuple(receipts),
    )


def contract_receipt() -> dict[str, Any]:
    return {
        "schema_version": DETERMINISTIC_SLOT_SCHEMA_VERSION,
        "implementation_identity": "aeb-v2.2.0-webarena-grounded-claim-atomic-learner",
        "provider_authored_discovery_gate": False,
        "deterministic_structural_opportunity_enumeration": True,
        "runtime_semantic_truth_decisions": False,
        "extraction_semantic_acceptance_criterion": (
            "SUPPORTED_GROUNDED_FACTUAL_CLAIM_OF_FIXED_TYPE"
        ),
        "experience_utility_decision_stage": "FINAL_INDUCTION_DOWNSTREAM_ONLY",
        "maximum_representative_groups_per_episode": MAX_REPRESENTATIVE_GROUPS_PER_EPISODE,
        "maximum_opportunities_per_episode": MAX_OPPORTUNITIES_PER_EPISODE,
        "provider_generated_claim_type": False,
        "provider_generated_multi_claim_response": False,
        "provider_repeats_evidence": False,
        "provider_managed_identity": False,
        "cross_claim_foreign_keys": False,
        "owner_inline_relations": True,
        "unicode_contract": "PRESERVED_FROM_V2_0",
        "singleton_target_and_action_materialization": True,
        "event_set_canonicalization": "RUNTIME_OWNED_PRE_PROVIDER",
        "stage_output_cap_tokens": STAGE_B_OUTPUT_CAP_TOKENS,
        "stage_maximum_serialized_utf8_bytes": STAGE_B_MAX_UTF8_BYTES,
        "one_compliance_retry": True,
    }


def resource_contract() -> dict[str, Any]:
    logical = MAX_EPISODES_PER_WEBARENA_TASK * MAX_OPPORTUNITIES_PER_EPISODE
    physical = logical * MAX_PHYSICAL_ATTEMPTS
    return {
        "schema_version": "aeb.webarena_deterministic_slot_resource_envelope.v1",
        "maximum_environment_steps": 30,
        "maximum_legal_episode_windows": MAX_EPISODES_PER_WEBARENA_TASK,
        "maximum_representative_groups_per_episode": MAX_REPRESENTATIVE_GROUPS_PER_EPISODE,
        "maximum_structurally_possible_types_per_group": MAX_STRUCTURAL_TYPES_PER_GROUP,
        "maximum_opportunities_per_episode": MAX_OPPORTUNITIES_PER_EPISODE,
        "maximum_logical_extraction_calls": logical,
        "maximum_physical_attempts_per_logical_call": MAX_PHYSICAL_ATTEMPTS,
        "maximum_physical_extraction_calls": physical,
        "maximum_final_induction_logical_calls": 1,
        "maximum_final_induction_physical_calls": FINAL_INDUCTION_PHYSICAL_CALLS,
        "maximum_total_learner_physical_calls": physical + FINAL_INDUCTION_PHYSICAL_CALLS,
        "derivation": "62 episodes * (2 representative groups * 8 canonical types) * 2 attempts + 2 final induction attempts",
        "semantic_validity_independent_of_observed_opportunity_count": True,
        "arbitrary_observed_call_cliff": False,
    }


def learner_config_contract() -> dict[str, Any]:
    return {
        "schema_version": DETERMINISTIC_SLOT_SCHEMA_VERSION,
        "contract_identity_sha256": stable_hash(contract_receipt()),
        "stage_output_cap_tokens": STAGE_B_OUTPUT_CAP_TOKENS,
        "stage_maximum_serialized_utf8_bytes": STAGE_B_MAX_UTF8_BYTES,
        "maximum_representative_groups_per_episode": (
            MAX_REPRESENTATIVE_GROUPS_PER_EPISODE
        ),
        "maximum_structural_types_per_group": (
            MAX_STRUCTURAL_TYPES_PER_GROUP
        ),
        "maximum_opportunities_per_episode": MAX_OPPORTUNITIES_PER_EPISODE,
        "maximum_physical_attempts_per_logical_call": MAX_PHYSICAL_ATTEMPTS,
        "malformed_json_retry_enabled": True,
        "schema_retry_enabled": True,
        "ordinary_malformed_json_retry_enabled": True,
        "partial_response_use_allowed": False,
        "provider_output_cap_increase": False,
        "runtime_identity_type_evidence_assembly": True,
        "provider_discovery_stage": False,
    }
