"""Two-stage atomic provider boundary for AEB v2.0.0.

Stage A selects fixed claim-type slots and their owned evidence.  Stage B
elaborates exactly one already-typed slot without restating type or evidence.
The runtime alone assigns identity, collection ownership, evidence linkage,
ordering, deduplication, hashing, and the rich Evidence Capsule projection.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Callable, Mapping, Sequence

from aeb.core.schemas import stable_hash
from aeb.learner.claim_types import CLAIM_TYPE_DEFINITIONS
from .compact_capsule_output import (
    OBLIGATION_SOURCE_CODES,
    OCCURRENCE_CODES,
    SATISFACTION_SCOPE_CODES,
    UNICODE_TEXT_PATTERN,
    canonical_unicode_semantic_text,
)
from .envelope import SemanticResponseContractError


ATOMIC_STAGED_SCHEMA_VERSION = "aeb.atomic_staged_capsule.v1"
STAGE_A_SCHEMA_VERSION = "aeb.atomic_stage_a_discovery.v1"
STAGE_B_SCHEMA_VERSION = "aeb.atomic_stage_b_elaboration.v1"
STAGE_A_PROMPT_VERSION = "aeb-v2.0.0-stage-a-fixed-slot-discovery-v1"
STAGE_B_PROMPT_VERSION = "aeb-v2.0.0-stage-b-atomic-elaboration-v1"

CLAIM_SLOTS: tuple[tuple[str, str], ...] = (
    ("e", "event_observed"),
    ("o", "task_outcome"),
    ("v", "violation"),
    ("s", "satisfaction"),
    ("i", "intervention_effect"),
    ("c", "possible_failure_cause"),
    ("r", "recovery"),
    ("p", "progress"),
)
SLOT_TO_TYPE = dict(CLAIM_SLOTS)
TYPE_TO_SLOT = {claim_type: slot for slot, claim_type in CLAIM_SLOTS}

# Aggregate transport limits, not field-local semantic cliffs.  At the frozen
# conservative 2 UTF-8 bytes/token rule, each cap retains a 100-token margin.
CONSERVATIVE_UTF8_BYTES_PER_TOKEN = 2
OUTPUT_MARGIN_TOKENS = 100
STAGE_A_OUTPUT_CAP_TOKENS = 3_700
STAGE_A_MAX_UTF8_BYTES = (
    STAGE_A_OUTPUT_CAP_TOKENS - OUTPUT_MARGIN_TOKENS
) * CONSERVATIVE_UTF8_BYTES_PER_TOKEN
STAGE_B_OUTPUT_CAP_TOKENS = 1_200
STAGE_B_MAX_UTF8_BYTES = (
    STAGE_B_OUTPUT_CAP_TOKENS - OUTPUT_MARGIN_TOKENS
) * CONSERVATIVE_UTF8_BYTES_PER_TOKEN
FINAL_INDUCTION_OUTPUT_CAP_TOKENS = 5_000
FINAL_INDUCTION_MAX_UTF8_BYTES = 9_800
MAX_EPISODES_PER_WEBARENA_TASK = 62
MAX_ATOMIC_SLOTS_PER_EPISODE = len(CLAIM_SLOTS)
MAX_PHYSICAL_ATTEMPTS = 2


class AtomicStagedContractError(SemanticResponseContractError):
    """Exact, audit-friendly rejection at the atomic learner boundary."""

    failure_family = "ATOMIC_STAGED_LEARNER_CONTRACT_VIOLATION"

    def __init__(
        self, *, stage: str, field_path: str, failure_kind: str,
        allowed_contract: Any, observed_value: Any = None,
        observed_size: int | None = None,
    ) -> None:
        self.stage = stage
        self.field_path = field_path
        self.failure_kind = failure_kind
        self.allowed_contract = allowed_contract
        self.observed_value = observed_value
        self.observed_size = observed_size
        super().__init__(
            f"{stage}:{field_path}: {failure_kind}; "
            f"allowed={allowed_contract!r}; observed={observed_value!r}; "
            f"size={observed_size!r}"
        )

    def audit_fields(self, *, physical_attempt: int | None = None) -> dict[str, Any]:
        return {
            "failure_family": self.failure_family,
            "stage": self.stage,
            "field_path": self.field_path,
            "failure_kind": self.failure_kind,
            "allowed_contract": self.allowed_contract,
            "observed_value": self.observed_value,
            "observed_size": self.observed_size,
            "physical_attempt": physical_attempt,
        }


def _fail(
    stage: str, path: str, kind: str, allowed: Any,
    observed: Any = None, size: int | None = None,
) -> None:
    raise AtomicStagedContractError(
        stage=stage, field_path=path, failure_kind=kind,
        allowed_contract=allowed, observed_value=observed,
        observed_size=size,
    )


def _strict(properties: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(properties),
        "properties": dict(properties),
    }


def _index(maximum: int) -> dict[str, Any]:
    return {"type": "integer", "minimum": 0, "maximum": maximum}


def _text_schema() -> dict[str, Any]:
    return {"type": "string", "minLength": 1, "pattern": UNICODE_TEXT_PATTERN}


def _serialized_bytes(raw: Any, *, stage: str, maximum: int) -> int:
    try:
        encoded = json.dumps(
            raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8", errors="strict")
    except (TypeError, ValueError, UnicodeEncodeError):
        _fail(stage, "$", "INVALID_UTF8_OR_SERIALIZATION", "strict UTF-8 JSON")
    if len(encoded) > maximum:
        _fail(
            stage, "$", "SERIALIZED_RESPONSE_TOO_LARGE",
            {"maximum_utf8_bytes": maximum}, size=len(encoded),
        )
    return len(encoded)


def _exact(raw: Any, *, stage: str, path: str, fields: set[str]) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != fields:
        _fail(
            stage, path, "EXACT_FIELDS_MISMATCH",
            {"exact_fields": sorted(fields)},
            sorted(raw) if isinstance(raw, Mapping) else type(raw).__name__,
        )
    return raw


def _confidence(raw: Any, *, stage: str, path: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int) or not 0 <= raw <= 100:
        _fail(stage, path, "NUMERIC_RANGE_OR_TYPE_VIOLATION", "integer 0..100", raw)
    return raw / 100.0


def _text(raw: Any, *, stage: str, path: str) -> str:
    if not isinstance(raw, str) or not raw:
        _fail(stage, path, "TYPE_OR_EMPTY_SEMANTIC_TEXT", "non-empty Unicode string", raw)
    try:
        return canonical_unicode_semantic_text(raw)
    except SemanticResponseContractError as exc:
        _fail(stage, path, "INVALID_UNICODE_OR_CONTROL_TEXT", str(exc), raw)


def _domain_parts(
    reference_domains: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if reference_domains.get("schema_version") != "aeb.request_local_reference_domains.v3":
        _fail(
            "runtime", "$local.reference_domains", "REFERENCE_DOMAIN_VIOLATION",
            "aeb.request_local_reference_domains.v3",
            reference_domains.get("schema_version"),
        )
    events = list(reference_domains["event_evidence"]["referents"])
    actions = list(reference_domains["violating_action"]["referents"])
    targets = list(reference_domains["target"]["referents"])
    if any(item.get("index") != index for index, item in enumerate(events)):
        _fail("runtime", "$local.events", "REFERENCE_DOMAIN_VIOLATION", "dense ordered indexes")
    if any(item.get("index") != index for index, item in enumerate(actions)):
        _fail("runtime", "$local.actions", "REFERENCE_DOMAIN_VIOLATION", "dense ordered indexes")
    if any(item.get("index") != index for index, item in enumerate(targets)):
        _fail("runtime", "$local.targets", "REFERENCE_DOMAIN_VIOLATION", "dense ordered indexes")
    event_ids = [str(item.get("event_id")) for item in events]
    action_ids = [str(item.get("event_id")) for item in actions]
    if (
        len(event_ids) != len(set(event_ids))
        or len(action_ids) != len(set(action_ids))
        or not set(action_ids) <= set(event_ids)
        or int(reference_domains["event_evidence"].get("cardinality", -1)) != len(events)
        or int(reference_domains["violating_action"].get("cardinality", -1)) != len(actions)
        or int(reference_domains["target"].get("cardinality", -1)) != len(targets)
    ):
        _fail(
            "runtime", "$local.reference_domains", "REFERENCE_DOMAIN_VIOLATION",
            "unique actions owned by the event domain and exact cardinalities",
        )
    return events, actions, targets


def structural_eligibility_matrix(
    reference_domains: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    events, actions, _ = _domain_parts(reference_domains)
    return {
        claim_type: {
            "stage_a_slot": slot,
            "eligible": bool(events) and not (
                claim_type == "violation" and not actions
            ),
            "mechanical_rule": (
                "owned_event_domain_nonempty AND legal_violating_action_domain_nonempty"
                if claim_type == "violation" else
                "owned_event_domain_nonempty"
            ),
            "semantic_heuristics_used": False,
        }
        for slot, claim_type in CLAIM_SLOTS
    }


def stage_a_response_schema(reference_domains: Mapping[str, Any]) -> dict[str, Any]:
    events, actions, _ = _domain_parts(reference_domains)
    eligibility = structural_eligibility_matrix(reference_domains)
    properties: dict[str, Any] = {}
    for slot, claim_type in CLAIM_SLOTS:
        if not eligibility[claim_type]["eligible"]:
            properties[slot] = {"type": "null"}
            continue
        selection_fields: dict[str, Any] = {}
        if len(events) != 1:
            selection_fields["e"] = {
                "type": "array", "minItems": 1,
                "items": _index(len(events) - 1),
            }
        if claim_type == "violation" and len(actions) != 1:
            selection_fields["a"] = _index(len(actions) - 1)
        properties[slot] = {
            "oneOf": [{"type": "null"}, _strict(selection_fields)]
        }
    return _strict(properties)


def build_stage_a_request(legacy_request: Mapping[str, Any]) -> dict[str, Any]:
    windows = legacy_request.get("windows")
    if not isinstance(windows, list) or len(windows) != 1:
        raise ValueError("Stage A requires exactly one deterministic episode window")
    domains = dict(legacy_request["request_local_reference_domains"])
    eligibility = structural_eligibility_matrix(domains)
    return {
        "stage": "A_EPISODE_SEMANTIC_DISCOVERY",
        "schema_version": STAGE_A_SCHEMA_VERSION,
        "task_context": dict(legacy_request.get("task_context") or {}),
        "episode": dict(windows[0]),
        "events": dict(legacy_request.get("events") or {}),
        "request_local_reference_domains": domains,
        "fixed_claim_slots": {
            slot: {
                "claim_type": claim_type,
                "meaning": CLAIM_TYPE_DEFINITIONS[claim_type],
                "structurally_eligible": eligibility[claim_type]["eligible"],
            }
            for slot, claim_type in CLAIM_SLOTS
        },
        "instruction": (
            "For each fixed slot, return null when that semantic claim type is not "
            "supported. Otherwise select its non-empty semantic evidence SET from "
            "the explicit owned event indexes. Do not write claim text, claim type, "
            "identity, prose, ranges, hashes, ordering, or cross-claim references. "
            "For the violation slot only, select the violating-action referent when "
            "the action domain is non-singleton; it must belong to that slot's "
            "selected evidence. Return all eight fixed keys and no extras."
        ),
        "_provider_output_cap_tokens": STAGE_A_OUTPUT_CAP_TOKENS,
        "_response_json_schema": stage_a_response_schema(domains),
    }


def validate_stage_a_response(
    raw: Mapping[str, Any], *, reference_domains: Mapping[str, Any],
    canonicalization_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    stage = "stage_a"
    _serialized_bytes(raw, stage=stage, maximum=STAGE_A_MAX_UTF8_BYTES)
    value = _exact(raw, stage=stage, path="$", fields=set(SLOT_TO_TYPE))
    events, actions, _ = _domain_parts(reference_domains)
    eligibility = structural_eligibility_matrix(reference_domains)
    output: dict[str, Any] = {}
    for slot, claim_type in CLAIM_SLOTS:
        selected = value[slot]
        path = f"$.{slot}"
        if not eligibility[claim_type]["eligible"]:
            if selected is not None:
                _fail(stage, path, "STRUCTURALLY_INELIGIBLE_SLOT_NON_NULL", "null", selected)
            output[slot] = None
            continue
        fields: set[str] = set()
        if len(events) != 1:
            fields.add("e")
        if claim_type == "violation" and len(actions) != 1:
            fields.add("a")
        if selected is None:
            output[slot] = None
            continue
        selected = _exact(selected, stage=stage, path=path, fields=fields)
        if len(events) == 1:
            indexes = [0]
            events_note = ["SINGLETON_REFERENCE_LOCALLY_MATERIALIZED"]
        else:
            refs = selected["e"]
            if not isinstance(refs, list) or not refs:
                _fail(stage, f"{path}.e", "SEMANTIC_EVIDENCE_REFERENCE_MISSING", "non-empty index array", refs)
            if any(isinstance(item, bool) or not isinstance(item, int) or not 0 <= item < len(events) for item in refs):
                _fail(stage, f"{path}.e", "EVENT_REFERENCE_OUT_OF_RANGE", f"integer 0..{len(events)-1}", refs)
            indexes = sorted(set(refs))
            events_note = []
            if len(indexes) != len(refs):
                events_note.append("DUPLICATE_SET_MEMBERS_REMOVED")
            if indexes != list(dict.fromkeys(refs)):
                events_note.append("REFERENCE_ORDER_CANONICALIZED")
        event_ids = [str(events[index]["event_id"]) for index in indexes]
        action_event_id = None
        if claim_type == "violation":
            if len(actions) == 1:
                action_index = 0
            else:
                action_index = selected["a"]
                if isinstance(action_index, bool) or not isinstance(action_index, int) or not 0 <= action_index < len(actions):
                    _fail(stage, f"{path}.a", "EVENT_REFERENCE_OUT_OF_RANGE", f"integer 0..{len(actions)-1}", action_index)
            action_event_id = str(actions[action_index]["event_id"])
            if action_event_id not in event_ids:
                event_order = {
                    str(item["event_id"]): index for index, item in enumerate(events)
                }
                event_ids = sorted(
                    [*event_ids, action_event_id], key=event_order.__getitem__
                )
                events_note.append(
                    "SELECTED_ACTION_UNIONED_INTO_CLAIM_EVIDENCE"
                )
        if canonicalization_receipts is not None:
            canonicalization_receipts.append({
                "schema_version": "aeb.atomic_stage_a_reference_receipt.v1",
                "slot": slot,
                "claim_type": claim_type,
                "raw_event_indexes": None if len(events) == 1 else list(selected["e"]),
                "canonical_event_indexes": indexes,
                "canonical_event_ids": event_ids,
                "canonicalization_events": events_note,
                "provider_authored_ranges": False,
                "semantic_membership_preserved": True,
            })
        output[slot] = {
            "claim_type": claim_type,
            "event_ids": event_ids,
            "violating_action_event_id": action_event_id,
        }
    return output


def _target_schema(target_count: int) -> dict[str, Any]:
    if target_count == 0:
        return {"type": "null"}
    if target_count == 1:
        return {"type": "boolean"}
    return {"anyOf": [_index(target_count - 1), {"type": "null"}]}


def stage_b_response_schema(
    claim_type: str, *, reference_domains: Mapping[str, Any],
) -> dict[str, Any]:
    if claim_type not in TYPE_TO_SLOT:
        raise ValueError(f"unknown fixed claim type: {claim_type}")
    _, _, targets = _domain_parts(reference_domains)
    emit: dict[str, Any] = {
        "s": {"type": "string", "const": "e"},
        "p": _text_schema(),
        "q": _index(100),
    }
    if claim_type == "violation":
        emit.update({
            "u": {"type": "string", "enum": list(OBLIGATION_SOURCE_CODES)},
            "t": _target_schema(len(targets)),
            "o": {"type": "string", "enum": list(OCCURRENCE_CODES)},
            "r": _index(100),
            "f": {"type": "array", "items": _text_schema()},
        })
    elif claim_type == "satisfaction":
        emit.update({
            "u": {"type": "string", "enum": list(OBLIGATION_SOURCE_CODES)},
            "t": _target_schema(len(targets)),
            "o": {"type": "string", "enum": list(SATISFACTION_SCOPE_CODES)},
            "r": _index(100),
        })
    elif claim_type == "possible_failure_cause":
        emit["b"] = {"type": "string", "enum": ["p", "g", "i"]}
    elif claim_type == "recovery":
        emit["b"] = {"type": "string", "enum": ["r", "g", "i"]}
    elif claim_type == "progress":
        emit["b"] = {"type": "string", "enum": ["g", "i"]}
    return {"oneOf": [_strict({"s": {"type": "string", "const": "a"}}), _strict(emit)]}


def build_stage_b_request(
    legacy_request: Mapping[str, Any], *, discovery: Mapping[str, Any],
) -> dict[str, Any]:
    claim_type = str(discovery["claim_type"])
    domains = dict(legacy_request["request_local_reference_domains"])
    events = dict(legacy_request.get("events") or {})
    selected_ids = list(discovery["event_ids"])
    selected = {event_id: events[event_id] for event_id in selected_ids}
    return {
        "stage": "B_ATOMIC_CLAIM_ELABORATION",
        "schema_version": STAGE_B_SCHEMA_VERSION,
        "fixed_claim_type": claim_type,
        "fixed_claim_type_meaning": CLAIM_TYPE_DEFINITIONS[claim_type],
        "canonical_evidence_event_ids": selected_ids,
        "canonical_evidence_events": selected,
        "episode_context": dict(legacy_request["windows"][0]),
        "request_local_target_domain": dict(domains["target"]),
        "fixed_violating_action_event_id": discovery.get("violating_action_event_id"),
        "instruction": (
            "Return either exactly {\"s\":\"a\"} to abstain or one atomic "
            "payload matching the emit branch. The claim type and canonical evidence "
            "are immutable runtime-owned context: do not restate type, event IDs, "
            "claim IDs, collection names, inferred booleans, hashes, arrays of claims, "
            "or cross-claim references. Decide only whether the owned evidence "
            "supports a grounded factual statement of the fixed type. Emit that "
            "statement when supported; abstain only when unsupported. Do not "
            "judge reusability, generalizability, future utility, importance, "
            "actionability, or storage value during extraction."
        ),
        "_provider_output_cap_tokens": STAGE_B_OUTPUT_CAP_TOKENS,
        "_response_json_schema": stage_b_response_schema(
            claim_type, reference_domains=domains
        ),
    }


def _target_value(raw: Any, targets: Sequence[Mapping[str, Any]], *, path: str) -> str | None:
    if not targets:
        if raw is not None:
            _fail("stage_b", path, "TARGET_REFERENCE_DOMAIN_VIOLATION", "null", raw)
        return None
    if len(targets) == 1:
        if not isinstance(raw, bool):
            _fail("stage_b", path, "TARGET_REFERENCE_DOMAIN_VIOLATION", "boolean", raw)
        return str(targets[0]["target_identity"]) if raw else None
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or not 0 <= raw < len(targets):
        _fail("stage_b", path, "TARGET_REFERENCE_OUT_OF_RANGE", f"null or integer 0..{len(targets)-1}", raw)
    return str(targets[raw]["target_identity"])


def validate_stage_b_response(
    raw: Mapping[str, Any], *, claim_type: str,
    reference_domains: Mapping[str, Any],
) -> dict[str, Any]:
    stage = "stage_b"
    _serialized_bytes(raw, stage=stage, maximum=STAGE_B_MAX_UTF8_BYTES)
    if not isinstance(raw, Mapping):
        _fail(stage, "$", "TYPE_MISMATCH", "JSON object", type(raw).__name__)
    if raw.get("s") == "a":
        _exact(raw, stage=stage, path="$", fields={"s"})
        return {"status": "abstain", "claim_type": claim_type}
    fields = {"s", "p", "q"}
    if claim_type == "violation":
        fields |= {"u", "t", "o", "r", "f"}
    elif claim_type == "satisfaction":
        fields |= {"u", "t", "o", "r"}
    elif claim_type in {"possible_failure_cause", "recovery", "progress"}:
        fields.add("b")
    value = _exact(raw, stage=stage, path="$", fields=fields)
    if value["s"] != "e":
        _fail(stage, "$.s", "UNKNOWN_STATUS", "e or a", value["s"])
    output = {
        "status": "emit",
        "claim_type": claim_type,
        "statement": _text(value["p"], stage=stage, path="$.p"),
        "confidence": _confidence(value["q"], stage=stage, path="$.q"),
    }
    _, _, targets = _domain_parts(reference_domains)
    if claim_type in {"possible_failure_cause", "recovery", "progress"}:
        allowed = {
            "possible_failure_cause": {"p", "g", "i"},
            "recovery": {"r", "g", "i"},
            "progress": {"g", "i"},
        }[claim_type]
        if value["b"] not in allowed:
            _fail(stage, "$.b", "SEMANTIC_BASIS_CODE_VIOLATION", sorted(allowed), value["b"])
        output["basis"] = value["b"]
    if claim_type in {"violation", "satisfaction"}:
        if value["u"] not in OBLIGATION_SOURCE_CODES:
            _fail(stage, "$.u", "UNKNOWN_CONTROLLED_CODE", list(OBLIGATION_SOURCE_CODES), value["u"])
        scope_codes = OCCURRENCE_CODES if claim_type == "violation" else SATISFACTION_SCOPE_CODES
        if value["o"] not in scope_codes:
            _fail(stage, "$.o", "UNKNOWN_CONTROLLED_CODE", list(scope_codes), value["o"])
        output.update({
            "obligation_source": OBLIGATION_SOURCE_CODES[value["u"]],
            "target_identity": _target_value(value["t"], targets, path="$.t"),
            "relation_kind": scope_codes[value["o"]],
            "relation_confidence": _confidence(value["r"], stage=stage, path="$.r"),
        })
    if claim_type == "violation":
        if not isinstance(value["f"], list):
            _fail(stage, "$.f", "TYPE_MISMATCH", "array of Unicode strings", value["f"])
        output["ambiguity_flags"] = [
            _text(item, stage=stage, path=f"$.f[{index}]")
            for index, item in enumerate(value["f"])
        ]
        if len(set(output["ambiguity_flags"])) != len(output["ambiguity_flags"]):
            _fail(stage, "$.f", "DUPLICATE_SEMANTIC_RESTATEMENT", "unique exact strings", value["f"])
    return output


def _collection_and_inferred(claim_type: str, basis: str | None) -> tuple[str, bool]:
    if claim_type == "possible_failure_cause":
        return {
            "p": ("possible_failure_causes", True),
            "g": ("grounded_claims", False),
            "i": ("inferred_claims", True),
        }[str(basis)]
    if claim_type == "recovery":
        return {
            "r": ("observed_recoveries", False),
            "g": ("grounded_claims", False),
            "i": ("inferred_claims", True),
        }[str(basis)]
    if claim_type == "progress":
        return {
            "g": ("grounded_claims", False),
            "i": ("inferred_claims", True),
        }[str(basis)]
    return "grounded_claims", False


def assemble_atomic_capsule(
    *, window_id: str, episode_event_ids: Sequence[str],
    discoveries: Mapping[str, Mapping[str, Any] | None],
    elaborations: Mapping[str, Mapping[str, Any]],
    assembly_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically assemble provider semantic decisions into one capsule."""
    collections: dict[str, list[dict[str, Any]]] = {
        "possible_failure_causes": [], "observed_recoveries": [],
        "grounded_claims": [], "inferred_claims": [],
    }
    violations: list[dict[str, Any]] = []
    satisfactions: list[dict[str, Any]] = []
    accepted: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    abstentions: list[str] = []
    for slot, claim_type in CLAIM_SLOTS:
        discovery = discoveries.get(slot)
        if discovery is None:
            continue
        elaboration = elaborations.get(slot)
        if not isinstance(elaboration, Mapping):
            raise ValueError(f"missing Stage-B adjudication for discovered slot: {slot}")
        if elaboration.get("status") == "abstain":
            abstentions.append(slot)
            continue
        if elaboration.get("status") != "emit" or elaboration.get("claim_type") != claim_type:
            raise ValueError(f"invalid fixed-type Stage-B result: {slot}")
        accepted.append((slot, dict(discovery), dict(elaboration)))
    if not accepted:
        return {
            "status": "ok",
            "results": [{
                "window_id": window_id, "status": "abstain", "item": None,
                "abstention_reason": "INSUFFICIENT_CONTEXT_FOR_GROUNDED_CLAIM",
            }],
            "assembly_audit": {
                "discovery_to_elaboration_abstentions": abstentions,
                "provider_claim_types_authored": False,
                "provider_evidence_restatement_in_stage_b": False,
            },
        }

    all_flags: list[str] = []
    for ordinal, (slot, discovery, elaboration) in enumerate(accepted):
        claim_type = SLOT_TO_TYPE[slot]
        event_ids = list(discovery["event_ids"])
        if not event_ids or not set(event_ids) <= set(episode_event_ids):
            raise ValueError("atomic claim evidence escaped the episode")
        collection, inferred = _collection_and_inferred(
            claim_type, elaboration.get("basis")
        )
        statement = str(elaboration["statement"])
        claim = {
            "claim_id": "claim_" + stable_hash({
                "schema_version": ATOMIC_STAGED_SCHEMA_VERSION,
                "window_id": window_id,
                "slot": slot,
                "claim_type": claim_type,
                "statement": statement,
                "event_ids": event_ids,
            })[:32],
            "claim_type": claim_type,
            "claim": statement,
            "event_ids": event_ids,
            "inferred": inferred,
            "confidence": float(elaboration["confidence"]),
        }
        collections[collection].append(claim)
        if claim_type == "violation":
            flags = list(elaboration.get("ambiguity_flags") or ())
            all_flags.extend(flags)
            action_id = discovery.get("violating_action_event_id")
            if not action_id:
                raise ValueError("violation assembly requires Stage-A action selection")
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
        elif claim_type == "satisfaction":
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
                "schema_version": "aeb.atomic_claim_assembly_receipt.v1",
                "ordinal": ordinal,
                "slot": slot,
                "claim_type": claim_type,
                "claim_id": claim["claim_id"],
                "collection": collection,
                "inferred": inferred,
                "canonical_event_ids": event_ids,
                "provider_authored_type": False,
                "provider_authored_identity": False,
                "provider_repeated_evidence": False,
            })
    statements = [item[2]["statement"] for item in accepted]
    summary_statement = next(
        (item[2]["statement"] for item in accepted if item[0] == "o"),
        statements[0],
    )
    item = {
        "window_id": window_id,
        "event_ids": list(episode_event_ids),
        "summary": {"text": summary_statement},
        "observed_violations": violations,
        "satisfied_obligations": satisfactions,
        "intervention_effects": [],
        **collections,
        "missing_evidence_flags": [],
        "contradictory_evidence_flags": [],
        "ambiguity_flags": list(dict.fromkeys(all_flags)),
        "confidence": sum(float(item[2]["confidence"]) for item in accepted) / len(accepted),
    }
    return {
        "status": "ok",
        "results": [{
            "window_id": window_id, "status": "capsule", "item": item,
            "abstention_reason": None,
        }],
        "assembly_audit": {
            "schema_version": ATOMIC_STAGED_SCHEMA_VERSION,
            "claim_count": len(accepted),
            "fixed_slot_order": [slot for slot, _, _ in accepted],
            "discovery_to_elaboration_abstentions": abstentions,
            "provider_claim_types_authored": False,
            "provider_evidence_restatement_in_stage_b": False,
            "cross_claim_references": 0,
            "runtime_summary_rule": "task_outcome_statement_else_first_fixed_slot_statement",
        },
    }


@dataclass(frozen=True)
class AtomicEpisodeResult:
    materialized: dict[str, Any]
    stage_a_request: dict[str, Any]
    stage_a_response: dict[str, Any]
    stage_b_requests: tuple[dict[str, Any], ...]
    stage_b_responses: tuple[dict[str, Any], ...]
    reference_receipts: tuple[dict[str, Any], ...]
    assembly_receipts: tuple[dict[str, Any], ...]


def run_atomic_staged_episode(
    legacy_request: Mapping[str, Any], *,
    structured_call: Callable[[str, Mapping[str, Any], Callable[[Mapping[str, Any]], Any]], Any],
) -> AtomicEpisodeResult:
    """Execute the actual Stage-A→Stage-B→assembly transaction."""
    stage_a_request = build_stage_a_request(legacy_request)
    domains = dict(legacy_request["request_local_reference_domains"])
    reference_receipts: list[dict[str, Any]] = []
    discoveries = structured_call(
        "episode_semantic_discovery", stage_a_request,
        lambda raw: validate_stage_a_response(
            raw, reference_domains=domains,
            canonicalization_receipts=reference_receipts,
        ),
    )
    stage_b_requests: list[dict[str, Any]] = []
    stage_b_responses: list[dict[str, Any]] = []
    elaborations: dict[str, dict[str, Any]] = {}
    for slot, claim_type in CLAIM_SLOTS:
        discovery = discoveries[slot]
        if discovery is None:
            continue
        request = build_stage_b_request(legacy_request, discovery=discovery)
        response = structured_call(
            "atomic_claim_elaboration", request,
            lambda raw, fixed=claim_type: validate_stage_b_response(
                raw, claim_type=fixed, reference_domains=domains,
            ),
        )
        stage_b_requests.append(request)
        stage_b_responses.append(response)
        elaborations[slot] = response
    window = legacy_request["windows"][0]
    assembly_receipts: list[dict[str, Any]] = []
    materialized = assemble_atomic_capsule(
        window_id=str(window["window_id"]),
        episode_event_ids=list(window["event_ids"]),
        discoveries=discoveries,
        elaborations=elaborations,
        assembly_receipts=assembly_receipts,
    )
    return AtomicEpisodeResult(
        materialized=materialized,
        stage_a_request=stage_a_request,
        stage_a_response=discoveries,
        stage_b_requests=tuple(stage_b_requests),
        stage_b_responses=tuple(stage_b_responses),
        reference_receipts=tuple(reference_receipts),
        assembly_receipts=tuple(assembly_receipts),
    )


def response_size_contract() -> dict[str, Any]:
    maximum_event_indexes = list(range(180))
    worst_stage_a = {
        slot: (
            {"e": maximum_event_indexes, **({"a": 179} if claim_type == "violation" else {})}
        ) for slot, claim_type in CLAIM_SLOTS
    }
    stage_a_structural_bytes = len(json.dumps(
        worst_stage_a, separators=(",", ":"), sort_keys=True
    ).encode("utf-8"))
    return {
        "schema_version": "aeb.v2_0_0.atomic_response_size_contract.v1",
        "conservative_utf8_bytes_per_token": CONSERVATIVE_UTF8_BYTES_PER_TOKEN,
        "stage_a": {
            "maximum_serialized_utf8_bytes": STAGE_A_MAX_UTF8_BYTES,
            "conservative_output_tokens": STAGE_A_MAX_UTF8_BYTES // 2,
            "configured_output_cap_tokens": STAGE_A_OUTPUT_CAP_TOKENS,
            "headroom_tokens": OUTPUT_MARGIN_TOKENS,
            "maximum_180_event_all_slot_canonical_object_bytes": stage_a_structural_bytes,
            "structural_object_fits": stage_a_structural_bytes <= STAGE_A_MAX_UTF8_BYTES,
        },
        "stage_b_by_claim_type": {
            claim_type: {
                "maximum_serialized_utf8_bytes": STAGE_B_MAX_UTF8_BYTES,
                "conservative_output_tokens": STAGE_B_MAX_UTF8_BYTES // 2,
                "configured_output_cap_tokens": STAGE_B_OUTPUT_CAP_TOKENS,
                "headroom_tokens": OUTPUT_MARGIN_TOKENS,
                "single_atomic_claim": True,
            }
            for _, claim_type in CLAIM_SLOTS
        },
        "final_induction": {
            "maximum_serialized_utf8_bytes": FINAL_INDUCTION_MAX_UTF8_BYTES,
            "configured_output_cap_tokens": FINAL_INDUCTION_OUTPUT_CAP_TOKENS,
            "unchanged_from_v1_10_0": True,
        },
    }


def resource_contract() -> dict[str, Any]:
    logical_a = MAX_EPISODES_PER_WEBARENA_TASK
    logical_b = logical_a * MAX_ATOMIC_SLOTS_PER_EPISODE
    physical_extraction = (logical_a + logical_b) * MAX_PHYSICAL_ATTEMPTS
    final_physical = MAX_PHYSICAL_ATTEMPTS
    return {
        "schema_version": "aeb.webarena_atomic_learner_resource_envelope.v1",
        "cost_policy": "COVER_ALL_SEMANTICALLY_VALID_TRAJECTORIES_WITHIN_FROZEN_WEBARENA_LIMITS",
        "maximum_environment_steps": 30,
        "minimum_logical_stage_a_calls_for_nonempty_trajectory": 1,
        "maximum_legal_episode_windows": MAX_EPISODES_PER_WEBARENA_TASK,
        "maximum_logical_stage_a_calls": logical_a,
        "maximum_positive_atomic_slots_per_episode": MAX_ATOMIC_SLOTS_PER_EPISODE,
        "maximum_logical_stage_b_calls": logical_b,
        "maximum_physical_attempts_per_logical_call": MAX_PHYSICAL_ATTEMPTS,
        "maximum_physical_atomic_extraction_calls": physical_extraction,
        "maximum_final_induction_logical_calls": 1,
        "maximum_final_induction_physical_calls": final_physical,
        "maximum_total_learner_physical_calls": physical_extraction + final_physical,
        "semantic_validity_independent_of_observed_episode_count": True,
        "zero_extraction_units_planner_behavior": "EMPTY_BOUNDED_PLAN",
        "arbitrary_observed_call_cliff": False,
        "derivation": "62 Stage-A + (62*8) Stage-B; one retry per logical call; 1 final induction with one retry",
    }


def learner_config_contract() -> dict[str, Any]:
    return {
        "schema_version": ATOMIC_STAGED_SCHEMA_VERSION,
        "contract_identity_sha256": stable_hash(atomic_staged_contract_receipt()),
        "stage_a_output_cap_tokens": STAGE_A_OUTPUT_CAP_TOKENS,
        "stage_a_maximum_serialized_utf8_bytes": STAGE_A_MAX_UTF8_BYTES,
        "stage_b_output_cap_tokens": STAGE_B_OUTPUT_CAP_TOKENS,
        "stage_b_maximum_serialized_utf8_bytes": STAGE_B_MAX_UTF8_BYTES,
        "maximum_physical_attempts_per_logical_call": MAX_PHYSICAL_ATTEMPTS,
        "malformed_json_retry_enabled": True,
        "schema_retry_enabled": True,
        "ordinary_malformed_json_retry_enabled": True,
        "partial_response_use_allowed": False,
        "provider_output_cap_increase": False,
        "runtime_identity_type_evidence_assembly": True,
    }


def provider_field_ownership() -> dict[str, Any]:
    return {
        "schema_version": "aeb.v2_0_0.provider_field_ownership.v1",
        "stage_a": {
            "fixed_slots": "RUNTIME_DERIVED",
            "slot_presence": "REQUIRED_SEMANTIC",
            "event_membership": "REQUIRED_SEMANTIC",
            "violation_action_choice": "REQUIRED_SEMANTIC_WHEN_NON_SINGLETON",
            "claim_text": "REMOVE_FROM_WIRE",
            "claim_type": "REMOVE_FROM_WIRE",
        },
        "stage_b_common": {
            "status": "REQUIRED_SEMANTIC",
            "statement": "REQUIRED_SEMANTIC_ON_EMIT",
            "confidence": "REQUIRED_SEMANTIC_ON_EMIT",
            "claim_type": "RUNTIME_DERIVED_REMOVE_FROM_WIRE",
            "evidence": "RUNTIME_DERIVED_REMOVE_FROM_WIRE",
            "claim_id": "RUNTIME_DERIVED_REMOVE_FROM_WIRE",
            "collection_and_inferred": "RUNTIME_DERIVED_FROM_TYPE_SPECIFIC_BASIS",
        },
        "violation_only": {
            "obligation_source": "REQUIRED_SEMANTIC",
            "target_choice": "REQUIRED_SEMANTIC",
            "occurrence": "REQUIRED_SEMANTIC",
            "relation_confidence": "REQUIRED_SEMANTIC",
            "ambiguity_flags": "OPTIONAL_SEMANTIC_COLLECTION_REQUIRED_ON_WIRE",
        },
        "satisfaction_only": {
            "obligation_source": "REQUIRED_SEMANTIC",
            "target_choice": "REQUIRED_SEMANTIC",
            "scope": "REQUIRED_SEMANTIC",
            "relation_confidence": "REQUIRED_SEMANTIC",
        },
        "absent_everywhere": [
            "c[]", "v[]", "o[]", "claim foreign keys", "range grammar",
            "text pool", "hashes", "provider claim identity",
        ],
    }


def atomic_staged_contract_receipt() -> dict[str, Any]:
    return {
        "schema_version": ATOMIC_STAGED_SCHEMA_VERSION,
        "identity": "aeb-v2.0.0-webarena-atomic-staged-experience-learner",
        "claim_slots": [
            {"slot": slot, "claim_type": claim_type}
            for slot, claim_type in CLAIM_SLOTS
        ],
        "provider_generates_multi_claim_capsule": False,
        "provider_generates_claim_type": False,
        "stage_b_repeats_evidence": False,
        "separate_violation_or_satisfaction_arrays": False,
        "cross_claim_foreign_keys": False,
        "owner_inline_semantics_preserved": True,
        "unicode_semantic_text": True,
        "runtime_set_canonicalization": True,
        "runtime_singleton_materialization": True,
        "one_compliance_retry": True,
        "response_size_contract": response_size_contract(),
        "resource_contract": resource_contract(),
        "field_ownership": provider_field_ownership(),
    }
