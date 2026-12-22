"""Owner-inline semantic-relation capsule contract and materialization.

The provider writes semantic text directly at the semantic object that owns it.
There is no provider-managed global text pool and therefore no text-reference
liveness graph.  A violation or satisfaction relation is owned inline by its
typed claim; separate relation arrays and claim indexes do not exist.  This
makes a cross-object claim/relation disagreement unrepresentable without the
runtime inventing, dropping, or repairing a semantic judgment.  Event references
express mathematical sets: the runtime validates their raw bounded encoding,
then deterministically canonicalizes membership in immutable event order.  Text
is preserved exactly and deterministically interned only after the complete
response has passed validation.  Persistent identity and event linkage are
injected only from immutable local evidence.
"""

from __future__ import annotations

import json
import math
import unicodedata
from typing import Any, Mapping, Sequence

from aeb.core.schemas import stable_hash
from .envelope import SemanticResponseContractError


COMPACT_CAPSULE_OUTPUT_SCHEMA_VERSION = "aeb.compact_capsule_output.v8"
LOCAL_CLAIM_IDENTITY_SEED_VERSION = "aeb.compact_capsule_output.v2"
LOCAL_TEXT_IDENTITY_SEED_VERSION = "aeb.semantic_text_identity.v1"
CAPSULE_OUTPUT_FAILURE_FAMILY = "LEARNER_CAPSULE_EXTRACTION_OUTPUT_TRUNCATION"
PROVIDER_LENGTH_TRUNCATION = "PROVIDER_LENGTH_TRUNCATION"
CAPSULE_SEMANTIC_FIELD_CONTRACT_VIOLATION = (
    "CAPSULE_SEMANTIC_FIELD_CONTRACT_VIOLATION"
)
CAPSULE_SEMANTIC_REFERENCE_CONTRACT_VIOLATION = (
    "CAPSULE_SEMANTIC_REFERENCE_CONTRACT_VIOLATION"
)
CAPSULE_RESPONSE_SIZE_CONTRACT_VIOLATION = (
    "CAPSULE_RESPONSE_SIZE_CONTRACT_VIOLATION"
)
INVALID_UNICODE_TEXT_CONTRACT = "INVALID_UNICODE_TEXT_CONTRACT"
INVALID_CONTROL_CHARACTER = "INVALID_CONTROL_CHARACTER"
INVALID_UTF8_OR_SERIALIZATION = "INVALID_UTF8_OR_SERIALIZATION"
EVENT_REFERENCE_OUT_OF_RANGE = "EVENT_REFERENCE_OUT_OF_RANGE"
REFERENCE_DOMAIN_VIOLATION = "REFERENCE_DOMAIN_VIOLATION"
SINGLETON_REFERENCE_LOCALLY_MATERIALIZED = (
    "SINGLETON_REFERENCE_LOCALLY_MATERIALIZED"
)

# Semantic text is Unicode, not ASCII.  The local validator is authoritative;
# this pattern mirrors the rejected control/surrogate classes for strict-schema
# transports.  Text is never normalized or transliterated.
UNICODE_TEXT_PATTERN = (
    r"^[^\u0000-\u001F\u007F-\u009F\uD800-\uDFFF\u2028\u2029]+$"
)
MAX_WINDOW_ID_CHARACTERS = 64
# v1.9.0 deliberately has no provider-field-local text or collection ceilings.
# The one principled transport limit is the complete serialized response below.
# Compatibility names remain importable for historical offline fixtures only;
# production v8 validation does not use them as provider semantic limits.
MAX_SUMMARY_CHARACTERS = 384
MAX_SUMMARY_UTF8_BYTES = 384
MAX_UNIQUE_SEMANTIC_TEXT_CHARACTERS = 240
MAX_UNIQUE_SEMANTIC_TEXT_UTF8_BYTES = 240
MAX_CLAIMS = 8
MAX_REFERENCE_RANGES = 3
MAX_REFERENCE_INDEXES = 16
MAX_RAW_EXPANDED_EVENT_REFERENCES = 2_048
MAX_CANONICAL_EVENT_REFERENCES = 2_048
MAX_VIOLATIONS = 1
MAX_SATISFACTIONS = 1
MAX_FLAGS = 3
MAX_FLAGS_PER_COLLECTION = 2
MAX_TARGET_HANDLES = 64
CONSERVATIVE_UTF8_BYTES_PER_TOKEN = 2
# Compatibility name for callers whose frozen configuration predates the
# bytes/characters distinction.  In v1.8.2 its unit is explicitly UTF-8 bytes.
CONSERVATIVE_CHARACTERS_PER_TOKEN = CONSERVATIVE_UTF8_BYTES_PER_TOKEN
PROVIDER_OUTPUT_CAP_TOKENS = 5_000
MAXIMUM_RESULTS_PER_RESPONSE = 1
CONFIDENCE_SCALE = 100

# Derived solely from the 5,000-token provider output resource envelope at
# the frozen conservative two-UTF-8-bytes/token accounting rule.  The reserved
# 100-token safety margin is 200 bytes.  This aggregate bound replaces all
# arbitrary provider field/cardinality cliffs.
MAX_SERIALIZED_RESPONSE_UTF8_BYTES = 9_800
MAX_SERIALIZED_RESPONSE_CHARACTERS = 9_800
MAX_WEBARENA_STEPS = 30
MAX_NORMALIZED_EVENTS_PER_WEBARENA_STEP = 6
MAX_WEBARENA_EVENT_SET_DOMAIN = (
    MAX_WEBARENA_STEPS * MAX_NORMALIZED_EVENTS_PER_WEBARENA_STEP
)

# Compatibility names now identify the single common semantic-text bound.
MAX_CLAIM_CHARACTERS = MAX_UNIQUE_SEMANTIC_TEXT_CHARACTERS
MAX_FLAG_CHARACTERS = MAX_UNIQUE_SEMANTIC_TEXT_CHARACTERS
MAX_OBLIGATION_CHARACTERS = MAX_UNIQUE_SEMANTIC_TEXT_CHARACTERS

CLAIM_COLLECTIONS = (
    "possible_failure_causes",
    "observed_recoveries",
    "grounded_claims",
    "inferred_claims",
)
CLAIM_COLLECTION_CODES = {
    "p": "possible_failure_causes",
    "r": "observed_recoveries",
    "g": "grounded_claims",
    "i": "inferred_claims",
}
CLAIM_TYPE_CODES = {
    "e": "event_observed",
    "o": "task_outcome",
    "v": "violation",
    "s": "satisfaction",
    "i": "intervention_effect",
    "c": "possible_failure_cause",
    "r": "recovery",
    "p": "progress",
}
FLAG_KIND_CODES = {"m": "missing", "c": "contradictory", "a": "ambiguous"}
OBLIGATION_SOURCE_CODES = {
    "t": "ENVIRONMENT_OR_TASK_CONTRACT",
    "b": "ACTIVE_BINDING_EXPERIENCE",
    "e": "EXECUTION_PRECONDITION",
    "i": "INFERRED_CANDIDATE_OBLIGATION",
}
OCCURRENCE_CODES = {"o": "occurred", "i": "imminent"}
SATISFACTION_SCOPE_CODES = {
    "e": "event",
    "w": "episode_window",
    "t": "task",
}

VIOLATING_ACTION_EVENT_TYPES = frozenset({
    "ACTION_PROPOSED",
    "ACTION_EXECUTED",
    "VALIDATION_ATTEMPT",
    "FINALIZATION_ATTEMPT",
    "INTERVENTION_EXECUTED",
})

_REJECTED_UNICODE_CATEGORIES = frozenset({"Cc", "Cs", "Zl", "Zp"})


def canonical_unicode_semantic_text(value: str) -> str:
    """Preserve valid semantic Unicode exactly, without normalization.

    Python ``str`` values are Unicode code points.  Surrogates are rejected
    before strict UTF-8 encoding; C0/C1 controls and Unicode line/paragraph
    separators are rejected because compact semantic fields are single-line.
    Every other Unicode scalar value is preserved code-point-for-code-point.
    """
    if not isinstance(value, str):
        raise SemanticResponseContractError("semantic text must be a string")
    for character in value:
        if unicodedata.category(character) in _REJECTED_UNICODE_CATEGORIES:
            raise SemanticResponseContractError(
                "semantic text contains a forbidden control or surrogate code point"
            )
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise SemanticResponseContractError(
            "semantic text is not strict UTF-8 serializable"
        ) from exc
    return value


def canonical_ascii_semantic_text(value: str) -> str:
    """Compatibility alias; v1.8.2 deliberately performs no ASCII rewrite."""
    return canonical_unicode_semantic_text(value)


class CapsuleResponseContractError(SemanticResponseContractError):
    """Structured generic response-contract failure for audit persistence."""

    failure_family = CAPSULE_SEMANTIC_FIELD_CONTRACT_VIOLATION

    def __init__(
        self, *, field_path: str, failure_kind: str, allowed_contract: Any,
        observed_value: Any = None, observed_size: int | None = None,
    ) -> None:
        self.field_path = str(field_path)
        self.failure_kind = str(failure_kind)
        self.allowed_contract = allowed_contract
        self.observed_value = observed_value
        self.observed_size = observed_size
        super().__init__(
            f"{self.field_path}: {self.failure_kind}; allowed={allowed_contract!r}; "
            f"observed={observed_value!r}; size={observed_size!r}"
        )

    def audit_fields(self, *, physical_attempt: int | None = None) -> dict[str, Any]:
        return {
            "failure_family": self.failure_family,
            "field_path": self.field_path,
            "failure_kind": self.failure_kind,
            "observed_value": self.observed_value,
            "observed_size": self.observed_size,
            "allowed_contract": self.allowed_contract,
            "physical_attempt": physical_attempt,
        }


class CapsuleSemanticFieldContractError(CapsuleResponseContractError):
    failure_family = CAPSULE_SEMANTIC_FIELD_CONTRACT_VIOLATION

    def __init__(
        self, *, field_path: str, observed_size: int, allowed_size: int,
    ) -> None:
        self.allowed_size = int(allowed_size)
        super().__init__(
            field_path=field_path,
            failure_kind="TEXT_LENGTH_OUT_OF_RANGE",
            allowed_contract={
                "minimum_characters": 1,
                "maximum_characters": self.allowed_size,
            },
            observed_size=int(observed_size),
        )


class CapsuleSemanticReferenceContractError(CapsuleResponseContractError):
    failure_family = CAPSULE_SEMANTIC_REFERENCE_CONTRACT_VIOLATION


class CapsuleResponseSizeContractError(CapsuleResponseContractError):
    failure_family = CAPSULE_RESPONSE_SIZE_CONTRACT_VIOLATION


def _field_failure(
    *, path: str, kind: str, observed: Any, allowed: Any,
    observed_size: int | None = None,
) -> None:
    raise CapsuleResponseContractError(
        field_path=path, failure_kind=kind, observed_value=observed,
        observed_size=observed_size, allowed_contract=allowed,
    )


def _reference_failure(*, path: str, kind: str, observed: Any, allowed: Any) -> None:
    raise CapsuleSemanticReferenceContractError(
        field_path=path, failure_kind=kind, observed_value=observed,
        allowed_contract=allowed,
    )


def _strict_object(properties: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(properties),
        "properties": dict(properties),
    }


def _text(max_length: int | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "string", "minLength": 1, "pattern": UNICODE_TEXT_PATTERN,
    }
    if max_length is not None:
        schema["maxLength"] = max_length
    return schema


def _local_index(maximum: int) -> dict[str, Any]:
    return {"type": "integer", "minimum": 0, "maximum": maximum}


def _event_reference_schema() -> dict[str, Any]:
    """Historical v1.8.x range/index transport retained for offline replay."""
    index = _local_index(2047)
    return _strict_object({
        "r": {
            "type": "array", "maxItems": MAX_REFERENCE_RANGES,
            "items": {
                "type": "array", "minItems": 2, "maxItems": 2,
                "items": index,
            },
        },
        "i": {
            "type": "array", "maxItems": MAX_REFERENCE_INDEXES,
            "items": index,
        },
    })


def _event_set_schema(event_count: int) -> dict[str, Any]:
    """The v8 semantic wire: one explicit list of owned event indexes.

    Raw order and multiplicity are intentionally unconstrained because the
    relation is a mathematical SET.  The aggregate response transport bound
    prevents unbounded raw duplication.  Canonical membership is bounded by
    the actual request-local domain, never by an unrelated constant.
    """
    if event_count < 0 or event_count > MAX_WEBARENA_EVENT_SET_DOMAIN:
        raise ValueError(
            "event evidence domain exceeds frozen WebArena structural bound: "
            f"{event_count}>{MAX_WEBARENA_EVENT_SET_DOMAIN}"
        )
    if event_count == 0:
        return {"type": "array", "maxItems": 0}
    return {
        "type": "array",
        "items": _local_index(event_count - 1),
    }


def compact_capsule_response_schema(
    expected_window_ids: Sequence[str], *,
    reference_domains: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one provider-independent schema, specialized by local domains.

    The optional domain contract is generated from immutable request evidence.
    When absent, historical range/index event references remain available only
    for offline fixture conversion.  Production v1.10.0 requests always supply
    a v3 request-local domain contract.
    """
    expected = tuple(str(item) for item in expected_window_ids)
    if len(expected) != MAXIMUM_RESULTS_PER_RESPONSE:
        raise ValueError("compact capsule calls require exactly one window")
    if (
        not expected[0] or len(expected[0]) > MAX_WINDOW_ID_CHARACTERS
        or any(ord(character) < 32 or ord(character) > 126 for character in expected[0])
    ):
        raise ValueError("compact capsule window_id exceeds frozen text bounds")
    from .capsule_contract import CapsuleAbstentionReason

    refs = _event_reference_schema()
    event_count = (
        int(reference_domains["event_evidence"]["cardinality"])
        if reference_domains is not None else None
    )
    action_count = (
        int(reference_domains["violating_action"]["cardinality"])
        if reference_domains is not None else None
    )
    target_count = (
        int(reference_domains["target"]["cardinality"])
        if reference_domains is not None else None
    )
    if target_count is None:
        target_index = {
            "anyOf": [_local_index(MAX_TARGET_HANDLES - 1), {"type": "null"}]
        }
    elif target_count == 0:
        target_index = {"type": "null"}
    elif target_count == 1:
        target_index = {"type": "boolean"}
    else:
        target_index = {
            "anyOf": [_local_index(target_count - 1), {"type": "null"}]
        }
    claim_fields = {
        "g": {"type": "string", "enum": list(CLAIM_COLLECTION_CODES)},
        "p": _text(None if reference_domains is not None else MAX_UNIQUE_SEMANTIC_TEXT_CHARACTERS),
        "n": {"type": "boolean"},
        "q": _local_index(CONFIDENCE_SCALE),
    }
    if event_count != 1:
        claim_fields["e"] = (
            _event_set_schema(event_count) if event_count is not None else refs
        )
    violation_fields = {
        "s": {"type": "string", "enum": list(OBLIGATION_SOURCE_CODES)},
        "t": target_index,
        "o": {"type": "string", "enum": list(OCCURRENCE_CODES)},
        "q": _local_index(CONFIDENCE_SCALE),
        "f": {
            "type": "array",
            "items": _text(None if reference_domains is not None else MAX_UNIQUE_SEMANTIC_TEXT_CHARACTERS),
        },
    }
    if action_count != 1:
        violation_fields["a"] = _local_index(
            max(0, action_count - 1) if action_count is not None else 2047
        )
    if event_count != 1:
        violation_fields["e"] = (
            _event_set_schema(event_count) if event_count is not None else refs
        )
    violation = _strict_object(violation_fields)
    satisfaction_fields = {
        "s": {"type": "string", "enum": list(OBLIGATION_SOURCE_CODES)},
        "t": target_index,
        "o": {"type": "string", "enum": list(SATISFACTION_SCOPE_CODES)},
        "q": _local_index(CONFIDENCE_SCALE),
    }
    if event_count != 1:
        satisfaction_fields["e"] = (
            _event_set_schema(event_count) if event_count is not None else refs
        )
    satisfaction = _strict_object(satisfaction_fields)
    generic_claim = _strict_object({
        **claim_fields,
        "t": {
            "type": "string",
            "enum": [code for code in CLAIM_TYPE_CODES if code not in {"v", "s"}],
        },
    })
    violation_claim = _strict_object({
        **claim_fields,
        "t": {"type": "string", "const": "v"},
        "r": violation,
    })
    satisfaction_claim = _strict_object({
        **claim_fields,
        "t": {"type": "string", "const": "s"},
        "r": satisfaction,
    })
    claim_variants = [generic_claim, satisfaction_claim]
    if action_count != 0:
        claim_variants.insert(1, violation_claim)
    claim = {"oneOf": claim_variants}
    return _strict_object({
        "s": {"type": "string", "enum": ["c", "a"]},
        "m": {"anyOf": [_text(None if reference_domains is not None else MAX_SUMMARY_CHARACTERS), {"type": "null"}]},
        "c": {"type": "array", "items": claim},
        "f": {
            "type": "array",
            "items": _strict_object({
                "k": {"type": "string", "enum": list(FLAG_KIND_CODES)},
                "p": _text(None if reference_domains is not None else MAX_UNIQUE_SEMANTIC_TEXT_CHARACTERS),
            }),
        },
        "q": {"anyOf": [_local_index(CONFIDENCE_SCALE), {"type": "null"}]},
        "a": {
            "anyOf": [
                {"type": "string", "enum": [item.value for item in CapsuleAbstentionReason]},
                {"type": "null"},
            ]
        },
    })


def _validate_text(
    value: Any, *, path: str, maximum: int | None,
    maximum_utf8_bytes: int | None,
) -> str:
    if not isinstance(value, str):
        _field_failure(
            path=path, kind="TYPE_MISMATCH", observed=type(value).__name__,
            allowed="non-empty strict-UTF-8 Unicode semantic string",
        )
    if not value:
        _field_failure(
            path=path, kind="EMPTY_SEMANTIC_TEXT", observed="",
            observed_size=0, allowed="non-empty Unicode semantic string",
        )
    if maximum is not None and len(value) > maximum:
        raise CapsuleSemanticFieldContractError(
            field_path=path, observed_size=len(value), allowed_size=maximum,
        )
    for character in value:
        category = unicodedata.category(character)
        if category in _REJECTED_UNICODE_CATEGORIES:
            kind = (
                INVALID_UNICODE_TEXT_CONTRACT
                if category == "Cs" else INVALID_CONTROL_CHARACTER
            )
            _field_failure(
                path=path, kind=kind, observed=f"U+{ord(character):04X}",
                observed_size=len(value),
                allowed=(
                    "Unicode scalar values except C0/C1 controls, surrogates, "
                    "and Unicode line/paragraph separators"
                ),
            )
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        _field_failure(
            path=path, kind=INVALID_UTF8_OR_SERIALIZATION, observed=None,
            observed_size=len(value), allowed="strict UTF-8 serializable Unicode",
        )
    if maximum_utf8_bytes is not None and len(encoded) > maximum_utf8_bytes:
        _field_failure(
            path=path, kind="TEXT_UTF8_BYTE_LENGTH_OUT_OF_RANGE",
            observed=None, observed_size=len(encoded),
            allowed={"maximum_utf8_bytes": maximum_utf8_bytes},
        )
    return value


def _require_array(
    value: Any, *, path: str, maximum: int | None = None,
) -> list[Any]:
    if not isinstance(value, list):
        _field_failure(
            path=path, kind="TYPE_MISMATCH", observed=type(value).__name__,
            allowed={"type": "array", "maximum_items": maximum},
        )
    if maximum is not None and len(value) > maximum:
        _field_failure(
            path=path, kind="CARDINALITY_EXCEEDED", observed=len(value),
            observed_size=len(value), allowed={"maximum_items": maximum},
        )
    return value


def _exact_object(value: Any, *, path: str, fields: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        _field_failure(
            path=path, kind="EXACT_FIELDS_MISMATCH",
            observed=(sorted(value) if isinstance(value, Mapping) else type(value).__name__),
            allowed={"exact_fields": sorted(fields)},
        )
    return value


def _decode_code(raw: Any, mapping: Mapping[str, str], *, path: str) -> str:
    if not isinstance(raw, str) or raw not in mapping:
        _field_failure(
            path=path, kind="UNKNOWN_CONTROLLED_CODE", observed=raw,
            allowed={"allowed_codes": list(mapping)},
        )
    return mapping[raw]


def _confidence(value: Any, *, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100:
        _field_failure(
            path=path, kind="NUMERIC_RANGE_OR_TYPE_VIOLATION", observed=value,
            allowed="integer percentage 0..100",
        )
    return value / CONFIDENCE_SCALE


def _resolve_index(value: Any, *, size: int, path: str, kind: str) -> int:
    if (
        isinstance(value, bool) or not isinstance(value, int)
        or value < 0 or value >= size
    ):
        _reference_failure(
            path=path, kind=kind, observed=value,
            allowed={"minimum": 0, "exclusive_maximum": size},
        )
    return value


def _expand_event_refs(
    raw: Any, *, event_ids: Sequence[str], path: str,
    canonicalization_receipts: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Validate a bounded raw encoding and canonicalize its event SET."""
    value = _exact_object(raw, path=path, fields={"r", "i"})
    ranges = _require_array(value["r"], path=f"{path}.r", maximum=MAX_REFERENCE_RANGES)
    indexes = _require_array(value["i"], path=f"{path}.i", maximum=MAX_REFERENCE_INDEXES)
    expanded: list[int] = []
    for index, pair in enumerate(ranges):
        pair_path = f"{path}.r[{index}]"
        if not isinstance(pair, list) or len(pair) != 2:
            _field_failure(
                path=pair_path, kind="RANGE_PAIR_SHAPE_VIOLATION", observed=pair,
                allowed="exactly two ordered event indexes",
            )
        start = _resolve_index(
            pair[0], size=len(event_ids), path=f"{pair_path}[0]",
            kind=EVENT_REFERENCE_OUT_OF_RANGE,
        )
        end = _resolve_index(
            pair[1], size=len(event_ids), path=f"{pair_path}[1]",
            kind=EVENT_REFERENCE_OUT_OF_RANGE,
        )
        if end < start:
            _reference_failure(
                path=pair_path, kind="EVENT_RANGE_REVERSED", observed=pair,
                allowed="start <= end",
            )
        expanded.extend(range(start, end + 1))
    for index, item in enumerate(indexes):
        expanded.append(_resolve_index(
            item, size=len(event_ids), path=f"{path}.i[{index}]",
            kind=EVENT_REFERENCE_OUT_OF_RANGE,
        ))
    if not expanded:
        _reference_failure(
            path=path, kind="SEMANTIC_EVIDENCE_REFERENCE_MISSING", observed=raw,
            allowed="one or more owned event indexes",
        )
    if len(expanded) > MAX_RAW_EXPANDED_EVENT_REFERENCES:
        _reference_failure(
            path=path, kind="RAW_EVENT_REFERENCE_CARDINALITY_EXCEEDED",
            observed=len(expanded),
            allowed={"maximum_expanded_memberships": MAX_RAW_EXPANDED_EVENT_REFERENCES},
        )
    canonical = sorted(set(expanded))
    if len(canonical) > MAX_CANONICAL_EVENT_REFERENCES:
        _reference_failure(
            path=path, kind="CANONICAL_EVENT_REFERENCE_CARDINALITY_EXCEEDED",
            observed=len(canonical),
            allowed={"maximum_set_members": MAX_CANONICAL_EVENT_REFERENCES},
        )
    duplicate_removed = len(canonical) != len(expanded)
    order_changed = canonical != list(dict.fromkeys(expanded))
    events = []
    if duplicate_removed:
        events.append("DUPLICATE_SET_MEMBERS_REMOVED")
    if order_changed:
        events.append("REFERENCE_ORDER_CANONICALIZED")
    if canonicalization_receipts is not None:
        canonicalization_receipts.append({
            "schema_version": "aeb.reference_canonicalization_receipt.v1",
            "owner_path": path,
            "semantic_classification": "SET",
            "raw_provider_references": {
                "r": [list(pair) for pair in ranges],
                "i": list(indexes),
            },
            "raw_expanded_references": list(expanded),
            "canonical_references": list(canonical),
            "canonical_event_ids": [str(event_ids[index]) for index in canonical],
            "raw_transport_cardinality": {
                "range_terms": len(ranges),
                "singleton_terms": len(indexes),
                "total_terms": len(ranges) + len(indexes),
            },
            "raw_expanded_cardinality": len(expanded),
            "canonical_semantic_cardinality": len(canonical),
            "canonicalization": (
                "REFERENCE_SET_CANONICALIZED" if events
                else "REFERENCE_SET_ALREADY_CANONICAL"
            ),
            "canonicalization_events": events,
            "raw_provider_references_sha256": stable_hash({
                "r": [list(pair) for pair in ranges], "i": list(indexes),
            }),
            "canonical_references_sha256": stable_hash(canonical),
            "semantic_membership_preserved": True,
        })
    return [str(event_ids[index]) for index in canonical]


def _compress_indexes(indexes: Sequence[int]) -> list[list[int]]:
    """Deterministically range-compress canonical indexes for local audit only."""
    values = sorted(set(int(item) for item in indexes))
    if not values:
        return []
    ranges: list[list[int]] = []
    start = previous = values[0]
    for item in values[1:]:
        if item == previous + 1:
            previous = item
            continue
        ranges.append([start, previous])
        start = previous = item
    ranges.append([start, previous])
    return ranges


def _canonicalize_event_set(
    raw: Any, *, event_ids: Sequence[str], path: str,
    canonicalization_receipts: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Validate and canonicalize the v8 provider-authored semantic event SET."""
    if not isinstance(raw, list):
        _field_failure(
            path=path, kind="TYPE_MISMATCH",
            observed=type(raw).__name__, allowed="array of owned event indexes",
        )
    expanded = [
        _resolve_index(
            item, size=len(event_ids), path=f"{path}[{index}]",
            kind=EVENT_REFERENCE_OUT_OF_RANGE,
        )
        for index, item in enumerate(raw)
    ]
    if not expanded:
        _reference_failure(
            path=path, kind="SEMANTIC_EVIDENCE_REFERENCE_MISSING",
            observed=raw, allowed="one or more owned event indexes",
        )
    canonical = sorted(set(expanded))
    if len(canonical) > len(event_ids):
        raise AssertionError("canonical event set escaped its owned domain")
    events = []
    if len(canonical) != len(expanded):
        events.append("DUPLICATE_SET_MEMBERS_REMOVED")
    if canonical != list(dict.fromkeys(expanded)):
        events.append("REFERENCE_ORDER_CANONICALIZED")
    if canonicalization_receipts is not None:
        canonicalization_receipts.append({
            "schema_version": "aeb.reference_canonicalization_receipt.v2",
            "owner_path": path,
            "semantic_classification": "SET",
            "raw_provider_references": list(raw),
            "canonical_references": list(canonical),
            "canonical_event_ids": [str(event_ids[index]) for index in canonical],
            "legal_domain_cardinality": len(event_ids),
            "raw_transport_cardinality": len(expanded),
            "canonical_semantic_cardinality": len(canonical),
            "canonicalization": (
                "REFERENCE_SET_CANONICALIZED" if events
                else "REFERENCE_SET_ALREADY_CANONICAL"
            ),
            "canonicalization_events": events,
            "local_storage_ranges": _compress_indexes(canonical),
            "provider_authored_compression": False,
            "semantic_membership_preserved": True,
        })
    return [str(event_ids[index]) for index in canonical]


def _local_claim_id(
    *, window_id: str, index: int, collection: str, claim_type: str,
    text: str, event_ids: Sequence[str], inferred: bool,
) -> str:
    return "claim_" + stable_hash({
        "schema_version": LOCAL_CLAIM_IDENTITY_SEED_VERSION,
        "window_id": window_id,
        "claim_index": index,
        "collection": collection,
        "claim_type": claim_type,
        "text": text,
        "event_ids": list(event_ids),
        "inferred": inferred,
    })[:32]


def _local_text_id(text: str) -> str:
    """Return a stable identity for exactly equal normalized semantic text."""
    return "text_" + stable_hash({
        "schema_version": LOCAL_TEXT_IDENTITY_SEED_VERSION,
        "text": text,
    })[:32]


def request_local_reference_domains(
    *, event_ids: Sequence[str], event_catalog: Mapping[str, Mapping[str, Any]],
    target_identities: Sequence[str],
) -> dict[str, Any]:
    """Derive model-visible legal domains from immutable local evidence."""
    owned = [str(item) for item in event_ids]
    targets = [str(item) for item in target_identities]
    if (
        not owned or len(set(owned)) != len(owned)
        or len(owned) > MAX_WEBARENA_EVENT_SET_DOMAIN
    ):
        raise ValueError("owned event domain must be non-empty and unique")
    if len(set(targets)) != len(targets):
        raise ValueError("target reference domain is invalid")
    event_referents = []
    action_referents = []
    for index, event_id in enumerate(owned):
        event = event_catalog.get(event_id)
        if not isinstance(event, Mapping):
            raise ValueError(f"owned event is absent from catalog: {event_id}")
        event_type = str(event.get("event_type") or "")
        referent = {
            "index": index, "event_id": event_id, "event_type": event_type,
        }
        event_referents.append(referent)
        if event_type in VIOLATING_ACTION_EVENT_TYPES:
            action_referents.append({
                "index": len(action_referents),
                "event_id": event_id,
                "event_type": event_type,
            })

    def domain(referents: list[dict[str, Any]], *, optional: bool) -> dict[str, Any]:
        size = len(referents)
        return {
            "cardinality": size,
            "referents": referents,
            "relationship_optional": optional,
            "wire_policy": (
                "RELATION_PROHIBITED" if size == 0 and not optional else
                "RELATION_ABSENT_ONLY" if size == 0 else
                "PROVIDER_PRESENCE_LOCAL_SINGLETON_IDENTITY" if size == 1 and optional else
                "LOCAL_SINGLETON_IDENTITY_OMIT_INDEX" if size == 1 else
                "PROVIDER_SELECTS_LEGAL_REFERENT"
            ),
        }

    return {
        "schema_version": "aeb.request_local_reference_domains.v3",
        "event_evidence": domain(event_referents, optional=False),
        "violating_action": domain(action_referents, optional=False),
        "target": domain([
            {"index": index, "target_identity": target}
            for index, target in enumerate(targets)
        ], optional=True),
        "owner_inline_semantic_relation": {
            "violation": (
                "claim t=v owns required r metadata; unavailable when the "
                "legal violating-action domain is empty"
            ),
            "satisfaction": "claim t=s owns required r metadata",
            "other_claim_types": "r field structurally prohibited",
            "cross_array_claim_index": "ABSENT",
            "local_semantic_repair": "PROHIBITED",
        },
        "selected_candidate_ids": {
            "policy": "UNCHANGED_PROVIDER_SELECTED_SET",
            "reason": (
                "optional reusable-candidate membership remains final-induction "
                "semantic judgment even when the candidate domain is singleton"
            ),
        },
        "event_set_wire": {
            "provider_representation": "EXPLICIT_INDEX_SET",
            "provider_authored_ranges": False,
            "raw_order_semantic": False,
            "raw_multiplicity_semantic": False,
            "canonical_cardinality_bound": "actual event_evidence cardinality",
            "maximum_structural_domain_cardinality": MAX_WEBARENA_EVENT_SET_DOMAIN,
            "local_canonicalization": "validate every index; sort; deduplicate",
            "local_storage_compression": "maximal inclusive ranges; audit only",
        },
    }


def _singleton_reference_receipt(
    *, path: str, event_id: str | None = None,
    target_identity: str | None = None,
) -> dict[str, Any]:
    materialized = (
        {"event_id": event_id} if event_id is not None else
        {"target_identity": target_identity}
    )
    return {
        "schema_version": "aeb.singleton_reference_materialization.v1",
        "owner_path": path,
        "semantic_classification": "MANDATORY_OR_DECLARED_SINGLETON_RELATION",
        "raw_provider_references": None,
        "canonical_references": [materialized],
        "canonicalization": SINGLETON_REFERENCE_LOCALLY_MATERIALIZED,
        "canonicalization_events": [SINGLETON_REFERENCE_LOCALLY_MATERIALIZED],
        "provider_authored_index": False,
        "semantic_membership_preserved": True,
    }


def materialize_compact_capsule_response(
    raw: Mapping[str, Any], *,
    expected_event_ids: Mapping[str, Sequence[str]],
    expected_target_identities: Mapping[str, Sequence[str]] | None = None,
    reference_domains: Mapping[str, Any] | None = None,
    normalization_receipts: list[dict[str, Any]] | None = None,
    interning_receipts: list[dict[str, Any]] | None = None,
    reference_canonicalization_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate v8 owner-inline relation semantics and materialize locally."""
    try:
        serialized = json.dumps(raw, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        _field_failure(
            path="$", kind="NON_JSON_VALUE", observed=type(raw).__name__,
            allowed="JSON object",
        )
    try:
        serialized_utf8_bytes = len(serialized.encode("utf-8", errors="strict"))
    except UnicodeEncodeError:
        _field_failure(
            path="$", kind=INVALID_UTF8_OR_SERIALIZATION, observed=None,
            allowed="JSON object strictly serializable as UTF-8",
        )
    if (
        len(serialized) > MAX_SERIALIZED_RESPONSE_CHARACTERS
        or serialized_utf8_bytes > MAX_SERIALIZED_RESPONSE_UTF8_BYTES
    ):
        raise CapsuleResponseSizeContractError(
            field_path="$", failure_kind="SERIALIZED_RESPONSE_TOO_LARGE",
            observed_size=serialized_utf8_bytes,
            allowed_contract={
                "maximum_serialized_characters": MAX_SERIALIZED_RESPONSE_CHARACTERS,
                "maximum_serialized_utf8_bytes": (
                    MAX_SERIALIZED_RESPONSE_UTF8_BYTES
                ),
                "authoritative_size_unit": "UTF8_BYTES",
                "provider_output_cap_tokens": PROVIDER_OUTPUT_CAP_TOKENS,
            },
        )
    expected_windows = tuple(expected_event_ids)
    if len(expected_windows) != 1:
        _field_failure(
            path="$local.expected_event_ids", kind="LOCAL_LINKAGE_CARDINALITY",
            observed=len(expected_windows), allowed={"exactly": 1},
        )
    value = _exact_object(
        raw, path="$", fields={"s", "m", "c", "f", "q", "a"},
    )
    window_id = expected_windows[0]
    dynamic_domains = reference_domains is not None
    for field, maximum in (("c", MAX_CLAIMS), ("f", MAX_FLAGS)):
        _require_array(
            value[field], path=field,
            maximum=(None if dynamic_domains else maximum),
        )
    if value["s"] == "a":
        from .capsule_contract import CapsuleAbstentionReason
        if (
            value["m"] is not None or value["q"] is not None
            or any(value[field] for field in ("c", "f"))
        ):
            _field_failure(
                path="$", kind="ABSTENTION_RELATIONSHIP_VIOLATION",
                observed=value, allowed="m/q null; c/f empty",
            )
        try:
            reason = CapsuleAbstentionReason(value["a"])
        except (TypeError, ValueError):
            _field_failure(
                path="a", kind="UNKNOWN_CONTROLLED_CODE", observed=value["a"],
                allowed={"allowed_codes": [item.value for item in CapsuleAbstentionReason]},
            )
        return {"status": "ok", "results": [{
            "window_id": window_id, "status": "abstain", "item": None,
            "abstention_reason": reason.value,
        }]}
    if value["s"] != "c" or value["a"] is not None:
        _field_failure(
            path="s/a", kind="CAPSULE_STATUS_RELATIONSHIP_VIOLATION",
            observed={"s": value["s"], "a": value["a"]},
            allowed="s='c' and a=null",
        )
    event_ids = [str(item) for item in expected_event_ids[window_id]]
    if not event_ids:
        _reference_failure(
            path="$local.event_ids", kind="LOCAL_EVIDENCE_LINKAGE_MISSING",
            observed=[], allowed="one or more immutable owned event IDs",
        )
    targets = [str(item) for item in (expected_target_identities or {}).get(window_id, ())]
    if len(set(targets)) != len(targets):
        _reference_failure(
            path="$local.target_handles", kind="LOCAL_TARGET_TABLE_INVALID",
            observed=targets,
            allowed={"bounded_by": "actual request-local domain", "unique": True},
        )
    if dynamic_domains:
        if reference_domains.get("schema_version") != (
            "aeb.request_local_reference_domains.v3"
        ):
            _reference_failure(
                path="$local.reference_domains", kind=REFERENCE_DOMAIN_VIOLATION,
                observed=reference_domains.get("schema_version"),
                allowed="aeb.request_local_reference_domains.v3",
            )
        domain_event_ids = [
            str(item.get("event_id"))
            for item in reference_domains["event_evidence"]["referents"]
        ]
        domain_targets = [
            str(item.get("target_identity"))
            for item in reference_domains["target"]["referents"]
        ]
        action_event_ids = [
            str(item.get("event_id"))
            for item in reference_domains["violating_action"]["referents"]
        ]
        if (
            domain_event_ids != event_ids
            or domain_targets != targets
            or len(action_event_ids) != len(set(action_event_ids))
            or not set(action_event_ids) <= set(event_ids)
        ):
            _reference_failure(
                path="$local.reference_domains", kind=REFERENCE_DOMAIN_VIOLATION,
                observed={
                    "events": domain_event_ids, "actions": action_event_ids,
                    "targets": domain_targets,
                },
                allowed="exact immutable owned event/action/target domains",
            )
    else:
        action_event_ids = list(event_ids)

    pending_owner_texts: list[tuple[str, str]] = []
    pending_reference_canonicalizations: list[dict[str, Any]] = []

    def validate_owner_text(
        raw_text: Any, *, path: str,
        maximum: int | None = None,
        maximum_utf8_bytes: int | None = None,
    ) -> str:
        validated = _validate_text(
            raw_text, path=path, maximum=maximum,
            maximum_utf8_bytes=maximum_utf8_bytes,
        )
        normalized = canonical_unicode_semantic_text(validated)
        pending_owner_texts.append((path, normalized))
        return normalized

    claims_by_index: list[dict[str, Any]] = []
    semantic_relation_owners: list[
        tuple[Mapping[str, Any], dict[str, Any], str, str]
    ] = []
    collections: dict[str, list[dict[str, Any]]] = {
        key: [] for key in CLAIM_COLLECTIONS
    }
    receipts = normalization_receipts if normalization_receipts is not None else []
    for index, raw_claim in enumerate(value["c"]):
        path = f"{window_id}.claims[{index}]"
        claim_fields = {"g", "t", "p", "n", "q"}
        if not dynamic_domains or len(event_ids) != 1:
            claim_fields.add("e")
        if (
            isinstance(raw_claim, Mapping)
            and raw_claim.get("t") in {"v", "s"}
        ):
            claim_fields.add("r")
        claim = _exact_object(
            raw_claim, path=path, fields=claim_fields,
        )
        collection = _decode_code(claim["g"], CLAIM_COLLECTION_CODES, path=f"{path}.g")
        claim_type = _decode_code(claim["t"], CLAIM_TYPE_CODES, path=f"{path}.t")
        if not isinstance(claim["n"], bool):
            _field_failure(
                path=f"{path}.n", kind="TYPE_MISMATCH",
                observed=type(claim["n"]).__name__, allowed="boolean",
            )
        inferred = claim["n"]
        if collection == "grounded_claims" and inferred:
            _field_failure(
                path=f"{path}.n", kind="COLLECTION_INFERENCE_RELATIONSHIP",
                observed=True, allowed=False,
            )
        if collection in {"inferred_claims", "possible_failure_causes"} and not inferred:
            _field_failure(
                path=f"{path}.n", kind="COLLECTION_INFERENCE_RELATIONSHIP",
                observed=False, allowed=True,
            )
        proposition = validate_owner_text(claim["p"], path=f"{path}.p")
        if dynamic_domains and len(event_ids) == 1:
            expanded_ids = [event_ids[0]]
            pending_reference_canonicalizations.append(
                _singleton_reference_receipt(
                    path=f"{path}.event_refs", event_id=event_ids[0],
                )
            )
        else:
            expanded_ids = (
                _canonicalize_event_set(
                    claim["e"], event_ids=event_ids,
                    path=f"{path}.event_refs",
                    canonicalization_receipts=pending_reference_canonicalizations,
                )
                if dynamic_domains else
                _expand_event_refs(
                    claim["e"], event_ids=event_ids,
                    path=f"{path}.event_refs",
                    canonicalization_receipts=pending_reference_canonicalizations,
                )
            )
        canonical_claim = {
            "claim_id": _local_claim_id(
                window_id=window_id, index=index, collection=collection,
                claim_type=claim_type, text=proposition,
                event_ids=expanded_ids, inferred=inferred,
            ),
            "claim_type": claim_type,
            "claim": proposition,
            "event_ids": expanded_ids,
            "inferred": inferred,
            "confidence": _confidence(claim["q"], path=f"{path}.q"),
        }
        claims_by_index.append(canonical_claim)
        semantic_relation_owners.append(
            (claim, canonical_claim, claim_type, path)
        )
        collections[collection].append(canonical_claim)
        receipts.append({
            "claim_path": path,
            "contract_version": COMPACT_CAPSULE_OUTPUT_SCHEMA_VERSION,
            "raw_claim_type_code": claim["t"],
            "canonical_claim_type": claim_type,
            "normalization_rule": "CONTROLLED_CODE_OWNER_TEXT_AND_LOCAL_REFERENCE_EXPANSION",
            "semantic_mapping_applied": False,
            "semantic_text_identity": _local_text_id(proposition),
            "claim_id_materialization": "LOCAL_STABLE_HASH",
        })

    def target_identity(raw_index: Any, *, path: str) -> str | None:
        if not dynamic_domains:
            if raw_index is None:
                return None
            index = _resolve_index(
                raw_index, size=len(targets), path=path,
                kind="TARGET_REFERENCE_OUT_OF_RANGE",
            )
            return targets[index]
        if not targets:
            if raw_index is not None:
                _reference_failure(
                    path=path, kind=REFERENCE_DOMAIN_VIOLATION,
                    observed=raw_index, allowed="null because target domain is empty",
                )
            return None
        if len(targets) == 1:
            if not isinstance(raw_index, bool):
                _reference_failure(
                    path=path, kind=REFERENCE_DOMAIN_VIOLATION,
                    observed=raw_index,
                    allowed="boolean relation-presence decision for singleton target",
                )
            if not raw_index:
                return None
            pending_reference_canonicalizations.append(
                _singleton_reference_receipt(
                    path=path, target_identity=targets[0],
                )
            )
            return targets[0]
        if raw_index is None:
            return None
        index = _resolve_index(
            raw_index, size=len(targets), path=path,
            kind="TARGET_REFERENCE_OUT_OF_RANGE",
        )
        return targets[index]

    violations = []
    satisfactions = []
    for owner_claim, canonical_claim, claim_type, claim_path in (
        semantic_relation_owners
    ):
        if claim_type not in {"violation", "satisfaction"}:
            # Exact owner fields above make relation metadata structurally
            # impossible for every other typed claim.
            continue
        relation_path = f"{claim_path}.r"
        relation_fields = (
            {"s", "t", "o", "q", "f"}
            if claim_type == "violation" else {"s", "t", "o", "q"}
        )
        if claim_type == "violation":
            if dynamic_domains and not action_event_ids:
                _reference_failure(
                    path=relation_path, kind=REFERENCE_DOMAIN_VIOLATION,
                    observed="owner-inline violation relation present",
                    allowed="type-v claim is prohibited when legal action domain is empty",
                )
            if not dynamic_domains or len(action_event_ids) != 1:
                relation_fields.add("a")
        if not dynamic_domains or len(event_ids) != 1:
            relation_fields.add("e")
        relation = _exact_object(
            owner_claim["r"], path=relation_path, fields=relation_fields,
        )

        if dynamic_domains and len(event_ids) == 1:
            relation_event_ids = [event_ids[0]]
            pending_reference_canonicalizations.append(
                _singleton_reference_receipt(
                    path=f"{relation_path}.e", event_id=event_ids[0],
                )
            )
        else:
            relation_event_ids = (
                _canonicalize_event_set(
                    relation["e"], event_ids=event_ids,
                    path=f"{relation_path}.e",
                    canonicalization_receipts=pending_reference_canonicalizations,
                )
                if dynamic_domains else
                _expand_event_refs(
                    relation["e"], event_ids=event_ids,
                    path=f"{relation_path}.e",
                    canonicalization_receipts=pending_reference_canonicalizations,
                )
            )

        if claim_type == "violation":
            if dynamic_domains and len(action_event_ids) == 1:
                violating_event_id = action_event_ids[0]
                pending_reference_canonicalizations.append(
                    _singleton_reference_receipt(
                        path=f"{relation_path}.a", event_id=violating_event_id,
                    )
                )
            else:
                violating_index = _resolve_index(
                    relation["a"], size=len(action_event_ids),
                    path=f"{relation_path}.a",
                    kind=EVENT_REFERENCE_OUT_OF_RANGE,
                )
                violating_event_id = action_event_ids[violating_index]
            local_flags = _require_array(
                relation["f"], path=f"{relation_path}.f",
                maximum=(None if dynamic_domains else MAX_FLAGS_PER_COLLECTION),
            )
            if len(set(local_flags)) != len(local_flags):
                _field_failure(
                    path=f"{relation_path}.f",
                    kind="DUPLICATE_SEMANTIC_RESTATEMENT",
                    observed=local_flags,
                    allowed="unique owner-inline independent explanations",
                )
            ambiguity_flags = [
                validate_owner_text(
                    text, path=f"{relation_path}.f[{flag_index}]",
                )
                for flag_index, text in enumerate(local_flags)
            ]
            violations.append({
                "violation_claim": canonical_claim["claim"],
                "obligation_source": _decode_code(
                    relation["s"], OBLIGATION_SOURCE_CODES,
                    path=f"{relation_path}.s",
                ),
                "target_identity": target_identity(
                    relation["t"], path=f"{relation_path}.t",
                ),
                "violating_action_event_id": violating_event_id,
                "supporting_observation_event_ids": relation_event_ids,
                "imminence_or_occurrence": _decode_code(
                    relation["o"], OCCURRENCE_CODES,
                    path=f"{relation_path}.o",
                ),
                "confidence": _confidence(
                    relation["q"], path=f"{relation_path}.q",
                ),
                "ambiguity_flags": ambiguity_flags,
            })
        else:
            satisfactions.append({
                "obligation_claim": canonical_claim["claim"],
                "obligation_source": _decode_code(
                    relation["s"], OBLIGATION_SOURCE_CODES,
                    path=f"{relation_path}.s",
                ),
                "satisfying_event_ids": relation_event_ids,
                "target_identity": target_identity(
                    relation["t"], path=f"{relation_path}.t",
                ),
                "satisfaction_scope": _decode_code(
                    relation["o"], SATISFACTION_SCOPE_CODES,
                    path=f"{relation_path}.o",
                ),
                "confidence": _confidence(
                    relation["q"], path=f"{relation_path}.q",
                ),
            })

    flag_collections = {"missing": [], "contradictory": [], "ambiguous": []}
    flag_owner_texts: set[tuple[str, str]] = set()
    for index, raw_flag in enumerate(value["f"]):
        path = f"{window_id}.flags[{index}]"
        flag = _exact_object(raw_flag, path=path, fields={"k", "p"})
        kind = _decode_code(flag["k"], FLAG_KIND_CODES, path=f"{path}.k")
        if not dynamic_domains and len(flag_collections[kind]) >= MAX_FLAGS_PER_COLLECTION:
            _field_failure(
                path=f"{path}.k", kind="PER_KIND_CARDINALITY_EXCEEDED",
                observed=kind, allowed={"maximum_per_kind": MAX_FLAGS_PER_COLLECTION},
            )
        flag_text = validate_owner_text(flag["p"], path=f"{path}.p")
        owner_key = (kind, flag_text)
        if owner_key in flag_owner_texts:
            _field_failure(
                path=f"{path}.p", kind="DUPLICATE_SEMANTIC_RESTATEMENT",
                observed=flag_text,
                allowed="one owner-inline flag per kind and exact text",
            )
        flag_owner_texts.add(owner_key)
        flag_collections[kind].append(flag_text)

    materialized = {
        "window_id": window_id,
        "event_ids": event_ids,
        "summary": {"text": validate_owner_text(
            value["m"], path=f"{window_id}.summary",
            maximum=(None if dynamic_domains else MAX_SUMMARY_CHARACTERS),
            maximum_utf8_bytes=(None if dynamic_domains else MAX_SUMMARY_UTF8_BYTES),
        )},
        "observed_violations": violations,
        "satisfied_obligations": satisfactions,
        "intervention_effects": [],
        **collections,
        "missing_evidence_flags": flag_collections["missing"],
        "contradictory_evidence_flags": flag_collections["contradictory"],
        "ambiguity_flags": flag_collections["ambiguous"],
        "confidence": _confidence(value["q"], path=f"{window_id}.q"),
    }
    # The complete response is valid at this point. Only now may local
    # identity assignment and exact-text deduplication occur, ensuring an
    # invalid physical response cannot contribute a receipt or partial state.
    local_texts: dict[str, dict[str, Any]] = {}
    completed_interning_receipts: list[dict[str, Any]] = []
    for owner_path, normalized in pending_owner_texts:
        identity = _local_text_id(normalized)
        existing = local_texts.get(identity)
        if existing is not None and existing["text"] != normalized:
            raise RuntimeError("local semantic text identity collision")
        reused = existing is not None
        if not reused:
            local_texts[identity] = {
                "text": normalized, "first_owner": owner_path,
            }
        completed_interning_receipts.append({
            "owner_path": owner_path,
            "text_identity": identity,
            "text_sha256": stable_hash(normalized),
            "text_characters": len(normalized),
            "text_utf8_bytes": len(normalized.encode("utf-8")),
            "normalization_rule": "NONE_PRESERVE_UNICODE_SCALAR_SEQUENCE",
            "normalization_changed_text": False,
            "deduplicated_to_existing_identity": reused,
            "first_owner_path": local_texts[identity]["first_owner"],
            "semantic_owner_preserved": True,
        })
    if interning_receipts is not None:
        interning_receipts.extend(completed_interning_receipts)
    if reference_canonicalization_receipts is not None:
        reference_canonicalization_receipts.extend(
            pending_reference_canonicalizations
        )
    return {"status": "ok", "results": [{
        "window_id": window_id, "status": "capsule", "item": materialized,
        "abstention_reason": None,
    }]}


def compact_capsule_prompt_contract() -> dict[str, Any]:
    """Publish every provider-authored field and every local invariant."""
    return {
        "transport": {
            "exact_fields": ["s", "m", "c", "f", "q", "a"],
            "status_codes": {"c": "capsule", "a": "abstain"},
            "capsule_rule": "s=c; m/q non-null; a=null",
            "abstention_rule": "s=a; m/q null; c/f empty; a allowed reason",
        },
        "owner_inline_semantic_text": {
            "field_local_length_limits": "NONE",
            "aggregate_response_utf8_byte_limit": MAX_SERIALIZED_RESPONSE_UTF8_BYTES,
            "text_rule": (
                "non-empty Unicode scalar sequence; reject C0/C1 controls, "
                "surrogates, U+2028, and U+2029; strict UTF-8"
            ),
            "normalization": "NONE_PRESERVE_EXACT_CODE_POINT_SEQUENCE",
            "json_serializer": "ensure_ascii=False; UTF-8",
            "generation_rule": (
                "generate each proposition or independent explanation once; "
                "no unowned text pool or scratch field exists"
            ),
            "local_interning": (
                "after complete validation, preserve exactly and assign "
                "stable identity to exact text while preserving every owner"
            ),
        },
        "array_cardinality_bounds": {
            "field_local_collection_limits": "NONE",
            "event_set_canonical_maximum": "actual request-local event domain N",
            "maximum_webarena_event_domain": MAX_WEBARENA_EVENT_SET_DOMAIN,
            "raw_event_list_duplicates": "bounded only by aggregate transport bytes",
            "violation_when_no_legal_action": (
                "type-v claim variant absent from provider schema"
            ),
        },
        "owner_inline_semantic_relations": {
            "claim_base": "c[] has g,t,p,n,q and e when event domain size >1",
            "violation_owner": (
                "c[] with t=v must also own r={s,t,o,q,f plus conditional a/e}"
            ),
            "satisfaction_owner": (
                "c[] with t=s must also own r={s,t,o,q plus conditional e}"
            ),
            "non_relation_claim": "all other c[].t variants structurally forbid r",
            "separate_relation_arrays": "ABSENT",
            "cross_array_claim_reference": "ABSENT",
            "semantic_repair_or_invention": "PROHIBITED",
            "materialization": (
                "canonical observed_violations/satisfied_obligations records are "
                "derived mechanically from each typed owner and its r metadata"
            ),
        },
        "request_local_reference_contract": {
            "c[t=v].r.t and c[t=s].r.t": (
                "null or zero-based index into request_local_target_identities"
            ),
            "event refs": (
                "one explicit array of zero-based indexes into owned "
                "response_event_ids; no provider-authored ranges"
            ),
            "singleton event refs": (
                "omit e entirely; runtime materializes the sole owned event"
            ),
            "typed claim relation refs": "none; each relation is inline at its owner",
            "singleton target refs": (
                "emit t boolean: false=absent, true=present with sole target "
                "materialized locally"
            ),
            "singleton violating-action refs": (
                "omit a entirely; runtime materializes the sole legal action event"
            ),
            "event ref semantics": (
                "SET: order and multiplicity are semantically irrelevant"
            ),
            "event ref processing": (
                "validate aggregate response size and every index type/range/owner; "
                "sort unique by immutable event index; optionally compress to "
                "maximal inclusive ranges locally for audit/storage"
            ),
            "persistence": (
                "all indexes are transport-local and disappear during materialization"
            ),
            "dynamic_domain_source": (
                "immutable owned event catalog and request-local target table"
            ),
        },
        "controlled_codes": {
            "c[].g claim collection": CLAIM_COLLECTION_CODES,
            "c[].t canonical claim type": CLAIM_TYPE_CODES,
            "c[t=v].r.s and c[t=s].r.s obligation source": OBLIGATION_SOURCE_CODES,
            "c[t=v].r.o occurrence": OCCURRENCE_CODES,
            "c[t=s].r.o scope": SATISFACTION_SCOPE_CODES,
            "f[].k flag kind": FLAG_KIND_CODES,
        },
        "numeric_bounds": {
            "confidence q fields": (
                "integer percent 0..100, expanded locally to float 0..1"
            ),
            "event reference indexes": (
                "integer 0..N-1 for exact request-local event domain N"
            ),
            "claim reference indexes": "ABSENT",
            "target reference indexes": (
                "null or integer 0..T-1 for exact request-local target domain T"
            ),
        },
        "provider_authored_identity_or_linkage_fields": [],
        "locally_materialized_fields": [
            "window_id", "event_ids", "claim_id", "claim event_ids",
            "obligation event IDs", "target identity from local target table",
            "violation/satisfaction proposition from its typed owner claim",
            "occurrence/scope labels from controlled codes", "intervention_effects",
            "exact-text identities and owner-preserving interning receipts",
        ],
        "validation": (
            "fail closed; no truncation, heuristic repair, index substitution, "
            "or partial persistence"
        ),
        "reference_failure_taxonomy": {
            "invalid_reference": "fails closed",
            "noncanonical_but_semantically_equivalent_reference_encoding": (
                "canonicalized locally with a raw/canonical audit receipt"
            ),
            "singleton_reference_locally_materialized": (
                "audit event, not a failure; provider authored no index"
            ),
        },
    }


def _maximally_escaped_unique_text(index: int, size: int) -> str:
    """Unique max-length strings where every source character JSON-escapes."""
    return "\\" * (index + 1) + '"' * (size - index - 1)


def worst_case_compact_capsule_response() -> dict[str, Any]:
    """Construct an exact aggregate-transport boundary response.

    v8 does not pretend there is a finite semantic-field-local maximum.  The
    maximal admissible wire object is defined by the complete UTF-8 response
    budget.  Backslash text exercises the actual two-byte JSON escaping case.
    """
    base = {
        "s": "c", "m": "", "c": [], "f": [], "q": 100, "a": None,
    }
    base_size = len(json.dumps(
        base, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8"))
    remaining = MAX_SERIALIZED_RESPONSE_UTF8_BYTES - base_size
    escaped = remaining // 2
    plain = remaining - (2 * escaped)
    base["m"] = "\\" * escaped + "x" * plain
    return base


def compact_output_worst_case_derivation() -> dict[str, Any]:
    response = worst_case_compact_capsule_response()
    serialized = json.dumps(response, ensure_ascii=False, separators=(",", ":"))
    serialized_utf8 = serialized.encode("utf-8")
    tokens = math.ceil(
        len(serialized_utf8) / CONSERVATIVE_UTF8_BYTES_PER_TOKEN
    )
    return {
        "bound_kind": "AGGREGATE_TRANSPORT_BOUND",
        "field_local_text_or_collection_bounds": 0,
        "combined_worst_case_serialized_characters": len(serialized),
        "worst_case_serialized_characters": len(serialized),
        "combined_worst_case_serialized_utf8_bytes": len(serialized_utf8),
        "worst_case_serialized_utf8_bytes": len(serialized_utf8),
        "actual_serializer_ensure_ascii": False,
        "actual_serializer_encoding": "UTF-8",
        "conservative_utf8_bytes_per_token": CONSERVATIVE_UTF8_BYTES_PER_TOKEN,
        "worst_case_estimated_tokens": tokens,
        "provider_output_cap_tokens": PROVIDER_OUTPUT_CAP_TOKENS,
        "remaining_output_token_headroom": PROVIDER_OUTPUT_CAP_TOKENS - tokens,
        "bound_derivation": {
            "provider_output_cap_tokens": PROVIDER_OUTPUT_CAP_TOKENS,
            "reserved_safety_tokens": 100,
            "bytes_per_token": CONSERVATIVE_UTF8_BYTES_PER_TOKEN,
            "formula": "(5000-100)*2=9800 UTF-8 bytes",
            "json_escape_boundary_exercised": True,
            "provider_global_text_pool_slots": 0,
        },
    }


def compact_output_contract_receipt() -> dict[str, Any]:
    derivation = compact_output_worst_case_derivation()
    if derivation["combined_worst_case_serialized_characters"] != (
        MAX_SERIALIZED_RESPONSE_CHARACTERS
    ):
        raise RuntimeError(
            "compact capsule worst-case derivation drift: "
            f"{derivation['combined_worst_case_serialized_characters']} != "
            f"{MAX_SERIALIZED_RESPONSE_CHARACTERS}"
        )
    if derivation["combined_worst_case_serialized_utf8_bytes"] != (
        MAX_SERIALIZED_RESPONSE_UTF8_BYTES
    ):
        raise RuntimeError(
            "compact capsule UTF-8 worst-case derivation drift: "
            f"{derivation['combined_worst_case_serialized_utf8_bytes']} != "
            f"{MAX_SERIALIZED_RESPONSE_UTF8_BYTES}"
        )
    tokens = derivation["worst_case_estimated_tokens"]
    return {
        "schema_version": COMPACT_CAPSULE_OUTPUT_SCHEMA_VERSION,
        "maximum_results_per_response": MAXIMUM_RESULTS_PER_RESPONSE,
        "maximum_serialized_response_characters": MAX_SERIALIZED_RESPONSE_CHARACTERS,
        "maximum_serialized_response_utf8_bytes": MAX_SERIALIZED_RESPONSE_UTF8_BYTES,
        "authoritative_response_size_unit": "UTF8_BYTES",
        "serializer_ensure_ascii": False,
        "serializer_encoding": "UTF-8",
        "conservative_utf8_bytes_per_token": CONSERVATIVE_UTF8_BYTES_PER_TOKEN,
        "maximum_estimated_output_tokens": tokens,
        "provider_output_cap_tokens": PROVIDER_OUTPUT_CAP_TOKENS,
        "minimum_output_token_margin": PROVIDER_OUTPUT_CAP_TOKENS - tokens,
        "provider_authored_identity_or_linkage_fields": [],
        "provider_authored_intervention_effects": False,
        "provider_managed_global_text_pool": False,
        "owner_inline_semantic_text": True,
        "owner_inline_semantic_relations": True,
        "separate_violation_or_satisfaction_wire_arrays": False,
        "provider_authored_claim_relation_indexes": False,
        "local_deterministic_text_interning": True,
        "unicode_semantic_text": True,
        "unicode_normalization": "NONE",
        "field_local_text_limits": None,
        "field_local_collection_limits": None,
        "event_reference_semantics": "SET",
        "provider_event_reference_representation": "EXPLICIT_INDEX_ARRAY",
        "provider_authored_range_compression": False,
        "local_deterministic_reference_canonicalization": True,
        "local_deterministic_range_compression": True,
        "deterministic_singleton_reference_materialization": True,
        "raw_reference_range_term_limit": None,
        "raw_reference_singleton_term_limit": None,
        "canonical_reference_set_limit": "actual request-local domain N",
        "maximum_webarena_event_set_domain": MAX_WEBARENA_EVENT_SET_DOMAIN,
        "request_local_references_are_semantic_or_evidentiary_only": True,
        "partial_response_use_allowed": False,
        "maximum_physical_attempts_per_logical_batch": 2,
        "failure_taxonomy": {
            INVALID_UNICODE_TEXT_CONTRACT: "FAIL_CLOSED",
            INVALID_CONTROL_CHARACTER: "FAIL_CLOSED",
            INVALID_UTF8_OR_SERIALIZATION: "FAIL_CLOSED",
            EVENT_REFERENCE_OUT_OF_RANGE: "FAIL_CLOSED",
            REFERENCE_DOMAIN_VIOLATION: "FAIL_CLOSED",
            SINGLETON_REFERENCE_LOCALLY_MATERIALIZED: "AUDIT_EVENT_NOT_FAILURE",
        },
        "semantic_field_contract_sha256": stable_hash(compact_capsule_prompt_contract()),
        "worst_case_derivation_sha256": stable_hash(derivation),
    }


def _compress_event_ids(
    referenced: Sequence[str], *, event_ids: Sequence[str],
) -> dict[str, list[Any]]:
    index_by_id = {str(event_id): index for index, event_id in enumerate(event_ids)}
    try:
        indexes = [index_by_id[str(event_id)] for event_id in referenced]
    except KeyError as exc:
        raise SemanticResponseContractError(
            f"legacy semantic item cited a non-owning event: {exc.args[0]}"
        ) from exc
    if not indexes or indexes != sorted(set(indexes)):
        raise SemanticResponseContractError(
            "legacy semantic event references are not non-empty and ordered"
        )
    ranges: list[list[int]] = []
    singletons: list[int] = []
    start = previous = indexes[0]
    for value in indexes[1:] + [None]:
        if value is not None and value == previous + 1:
            previous = value
            continue
        if previous > start:
            ranges.append([start, previous])
        else:
            singletons.append(start)
        if value is not None:
            start = previous = value
    if len(ranges) > MAX_REFERENCE_RANGES or len(singletons) > MAX_REFERENCE_INDEXES:
        raise SemanticResponseContractError(
            "legacy event references exceed compact range/index cardinality"
        )
    return {"r": ranges, "i": singletons}


def _encode_confidence_percent(value: Any) -> int:
    if (
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(float(value)) or not 0 <= float(value) <= 1
    ):
        raise SemanticResponseContractError("legacy confidence is outside [0,1]")
    scaled = float(value) * CONFIDENCE_SCALE
    rounded = round(scaled)
    if not math.isclose(scaled, rounded, abs_tol=1e-9):
        raise SemanticResponseContractError(
            "legacy confidence is not exactly representable as integer percent"
        )
    return int(rounded)


def compact_legacy_capsule_response(
    raw: Mapping[str, Any], *,
    expected_event_ids: Mapping[str, Sequence[str]],
    expected_target_identities: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Offline oracle converting a canonical legacy item into v8 owner form."""
    results = raw.get("results") if isinstance(raw, Mapping) else None
    if raw.get("status") != "ok" or not isinstance(results, list) or len(results) != 1:
        raise SemanticResponseContractError("legacy fixture must contain one result")
    result = results[0]
    if result.get("status") == "abstain":
        return {
            "s": "a", "m": None, "c": [], "f": [], "q": None,
            "a": result.get("abstention_reason"),
        }
    window_id = str(result.get("window_id") or "")
    if window_id not in expected_event_ids:
        raise SemanticResponseContractError("legacy fixture changed window linkage")
    item = result.get("item")
    if not isinstance(item, Mapping):
        raise SemanticResponseContractError("legacy capsule item is absent")
    event_ids = list(expected_event_ids[window_id])
    if list(item.get("event_ids") or ()) != event_ids:
        raise SemanticResponseContractError("legacy capsule linkage mismatch")
    if item.get("intervention_effects"):
        raise SemanticResponseContractError(
            "provider-authored intervention effects cannot be migrated"
        )

    collection_codes = {value: key for key, value in CLAIM_COLLECTION_CODES.items()}
    claim_type_codes = {value: key for key, value in CLAIM_TYPE_CODES.items()}
    claims = []
    canonical_claims = []
    for collection in CLAIM_COLLECTIONS:
        for claim in item.get(collection, ()):
            canonical_claims.append(claim)
            claims.append({
                "g": collection_codes[collection],
                "t": claim_type_codes[claim["claim_type"]],
                "p": canonical_ascii_semantic_text(str(claim["claim"])),
                "e": _compress_event_ids(claim["event_ids"], event_ids=event_ids),
                "n": claim["inferred"],
                "q": _encode_confidence_percent(claim["confidence"]),
            })

    def claim_reference(text: str, claim_type: str) -> int:
        canonical = canonical_ascii_semantic_text(text)
        matches = [
            index for index, claim in enumerate(canonical_claims)
            if claim.get("claim_type") == claim_type
            and canonical_ascii_semantic_text(claim.get("claim", "")) == canonical
        ]
        if len(matches) != 1:
            raise SemanticResponseContractError(
                f"legacy {claim_type} proposition is not exactly one canonical claim"
            )
        return matches[0]

    targets = [
        str(item) for item in
        (expected_target_identities or {}).get(window_id, ())
    ]

    def target_reference(target: Any) -> int | None:
        if target is None:
            return None
        try:
            return targets.index(str(target))
        except ValueError as exc:
            raise SemanticResponseContractError(
                "legacy target is absent from immutable local target table"
            ) from exc

    source_codes = {value: key for key, value in OBLIGATION_SOURCE_CODES.items()}
    occurrence_codes = {value: key for key, value in OCCURRENCE_CODES.items()}
    scope_codes = {value: key for key, value in SATISFACTION_SCOPE_CODES.items()}
    for violation in item.get("observed_violations", ()):
        claim_index = claim_reference(violation["violation_claim"], "violation")
        if "r" in claims[claim_index]:
            raise SemanticResponseContractError(
                "legacy claim owns more than one semantic relation"
            )
        claims[claim_index]["r"] = {
            "s": source_codes[violation["obligation_source"]],
            "t": target_reference(violation["target_identity"]),
            "a": event_ids.index(violation["violating_action_event_id"]),
            "e": _compress_event_ids(
                violation["supporting_observation_event_ids"], event_ids=event_ids,
            ),
            "o": occurrence_codes[violation["imminence_or_occurrence"]],
            "q": _encode_confidence_percent(violation["confidence"]),
            "f": [
                canonical_ascii_semantic_text(str(text))
                for text in violation["ambiguity_flags"]
            ],
        }
    for satisfaction in item.get("satisfied_obligations", ()):
        claim_index = claim_reference(
            satisfaction["obligation_claim"], "satisfaction",
        )
        if "r" in claims[claim_index]:
            raise SemanticResponseContractError(
                "legacy claim owns more than one semantic relation"
            )
        claims[claim_index]["r"] = {
            "s": source_codes[satisfaction["obligation_source"]],
            "e": _compress_event_ids(
                satisfaction["satisfying_event_ids"], event_ids=event_ids,
            ),
            "t": target_reference(satisfaction["target_identity"]),
            "o": scope_codes[satisfaction["satisfaction_scope"]],
            "q": _encode_confidence_percent(satisfaction["confidence"]),
        }
    missing_relation_owners = [
        index for index, claim in enumerate(claims)
        if claim["t"] in {"v", "s"} and "r" not in claim
    ]
    if missing_relation_owners:
        raise SemanticResponseContractError(
            "legacy typed semantic claim has no owned relation metadata: "
            f"{missing_relation_owners}"
        )
    flag_codes = {value: key for key, value in FLAG_KIND_CODES.items()}
    flags = [
        {"k": flag_codes[kind], "p": canonical_ascii_semantic_text(str(text))}
        for kind, field in (
            ("missing", "missing_evidence_flags"),
            ("contradictory", "contradictory_evidence_flags"),
            ("ambiguous", "ambiguity_flags"),
        )
        for text in item.get(field, ())
    ]
    summary = item.get("summary")
    summary_text = summary.get("text") if isinstance(summary, Mapping) else summary
    return {
        "s": "c",
        "m": canonical_ascii_semantic_text(str(summary_text)),
        "c": claims,
        "f": flags,
        "q": _encode_confidence_percent(item["confidence"]),
        "a": None,
    }
