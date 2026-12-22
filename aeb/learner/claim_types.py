"""Authoritative, fail-closed Evidence Capsule claim-type contract.

This module is the single source of truth for provider schemas, prompt
instructions, response parsing, grounding, capsule persistence, experience
construction, retrieval, and revision.  It intentionally does not provide
semantic aliases: a narrower or broader claim kind cannot be converted into a
canonical kind without changing meaning.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping, Sequence


CLAIM_TYPE_CONTRACT_VERSION = "aeb.canonical-claim-type.v1"

CLAIM_TYPE_DEFINITIONS: Mapping[str, str] = MappingProxyType({
    "event_observed": (
        "A directly observed runtime event or state, without an outcome, "
        "obligation, cause, recovery, or progress interpretation."
    ),
    "task_outcome": (
        "A task-level execution outcome supported by runtime evidence; never "
        "an inferred official benchmark judgment."
    ),
    "violation": (
        "A directly evidenced violation of an explicit task, environment, or "
        "binding obligation."
    ),
    "satisfaction": (
        "A directly evidenced satisfaction of an explicit task, environment, "
        "or binding obligation."
    ),
    "intervention_effect": (
        "An observed effect linked to a recorded binding intervention."
    ),
    "possible_failure_cause": (
        "An explicitly inferred, evidence-linked possible cause of failure."
    ),
    "recovery": "A directly observed recovery from a prior adverse state.",
    "progress": "A directly observed material step toward the task objective.",
})

CANONICAL_CLAIM_TYPES: tuple[str, ...] = tuple(CLAIM_TYPE_DEFINITIONS)
CANONICAL_CLAIM_TYPE_SET = frozenset(CANONICAL_CLAIM_TYPES)


class ClaimTypeContractError(ValueError):
    """Raised when a claim type cannot be accepted without semantic coercion."""


def claim_type_contract() -> dict[str, Any]:
    """Return the exact provider- and audit-facing canonical contract."""
    return {
        "schema_version": CLAIM_TYPE_CONTRACT_VERSION,
        "allowed_values": list(CANONICAL_CLAIM_TYPES),
        "meanings": dict(CLAIM_TYPE_DEFINITIONS),
        "additional_values_allowed": False,
        "semantic_aliases_allowed": False,
        "normalization": (
            "Only surrounding ASCII whitespace and ASCII letter case may be "
            "normalized when the result is exactly one canonical value."
        ),
    }


def claim_type_json_schema() -> dict[str, Any]:
    """Return the strict JSON Schema fragment used by semantic providers."""
    meanings = "; ".join(
        f"{name}: {meaning}"
        for name, meaning in CLAIM_TYPE_DEFINITIONS.items()
    )
    return {
        "type": "string",
        "enum": list(CANONICAL_CLAIM_TYPES),
        "description": (
            "Canonical Evidence Capsule claim type. No values outside this "
            f"enum are permitted. Meanings: {meanings}"
        ),
    }


def normalize_claim_type(raw_claim_type: Any) -> tuple[str, dict[str, Any]]:
    """Normalize a lossless surface variant or reject it deterministically.

    This accepts only casing and surrounding ASCII-whitespace variants.  It
    does not translate synonyms, subtypes, umbrella types, separators, or
    otherwise malformed values.
    """
    if not isinstance(raw_claim_type, str):
        raise ClaimTypeContractError(
            "claim_type must be a non-null string"
        )
    stripped = raw_claim_type.strip(" \t\r\n\f\v")
    if not stripped.isascii():
        raise ClaimTypeContractError(
            f"unsupported non-ASCII claim_type: {raw_claim_type!r}"
        )
    canonical = stripped.lower()
    if canonical not in CANONICAL_CLAIM_TYPE_SET:
        raise ClaimTypeContractError(
            f"unsupported claim_type: {raw_claim_type!r}"
        )
    if raw_claim_type == canonical:
        rule = "EXACT_IDENTITY"
    elif stripped == canonical:
        rule = "SURROUNDING_ASCII_WHITESPACE_TRIM"
    elif stripped == raw_claim_type:
        rule = "ASCII_CASE_NORMALIZATION"
    else:
        rule = "SURROUNDING_ASCII_WHITESPACE_AND_CASE_NORMALIZATION"
    return canonical, {
        "contract_version": CLAIM_TYPE_CONTRACT_VERSION,
        "raw_claim_type": raw_claim_type,
        "canonical_claim_type": canonical,
        "normalization_rule": rule,
        "semantic_mapping_applied": False,
    }


def require_canonical_claim_type(value: Any) -> str:
    """Require an already-canonical value at durable/internal boundaries."""
    if not isinstance(value, str) or value not in CANONICAL_CLAIM_TYPE_SET:
        raise ClaimTypeContractError(
            f"non-canonical persisted claim_type: {value!r}"
        )
    return value


def validate_capsule_claim_types(
    grounded_claims: Sequence[Mapping[str, Any]],
    inferred_claims: Sequence[Mapping[str, Any]],
    *,
    possible_failure_causes: Sequence[Mapping[str, Any]] = (),
    observed_recoveries: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Apply the same strict contract to a capsule's complete claim surface."""
    for collection_name, claims in (
        ("grounded_claims", grounded_claims),
        ("inferred_claims", inferred_claims),
        ("possible_failure_causes", possible_failure_causes),
        ("observed_recoveries", observed_recoveries),
    ):
        for index, claim in enumerate(claims):
            if not isinstance(claim, Mapping):
                raise ClaimTypeContractError(
                    f"{collection_name}[{index}] must be an object"
                )
            try:
                value = claim["claim_type"]
            except KeyError as exc:
                raise ClaimTypeContractError(
                    f"{collection_name}[{index}] missing claim_type"
                ) from exc
            require_canonical_claim_type(value)
