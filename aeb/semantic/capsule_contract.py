"""Auditable per-window capsule response contract.

Capsule abstention concerns extractable execution facts.  Candidate
abstention concerns reusable persistent experience.  The enums are separate
on purpose and must not be interchanged.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Mapping

from .envelope import SemanticResponseContractError


CAPSULE_WINDOW_RESPONSE_SCHEMA_VERSION = (
    "aeb.capsule_window_semantic_response.v1"
)


class CapsuleWindowStatus(str, Enum):
    CAPSULE = "capsule"
    ABSTAIN = "abstain"


class CapsuleAbstentionReason(str, Enum):
    NO_MEANINGFUL_RUNTIME_EVIDENCE = "NO_MEANINGFUL_RUNTIME_EVIDENCE"
    UNGROUNDABLE_EVENT_LINKAGE = "UNGROUNDABLE_EVENT_LINKAGE"
    CORRUPTED_OR_INCOMPLETE_WINDOW = "CORRUPTED_OR_INCOMPLETE_WINDOW"
    DUPLICATE_EQUIVALENT_WINDOW = "DUPLICATE_EQUIVALENT_WINDOW"
    PURE_INFRASTRUCTURE_NOISE = "PURE_INFRASTRUCTURE_NOISE"
    INSUFFICIENT_CONTEXT_FOR_GROUNDED_CLAIM = (
        "INSUFFICIENT_CONTEXT_FOR_GROUNDED_CLAIM"
    )


class CandidateAbstentionReason(str, Enum):
    LOCAL_ONLY_EVIDENCE = "LOCAL_ONLY_EVIDENCE"
    AMBIGUOUS_REUSE_SCOPE = "AMBIGUOUS_REUSE_SCOPE"
    INSUFFICIENT_REUSABLE_SUPPORT = "INSUFFICIENT_REUSABLE_SUPPORT"
    CONTRADICTORY_CAPSULES = "CONTRADICTORY_CAPSULES"
    NO_EXECUTABLE_PREDICATE = "NO_EXECUTABLE_PREDICATE"


def per_window_response_schema(
    capsule_item_schema: Mapping[str, Any],
) -> dict[str, Any]:
    reason_values = [item.value for item in CapsuleAbstentionReason]
    result = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "window_id", "status", "item", "abstention_reason",
        ],
        "properties": {
            "window_id": {"type": "string"},
            "status": {
                "type": "string",
                "enum": [item.value for item in CapsuleWindowStatus],
            },
            "item": {
                "anyOf": [
                    dict(capsule_item_schema),
                    {"type": "null"},
                ],
            },
            "abstention_reason": {
                "anyOf": [
                    {"type": "string", "enum": reason_values},
                    {"type": "null"},
                ],
            },
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "results"],
        "properties": {
            "status": {"type": "string", "const": "ok"},
            "results": {"type": "array", "items": result},
        },
    }


def validate_per_window_response(
    raw: Mapping[str, Any], *,
    expected_window_ids: set[str],
    item_validator: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    if set(raw) != {"status", "results"}:
        raise SemanticResponseContractError(
            "capsule response must contain exactly status and results"
        )
    if raw.get("status") != "ok":
        raise SemanticResponseContractError(
            "capsule response status must be exactly 'ok'"
        )
    results = raw.get("results")
    if not isinstance(results, list):
        raise SemanticResponseContractError(
            "capsule response results must be an array"
        )
    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw_result in enumerate(results):
        if not isinstance(raw_result, Mapping):
            raise SemanticResponseContractError(
                f"capsule result {index} must be an object"
            )
        required = {
            "window_id", "status", "item", "abstention_reason",
        }
        if set(raw_result) != required:
            raise SemanticResponseContractError(
                f"capsule result {index} fields mismatch"
            )
        window_id = raw_result["window_id"]
        if not isinstance(window_id, str) or not window_id:
            raise SemanticResponseContractError(
                f"capsule result {index} window_id is required"
            )
        if window_id not in expected_window_ids:
            raise SemanticResponseContractError(
                f"capsule result references unknown window: {window_id}"
            )
        if window_id in seen:
            raise SemanticResponseContractError(
                f"capsule result duplicates window: {window_id}"
            )
        seen.add(window_id)
        try:
            status = CapsuleWindowStatus(raw_result["status"])
        except (TypeError, ValueError) as exc:
            raise SemanticResponseContractError(
                f"capsule result {window_id} has invalid status"
            ) from exc
        item = raw_result["item"]
        reason = raw_result["abstention_reason"]
        if status is CapsuleWindowStatus.CAPSULE:
            if not isinstance(item, Mapping):
                raise SemanticResponseContractError(
                    f"capsule result {window_id} requires one item"
                )
            if reason is not None:
                raise SemanticResponseContractError(
                    f"capsule result {window_id} cannot have abstention_reason"
                )
            item = item_validator(item)
        else:
            if item is not None:
                raise SemanticResponseContractError(
                    f"capsule abstention {window_id} requires item=null"
                )
            try:
                CapsuleAbstentionReason(reason)
            except (TypeError, ValueError) as exc:
                raise SemanticResponseContractError(
                    f"capsule abstention {window_id} requires a valid reason"
                ) from exc
        validated.append({
            "window_id": window_id,
            "status": status.value,
            "item": item,
            "abstention_reason": reason,
        })
    missing = expected_window_ids - seen
    if missing:
        raise SemanticResponseContractError(
            f"capsule response omitted windows: {sorted(missing)}"
        )
    return {"status": "ok", "results": validated}
