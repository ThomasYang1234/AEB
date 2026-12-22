"""Canonical strict response envelope for production semantic calls."""

from __future__ import annotations

from typing import Any, Callable, Mapping


SEMANTIC_RESPONSE_SCHEMA_VERSION = "aeb.semantic_response_envelope.v1"
SEMANTIC_RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AEBSemanticResponseEnvelope",
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "items"],
    "properties": {
        "status": {"type": "string", "enum": ["ok", "abstain"]},
        "items": {"type": "array", "items": {}},
    },
    "allOf": [
        {
            "if": {"properties": {"status": {"const": "abstain"}}},
            "then": {"properties": {"items": {"maxItems": 0}}},
        },
        {
            "if": {"properties": {"status": {"const": "ok"}}},
            "then": {"properties": {"items": {"minItems": 1}}},
        },
    ],
}


class SemanticResponseContractError(ValueError):
    """A parsed JSON object violated the canonical response contract."""


def validate_semantic_envelope(
    raw: Mapping[str, Any],
    *,
    item_validator: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    if set(raw) != {"status", "items"}:
        missing = sorted({"status", "items"} - set(raw))
        unknown = sorted(set(raw) - {"status", "items"})
        raise SemanticResponseContractError(
            "semantic response envelope fields mismatch: "
            f"missing={missing}; unknown={unknown}"
        )
    status = raw["status"]
    items = raw["items"]
    if not isinstance(status, str) or status not in {"ok", "abstain"}:
        raise SemanticResponseContractError(
            "semantic response status must be exactly 'ok' or 'abstain'"
        )
    if not isinstance(items, list):
        raise SemanticResponseContractError(
            "semantic response items must be an array"
        )
    if status == "abstain" and items:
        raise SemanticResponseContractError(
            "semantic abstention requires items == []"
        )
    if status == "ok" and not items:
        raise SemanticResponseContractError(
            "semantic ok response requires at least one item"
        )
    validated: list[Any] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise SemanticResponseContractError(
                f"semantic response item {index} must be an object"
            )
        try:
            validated.append(
                item_validator(item) if item_validator is not None else dict(item)
            )
        except SemanticResponseContractError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise SemanticResponseContractError(
                f"semantic response item {index} failed schema validation: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    return {"status": status, "items": validated}


def compliance_retry_request(
    request: Mapping[str, Any], error: Exception
) -> dict[str, Any]:
    """Attach only contract correction instructions; never semantic content."""
    value = dict(request)
    response_schema = request.get("_response_json_schema")
    properties = (
        response_schema.get("properties", {})
        if isinstance(response_schema, Mapping) else {}
    )
    compact_capsule = False
    compact_owner_inline_fields = {"s", "m", "c", "f", "q", "a"}
    if set(properties) == compact_owner_inline_fields:
        required_envelope = {
            "exact_top_level_fields": [
                "s", "m", "c", "f", "q", "a",
            ],
            "capsule": "s=c; m and q non-null; a=null",
            "abstention": "s=a; m=null; q=null; c/f empty",
            "unknown_fields_allowed": False,
            "omission_allowed": False,
            "semantic_field_contract": request.get(
                "capsule_semantic_field_contract"
            ),
        }
        compact_capsule = True
    elif "results" in properties:
        immutable_linkage = request.get("immutable_semantic_linkage")
        episodes = (
            immutable_linkage.get("episodes", {})
            if isinstance(immutable_linkage, Mapping) else {}
        )
        required_envelope = {
            "status": "ok",
            "results": (
                "one explicit capsule-or-abstain result for every original "
                "window_id, with exact set equality"
            ),
            "exact_top_level_fields": ["status", "results"],
            "unknown_fields_allowed": False,
            "omission_allowed": False,
            "exact_capsule_event_ids": {
                str(window_id): list(
                    dict(contract).get("response_event_ids", ())
                )
                for window_id, contract in sorted(episodes.items())
                if isinstance(contract, Mapping)
            },
            "semantic_contract_hash": (
                immutable_linkage.get("semantic_contract_hash")
                if isinstance(immutable_linkage, Mapping) else None
            ),
        }
        compact_capsule = isinstance(
            request.get("capsule_output_contract"), Mapping
        )
    elif set(properties) == {"decision"}:
        required_envelope = {
            "exact_top_level_fields": ["decision"],
            "decision": "exactly ACCEPT or REJECT",
            "provider_group_identity_field": "PROHIBITED",
            "unknown_fields_allowed": False,
            "omission_allowed": False,
        }
    elif "selected_candidate_ids" in properties:
        required_envelope = {
            "successful": {
                "status": "ok",
                "selected_candidate_ids": (
                    "one or more unique candidate_id values copied exactly "
                    "from the original candidate_templates"
                ),
            },
            "abstention": {
                "status": "abstain", "selected_candidate_ids": [],
            },
            "exact_top_level_fields": [
                "status", "selected_candidate_ids",
            ],
            "unknown_fields_allowed": False,
        }
    else:
        required_envelope = {
            "successful": {
                "status": "ok", "items": ["schema-valid objects"]
            },
            "abstention": {"status": "abstain", "items": []},
            "exact_top_level_fields": ["status", "items"],
            "unknown_fields_allowed": False,
        }
    validator_error = f"{type(error).__name__}: {error}"
    # Retry diagnostics are transport-only metadata.  Bound them so a
    # provider-authored invalid value cannot make an otherwise valid retry
    # exceed the frozen per-call input envelope.
    if len(validator_error) > 1_000:
        validator_error = validator_error[:1_000]
    value["schema_compliance_retry"] = {
        "validator_error": validator_error,
        "required_envelope": required_envelope,
        "instruction": (
            "Repeat the same semantic judgment without changing its content. "
            "Correct only the JSON envelope or schema fields. Follow the "
            "attached response JSON schema and the stage-specific required "
            "envelope above. Candidate IDs must be copied exactly; never "
            "repeat candidate templates in the response. For capsule results, "
            + (
                "emit only compact zero-based event references; canonical "
                "window/event linkage is materialized locally. Do not emit "
                "item.window_id, item.event_ids, claim_id, or intervention "
                "effects. Emit text only at its consuming semantic owner; "
                "there is no global text pool or text-reference index. Obey "
                "every explicit text, list, enum, and numeric "
                "bound in semantic_field_contract; do not truncate or repair "
                "semantic content."
                if compact_capsule else
                "item.event_ids must equal the exact ordered list in "
                "exact_capsule_event_ids for that window. Context event IDs "
                "are not capsule ownership."
            )
        ),
    }
    return value
