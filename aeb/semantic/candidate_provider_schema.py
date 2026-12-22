"""Lossless provider-schema projection for CandidateBindingExperience.

The typed CandidateBindingExperience and its validator define the contract.
This module projects that contract into the provider's strict JSON Schema subset.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from typing import Any, Mapping

from jsonschema import Draft202012Validator

from aeb.core.schemas import stable_hash
from aeb.learner.learner_schemas import (
    CANDIDATE_SCHEMA,
    CandidateBindingExperience,
)
from aeb.semantic.envelope import SemanticResponseContractError


AUTHORITATIVE_CANDIDATE_RESPONSE_SCHEMA_VERSION = (
    "aeb.authoritative_candidate_response.v1"
)
OPENAI_CANDIDATE_RESPONSE_SCHEMA_VERSION = (
    "aeb.openai_candidate_response.v1"
)

_PROVIDER_ALLOWED_KEYWORDS = {
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "anyOf", "description",
}
_MOVED_TO_LOCAL_VALIDATOR = {
    "allOf", "if", "then", "else", "not", "const", "minimum", "maximum",
    "minItems", "maxItems", "uniqueItems", "default", "format",
    "patternProperties", "dependentSchemas",
}
_CANDIDATE_FIELDS = tuple(
    item.name for item in fields(CandidateBindingExperience)
)


def _strict_object(properties: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": dict(properties),
    }


def _strings(*, min_items: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {
        "type": "array", "items": {"type": "string"},
    }
    if min_items is not None:
        value["minItems"] = min_items
    return value


def _json_scalar() -> dict[str, Any]:
    return {
        "anyOf": [
            {"type": "string"},
            {"type": "number"},
            {"type": "boolean"},
            {"type": "null"},
        ]
    }


def _predicate_schema() -> dict[str, Any]:
    return _strict_object({
        "predicate_id": {"type": "string"},
        "feature_key": {"type": "string"},
        "operator": {"type": "string"},
        "expected_value": _json_scalar(),
        "target_binding": {
            "anyOf": [{"type": "string"}, {"type": "null"}],
        },
        "temporal_scope": _strict_object({
            "kind": {"type": "string"},
        }),
        "required": {"type": "boolean"},
        "confidence": {
            "type": "number", "minimum": 0, "maximum": 1,
        },
        "source_capsule_ids": _strings(min_items=1),
        "ambiguity_behavior": {"type": "string"},
        "schema_version": {
            "type": "string", "const": "aeb.executable_predicate.v1",
        },
    })


def candidate_item_schema() -> dict[str, Any]:
    predicate = _predicate_schema()
    return _strict_object({
        "schema_version": {
            "type": "string", "const": CANDIDATE_SCHEMA,
        },
        "candidate_id": {"type": "string"},
        "scope": _strict_object({
            "benchmark_scope": _strings(min_items=1),
            "target_scope": _strict_object({
                "identities": _strings(min_items=1),
            }),
        }),
        "condition": _strict_object({
            "ALL": {
                "type": "array",
                "items": deepcopy(predicate),
                "minItems": 1,
            },
        }),
        "obligation": _strict_object({
            "claim": {"type": "string"},
            "source": {"type": "string"},
        }),
        "observables": _strict_object({
            "state_features": _strings(min_items=1),
            "action_features": _strings(min_items=1),
            "observation_features": _strings(min_items=1),
        }),
        "satisfaction": deepcopy(predicate),
        "violation": deepcopy(predicate),
        "recovery_policy": _strict_object({
            "action": {"type": "string"},
        }),
        "binding_policy": _strict_object({
            "supported_binding_actions": _strings(min_items=1),
            "preferred_initial_action": {"type": "string"},
            "escalation_conditions": _strict_object({
                "requires_additional_grounded_evidence": {
                    "type": "boolean",
                },
                "minimum_support_count_for_enforcement": {
                    "type": "integer", "minimum": 2,
                },
                "minimum_independent_tasks_for_enforcement": {
                    "type": "integer", "minimum": 2,
                },
                "requires_explicit_violation": {"type": "boolean"},
                "requires_no_ambiguity": {"type": "boolean"},
                "requires_adapter_safe_constraint": {"type": "boolean"},
            }),
            "downgrade_conditions": deepcopy(predicate),
            "release_conditions": deepcopy(predicate),
            "enforcement_constraint": _strict_object({
                "kind": {"type": "string"},
                "replacement_action": {"type": "string"},
                "requires_explicit_violation": {"type": "boolean"},
            }),
            "advice_template": {"type": "string"},
            "control_cost": {
                "type": "number", "minimum": 0, "maximum": 1,
            },
        }),
        "utility_statistics": _strict_object({
            "support_count": {"type": "integer", "minimum": 0},
            "contradiction_count": {"type": "integer", "minimum": 0},
            "successful_use_count": {"type": "integer", "minimum": 0},
            "failed_use_count": {"type": "integer", "minimum": 0},
            "false_positive_count": {"type": "integer", "minimum": 0},
            "confidence": {
                "type": "number", "minimum": 0, "maximum": 1,
            },
        }),
        "experience_statement": {"type": "string"},
        "rationale": {"type": "string"},
        "supporting_capsule_ids": _strings(min_items=1),
        "supporting_event_ids": _strings(min_items=1),
        "negative_example_ids": _strings(),
        "ambiguity_conditions": {
            "type": "array",
            "items": _strict_object({
                "capsule_id": {"type": "string"},
                "flags": _strings(),
            }),
        },
        "proposed_confidence": {
            "type": "number", "minimum": 0, "maximum": 1,
        },
        "proposed_lifecycle": {
            "type": "string", "enum": ["candidate", "active"],
        },
        "semantic_identity_key": {"type": "string"},
        "induction_reason": {"type": "string"},
        "inferred_fields": _strings(),
        "directly_grounded_fields": _strings(min_items=1),
    })


def authoritative_candidate_response_schema() -> dict[str, Any]:
    """Document the full internal transport constraints.

    CandidateBindingExperience.from_dict and the unchanged trusted candidate
    validator remain authoritative beyond what JSON Schema can express.
    """
    schema = _strict_object({
        "status": {"type": "string", "enum": ["ok", "abstain"]},
        "items": {
            "type": "array",
            "items": candidate_item_schema(),
        },
    })
    schema["allOf"] = [
        {
            "if": {
                "properties": {
                    "status": {"const": "abstain"},
                },
            },
            "then": {
                "properties": {
                    "items": {"maxItems": 0},
                },
            },
        },
        {
            "if": {
                "properties": {"status": {"const": "ok"}},
            },
            "then": {
                "properties": {"items": {"minItems": 1}},
            },
        },
    ]
    return schema


def _keyword_paths(value: Any, path: str = "$") -> list[tuple[str, str, Any]]:
    output: list[tuple[str, str, Any]] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}/{key}"
            output.append((child, str(key), item))
            output.extend(_keyword_paths(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            output.extend(_keyword_paths(item, f"{path}/{index}"))
    return output


def schema_keyword_inventory(schema: Mapping[str, Any]) -> dict[str, Any]:
    tracked = (
        "oneOf", "anyOf", "allOf", "not", "if", "then", "else", "const",
        "enum", "$ref", "$defs", "patternProperties", "dependentSchemas",
        "additionalProperties", "default", "format", "minimum", "maximum",
        "minItems", "maxItems", "uniqueItems",
    )
    occurrences = {key: [] for key in tracked}
    nullable_unions: list[str] = []
    tuple_arrays: list[str] = []
    object_count = 0
    array_count = 0
    max_depth = 0

    def visit(value: Any, path: str, depth: int) -> None:
        nonlocal object_count, array_count, max_depth
        max_depth = max(max_depth, depth)
        if isinstance(value, Mapping):
            object_count += 1
            raw_type = value.get("type")
            if (
                isinstance(raw_type, list)
                and "null" in raw_type
            ):
                nullable_unions.append(path + "/type")
            if raw_type == "array" and isinstance(value.get("items"), list):
                tuple_arrays.append(path + "/items")
            for key, item in value.items():
                if key in occurrences:
                    occurrences[key].append({
                        "path": f"{path}/{key}",
                        "value_type": type(item).__name__,
                        "value": item,
                    })
                visit(item, f"{path}/{key}", depth + 1)
        elif isinstance(value, list):
            array_count += 1
            for index, item in enumerate(value):
                visit(item, f"{path}/{index}", depth + 1)

    visit(schema, "$", 0)
    return {
        "canonical_schema_hash": stable_hash(schema),
        "maximum_nesting_depth": max_depth,
        "object_count": object_count,
        "array_count": array_count,
        "keyword_occurrences": occurrences,
        "nullable_unions": nullable_unions,
        "tuple_arrays": tuple_arrays,
    }


def reduce_rejected_schema(
    rejected: Mapping[str, Any],
    accepted_reference: Mapping[str, Any],
) -> dict[str, Any]:
    """Differentially isolate keyword/value shapes absent from a working schema."""
    accepted_enum_shapes = set()
    for _, keyword, value in _keyword_paths(accepted_reference):
        if keyword == "enum" and isinstance(value, list):
            accepted_enum_shapes.add(tuple(
                sorted({type(item).__name__ for item in value})
            ))
    unmatched = []
    for path, keyword, value in _keyword_paths(rejected):
        if keyword == "enum" and isinstance(value, list):
            shape = tuple(sorted({type(item).__name__ for item in value}))
            if shape not in accepted_enum_shapes:
                unmatched.append({
                    "path": path,
                    "keyword": keyword,
                    "value_shape": list(shape),
                    "subtree": {"enum": value},
                })
    if len(unmatched) != 1:
        raise ValueError(
            "deterministic reduction did not isolate exactly one unmatched "
            f"keyword/value shape: {len(unmatched)}"
        )
    isolated = unmatched[0]
    if isolated["value_shape"] != ["dict"]:
        raise ValueError("isolated subtree is not the object-valued enum")
    return {
        "method": (
            "keyword/value-shape differential against the exact provider-"
            "accepted keyed capsule schema"
        ),
        "provider_error_pointer_available": False,
        "unmatched_construct_count": 1,
        "smallest_isolated_subtree": isolated,
        "reproduction": {
            "old_items_schema": rejected["properties"]["items"]["items"],
            "failure_observed": (
                "provider HTTP 400 before inference for the exact old schema"
            ),
        },
        "replacement": (
            "replace object-valued enum with one explicit strict candidate "
            "object schema; preserve exact-template equality locally"
        ),
    }


def _compile_node(
    value: Any, *, path: str, audit: list[dict[str, Any]],
    property_map: bool = False,
) -> Any:
    if isinstance(value, list):
        return [
            _compile_node(item, path=f"{path}/{index}", audit=audit)
            for index, item in enumerate(value)
        ]
    if not isinstance(value, Mapping):
        return deepcopy(value)
    output: dict[str, Any] = {}
    for key, item in value.items():
        child = f"{path}/{key}"
        if property_map:
            output[key] = _compile_node(item, path=child, audit=audit)
            continue
        if key in _MOVED_TO_LOCAL_VALIDATOR:
            replacement = None
            if key == "const":
                replacement = {"enum": [deepcopy(item)]}
                output.update(replacement)
            audit.append({
                "path": child,
                "action": (
                    "converted_to_scalar_enum"
                    if replacement is not None
                    else "removed_from_provider_schema"
                ),
                "constraint": key,
                "enforced_by": (
                    "trusted exact-template/internal candidate validator"
                ),
                "semantic_field_removed": False,
            })
            continue
        if key.startswith("$") or (
            key not in _PROVIDER_ALLOWED_KEYWORDS
            and key not in {"title"}
        ):
            raise ValueError(f"unsupported provider schema keyword:{child}")
        if key == "title":
            audit.append({
                "path": child,
                "action": "removed_annotation",
                "constraint": "title",
                "enforced_by": "not applicable",
                "semantic_field_removed": False,
            })
            continue
        output[key] = _compile_node(
            item, path=child, audit=audit,
            property_map=(key == "properties"),
        )
    return output


def compile_candidate_schema_for_openai(
    authoritative_schema: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile a strict provider shape while retaining local authority."""
    source = deepcopy(dict(authoritative_schema))
    candidate_properties = (
        source.get("properties", {})
        .get("items", {})
        .get("items", {})
        .get("properties", {})
    )
    if tuple(candidate_properties) != _CANDIDATE_FIELDS:
        raise ValueError(
            "authoritative candidate semantic fields differ from typed record: "
            f"expected={list(_CANDIDATE_FIELDS)} "
            f"actual={list(candidate_properties)}"
        )
    audit: list[dict[str, Any]] = []
    compiled = _compile_node(source, path="$", audit=audit)
    Draft202012Validator.check_schema(compiled)
    output_properties = (
        compiled["properties"]["items"]["items"]["properties"]
    )
    if set(output_properties) != set(_CANDIDATE_FIELDS):
        raise ValueError("provider compilation discarded candidate fields")
    # Every provider-facing object must be strict and fully required.
    for path, _, node in _keyword_paths(compiled):
        if isinstance(node, Mapping) and node.get("type") == "object":
            properties = node.get("properties")
            if (
                not isinstance(properties, Mapping)
                or node.get("additionalProperties") is not False
                or set(node.get("required", ())) != set(properties)
            ):
                raise ValueError(f"non-strict provider object:{path}")
    return compiled, {
        "schema_version": "aeb.candidate_provider_schema_compilation.v1",
        "source_schema_version": (
            AUTHORITATIVE_CANDIDATE_RESPONSE_SCHEMA_VERSION
        ),
        "output_schema_version": OPENAI_CANDIDATE_RESPONSE_SCHEMA_VERSION,
        "source_schema_hash": stable_hash(source),
        "output_schema_hash": stable_hash(compiled),
        "candidate_fields_before": list(candidate_properties),
        "candidate_fields_after": list(output_properties),
        "semantic_fields_discarded": [],
        "conversions": audit,
        "local_authority": [
            "CandidateBindingExperience.from_dict",
            "unchanged _candidate_validator exact-template comparison",
            "unchanged executable-predicate validation",
            "validate_semantic_envelope status/items relationship",
        ],
    }


def validate_provider_candidate_response(
    raw: Mapping[str, Any], *,
    provider_schema: Mapping[str, Any],
    trusted_validator: Any,
) -> dict[str, Any]:
    errors = sorted(
        Draft202012Validator(provider_schema).iter_errors(raw),
        key=lambda item: list(item.absolute_path),
    )
    if errors:
        first = errors[0]
        pointer = "/" + "/".join(str(item) for item in first.absolute_path)
        raise SemanticResponseContractError(
            f"provider candidate schema validation failed at {pointer}: "
            f"{first.message}"
        )
    return trusted_validator(raw)
