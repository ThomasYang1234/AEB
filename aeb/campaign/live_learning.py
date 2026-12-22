"""Production, schema-bound post-task learning for corrected live AEB campaigns.

The first semantic stage summarizes grounded execution evidence without
judging persistent-memory suitability.  Candidate induction is the separate
stage that decides whether capsules support reusable experience.
"""

from __future__ import annotations

import json
import hashlib
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from aeb.adapters import SWEBenchAdapter, WebArenaAdapter
from aeb.core.schemas import BindingAction, canonical_json, stable_hash
from aeb.learner.binding_experience_learner import BindingExperienceLearner
from aeb.learner.capsule_archive import EvidenceCapsuleArchive
from aeb.learner.capsule_extractor import EvidenceCapsuleExtractor
from aeb.learner.capsule_grounding import verify_capsule
from aeb.learner.claim_types import (
    CLAIM_TYPE_CONTRACT_VERSION,
    claim_type_contract,
    claim_type_json_schema,
    normalize_claim_type,
)
from aeb.learner.capsule_semantic_backend import CapsuleSemanticBackend
from aeb.learner.episode_segmentation import (
    DeterministicEpisodeSegmenter, EpisodeType, EpisodeWindow,
)
from aeb.learner.runtime_events import RuntimeEventType
from aeb.learner.experience_induction import (
    deterministic_candidate,
    group_capsules,
    learnable_view,
)
from aeb.learner.learner_backend import LearnerBackend
from aeb.learner.learner_schemas import CandidateBindingExperience
from aeb.learner.evidence_capsule import (
    INTERVENTION_EFFECT_SCHEMA_VERSION,
)
from aeb.semantic import (
    OpenAISemanticBackend, SemanticBackendConfig,
    SemanticBackendManager,
)
from aeb.semantic.backend import OpenAICompatibleSemanticBackend
from aeb.semantic.candidate_provider_schema import (
    authoritative_candidate_response_schema,
    compile_candidate_schema_for_openai,
)
from aeb.semantic.envelope import (
    SemanticResponseContractError, compliance_retry_request,
    validate_semantic_envelope,
)
from aeb.semantic.capsule_contract import (
    CandidateAbstentionReason, CapsuleAbstentionReason,
    per_window_response_schema,
    validate_per_window_response,
)
from aeb.semantic.compact_capsule_output import (
    CAPSULE_OUTPUT_FAILURE_FAMILY,
    COMPACT_CAPSULE_OUTPUT_SCHEMA_VERSION,
    MAX_TARGET_HANDLES,
    PROVIDER_LENGTH_TRUNCATION,
    compact_capsule_prompt_contract,
    compact_capsule_response_schema,
    compact_output_contract_receipt,
    materialize_compact_capsule_response,
    request_local_reference_domains,
)
from aeb.semantic.deterministic_slot_atomic_output import (
    DETERMINISTIC_SLOT_SCHEMA_VERSION,
    ATOMIC_OPPORTUNITY_PROMPT_VERSION,
    contract_receipt as deterministic_slot_contract_receipt,
    learner_config_contract,
    resource_contract as deterministic_resource_contract,
    run_deterministic_slot_episode,
)
from .learner_episode_view import (
    LearnerEpisodePackagingError,
    build_learner_episode_view,
    request_budget_receipt,
)
from .window_decomposition import (
    DECOMPOSITION_SCHEMA_VERSION,
    OversizedWindowNotDecomposable,
    bounded_window_tokens as _bounded_window_tokens,
    decompose_oversized_prepared_windows,
    resolve_owned_event_domain_bound,
)


LIVE_SCHEMA_VERSION = "aeb-live-learning-v18-grounded-claim-atomic-runtime-r2"
CAPSULE_SELECTION_SCHEMA = ATOMIC_OPPORTUNITY_PROMPT_VERSION
CANDIDATE_REVIEW_SCHEMA = "aeb-live-candidate-review-atomic-failsoft-r2"
CANDIDATE_SELECTION_RESPONSE_SCHEMA = (
    "aeb.candidate_selection_response.v1"
)
ATOMIC_REVIEW_RESPONSE_SCHEMA = "aeb.atomic_semantic_review_response.v1"
RUNTIME_REVISION_ID = (
    "aeb-v2.2.0-runtime-r2-final-binding-contract-and-learner-failsoft"
)
BINDING_EVIDENCE_SCHEMA = "aeb.live-binding-evidence.v1"
IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA = "aeb.immutable-semantic-linkage.v1"
MAX_CAPSULES_PER_EPISODE = 1
# Authoritative WebArena task bound: the frozen segmenter ceiling is 2*n+2 for
# the 30-step WebArena runtime, i.e. 62 legal episode windows.  Benchmarks with
# a different declared step ceiling resolve their own bound from the frozen
# learner resource envelope through :func:`resolve_capsule_task_bound`.
MAX_CAPSULES_PER_TASK = 62


def resolve_capsule_task_bound(
    learner: Mapping[str, Any] | None = None,
) -> int:
    """Resolve the task-level episode bound from a frozen learner envelope.

    WebArena's authoritative method declares 62 legal episode windows for its
    30-step runtime.  The SWE-Bench port declares 502 for the 250-step MiniSWE
    runtime using the identical derivation rule (``2 * steps + 2``).  The bound
    is always read from the frozen envelope; it is never inferred from observed
    opportunities.
    """

    if not learner:
        return MAX_CAPSULES_PER_TASK
    resource = dict(learner.get("learner_resource_envelope") or {})
    value = resource.get("maximum_legal_episode_windows")
    if value is None:
        return MAX_CAPSULES_PER_TASK
    bound = int(value)
    if bound <= 0:
        raise ValueError("declared task capsule bound must be positive")
    return bound


VALID_SEMANTIC_ABSTENTION = "VALID_SEMANTIC_ABSTENTION"
SCHEMA_OR_GROUNDING_REJECTED_ABSTENTION = (
    "SCHEMA_OR_GROUNDING_REJECTED_ABSTENTION"
)
VALID_EXPERIENCE_UPDATE = "VALID_EXPERIENCE_UPDATE"
LEARNER_CALL_BUDGET_EXCEEDED = "LEARNER_CALL_BUDGET_EXCEEDED"
TRAJECTORY_OUTSIDE_DECLARED_RESOURCE_ENVELOPE = (
    "TRAJECTORY_OUTSIDE_DECLARED_RESOURCE_ENVELOPE"
)


class LearnerCallBudgetExceeded(RuntimeError):
    """A valid plan cannot be scheduled inside the declared call budget."""


class TrajectoryOutsideDeclaredResourceEnvelope(RuntimeError):
    """Evidence violates an explicit structural or per-call resource bound."""


_SECRET_PATTERNS = (
    re.compile(
        r"(?i)\\b(?:api[_-]?key|access[_-]?token|auth(?:orization)?|"
        r"password|passwd|secret|cookie)\\s*[:=]\\s*[^\\s,;]+"),
    re.compile(r"(?i)\\bbearer\\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"\\bsk-[A-Za-z0-9_-]{12,}\\b"),
)


def _validate_live_learning_model_config(
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Validate a role-local AEB learner without permitting substitution."""

    from .execution_provider import resolve_execution_model

    frozen = dict(config)
    if frozen.get("enabled") is not True:
        raise ValueError("AEB learner model is not enabled")
    requested = str(
        frozen.get("requested_model") or frozen.get("model") or ""
    )
    identity = resolve_execution_model(
        requested, require_credentials=False
    )
    if identity.provider not in {"deepseek", "openai"}:
        raise ValueError("WebArena AEB learner provider is unsupported")
    if (
        frozen.get("provider") != identity.provider
        or frozen.get("api_model") != identity.api_model
        or frozen.get("self_judgment_model") != identity.api_model
        or frozen.get("memory_extraction_model") != identity.api_model
        or frozen.get("thinking_mode") != identity.thinking_mode
        or frozen.get("openai_learning_fallback") is not False
    ):
        raise ValueError("WebArena AEB learner role identity mismatch")
    return frozen, requested


def _sanitize_external(value: Any) -> Any:
    """Redact secret-looking values from the two outbound semantic payloads."""
    if isinstance(value, Mapping):
        return {
            str(key): (
                "[REDACTED]"
                if any(token in str(key).lower() for token in (
                    "api_key", "authorization", "access_token", "password",
                    "passwd", "secret", "cookie",
                ))
                else _sanitize_external(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_external(item) for item in value]
    if isinstance(value, str):
        output = value
        for pattern in _SECRET_PATTERNS:
            output = pattern.sub("[REDACTED]", output)
        return output
    return value


def _raw_capsule_count(audit: Sequence[Mapping[str, Any]]) -> int:
    """Count logical capsule results in the last raw extraction response."""
    for entry in reversed(audit):
        if entry.get("purpose") != "capsule_extraction":
            continue
        responses = entry.get("raw_responses")
        if not isinstance(responses, list) or not responses:
            return 0
        try:
            raw = json.loads(responses[-1])
        except (TypeError, json.JSONDecodeError):
            return 0
        if isinstance(raw, Mapping) and set(raw) == {
            "s", "m", "c", "v", "o", "f", "q", "a",
        }:
            return int(raw.get("s") == "c")
        results = raw.get("results") if isinstance(raw, Mapping) else None
        if not isinstance(results, list):
            return 0
        return sum(
            isinstance(item, Mapping) and item.get("status") == "capsule"
            for item in results
        )
    return 0


_CAPSULE_SEMANTIC_FIELDS = {
    "window_id", "event_ids", "summary", "observed_violations",
    "satisfied_obligations", "intervention_effects",
    "possible_failure_causes", "observed_recoveries", "grounded_claims",
    "inferred_claims", "missing_evidence_flags",
    "contradictory_evidence_flags", "ambiguity_flags", "confidence",
}

_CLAIM_FIELDS = {
    "claim_id", "claim_type", "claim", "event_ids", "inferred",
    "confidence",
}
_CLAIM_COLLECTION_FIELDS = (
    "possible_failure_causes", "observed_recoveries", "grounded_claims",
    "inferred_claims",
)


def _strict_object(properties: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(properties),
        "properties": dict(properties),
    }


def _live_candidate_provider_schema() -> tuple[
    dict[str, Any], dict[str, Any]
]:
    """Use the frozen lossless OpenAI transport schema for live induction."""
    return compile_candidate_schema_for_openai(
        authoritative_candidate_response_schema()
    )


def _capsule_response_schema(
    expected_event_ids: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    strings = {"type": "array", "items": {"type": "string"}}
    nullable_string = {"type": ["string", "null"]}
    nullable_bool = {"type": ["boolean", "null"]}
    claim = _strict_object({
        "claim_id": {"type": "string"},
        "claim_type": claim_type_json_schema(),
        "claim": {"type": "string"},
        "event_ids": strings,
        "inferred": {"type": "boolean"},
        "confidence": {"type": "number"},
    })
    violation = _strict_object({
        "violation_claim": {"type": "string"},
        "obligation_source": {"type": "string"},
        "target_identity": nullable_string,
        "violating_action_event_id": {"type": "string"},
        "supporting_observation_event_ids": strings,
        "imminence_or_occurrence": {"type": "string"},
        "confidence": {"type": "number"},
        "ambiguity_flags": strings,
    })
    satisfaction = _strict_object({
        "obligation_claim": {"type": "string"},
        "obligation_source": {"type": "string"},
        "satisfying_event_ids": strings,
        "target_identity": nullable_string,
        "satisfaction_scope": {"type": "string"},
        "confidence": {"type": "number"},
    })
    effect = _strict_object({
        "schema_version": {"type": "string"},
        "binding_decision_id": {"type": "string"},
        "experience_id": nullable_string,
        "binding_action": {"type": "string"},
        "proposed_action_event_id": {"type": "string"},
        "executed_action_event_id": {"type": "string"},
        "pre_intervention_state_event_ids": strings,
        "post_intervention_event_ids": strings,
        "immediate_effect": nullable_string,
        "delayed_effect": nullable_string,
        "progress_after_intervention": nullable_bool,
        "failure_after_intervention": nullable_bool,
        "blocking_loop_detected": nullable_bool,
        "recovery_observed": nullable_bool,
        "obligation_satisfied": nullable_bool,
        "false_positive_signal": nullable_bool,
        "effect_confidence": {"type": "number"},
        "ambiguity_flags": strings,
    })
    item = _strict_object({
        "window_id": {"type": "string"},
        "event_ids": {
            "type": "array", "items": {"type": "string"}, "minItems": 1,
        },
        "summary": _strict_object({"text": {"type": "string"}}),
        "observed_violations": {"type": "array", "items": violation},
        "satisfied_obligations": {"type": "array", "items": satisfaction},
        "intervention_effects": {"type": "array", "items": effect},
        "possible_failure_causes": {"type": "array", "items": claim},
        "observed_recoveries": {"type": "array", "items": claim},
        "grounded_claims": {"type": "array", "items": claim},
        "inferred_claims": {"type": "array", "items": claim},
        "missing_evidence_flags": strings,
        "contradictory_evidence_flags": strings,
        "ambiguity_flags": strings,
        "confidence": {"type": "number"},
    })
    schema = per_window_response_schema(item)
    if expected_event_ids:
        result_schema = schema["properties"]["results"]["items"]
        result_schema["allOf"] = [
            {
                "if": {
                    "properties": {
                        "window_id": {"const": window_id},
                        "status": {"const": "capsule"},
                    },
                    "required": ["window_id", "status"],
                },
                "then": {
                    "properties": {
                        "item": {
                            "properties": {
                                "window_id": {"const": window_id},
                                "event_ids": {"const": list(event_ids)},
                            },
                            "required": ["window_id", "event_ids"],
                        },
                    },
                },
            }
            for window_id, event_ids in sorted(expected_event_ids.items())
        ]
    return schema


def _validate_claim(
    raw: Any, *, path: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(raw, Mapping) or set(raw) != _CLAIM_FIELDS:
        actual = set(raw) if isinstance(raw, Mapping) else set()
        raise SemanticResponseContractError(
            f"invalid claim schema at {path}: "
            f"missing={sorted(_CLAIM_FIELDS-actual)}; "
            f"unknown={sorted(actual-_CLAIM_FIELDS)}"
        )
    claim = dict(raw)
    for key in ("claim_id", "claim"):
        if not isinstance(claim[key], str) or not claim[key]:
            raise SemanticResponseContractError(
                f"claim {key} must be a non-empty string at {path}"
            )
    if (
        not isinstance(claim["event_ids"], list)
        or not claim["event_ids"]
        or any(
            not isinstance(event_id, str) or not event_id
            for event_id in claim["event_ids"]
        )
    ):
        raise SemanticResponseContractError(
            f"claim event_ids must be non-empty strings at {path}"
        )
    if not isinstance(claim["inferred"], bool):
        raise SemanticResponseContractError(
            f"claim inferred must be boolean at {path}"
        )
    confidence = claim["confidence"]
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(float(confidence))
        or not 0 <= float(confidence) <= 1
    ):
        raise SemanticResponseContractError(
            f"claim confidence must be finite and in [0,1] at {path}"
        )
    try:
        canonical, receipt = normalize_claim_type(claim["claim_type"])
    except ValueError as exc:
        raise SemanticResponseContractError(
            f"claim_type contract violation at {path}: {exc}"
        ) from exc
    claim["claim_type"] = canonical
    return claim, {"claim_path": path, **receipt}


def _validate_capsule_item(
    item: Mapping[str, Any], *,
    normalization_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if set(item) != _CAPSULE_SEMANTIC_FIELDS:
        raise SemanticResponseContractError(
            "invalid live capsule-extraction item schema: "
            f"missing={sorted(_CAPSULE_SEMANTIC_FIELDS-set(item))}; "
            f"unknown={sorted(set(item)-_CAPSULE_SEMANTIC_FIELDS)}"
        )
    if not isinstance(item["window_id"], str) or not item["window_id"]:
        raise SemanticResponseContractError("capsule window_id is required")
    if not isinstance(item["event_ids"], list) or not item["event_ids"]:
        raise SemanticResponseContractError(
            "capsule event_ids must be a non-empty list"
        )
    for key in _CAPSULE_SEMANTIC_FIELDS - {
        "window_id", "event_ids", "summary", "confidence",
    }:
        if not isinstance(item[key], list):
            raise SemanticResponseContractError(
                f"capsule {key} must be a list"
            )
    if not isinstance(item["summary"], Mapping):
        raise SemanticResponseContractError(
            "capsule summary must be an object"
        )
    if not isinstance(item["confidence"], (int, float)):
        raise SemanticResponseContractError(
            "capsule confidence must be numeric"
        )
    validated = dict(item)
    receipts = normalization_receipts if normalization_receipts is not None else []
    for field in _CLAIM_COLLECTION_FIELDS:
        normalized_claims = []
        for index, raw_claim in enumerate(item[field]):
            claim, receipt = _validate_claim(
                raw_claim,
                path=f"{item['window_id']}.{field}[{index}]",
            )
            normalized_claims.append(claim)
            receipts.append(receipt)
        validated[field] = normalized_claims
    return validated


def _validate_capsule_extraction(
    raw: Mapping[str, Any], *,
    expected_window_ids: set[str] | None = None,
    normalization_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if expected_window_ids is None:
        results = raw.get("results") if isinstance(raw, Mapping) else None
        expected_window_ids = {
            str(item.get("window_id"))
            for item in (results or ())
            if isinstance(item, Mapping) and item.get("window_id")
        }
    receipts: list[dict[str, Any]] = []
    validated = validate_per_window_response(
        raw, expected_window_ids=expected_window_ids,
        item_validator=lambda item: _validate_capsule_item(
            item, normalization_receipts=receipts
        ),
    )
    if normalization_receipts is not None:
        normalization_receipts.extend(receipts)
    return validated


def _validate_capsule_extraction_linkage(
    raw: Mapping[str, Any],
    *,
    expected_event_ids: Mapping[str, Sequence[str]],
    normalization_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate immutable window/event linkage inside the retry boundary."""
    validated = _validate_capsule_extraction(
        raw, expected_window_ids=set(expected_event_ids),
        normalization_receipts=normalization_receipts,
    )
    for result in validated["results"]:
        if result["status"] != "capsule":
            continue
        item = result["item"]
        if item["window_id"] != result["window_id"]:
            raise SemanticResponseContractError(
                "capsule item changed immutable window linkage: "
                f"{result['window_id']}"
            )
        expected = list(expected_event_ids[item["window_id"]])
        if list(item["event_ids"]) != expected:
            raise SemanticResponseContractError(
                "capsule output changed immutable event linkage: "
                f"{item['window_id']}"
            )
    return validated


class _NoFallbackCapsuleBackend(CapsuleSemanticBackend):
    """Metadata carrier; extraction is supplied only by the real model call."""

    backend_id = "openai-reviewed-capsule-builder-v2"
    model = "gpt-4o-mini"

    def extract(self, prepared_episode: Mapping[str, Any]) -> dict[str, Any]:
        raise RuntimeError("deterministic capsule semantic fallback is disabled")


def _predicate_errors(candidate: CandidateBindingExperience) -> list[str]:
    errors: list[str] = []
    required = {
        "predicate_id", "feature_key", "operator", "expected_value",
        "target_binding", "temporal_scope", "required", "confidence",
        "source_capsule_ids", "ambiguity_behavior", "schema_version",
    }
    predicates = []
    condition = candidate.condition
    for value in condition.values():
        predicates.extend(value if isinstance(value, list) else [value])
    predicates.extend((candidate.satisfaction, candidate.violation))
    predicates.extend((
        candidate.binding_policy.get("downgrade_conditions"),
        candidate.binding_policy.get("release_conditions"),
    ))
    for index, predicate in enumerate(predicates):
        if not isinstance(predicate, Mapping):
            errors.append(f"predicate_{index}_not_object")
            continue
        missing = required - set(predicate)
        if missing:
            errors.append(f"predicate_{index}_missing:{sorted(missing)}")
        if predicate.get("schema_version") != "aeb.executable_predicate.v1":
            errors.append(f"predicate_{index}_unsupported_schema")
        if not predicate.get("feature_key"):
            errors.append(f"predicate_{index}_missing_feature_key")
        if not isinstance(predicate.get("temporal_scope"), Mapping):
            errors.append(f"predicate_{index}_invalid_temporal_scope")
    return errors


def _candidate_validator(
    allowed_templates: Mapping[str, Mapping[str, Any]],
):
    def validate(raw: Mapping[str, Any]) -> dict[str, Any]:
        def validate_item(item: Mapping[str, Any]) -> dict[str, Any]:
            candidate = CandidateBindingExperience.from_dict(item)
            errors = _predicate_errors(candidate)
            if errors:
                raise SemanticResponseContractError(";".join(errors))
            expected = allowed_templates.get(candidate.candidate_id)
            if expected is None:
                raise SemanticResponseContractError(
                    "candidate was not derived from supplied capsules"
                )
            if dict(item) != dict(expected):
                raise SemanticResponseContractError(
                    "semantic review changed grounded candidate template"
                )
            return candidate.to_dict()
        return validate_semantic_envelope(raw, item_validator=validate_item)
    return validate


def _candidate_selection_provider_schema(
    allowed_candidate_ids: Sequence[str],
    *,
    task_bound: int = MAX_CAPSULES_PER_TASK,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bound final induction output to a decision over immutable templates.

    Candidate templates still contain the full Binding Experience semantics
    and evidence.  The provider now returns only its selection; the trusted
    local validator materializes the selected templates losslessly.
    """
    candidate_ids = list(dict.fromkeys(str(item) for item in allowed_candidate_ids))
    if not candidate_ids:
        raise ValueError("candidate selection schema requires candidate IDs")
    if len(candidate_ids) > task_bound:
        raise ValueError("candidate selection cardinality exceeds method bound")
    if task_bound != MAX_CAPSULES_PER_TASK and int(task_bound) <= 0:
        raise ValueError("candidate selection task bound must be positive")
    schema = _strict_object({
        "status": {"type": "string", "enum": ["ok", "abstain"]},
        "selected_candidate_ids": {
            "type": "array",
            "items": {"type": "string", "enum": candidate_ids},
        },
    })
    return schema, {
        "schema_version": CANDIDATE_SELECTION_RESPONSE_SCHEMA,
        "provider_output_fields": ["status", "selected_candidate_ids"],
        "allowed_candidate_ids": candidate_ids,
        "maximum_selection_cardinality": len(candidate_ids),
        "structural_maximum_candidate_domain": int(task_bound),
        "provider_schema_cardinality_constraint": (
            "item enum; raw/canonical cardinality, status relationship, and "
            "deterministic set canonicalization are enforced by the trusted "
            "local validator because the repository's "
            "exercised cross-provider schema subset excludes minItems, "
            "maxItems, uniqueItems, if, and then"
        ),
        "candidate_semantics_location": (
            "immutable candidate_templates in request; selected templates are "
            "materialized locally by exact candidate_id lookup"
        ),
        "candidate_fields_removed_from_persistent_semantics": [],
    }


def _candidate_selection_validator(
    allowed_templates: Mapping[str, Mapping[str, Any]],
    canonicalization_receipts: list[dict[str, Any]] | None = None,
    *,
    task_bound: int = MAX_CAPSULES_PER_TASK,
):
    """Validate a selection SET, canonicalize it, and expand exact templates."""
    allowed = {str(key): dict(value) for key, value in allowed_templates.items()}
    if len(allowed) > task_bound:
        raise ValueError("candidate selection cardinality exceeds method bound")

    def validate(raw: Mapping[str, Any]) -> dict[str, Any]:
        required = {"status", "selected_candidate_ids"}
        if set(raw) != required:
            raise SemanticResponseContractError(
                "candidate selection envelope fields mismatch: "
                f"missing={sorted(required-set(raw))}; "
                f"unknown={sorted(set(raw)-required)}"
            )
        status = raw["status"]
        selected = raw["selected_candidate_ids"]
        if status not in {"ok", "abstain"}:
            raise SemanticResponseContractError(
                "candidate selection status must be exactly ok or abstain"
            )
        if not isinstance(selected, list) or any(
            not isinstance(item, str) for item in selected
        ):
            raise SemanticResponseContractError(
                "selected_candidate_ids must be an array of strings"
            )
        unknown = [item for item in selected if item not in allowed]
        if unknown:
            raise SemanticResponseContractError(
                f"candidate selection contains unknown IDs: {unknown}"
            )
        selected_members = set(selected)
        canonical = [item for item in allowed if item in selected_members]
        if len(canonical) > min(len(allowed), task_bound):
            raise SemanticResponseContractError(
                "canonical candidate selection exceeds grounded template cardinality"
            )
        if status == "abstain" and canonical:
            raise SemanticResponseContractError(
                "candidate abstention requires selected_candidate_ids == []"
            )
        if status == "ok" and not canonical:
            raise SemanticResponseContractError(
                "candidate ok response requires at least one candidate_id"
            )
        if canonicalization_receipts is not None:
            events = []
            if len(canonical) != len(selected):
                events.append("DUPLICATE_SET_MEMBERS_REMOVED")
            if canonical != list(dict.fromkeys(selected)):
                events.append("REFERENCE_ORDER_CANONICALIZED")
            canonicalization_receipts.append({
                "schema_version": "aeb.reference_canonicalization_receipt.v1",
                "owner_path": "experience_induction.selected_candidate_ids",
                "semantic_classification": "SET",
                "raw_provider_references": list(selected),
                "canonical_references": list(canonical),
                "raw_transport_cardinality": len(selected),
                "canonical_semantic_cardinality": len(canonical),
                "canonicalization": (
                    "REFERENCE_SET_CANONICALIZED" if events
                    else "REFERENCE_SET_ALREADY_CANONICAL"
                ),
                "canonicalization_events": events,
                "semantic_membership_preserved": True,
            })
        return {
            "status": status,
            "items": [dict(allowed[item]) for item in canonical],
        }

    return validate


def _candidate_review_request(
    *, task_id: str, benchmark: str,
    templates: Mapping[str, Mapping[str, Any]],
    task_bound: int = MAX_CAPSULES_PER_TASK,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the unchanged semantic review with a compact output contract."""
    candidate_schema, schema_audit = _candidate_selection_provider_schema(
        tuple(templates), task_bound=task_bound
    )
    request = _sanitize_external({
        "task_id": task_id,
        "benchmark": benchmark,
        "candidate_templates": [dict(item) for item in templates.values()],
        "required_output_schema": {
            "status": "exactly ok or abstain",
            "selected_candidate_ids": (
                "IDs copied exactly from candidate_templates; membership is "
                "a set canonicalized locally; one or more for ok and empty "
                "for abstain"
            ),
            "additional_top_level_fields": False,
        },
        "candidate_abstention_semantics": {
            "meaning": (
                "grounded capsules do not support a reusable structured "
                "Binding Experience"
            ),
            "audit_reason_when_abstaining": (
                CandidateAbstentionReason
                .INSUFFICIENT_REUSABLE_SUPPORT.value
            ),
        },
        "instruction": (
            "Independently review the supplied complete candidate templates. "
            "Select only naturally supported templates. Return their exact "
            "candidate_id values, without rewriting any template "
            "field. Return abstain when none is supported, using exactly "
            "{\"status\":\"abstain\",\"selected_candidate_ids\":[]}. "
            "Guarded binding actions in a template are deterministic policy "
            "structure; never change the semantic judgment, fabricate "
            "evidence, or alter IDs."
        ),
        "_response_json_schema": candidate_schema,
    })
    return request, schema_audit


def _atomic_review_provider_schema() -> dict[str, Any]:
    """Smallest provider contract for one runtime-owned evidence group."""
    return _strict_object({
        "decision": {"type": "string", "enum": ["ACCEPT", "REJECT"]},
    })


def _atomic_review_validator(raw: Mapping[str, Any]) -> dict[str, str]:
    if set(raw) != {"decision"}:
        raise SemanticResponseContractError(
            "atomic review fields must be exactly ['decision']"
        )
    decision = raw.get("decision")
    if decision not in {"ACCEPT", "REJECT"}:
        raise SemanticResponseContractError(
            "atomic review decision must be exactly ACCEPT or REJECT"
        )
    return {"decision": str(decision)}


def _atomic_candidate_review_request(
    *, task_id: str, benchmark: str, template: Mapping[str, Any],
    group_index: int, group_count: int,
) -> dict[str, Any]:
    """Review exactly one locally selected canonical evidence group.

    Group identity is runtime-owned request context.  The provider cannot
    author, echo, select, or remap it because the response has one controlled
    decision field and no identity field.
    """
    capsule_ids = tuple(sorted(
        str(item) for item in template.get("supporting_capsule_ids", ())
    ))
    return _sanitize_external({
        "task_id": task_id,
        "benchmark": benchmark,
        "runtime_revision": RUNTIME_REVISION_ID,
        "runtime_owned_evidence_group": {
            "canonical_group_index": group_index,
            "canonical_group_count": group_count,
            "canonical_identity_sha256": stable_hash(capsule_ids),
            "supporting_capsule_ids": list(capsule_ids),
        },
        "candidate_template": dict(template),
        "required_output_schema": {
            "decision": "exactly ACCEPT or REJECT",
            "provider_group_identity_field": "PROHIBITED",
            "additional_top_level_fields": False,
        },
        "instruction": (
            "Review exactly this one runtime-selected evidence group. Decide "
            "whether its immutable grounded candidate template is naturally "
            "supported. Return exactly {\"decision\":\"ACCEPT\"} or "
            "{\"decision\":\"REJECT\"}. Do not echo, select, reconstruct, "
            "or author any group or candidate identity. Never rewrite the "
            "template, fabricate evidence, or infer approval from uncertainty."
        ),
        "_response_json_schema": _atomic_review_provider_schema(),
    })


def _review_candidate_templates_atomically(
    *, manager: SemanticBackendManager, task_id: str, benchmark: str,
    templates: Mapping[str, Mapping[str, Any]], model: str,
    per_call_input_limit: int,
    task_bound: int = MAX_CAPSULES_PER_TASK,
) -> dict[str, Any]:
    """Give every canonical group one review call and one local terminal state."""
    from .anti_leakage import validate_learning_payload

    requests: list[dict[str, Any]] = []
    preflights: list[dict[str, Any]] = []
    statuses: list[dict[str, Any]] = []
    accepted: dict[str, dict[str, Any]] = {}
    schema_compilation = {
        "schema_version": ATOMIC_REVIEW_RESPONSE_SCHEMA,
        "runtime_revision": RUNTIME_REVISION_ID,
        "provider_output_fields": ["decision"],
        "provider_output_codes": ["ACCEPT", "REJECT"],
        "provider_authored_group_identity": False,
        "canonical_group_count": len(templates),
        "maximum_group_count": int(task_bound),
        "one_group_per_provider_call": True,
        "provider_failure_semantics": (
            "REVIEW_REJECTED_PROVIDER_FAILURE for affected group only"
        ),
    }
    for group_index, (candidate_id, raw_template) in enumerate(
        sorted(templates.items()), 1
    ):
        template = dict(raw_template)
        request = _atomic_candidate_review_request(
            task_id=task_id, benchmark=benchmark, template=template,
            group_index=group_index, group_count=len(templates),
        )
        requests.append(request)
        validate_learning_payload(
            request,
            context="live_aeb_learning.atomic_candidate_review_request",
        )
        preflights.append(_provider_attempt_preflight(
            request, model=model, max_input_tokens=per_call_input_limit,
        ))
        capsule_ids = list(template["supporting_capsule_ids"])
        try:
            reviewed_group = manager.structured_call(
                "semantic_review", request, _atomic_review_validator,
            )
        except (json.JSONDecodeError, SemanticResponseContractError) as exc:
            statuses.append({
                "runtime_owned_candidate_id": candidate_id,
                "runtime_owned_capsule_ids": capsule_ids,
                "terminal_status": "REVIEW_REJECTED_PROVIDER_FAILURE",
                "provider_authored_group_identity": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            continue
        decision = reviewed_group["decision"]
        terminal = (
            "REVIEW_ACCEPTED" if decision == "ACCEPT"
            else "REVIEW_REJECTED"
        )
        statuses.append({
            "runtime_owned_candidate_id": candidate_id,
            "runtime_owned_capsule_ids": capsule_ids,
            "terminal_status": terminal,
            "provider_authored_group_identity": False,
            "error_type": None,
            "error": None,
        })
        if terminal == "REVIEW_ACCEPTED":
            accepted[candidate_id] = template
    if (
        len(statuses) != len(templates)
        or any(
            item["terminal_status"] not in {
                "REVIEW_ACCEPTED", "REVIEW_REJECTED",
                "REVIEW_REJECTED_PROVIDER_FAILURE",
            }
            for item in statuses
        )
    ):
        raise RuntimeError(
            "runtime r2 left an evidence group without terminal status"
        )
    return {
        "requests": requests,
        "preflights": preflights,
        "terminal_statuses": statuses,
        "accepted_templates": accepted,
        "schema_compilation": schema_compilation,
    }


def _bounded_value(
    value: Any, *, string_limit: int = 1_000,
    path: str = "$", truncation_flags: list[str] | None = None,
) -> Any:
    """Bound excerpts while recording every truncation location."""
    flags = truncation_flags if truncation_flags is not None else []
    if isinstance(value, Mapping):
        return {
            str(key): _bounded_value(
                item, string_limit=string_limit,
                path=f"{path}.{key}", truncation_flags=flags,
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _bounded_value(
                item, string_limit=string_limit,
                path=f"{path}[{index}]", truncation_flags=flags,
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, str) and len(value) > string_limit:
        flags.append(path)
        return value[:string_limit] + (
            f"...[TRUNCATED:{len(value)-string_limit}_CHARS]"
        )
    return value


def _prepare_event_catalog(
    view: Any, windows: Sequence[EpisodeWindow],
) -> dict[str, dict[str, Any]]:
    referenced_ids = {
        event_id
        for window in windows
        for event_id in (
            tuple(window.event_ids)
            + tuple(window.prior_context_event_ids)
            + tuple(window.subsequent_context_event_ids)
        )
    }
    detailed_ids = {
        event_id
        for window in windows
        for event_id in (
            tuple(window.representative_event_ids)
            + tuple(window.prior_context_event_ids)
            + tuple(window.subsequent_context_event_ids)
        )
    }
    catalog: dict[str, dict[str, Any]] = {}
    for event_id in sorted(
        referenced_ids, key=lambda value: view.get_event(value).sequence_index
    ):
        event = view.get_event(event_id)
        flags: list[str] = []
        excerpt = (
            _bounded_value(
                event.normalized_payload, truncation_flags=flags
            )
            if event_id in detailed_ids
            else None
        )
        common = {
            "event_id": event_id,
            "event_type": event.event_type.value,
            "sequence_index": event.sequence_index,
            "decision_id": event.decision_id,
            "full_payload_sha256": event.payload_hash,
            # The outbound request carries a content-addressed reference, not
            # a mutable local path. The verified trajectory view retains the
            # source-ledger reference for local grounding.
            "full_payload_reference": f"sha256:{event.payload_hash}",
            "structured_status": {
                "returncode": event.normalized_payload.get("returncode"),
                "execution_status": event.normalized_payload.get(
                    "execution_status"
                ),
                "failure_status_source": event.normalized_payload.get(
                    "failure_status_source"
                ),
                "environment_exception": event.normalized_payload.get(
                    "environment_exception"
                ),
            },
            "failure_signal": event.failure_signal,
            "progress_signal": event.progress_signal,
            "validation_signal": event.validation_signal,
            "finalization_signal": event.finalization_signal,
        }
        compact_status = {
            key: value for key, value in common["structured_status"].items()
            if value is not None
        }
        catalog[event_id] = (
            {
                **common,
                "actor": event.actor,
                "action_role": event.action_role,
                "target_identity": event.target_identity,
                "normalized_payload_excerpt": excerpt,
                "truncated": bool(flags),
                "truncation_flags": flags,
                "payload_excerpt_omitted_as_recurrence_duplicate": False,
                "binding_action": (
                    event.binding_action.value
                    if event.binding_action else None
                ),
                "intervention_applied": event.intervention_applied,
                "ambiguity_flags": list(event.ambiguity_flags),
            }
            if event_id in detailed_ids
            else {
                "event_type": event.event_type.value,
                "sequence_index": event.sequence_index,
                "decision_id": event.decision_id,
                "full_payload_sha256": event.payload_hash,
                "full_payload_reference": f"sha256:{event.payload_hash}",
                **(
                    {"structured_status": compact_status}
                    if compact_status else {}
                ),
                **(
                    {"failure_signal": event.failure_signal}
                    if event.failure_signal is not None else {}
                ),
                **(
                    {"progress_signal": event.progress_signal}
                    if event.progress_signal is not None else {}
                ),
                **(
                    {"validation_signal": event.validation_signal}
                    if event.validation_signal is not None else {}
                ),
                **(
                    {"finalization_signal": event.finalization_signal}
                    if event.finalization_signal is not None else {}
                ),
                "payload_excerpt_omitted_as_recurrence_duplicate": True,
            }
        )
    return catalog


_SEMANTIC_OPERATIONAL_KEYS = {
    "batch_count",
    "batch_index",
    "parser_retry_count",
    "physical_model_call_count",
    "provider_attempt",
    "provider_attempt_index",
    "provider_call",
    "provider_request_id",
    "schema_compliance_retry",
}


def _semantic_projection(value: Any) -> Any:
    """Remove transport/retry metadata from deterministic semantic hashes."""
    if isinstance(value, Mapping):
        return {
            str(key): _semantic_projection(item)
            for key, item in sorted(value.items(), key=lambda row: str(row[0]))
            if str(key) not in _SEMANTIC_OPERATIONAL_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_semantic_projection(item) for item in value]
    return value


def _event_semantic_projection(event: Any) -> dict[str, Any]:
    """Canonical event graph row, independent of packaging and provider calls."""
    return {
        "event_id": event.event_id,
        "event_type": event.event_type.value,
        "sequence_index": event.sequence_index,
        "decision_id": event.decision_id,
        "actor": event.actor,
        "action_role": event.action_role,
        "target_identity": event.target_identity,
        "payload_hash": event.payload_hash,
        "preceding_event_ids": list(event.preceding_event_ids),
        "producing_action_event_id": event.producing_action_event_id,
        "resulting_observation_event_id": event.resulting_observation_event_id,
        "binding_decision_id": event.binding_decision_id,
        "binding_action": (
            event.binding_action.value if event.binding_action else None
        ),
        "intervention_applied": event.intervention_applied,
        "material_state_change": event.material_state_change,
        "progress_signal": event.progress_signal,
        "failure_signal": event.failure_signal,
        "validation_signal": event.validation_signal,
        "finalization_signal": event.finalization_signal,
        "retrieved_experience_ids": list(event.retrieved_experience_ids),
        "activated_experience_ids": list(event.activated_experience_ids),
    }


def _attach_immutable_semantic_linkage(
    view: Any,
    prepared_windows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Authenticate episode ownership before any batching or provider retry."""
    event_rows = [
        _event_semantic_projection(event) for event in view.events
    ]
    all_event_semantic_hashes = {
        row["event_id"]: stable_hash({
            "schema_version": IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA,
            "event": row,
        })
        for row in event_rows
    }
    event_graph_hash = stable_hash({
        "schema_version": IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA,
        "task_id": view.events[0].task_id,
        "trajectory_id": view.events[0].trajectory_id,
        "events": event_rows,
    })
    cycle_hashes = {
        str(cycle["decision_cycle_id"]): stable_hash({
            "schema_version": IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA,
            "binding_cycle": _semantic_projection(cycle),
        })
        for cycle in view.task_context.get("binding_decision_cycles", ())
    }
    output: list[dict[str, Any]] = []
    episode_contracts: dict[str, dict[str, Any]] = {}
    for raw_window in prepared_windows:
        window = dict(raw_window)
        primary_ids = list(window["event_ids"])
        prior_ids = list(window.get("prior_context_event_ids", ()))
        subsequent_ids = list(
            window.get("subsequent_context_event_ids", ())
        )
        referenced_ids = list(dict.fromkeys(
            primary_ids + prior_ids + subsequent_ids
        ))
        referenced_cycle_ids = sorted({
            str(view.get_event(event_id).decision_id)
            for event_id in referenced_ids
            if view.get_event(event_id).decision_id is not None
            and str(view.get_event(event_id).decision_id) in cycle_hashes
        })
        semantic_window = {
            key: value for key, value in window.items()
            if key not in {
                "episode_semantic_hash", "event_graph_hash",
                "binding_cycle_semantic_hashes",
            }
        }
        episode_semantic_hash = stable_hash({
            "schema_version": IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA,
            "window": _semantic_projection(semantic_window),
            "referenced_event_semantic_hashes": [
                [event_id, all_event_semantic_hashes[event_id]]
                for event_id in referenced_ids
            ],
            "binding_cycle_semantic_hashes": {
                cycle_id: cycle_hashes[cycle_id]
                for cycle_id in referenced_cycle_ids
            },
        })
        window.update({
            "episode_semantic_hash": episode_semantic_hash,
            "event_graph_hash": event_graph_hash,
            "binding_cycle_semantic_hashes": {
                cycle_id: cycle_hashes[cycle_id]
                for cycle_id in referenced_cycle_ids
            },
        })
        output.append(window)
        episode_contracts[str(window["window_id"])] = {
            "episode_semantic_hash": episode_semantic_hash,
            "response_event_ids": primary_ids,
            "non_owning_prior_context_event_ids": prior_ids,
            "non_owning_subsequent_context_event_ids": subsequent_ids,
        }
    contract_event_ids = set()
    for episode in episode_contracts.values():
        contract_event_ids.update(episode["response_event_ids"])
        contract_event_ids.update(
            episode["non_owning_prior_context_event_ids"]
        )
        contract_event_ids.update(
            episode["non_owning_subsequent_context_event_ids"]
        )
    contract = {
        "schema_version": IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA,
        "event_graph_hash": event_graph_hash,
        "event_semantic_hashes": {
            event_id: all_event_semantic_hashes[event_id]
            for event_id in sorted(contract_event_ids)
        },
        "binding_cycle_semantic_hashes": cycle_hashes,
        "episodes": episode_contracts,
    }
    contract["semantic_contract_hash"] = stable_hash(contract)
    return output, contract


def _prepare_windows(
    extractor: EvidenceCapsuleExtractor, view: Any,
    windows: Sequence[EpisodeWindow],
    binding_events: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[dict[str, Any]], dict[str, EpisodeWindow]]:
    del extractor  # construction remains separate from semantic packaging
    catalog = _prepare_event_catalog(view, windows)
    projected_binding_cycles = {
        str(item["decision_cycle_id"]): dict(item)
        for item in view.task_context.get("binding_decision_cycles", ())
        if item.get("schema_version") == "aeb.learner_binding_projection.v1"
    }
    delivered_projected_cycle_ids: set[str] = set()
    prepared_windows: list[dict[str, Any]] = []
    by_id: dict[str, EpisodeWindow] = {}
    for window in windows:
        by_id[window.episode_id] = window
        events = [view.get_event(event_id) for event_id in window.event_ids]
        decision_ids = {
            item.decision_id for item in events if item.decision_id is not None
        }
        represented_event_ids = set(window.event_ids)
        represented_event_ids.update(window.representative_event_ids)
        represented_event_ids.update(
            event_id
            for occurrence in window.occurrence_event_ids
            for event_id in occurrence
        )
        represented_event_ids.update(window.prior_context_event_ids)
        represented_event_ids.update(window.subsequent_context_event_ids)
        represented_cycle_ids = sorted({
            str(view.get_event(event_id).decision_id)
            for event_id in represented_event_ids
            if view.get_event(event_id).decision_id is not None
            and str(view.get_event(event_id).decision_id)
            in projected_binding_cycles
        })
        represented_cycle_ids = [
            cycle_id for cycle_id in represented_cycle_ids
            if cycle_id not in delivered_projected_cycle_ids
        ]
        delivered_projected_cycle_ids.update(represented_cycle_ids)
        window_binding_events = [
            dict(item) for item in binding_events
            if item.get("decision_id") in decision_ids
        ]
        proposed = [
            item.event_id for item in events
            if item.event_type is RuntimeEventType.ACTION_PROPOSED
        ]
        executed = [
            item.event_id for item in events
            if item.event_type is RuntimeEventType.ACTION_EXECUTED
        ]
        observations = [
            item for item in events
            if item.event_type is RuntimeEventType.OBSERVATION_RECEIVED
        ]
        statuses = [{
            "observation_event_id": item.event_id,
            "returncode": item.normalized_payload.get("returncode"),
            "execution_status": item.normalized_payload.get(
                "execution_status"
            ),
            "failure_signal": item.failure_signal,
            "failure_status_source": item.normalized_payload.get(
                "failure_status_source"
            ),
            "environment_exception": item.normalized_payload.get(
                "environment_exception"
            ),
        } for item in observations]
        ambiguity = sorted({
            flag for item in events for flag in item.ambiguity_flags
        })
        truncated = sorted({
            event_id for event_id in window.event_ids
            if catalog[event_id].get("truncated", False)
        })
        prepared = {
            "window_id": window.episode_id,
            "episode_type": window.episode_type.value,
            "target_identity": window.target_identity,
            "event_ids": list(window.event_ids),
            "representative_event_ids": list(
                window.representative_event_ids
            ),
            "occurrence_event_ids": [
                list(item) for item in window.occurrence_event_ids
            ],
            "recurrence_count": window.recurrence_count,
            "first_sequence_index": window.first_sequence_index,
            "last_sequence_index": window.last_sequence_index,
            "outcome_variation": list(window.outcome_variation),
            "proposed_action_event_ids": proposed,
            "executed_action_event_ids": executed,
            "immediate_observation_event_ids": [
                item.event_id for item in observations
            ],
            "structured_environment_status": statuses,
            "prior_context_event_ids": list(
                window.prior_context_event_ids
            ),
            "subsequent_context_event_ids": list(
                window.subsequent_context_event_ids
            ),
            "task_outcome_included": window.task_outcome_included,
            "ambiguity_flags": ambiguity,
            "truncation_flags": [
                f"payload_excerpt_truncated:{item}" for item in truncated
            ],
            "semantic_group_key": window.semantic_group_key,
            "binding_event_ids": [
                item["binding_event_id"] for item in window_binding_events
            ],
            "binding_events": window_binding_events,
        }
        if projected_binding_cycles:
            prepared.update({
                "binding_cycle_ids": represented_cycle_ids,
                "binding_cycles": [
                    projected_binding_cycles[cycle_id]
                    for cycle_id in represented_cycle_ids
                ],
            })
        prepared_windows.append(prepared)
    linked_windows, _ = _attach_immutable_semantic_linkage(
        view, prepared_windows
    )
    return linked_windows, by_id


def _deterministic_binding_effects(
    view: Any, window: EpisodeWindow,
    binding_events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Link real Binder chains to ordinary action/observation evidence.

    This deliberately reports observed associations, never causal credit.  The
    semantic extractor still describes ordinary execution, while exact Binder
    identities and post-observation flags come only from the runtime ledger.
    """
    events = [view.get_event(event_id) for event_id in window.event_ids]
    by_decision: dict[str, list[Any]] = {}
    for event in events:
        if event.decision_id is not None:
            by_decision.setdefault(event.decision_id, []).append(event)
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for fact in binding_events:
        decision_id = str(fact.get("decision_id") or "")
        if decision_id not in by_decision:
            continue
        identity = str(
            fact.get("binding_decision_id")
            or fact.get("global_binding_plan_id")
            or fact.get("experience_id")
            or fact.get("binding_event_id")
        )
        groups.setdefault((decision_id, identity), []).append(fact)

    output: list[dict[str, Any]] = []
    priority = {
        "BINDING_RELEASED": BindingAction.RELEASE.value,
        "BINDING_DOWNGRADED": BindingAction.DOWNGRADE.value,
    }
    for (decision_id, identity), facts in sorted(groups.items()):
        event_types = {str(item.get("event_type")) for item in facts}
        action = next((
            value for event_type, value in priority.items()
            if event_type in event_types
        ), None)
        if action is None:
            action = next((
                str(item["binding_action"]) for item in reversed(facts)
                if item.get("binding_action")
            ), BindingAction.NOOP.value)
        if action == BindingAction.NOOP.value:
            continue
        decision_events = by_decision[decision_id]
        proposed = next((
            item for item in decision_events
            if item.event_type is RuntimeEventType.ACTION_PROPOSED
        ), None)
        executed = next((
            item for item in decision_events
            if item.event_type is RuntimeEventType.ACTION_EXECUTED
        ), None)
        observations = [
            item for item in decision_events
            if item.event_type is RuntimeEventType.OBSERVATION_RECEIVED
        ]
        if proposed is None or executed is None or not observations:
            continue
        post = next((
            item for item in reversed(facts)
            if item.get("event_type") == "POST_BINDING_OBSERVATION_LINKED"
        ), None)
        post_facts = dict(
            (post or {}).get("immediate_runtime_facts") or {}
        )
        considered_facts = [
            dict(item.get("immediate_runtime_facts") or {})
            for item in facts
            if item.get("event_type") == "BINDING_CONSIDERED"
        ]
        advice_followed = (
            True if "ADVICE_FOLLOWED" in event_types else
            False if "ADVICE_IGNORED" in event_types else None
        )
        blocking_loop = any(
            dict(item.get("immediate_runtime_facts") or {}).get(
                "blocking_loop_detected"
            ) is True
            for item in facts
        )
        obligation_satisfied = (
            True if any(
                str(item.get("satisfaction_result")).upper() == "TRUE"
                for item in considered_facts
            ) else None
        )
        changed = proposed.normalized_payload != executed.normalized_payload
        output.append({
            "schema_version": INTERVENTION_EFFECT_SCHEMA_VERSION,
            "binding_decision_id": str(
                next((
                    item.get("binding_decision_id") for item in facts
                    if item.get("binding_decision_id")
                ), identity)
            ),
            "experience_id": next((
                item.get("experience_id") for item in facts
                if item.get("experience_id")
            ), None),
            "binding_action": action,
            "proposed_action_event_id": proposed.event_id,
            "executed_action_event_id": executed.event_id,
            "pre_intervention_state_event_ids": [proposed.event_id],
            "post_intervention_event_ids": [
                item.event_id for item in observations
            ],
            "immediate_effect": (
                f"Observed {action} binding; proposed and executed actions "
                + ("differed." if changed else "were identical.")
            ),
            "delayed_effect": None,
            "progress_after_intervention": post_facts.get("progress"),
            "failure_after_intervention": post_facts.get("failure"),
            "blocking_loop_detected": (
                True if blocking_loop else None
            ),
            "recovery_observed": (
                True if post_facts.get("progress") is True
                and post_facts.get("failure") is not True else None
            ),
            "obligation_satisfied": obligation_satisfied,
            "false_positive_signal": next((
                dict(item.get("immediate_runtime_facts") or {}).get(
                    "false_positive_signal"
                ) for item in facts
                if dict(item.get("immediate_runtime_facts") or {}).get(
                    "false_positive_signal"
                ) is not None
            ), None),
            "effect_confidence": 1.0,
            "ambiguity_flags": sorted({
                flag for item in facts
                for flag in item.get("ambiguity_flags", ())
            }),
            "advice_followed": advice_followed,
            "binding_event_ids": [
                str(item["binding_event_id"]) for item in facts
            ],
        })
    return output


def _augment_binding_windows(
    segmenter: DeterministicEpisodeSegmenter, view: Any,
    windows: Sequence[EpisodeWindow],
    binding_events: Sequence[Mapping[str, Any]],
) -> tuple[EpisodeWindow, ...]:
    """Ensure a neutral-but-real binding decision has an extractable episode."""
    relevant_decisions = {
        str(item.get("decision_id"))
        for item in binding_events
        if item.get("decision_id") is not None
        and (
            item.get("binding_action") not in {None, BindingAction.NOOP.value}
            or item.get("event_type") in {
                "BINDING_DOWNGRADED", "BINDING_RELEASED",
            }
        )
    }
    relevant_decisions.update(
        str(item["decision_cycle_id"])
        for item in view.task_context.get("binding_decision_cycles", ())
        if item.get("schema_version") == "aeb.learner_binding_projection.v1"
    )
    projected_decisions = {
        str(item["decision_cycle_id"])
        for item in view.task_context.get("binding_decision_cycles", ())
        if item.get("schema_version") == "aeb.learner_binding_projection.v1"
    }
    covered_event_ids: set[str] = {
        event_id for window in windows for event_id in window.event_ids
    }
    if projected_decisions:
        for window in windows:
            covered_event_ids.update(window.representative_event_ids)
            covered_event_ids.update(window.prior_context_event_ids)
            covered_event_ids.update(window.subsequent_context_event_ids)
            covered_event_ids.update(
                event_id
                for occurrence in window.occurrence_event_ids
                for event_id in occurrence
            )
    covered = {
        view.get_event(event_id).decision_id
        for event_id in covered_event_ids
        if view.get_event(event_id).decision_id is not None
    }
    additions = []
    for decision_id in sorted(relevant_decisions - covered):
        unit = tuple(
            item for item in view.events if item.decision_id == decision_id
        )
        if not unit:
            continue
        additions.append(segmenter._window(
            view, kind=EpisodeType.INTERVENTION_EPISODE,
            primary_units=(unit,), representative_units=(unit,),
            reasons=("task_local_binding_event_chain",),
        ))
    return tuple(sorted(
        tuple(windows) + tuple(additions),
        key=lambda item: (
            item.first_sequence_index
            if item.first_sequence_index is not None else 10**12,
            item.episode_type.value,
            item.episode_id,
        ),
    ))


def prepare_bounded_provider_windows(
    view: Any, windows: Sequence[EpisodeWindow], *,
    extractor: Any, binding_events: Sequence[Mapping[str, Any]] = (),
    initial_batch_limit: int, per_call_input_limit: int,
    decomposition_headroom_tokens: int = 0,
    maximum_extraction_batches: int | None = None,
    maximum_owned_events: int | None = None,
    model: str = "gpt-4o-mini",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], tuple[list[dict[str, Any]], ...], dict[str, Any]]:
    """Prepare provider-bound learner windows, decomposing oversized ones.

    This is the single authoritative path from deterministic episode windows to
    provider-safe batches.  It is deliberately a pure function of frozen
    evidence so it can be exercised offline for the position-152 recovery
    evidence without any provider call.
    """
    prepared_windows, window_by_id = _prepare_windows(
        extractor, view, windows, binding_events
    )
    event_catalog = _prepare_event_catalog(view, windows)
    def _link_children(children):
        linked, _contract = _attach_immutable_semantic_linkage(view, children)
        return linked

    def _request_estimate(child):
        """The exact quantity the per-call guard bounds.

        The authoritative guard bounds the *largest permitted attempt form*,
        i.e. the worse of the initial request and its compliance retry, so the
        decomposition must converge on that same quantity.

        A window whose owned-event domain violates the frozen request-local
        reference domain bound cannot even be turned into a request; that is an
        over-bound condition (never "safe"), so it is reported as such instead
        of aborting the decomposition.
        """

        try:
            request = _capsule_extraction_requests(view, [[child]], event_catalog)[0]
        except ValueError as exc:
            if "owned event domain" in str(exc):
                return 10 ** 9
            raise
        return _provider_attempt_preflight(
            request, model=model, max_input_tokens=10 ** 9,
        )["maximum_attempt_estimate_tokens"]

    prepared_windows, window_by_id, decomposition = (
        decompose_oversized_prepared_windows(
            view, prepared_windows, window_by_id, event_catalog,
            provider_bound_tokens=min(initial_batch_limit, per_call_input_limit),
            decomposition_headroom_tokens=decomposition_headroom_tokens,
            maximum_provider_windows=maximum_extraction_batches,
            maximum_owned_events=maximum_owned_events,
            request_estimator=_request_estimate,
            post_process=_link_children,
        )
    )
    # ---- mandatory certification invariant.  Every provider-bound window that
    # the decomposition stage certified safe MUST still pass the authoritative
    # per-call preflight immediately before provider construction, so a size
    # violation can never first be discovered downstream.
    uncertified = [
        {
            "window_id": window.get("window_id"),
            "authoritative_max_attempt_tokens": _request_estimate(window),
            "per_call_input_limit": int(per_call_input_limit),
        }
        for window in prepared_windows
        if _request_estimate(window) > int(per_call_input_limit)
    ]
    if uncertified:
        raise RuntimeError(
            "provider-window safety certification invariant violated: "
            + json.dumps(uncertified[:5], sort_keys=True)
        )
    batches = _window_batches(
        prepared_windows, event_catalog=event_catalog,
        max_estimated_tokens=initial_batch_limit,
    )
    return prepared_windows, window_by_id, event_catalog, batches, decomposition


def _window_batches(
    prepared_windows: Sequence[Mapping[str, Any]], *,
    event_catalog: Mapping[str, Mapping[str, Any]] | None = None,
    max_estimated_tokens: int = 128_000,
) -> tuple[list[dict[str, Any]], ...]:
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_tokens = 0
    current_event_ids: set[str] = set()
    for window in prepared_windows:
        # Shared with the oversized-window decomposition so the guard and the
        # repair can never disagree about what "bounded" means.
        bounded_tokens, referenced = _bounded_window_tokens(
            window, event_catalog, current_event_ids
        )
        if current and current_tokens + bounded_tokens > max_estimated_tokens:
            batches.append(current)
            current, current_tokens, current_event_ids = [], 0, set()
            bounded_tokens, referenced = _bounded_window_tokens(
                window, event_catalog, current_event_ids
            )
        if bounded_tokens > max_estimated_tokens:
            raise RuntimeError(
                "bounded episode exceeds per-batch token preflight: "
                f"{window.get('window_id')}:{bounded_tokens}"
            )
        current.append(dict(window))
        current_tokens += bounded_tokens
        current_event_ids.update(referenced)
    if current:
        batches.append(current)
    return tuple(batches)


_BROWSER_ACTION_TARGET_PATTERN = re.compile(
    r"\b(?:click|hover|type|press|select_option|check|uncheck)"
    r"\(\s*['\"]([^'\"]+)['\"]"
)


def _request_local_target_identities(
    window: Mapping[str, Any],
    event_catalog: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Derive an ordered target table from immutable owned evidence only.

    The table is provider-visible input. The provider can select an index but
    cannot author target identity text. Browser actions containing more than
    one primitive are decoded locally so a nested action target (for example
    the second click in a two-line action) is not lost behind the event's
    primary target field.
    """
    targets: list[str] = []

    def add(value: Any) -> None:
        if value is None or isinstance(value, (Mapping, list, tuple)):
            return
        candidate = str(value)
        if candidate and candidate not in targets:
            targets.append(candidate)

    add(window.get("target_identity"))
    for event_id in window.get("event_ids", ()):
        event = event_catalog[str(event_id)]
        add(event.get("target_identity"))
        excerpt = event.get("normalized_payload_excerpt")
        if not isinstance(excerpt, Mapping):
            continue
        for key in ("target_identity", "target_id", "bid", "element_id"):
            add(excerpt.get(key))
        action_text = excerpt.get("text")
        if isinstance(action_text, str):
            for match in _BROWSER_ACTION_TARGET_PATTERN.finditer(action_text):
                add(match.group(1))
    if len(targets) > MAX_TARGET_HANDLES:
        raise RuntimeError(
            "immutable request-local target table exceeds frozen cardinality: "
            f"{len(targets)}>{MAX_TARGET_HANDLES}"
        )
    return targets


def _capsule_extraction_requests(
    view: Any,
    batches: Sequence[Sequence[Mapping[str, Any]]],
    event_catalog: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build the exact bounded, redacted production extraction requests."""
    # Output cardinality is independent of historical input batching.  Each
    # logical episode window gets one bounded provider response.
    batches = tuple(
        (dict(window),)
        for batch in batches
        for window in batch
    )
    task_context = dict(view.task_context)
    projected_binding_cycles = task_context.get("binding_decision_cycles", ())
    if any(
        item.get("schema_version") == "aeb.learner_binding_projection.v1"
        for item in projected_binding_cycles
    ):
        source_ids = list(task_context.pop("binding_event_ids", ()))
        task_context.pop("binding_decision_cycles", None)
        compact_trajectory = str(
            task_context.pop("compact_think_action_trajectory", "")
        )
        task_context.update({
            "binding_cycle_delivery": "partitioned_by_episode_window",
            "binding_event_set_hash": stable_hash({
                "schema_version": "aeb.binding_event_id_set.v1",
                "binding_event_ids": source_ids,
            }),
            "compact_trajectory_delivery": (
                "reasoning_excerpt_in_observation_event_and_action_events"
            ),
            "compact_trajectory_hash": stable_hash(compact_trajectory),
        })
    base = {
        "task_context": task_context,
        "required_output_schema": {
            "exact_top_level_fields": [
                "s", "m", "c", "f", "q", "a",
            ],
            "capsule_status": "s=c",
            "abstention_status": "s=a",
            "additional_top_level_fields": False,
        },
        "allowed_capsule_abstention_reasons": [
            item.value for item in CapsuleAbstentionReason
        ],
        "canonical_claim_type_contract": claim_type_contract(),
        "capsule_output_contract": compact_output_contract_receipt(),
        "capsule_semantic_field_contract": compact_capsule_prompt_contract(),
        "instruction": (
            "Process exactly one bounded episode window. Extract grounded "
            "execution facts, action-to-observation results, failure, progress, "
            "recovery, validation, finalization, termination, directly observed "
            "Binding Events, obligations, supported causes, and ambiguity. "
            "Do not decide reuse or persistence, infer official success, or "
            "treat reporting-only outcomes as observed. Context events are "
            "non-owning and cannot be cited. Return exactly fields "
            "s,m,c,f,q,a; no extras. c[] base fields are {g,t,p,n,q}; "
            "add e only when the visible event domain has more than one member. "
            "g codes are "
            "p=possible_failure_causes,r=observed_recoveries,g=grounded_claims,"
            "i=inferred_claims; t codes are e=event_observed,o=task_outcome,"
            "v=violation,s=satisfaction,i=intervention_effect,c=possible_"
            "failure_cause,r=recovery,p=progress. Use no other claim type. "
            "Write a claim proposition once in c[].p and an independent flag "
            "explanation once in f[].p. A type-v claim must own inline relation "
            "metadata r={s,t,o,q,f plus conditional a/e}; a type-s claim must own "
            "inline relation metadata r={s,t,o,q plus conditional e}. Every other "
            "claim type structurally forbids r. Write each independent violation "
            "ambiguity explanation once in the owning type-v c[].r.f[]. No global "
            "text pool, text index, "
            "rationale, scratch, duplicate restatement, or unconsumed semantic "
            "object is allowed. Separate v[]/o[] arrays and cross-array claim "
            "indexes do not exist. Relation semantics are asserted only by the "
            "typed claim that owns r; do not rewrite the proposition. Relation source s "
            "codes: t=ENVIRONMENT_OR_TASK_CONTRACT,b=ACTIVE_BINDING_EXPERIENCE,"
            "e=EXECUTION_PRECONDITION,i=INFERRED_CANDIDATE_OBLIGATION. "
            "type-v r.o: o=occurred,i=imminent. type-s r.o: e=event,w=episode_window,"
            "t=task. f[].k: m=missing,c=contradictory,a=ambiguous. "
            "Select a non-empty semantic evidence SET by listing zero-based "
            "owned response_event_ids directly in e when the visible event "
            "domain has more than one "
            "member. When it has exactly one member, omit every c/r e field; "
            "the runtime materializes that sole identity after the relation is "
            "declared by emitting its owner object. References express a non-empty SET; "
            "order and duplicates do not change meaning. The runtime validates "
            "every raw index and owner, sorts/deduplicates by immutable event "
            "order, and performs any range compression locally. Do not author "
            "ranges, compression groups, hashes, ordering, or deduplication. "
            "No claim relation reference is emitted because r is inline at its "
            "typed owner. For a singleton target domain, r.t is boolean "
            "(false=absent, true=present "
            "and locally materialized); for a multi-target domain, t is null or "
            "an index. For a singleton legal violating-action domain omit a; for "
            "a multi-action domain select its request-local action index. All "
            "legal domains are listed in request_local_reference_domains and all handles are request-local. Do not emit "
            "window/event IDs, claim_id, target text, or intervention effects; "
            "local runtime materializes them. Semantic text preserves exact "
            "Unicode scalar sequences without normalization; C0/C1 controls, "
            "surrogates, U+2028, and U+2029 are forbidden. There are no "
            "field-local text, collection, range-term, or singleton-index caps. "
            "The complete compact response is limited to 9,800 UTF-8 bytes, "
            "derived from the 5,000-token output cap with 100 tokens reserved at "
            "two UTF-8 bytes/token. Each canonical event SET is bounded only by "
            "its exact visible domain N; event indexes are integers 0..N-1. "
            "Claim and target indexes are bounded by their exact local domains; "
            "q is integer 0..100. Grounded claims have n=false; inferred claims and possible "
            "causes have n=true. Type-v/type-s claims and their required inline r "
            "metadata need directly visible obligation evidence or must not be "
            "emitted. Capsule: s=c, m/q non-null, "
            "a=null. Abstention only if no reliable fact: s=a, m/q null, c/f "
            "empty, a is an allowed reason. Omission is not abstention. Never "
            "truncate, repair, or partially emit semantics."
        ),
    }
    requests = []
    for batch_index, batch in enumerate(batches):
        referenced_ids = {
            event_id
            for window in batch
            for event_id in (
                tuple(window.get("event_ids", ()))
                + tuple(window.get("prior_context_event_ids", ()))
                + tuple(window.get("subsequent_context_event_ids", ()))
            )
        }
        expected_event_ids = {
            str(window["window_id"]): list(window["event_ids"])
            for window in batch
        }
        expected_target_identities = {
            str(window["window_id"]): _request_local_target_identities(
                window, event_catalog
            )
            for window in batch
        }
        window_id = str(batch[0]["window_id"])
        reference_domains = request_local_reference_domains(
            event_ids=expected_event_ids[window_id],
            event_catalog=event_catalog,
            target_identities=expected_target_identities[window_id],
        )
        if hasattr(view, "events"):
            _, full_contract = _attach_immutable_semantic_linkage(view, batch)
        else:
            # Compatibility for offline token-planning probes that use a
            # task-context-only stand-in. Production trajectory views always
            # take the fully linked branch above.
            projected_catalog = {
                event_id: _semantic_projection(event_catalog[event_id])
                for event_id in sorted(referenced_ids)
            }
            fallback_graph_hash = stable_hash({
                "schema_version": IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA,
                "events": projected_catalog,
            })
            fallback_episodes = {
                str(window["window_id"]): {
                    "episode_semantic_hash": stable_hash({
                        "schema_version": IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA,
                        "window": _semantic_projection(window),
                        "events": projected_catalog,
                    }),
                    "response_event_ids": list(window["event_ids"]),
                    "non_owning_prior_context_event_ids": list(
                        window.get("prior_context_event_ids", ())
                    ),
                    "non_owning_subsequent_context_event_ids": list(
                        window.get("subsequent_context_event_ids", ())
                    ),
                }
                for window in batch
            }
            full_contract = {
                "schema_version": IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA,
                "event_graph_hash": fallback_graph_hash,
                "event_semantic_hashes": {
                    event_id: stable_hash(value)
                    for event_id, value in projected_catalog.items()
                },
                "binding_cycle_semantic_hashes": {},
                "episodes": fallback_episodes,
            }
            full_contract["semantic_contract_hash"] = stable_hash(
                full_contract
            )
        batch_contract = {
            **full_contract,
            "episodes": {
                window_id: full_contract["episodes"][window_id]
                for window_id in sorted(expected_event_ids)
            },
        }
        batch_contract["semantic_contract_hash"] = stable_hash({
            key: value for key, value in batch_contract.items()
            if key != "semantic_contract_hash"
        })
        requests.append(_sanitize_external({
            **base,
            "batch_index": batch_index,
            "batch_count": len(batches),
            "immutable_semantic_linkage": batch_contract,
            "events": {
                event_id: event_catalog[event_id]
                for event_id in sorted(
                    referenced_ids,
                    key=lambda value: event_catalog[value][
                        "sequence_index"
                    ],
                )
            },
            "windows": list(batch),
            "request_local_target_identities": list(
                expected_target_identities[str(batch[0]["window_id"])]
            ),
            "request_local_reference_domains": reference_domains,
            "_response_json_schema": compact_capsule_response_schema(
                tuple(expected_event_ids), reference_domains=reference_domains,
            ),
        }))
    return requests


def _provider_request_token_estimate(
    request: Mapping[str, Any], *, model: str = "gpt-4o-mini",
) -> int:
    """Estimate the complete provider input, including response JSON schema."""
    payload = dict(request)
    schema = payload.pop("_response_json_schema", None)
    system = (
        "Return exactly one JSON object matching the requested schema. "
        "Do not use markdown fences."
    )
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True
    )
    schema_text = json.dumps(
        schema, ensure_ascii=False, sort_keys=True
    ) if schema is not None else ""
    try:
        import tiktoken

        encoding = tiktoken.encoding_for_model(model)
        return (
            len(encoding.encode(system))
            + len(encoding.encode(serialized))
            + len(encoding.encode(schema_text))
            + 64
        )
    except (ImportError, KeyError):
        # A two-characters-per-token fallback is deliberately conservative
        # for code, hashes, and terminal output.
        return max(1, (len(system) + len(serialized) + len(schema_text)) // 2)


def _provider_attempt_preflight(
    request: Mapping[str, Any], *, model: str, max_input_tokens: int,
) -> dict[str, int]:
    """Bound both the initial request and its largest permitted retry form."""
    initial = _provider_request_token_estimate(request, model=model)
    retry = _provider_request_token_estimate(
        compliance_retry_request(
            request,
            SemanticResponseContractError("x" * 2_000),
        ),
        model=model,
    )
    maximum = max(initial, retry)
    if maximum > max_input_tokens:
        raise TrajectoryOutsideDeclaredResourceEnvelope(
            f"{TRAJECTORY_OUTSIDE_DECLARED_RESOURCE_ENVELOPE}: provider "
            f"attempt form exceeds per-call input guard: {maximum}>"
            f"{max_input_tokens}"
        )
    return {
        "initial_request_estimate_tokens": initial,
        "maximum_retry_request_estimate_tokens": retry,
        "maximum_attempt_estimate_tokens": maximum,
        "minimum_attempt_headroom_tokens": max_input_tokens - maximum,
    }


def _validate_webarena_resource_envelope(
    learner: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate frozen extraction plus the runtime-r2 atomic review ceiling.

    The same validator serves every benchmark that declares a frozen learner
    resource envelope.  WebArena declares its 30-step runtime; SWE-Bench
    declares the frozen MiniSWE 250-step ceiling.  Both must satisfy the
    identical derivation rule, so no benchmark-specific floor is invented
    here -- only the step ceiling that the benchmark itself fixes differs.
    """
    resource = dict(learner.get("learner_resource_envelope") or {})
    steps = int(resource["maximum_environment_steps"])
    if steps == int(
        deterministic_resource_contract()["maximum_environment_steps"]
    ):
        extraction_resource = deterministic_resource_contract()
        extraction_keys = {
            "maximum_environment_steps", "maximum_legal_episode_windows",
            "maximum_opportunities_per_episode",
            "maximum_representative_groups_per_episode",
            "maximum_structurally_possible_types_per_group",
            "maximum_logical_extraction_calls",
            "maximum_physical_attempts_per_logical_call",
            "maximum_physical_extraction_calls",
            "arbitrary_observed_call_cliff",
            "semantic_validity_independent_of_observed_opportunity_count",
        }
        if any(
            resource.get(key) != extraction_resource.get(key)
            for key in extraction_keys
        ):
            raise ValueError(
                "deterministic-slot WebArena extraction resource envelope "
                "mismatch"
            )
    # A WebArena decision unit can independently carry failure and progress.
    # Recovery episodes trade against a missing failure membership.  Under
    # the frozen Binder budget and recurrence grouping, blocked finalizations
    # can add at most one net window; an executed finalization displaces a
    # progress membership, and the terminal unit adds one more.  The tight
    # frozen segmenter ceiling is therefore 2*n+2 for every benchmark whose
    # logical steps are the decision units.
    derived_logical = 2 * steps + 2
    episodes = int(resource["maximum_legal_episode_windows"])
    opportunities_per_episode = int(
        resource["maximum_opportunities_per_episode"]
    )
    logical_extraction = int(resource["maximum_logical_extraction_calls"])
    attempts = int(resource["maximum_physical_attempts_per_logical_call"])
    physical_extraction = logical_extraction * attempts
    review_logical = int(
        resource["maximum_atomic_semantic_review_logical_calls"]
    )
    review_attempts = int(
        resource["maximum_physical_attempts_per_atomic_review"]
    )
    review_physical = int(
        resource["maximum_atomic_semantic_review_physical_calls"]
    )
    total_physical = physical_extraction + review_physical
    capsule_task_bound = resolve_capsule_task_bound(learner)
    batch_limits = dict(learner.get("batch_limits") or {})
    per_call_input = int(learner["per_call_input_preflight_tokens"])
    stage_cap = int(dict(learner[
        "deterministic_slot_atomic_output_contract"
    ])["stage_output_cap_tokens"])
    review_cap = int(dict(learner["final_induction_output_robustness"])[
        "initial_output_cap_tokens"
    ])
    worst_output = (
        logical_extraction * attempts * stage_cap
        + review_physical * review_cap
    )
    if (
        steps != int(dict(learner["episode_packaging"])[
            "maximum_logical_steps"
        ])
        or episodes != derived_logical
        or logical_extraction != episodes * opportunities_per_episode
        or int(batch_limits["maximum_extraction_batches"]) != episodes
        or attempts != int(dict(learner[
            "deterministic_slot_atomic_output_contract"
        ])["maximum_physical_attempts_per_logical_call"])
        or physical_extraction
        != int(resource["maximum_physical_extraction_calls"])
        or review_logical != capsule_task_bound
        or review_logical != episodes
        or review_attempts != int(dict(learner[
            "final_induction_output_robustness"
        ])["maximum_physical_attempts"])
        or review_physical != review_logical * review_attempts
        or int(resource["maximum_final_induction_logical_calls"]) != 0
        or int(resource["maximum_final_induction_physical_calls"]) != 0
        or total_physical
        != int(resource["maximum_total_learner_physical_calls"])
        or total_physical != int(learner["maximum_semantic_calls"])
        or int(learner["cumulative_input_allowance_tokens"])
        != total_physical * per_call_input
        or int(learner["cumulative_output_allowance_tokens"])
        != worst_output
    ):
        raise ValueError("WebArena learner resource-envelope arithmetic mismatch")
    return {
        **resource,
        "derived_maximum_legal_episode_windows": episodes,
        "derived_maximum_logical_extraction_calls": logical_extraction,
        "derived_maximum_physical_extraction_calls": physical_extraction,
        "derived_maximum_atomic_semantic_review_logical_calls": review_logical,
        "derived_maximum_atomic_semantic_review_physical_calls": review_physical,
        "derived_maximum_total_learner_physical_calls": total_physical,
    }


def _rebatch_for_provider_context(
    view: Any,
    batches: Sequence[Sequence[Mapping[str, Any]]],
    event_catalog: Mapping[str, Mapping[str, Any]],
    *,
    model: str = "gpt-4o-mini",
    max_input_tokens: int = 120_000,
    max_batches: int = 6,
) -> tuple[list[dict[str, Any]], ...]:
    """Fit singleton episode calls inside input and output budgets.

    Singleton calls are an output-side safety boundary: a recurrence-heavy
    episode may contain many events, but its compact semantic response can
    never multiply the per-window cardinality bound.
    """
    if max_batches < 1:
        raise ValueError("max_batches must be positive")
    windows = [
        dict(window) for batch in batches for window in batch
    ]
    if len(windows) > max_batches:
        raise LearnerCallBudgetExceeded(
            f"{LEARNER_CALL_BUDGET_EXCEEDED}: compact capsule output requires "
            "more singleton extraction "
            f"batches than the frozen call budget permits: "
            f"{len(windows)}>{max_batches}"
        )
    pending = [[window] for window in windows]
    output: list[list[dict[str, Any]]] = []
    while pending:
        batch = pending.pop(0)
        request = _capsule_extraction_requests(
            view, [batch], event_catalog
        )[0]
        try:
            _provider_attempt_preflight(
                request, model=model, max_input_tokens=max_input_tokens,
            )
        except TrajectoryOutsideDeclaredResourceEnvelope as exc:
            estimated = _provider_request_token_estimate(
                request, model=model
            )
            raise TrajectoryOutsideDeclaredResourceEnvelope(
                f"{TRAJECTORY_OUTSIDE_DECLARED_RESOURCE_ENVELOPE}: single "
                "bounded episode exceeds provider context preflight: "
                f"{batch[0].get('window_id')}:{estimated}>"
                f"{max_input_tokens}; attempt-form detail={exc}"
            ) from exc
        else:
            output.append([dict(item) for item in batch])
            continue
    return tuple(output)


class _ReviewedCandidateBackend(LearnerBackend):
    """Return only the independently reviewed candidate for an exact group."""

    backend_id = "live-reviewed-candidate-backend-v2"

    def __init__(self, candidates: Sequence[CandidateBindingExperience]):
        self._by_capsules = {
            tuple(sorted(item.supporting_capsule_ids)): item
            for item in candidates
        }

    def induce(self, prepared: Mapping[str, Any]) -> CandidateBindingExperience:
        key = tuple(sorted(item["capsule_id"] for item in prepared["views"]))
        try:
            return self._by_capsules[key]
        except KeyError as exc:
            raise ValueError(
                "semantic review omitted or mismatched an evidence group") from exc


def _extract_task_objective(
    *, benchmark: str, trajectory: str,
    runtime_history: Sequence[Mapping[str, Any]],
) -> str | None:
    """Read an already-saved objective without inferring missing content."""
    if benchmark == "swebench":
        try:
            parsed = json.loads(trajectory)
        except (json.JSONDecodeError, TypeError):
            parsed = {}
        messages = parsed.get("messages", ()) if isinstance(parsed, dict) else ()
        for message in messages:
            if (
                isinstance(message, Mapping)
                and message.get("role") == "user"
                and str(message.get("content") or "").strip()
            ):
                return str(message["content"])
    for raw in runtime_history:
        observation = raw.get("observation")
        if not isinstance(observation, Mapping):
            continue
        goal = observation.get("goal")
        if isinstance(goal, str) and goal.strip():
            return goal
        for message in observation.get("chat_messages", ()):
            if (
                isinstance(message, Mapping)
                and message.get("role") == "user"
                and str(message.get("message") or "").strip()
            ):
                return str(message["message"])
    return None


def _trajectory_view(
    *, benchmark: str, task_id: str, campaign_id: str,
    runtime_history: Sequence[Mapping[str, Any]], input_snapshot_id: str,
    task_result: Mapping[str, Any], immutable_reference: str,
    task_objective: str | None = None, stream_position: int | None = None,
    binding_events: Sequence[Mapping[str, Any]] = (),
    compact_trajectory: str | None = None,
    binding_cycles: Sequence[Mapping[str, Any]] = (),
):
    adapter = SWEBenchAdapter() if benchmark == "swebench" else WebArenaAdapter()
    projected_cycle_mode = any(
        item.get("schema_version") == "aeb.learner_binding_projection.v1"
        for item in binding_cycles
    )
    projected_cycles_by_id = {
        str(item["decision_cycle_id"]): item
        for item in binding_cycles
        if projected_cycle_mode
    }
    rows = []
    for index, raw in enumerate(runtime_history):
        metadata = dict(raw.get("metadata") or {})
        refs = dict(raw.get("runtime_references") or {})
        decision_id = metadata.get(
            "decision_id", f"{campaign_id}:{task_id}:{index:06d}"
        )
        projected_cycle = projected_cycles_by_id.get(str(decision_id), {})
        proposed_action = raw.get("proposed_action", raw.get("action"))
        final_action = raw.get(
            "final_action", raw.get("action", proposed_action)
        )
        if (
            isinstance(final_action, Mapping)
            and final_action == {"same_as_proposed": True}
        ):
            final_action = proposed_action
        rows.append({
            "task_id": task_id,
            "decision_index": index,
            "decision_id": decision_id,
            "action": proposed_action,
            "proposed_action": proposed_action,
            "final_action": final_action,
            "observation": raw.get("observation"),
            "state_before_reference": refs.get("state_before_reference"),
            "state_after_reference": refs.get("state_after_reference"),
            "retrieved_experience_ids": tuple(
                metadata.get(
                    "retrieved_experience_ids",
                    projected_cycle.get("retrieved_experience_ids", ()),
                )),
            "activated_experience_ids": tuple(
                metadata.get(
                    "activated_experience_ids",
                    projected_cycle.get("activated_experience_ids", ()),
                )),
            "binding_decision_id": metadata.get("decision_id"),
            "binding_action": metadata.get("binding_action"),
            "intervention_applied": int(
                metadata.get("intervention_count", 0) or 0) > 0,
        })
    if not rows:
        raise ValueError("live learning requires linked runtime action/observation history")
    source_binding_event_ids = list(dict.fromkeys(
        str(event_id)
        for cycle in binding_cycles
        for event_id in (
            (
                tuple(cycle.get("explicit_material_event_ids", ()))
                + tuple(cycle.get("compactly_represented_event_ids", ()))
            ) if projected_cycle_mode else cycle.get("binding_event_ids", ())
        )
    ))
    task_context = {
        "benchmark": benchmark,
        "task_id": task_id,
        "task_objective": task_objective,
        "task_objective_available": task_objective is not None,
        "task_stream_position": stream_position,
        "input_store_snapshot": input_snapshot_id,
        "task_level_runtime_outcome": dict(task_result),
        "ambiguity_flags": list(task_result.get("ambiguity_flags", ())),
        "binding_evidence_schema": BINDING_EVIDENCE_SCHEMA,
        "binding_event_count": (
            len(source_binding_event_ids)
            if projected_cycle_mode else len(binding_events)
        ),
        "binding_event_ids": (
            source_binding_event_ids
            if projected_cycle_mode else [
                str(item["binding_event_id"]) for item in binding_events
            ]
        ),
        "compact_think_action_trajectory": compact_trajectory,
        "binding_decision_cycles": [dict(item) for item in binding_cycles],
    }
    if projected_cycle_mode:
        task_context.update({
            "binding_projection_schema": "aeb.learner_binding_projection.v1",
            "explicit_material_binding_event_count": len(binding_events),
            "all_raw_binding_events_accounted": (
                sum(
                    int(cycle.get("raw_event_count", 0))
                    for cycle in binding_cycles
                ) == len(source_binding_event_ids)
            ),
        })
    return adapter.build_trajectory_evidence_view(
        rows,
        campaign_id=campaign_id,
        run_id=campaign_id,
        attempt_id=f"{campaign_id}:{task_id}",
        task_id=task_id,
        trajectory_id=task_id,
        store_snapshot_id=input_snapshot_id,
        immutable_ledger_reference=immutable_reference,
        task_result_reference=immutable_reference,
        task_result=dict(task_result),
        task_context=task_context,
        learning_visible_only=True,
    )


def run_live_aeb_learning(
    *, task_id: str, benchmark: str, trajectory: str,
    official_outcome: Mapping[str, Any] | None = None,
    output_path: str | Path,
    runtime: Any, runtime_history: Sequence[Mapping[str, Any]],
    task_result: Mapping[str, Any], stream_position: int,
    campaign_id: str,
    binding_events: Sequence[Mapping[str, Any]] = (),
    binding_cycles: Sequence[Mapping[str, Any]] = (),
    model: str = "gpt-4o-mini",
    learning_model_config: Mapping[str, Any] | None = None,
    learner_config: Mapping[str, Any] | None = None,
    max_semantic_calls: int = 8,
    max_total_estimated_input_tokens: int = 250_000,
    resume_semantic_audits: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Run two real semantic reviews and atomically commit accepted mutations."""
    from .anti_leakage import validate_learning_payload
    from .outcomes import ReportingOnlyTaskOutcome

    if getattr(runtime, "read_only", False):
        raise RuntimeError("learning disabled for frozen memory")
    frozen_learner = dict(learner_config or {})
    if learning_model_config is not None:
        frozen_model, model = _validate_live_learning_model_config(
            learning_model_config
        )
        required_learner = {
            "maximum_semantic_calls",
            "structured_response_retries",
            "per_call_input_preflight_tokens",
            "batch_limits",
            "cumulative_input_allowance_tokens",
            "cumulative_output_allowance_tokens",
            "provider_output_cap_tokens",
            "provider_timeout_seconds",
            "immutable_semantic_linkage",
            "final_induction_output_robustness",
            "deterministic_slot_atomic_output_contract",
        }
        # WebArena always carries bounded episode packaging.  SWE-Bench
        # enforces it whenever the frozen learner declares it (the Full AEB
        # SWE method does), while a legacy learner without bounded packaging
        # remains readable through the historical path.
        if (
            benchmark == "webarena"
            or "episode_packaging" in frozen_learner
        ):
            required_learner.update({
                "episode_packaging", "learner_resource_envelope",
            })
        missing = required_learner - set(frozen_learner)
        if missing:
            raise ValueError(
                f"incomplete frozen AEB learner configuration: {sorted(missing)}"
            )
        batch_limits = dict(frozen_learner["batch_limits"])
        required_batch_limits = {
            "initial_window_batch_estimated_tokens",
            "maximum_extraction_batches",
            "maximum_candidate_review_batches",
        }
        missing_batch_limits = required_batch_limits - set(batch_limits)
        if missing_batch_limits:
            raise ValueError(
                "incomplete frozen AEB learner batch configuration: "
                f"{sorted(missing_batch_limits)}"
            )
        if int(batch_limits["maximum_candidate_review_batches"]) != (
            resolve_capsule_task_bound(frozen_learner)
        ):
            raise ValueError(
                "runtime r2 requires one atomic review opportunity for every "
                "structurally possible evidence group"
            )
        output_robustness = dict(
            frozen_learner["final_induction_output_robustness"]
        )
        if output_robustness != {
            "schema_version": ATOMIC_REVIEW_RESPONSE_SCHEMA,
            "response_contract": "atomic_accept_reject_no_provider_identity",
            "maximum_physical_attempts": 2,
            "malformed_json_retry_enabled": True,
            "partial_response_use_allowed": False,
            "initial_output_cap_tokens": 5000,
            "retry_output_cap_tokens": 5000,
            "provider_output_cap_increase": False,
        }:
            raise ValueError(
                "AEB final induction output robustness policy mismatch"
            )
        capsule_output_robustness = dict(
            frozen_learner["deterministic_slot_atomic_output_contract"]
        )
        expected_capsule_output_robustness = learner_config_contract()
        if capsule_output_robustness != expected_capsule_output_robustness:
            raise ValueError(
                "AEB capsule-extraction output robustness policy mismatch"
            )
        max_semantic_calls = int(
            frozen_learner["maximum_semantic_calls"]
        )
        max_total_estimated_input_tokens = int(
            frozen_learner["cumulative_input_allowance_tokens"]
        )

    resource_envelope = (
        _validate_webarena_resource_envelope(frozen_learner)
        if (
            "episode_packaging" in frozen_learner
            and learning_model_config is not None
        )
        else None
    )
    capsule_task_bound = resolve_capsule_task_bound(frozen_learner)

    # Reporting data is typed and retained for reporting, but never joined to
    # the trajectory view, capsule payload, semantic request, or calibration.
    official_outcome = dict(official_outcome or {})
    ReportingOnlyTaskOutcome(
        task_id=task_id,
        benchmark=benchmark,
        official_success=official_outcome.get("official_success"),
        official_reward=official_outcome.get("official_reward"),
        evaluator_result=official_outcome.get("evaluator_result"),
        swebench_resolved=official_outcome.get("resolved"),
        reporting_metadata={
            key: value for key, value in official_outcome.items()
            if key not in {
                "official_success", "official_reward", "evaluator_result",
                "resolved",
            }
        },
    )
    validate_learning_payload(
        task_result, context="live_aeb_learning.task_result")
    validate_learning_payload(
        tuple(runtime_history), context="live_aeb_learning.runtime_history")
    binding_facts = tuple(
        dict(item) for item in sorted(
            binding_events,
            key=lambda item: (
                int(item.get("sequence_index", 0)),
                str(item.get("binding_event_id", "")),
            ),
        )
    )
    if len({
        item.get("binding_event_id") for item in binding_facts
    }) != len(binding_facts):
        raise ValueError("duplicate task-local BindingEvent evidence")
    if any(
        item.get("task_id") != task_id or not item.get("binding_event_id")
        for item in binding_facts
    ):
        raise ValueError("cross-task or identity-free BindingEvent evidence")
    validate_learning_payload(
        binding_facts, context="live_aeb_learning.binding_events")
    cycle_facts = tuple(
        dict(item) for item in sorted(
            binding_cycles,
            key=lambda item: int(item.get("sequence_index", 0)),
        )
    )
    if len({
        item.get("decision_cycle_id") for item in cycle_facts
    }) != len(cycle_facts):
        raise ValueError("duplicate BindingDecisionCycle evidence")
    if any(
        item.get("task_id") != task_id
        or not item.get("decision_cycle_id")
        for item in cycle_facts
    ):
        raise ValueError("cross-task or identity-free BindingDecisionCycle evidence")
    event_cycle_ids = {
        str(item.get("decision_cycle_id") or item.get("decision_id"))
        for item in binding_facts
    }
    if cycle_facts and not {
        str(item["decision_cycle_id"]) for item in cycle_facts
    }.issubset(event_cycle_ids):
        raise ValueError("BindingDecisionCycle lacks typed event lineage")
    validate_learning_payload(
        cycle_facts, context="live_aeb_learning.binding_cycles")
    validate_learning_payload(
        trajectory, context="live_aeb_learning.trajectory")
    if runtime.store is None or not runtime.task_input_snapshot:
        raise RuntimeError("live AEB learner requires the prepared evolving Store")
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    binding_artifact = target.parent / "aeb_binding_events.jsonl"
    binding_artifact_sha256 = None
    if binding_facts:
        binding_artifact_payload = "".join(
            canonical_json(item) + "\n" for item in binding_facts
        )
        binding_artifact.write_text(binding_artifact_payload, encoding="utf-8")
        binding_artifact_sha256 = hashlib.sha256(
            binding_artifact_payload.encode("utf-8")
        ).hexdigest()
    task_objective = _extract_task_objective(
        benchmark=benchmark, trajectory=trajectory,
        runtime_history=runtime_history,
    )
    episode_packaging_config = dict(
        frozen_learner.get("episode_packaging") or {}
    )
    packaging_receipt_path = (
        target.parent / "aeb_learner_episode_packaging.json"
        if episode_packaging_config else None
    )
    try:
        learner_episode = (
            build_learner_episode_view(
                task_id=task_id,
                runtime_history=runtime_history,
                compact_trajectory=trajectory,
                binding_events=binding_facts,
                binding_cycles=cycle_facts,
                config=episode_packaging_config,
            )
            if episode_packaging_config else None
        )
    except LearnerEpisodePackagingError as exc:
        assert packaging_receipt_path is not None
        packaging_receipt_path.write_text(json.dumps({
            "schema_version": episode_packaging_config.get("schema_version"),
            "status": "FAILED_CLOSED_BEFORE_PROVIDER_CONSTRUCTION",
            "task_id": task_id,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise
    learner_runtime_history = (
        learner_episode.runtime_history if learner_episode
        else tuple(runtime_history)
    )
    learner_compact_trajectory = (
        learner_episode.compact_trajectory if learner_episode else trajectory
    )
    learner_binding_events = (
        learner_episode.binding_events if learner_episode else binding_facts
    )
    learner_binding_cycles = (
        learner_episode.binding_cycles if learner_episode else cycle_facts
    )
    view = _trajectory_view(
        benchmark=benchmark, task_id=task_id, campaign_id=campaign_id,
        runtime_history=learner_runtime_history,
        input_snapshot_id=runtime.task_input_snapshot,
        task_result=task_result,
        immutable_reference=(
            "trajectory-sha256:" + stable_hash(trajectory)
        ),
        task_objective=task_objective,
        stream_position=stream_position,
        binding_events=learner_binding_events,
        compact_trajectory=learner_compact_trajectory,
        binding_cycles=learner_binding_cycles,
    )
    segmenter = DeterministicEpisodeSegmenter()
    windows = _augment_binding_windows(
        segmenter, view, segmenter.segment(view), learner_binding_events
    )
    if (
        resource_envelope is not None
        and len(windows)
        > int(resource_envelope["maximum_legal_episode_windows"])
    ):
        raise TrajectoryOutsideDeclaredResourceEnvelope(
            f"{TRAJECTORY_OUTSIDE_DECLARED_RESOURCE_ENVELOPE}: segmented "
            f"episode count {len(windows)}>"
            f"{resource_envelope['maximum_legal_episode_windows']}"
        )
    extractor = EvidenceCapsuleExtractor(
        _NoFallbackCapsuleBackend(), segmenter=segmenter)
    initial_batch_limit = int(
        dict(frozen_learner.get("batch_limits") or {}).get(
            "initial_window_batch_estimated_tokens", 128_000
        )
    )
    per_call_input_limit = int(
        frozen_learner.get("per_call_input_preflight_tokens", 120_000)
    )
    if episode_packaging_config:
        per_call_input_limit = min(
            per_call_input_limit,
            int(episode_packaging_config["context_window_tokens"])
            - int(episode_packaging_config["required_output_reserve_tokens"])
            - int(episode_packaging_config["safety_margin_tokens"]),
        )
    maximum_extraction_batches = int(
        dict(frozen_learner.get("batch_limits") or {}).get(
            "maximum_extraction_batches", max(1, max_semantic_calls - 2)
        )
    )
    # ---- SWE-scale oversized-episode repair.
    # A single logical window whose bounded estimate exceeds the provider-safe
    # per-request input bound is decomposed deterministically into bounded
    # sub-windows *before* any provider construction.  Windows that already fit
    # are untouched, and the guard inside _window_batches still fails closed for
    # genuinely unsplittable evidence.
    (
        prepared_windows, window_by_id, event_catalog, batches,
        window_decomposition,
    ) = prepare_bounded_provider_windows(
        view, windows,
        extractor=extractor,
        binding_events=learner_binding_events,
        initial_batch_limit=initial_batch_limit,
        per_call_input_limit=per_call_input_limit,
        decomposition_headroom_tokens=int(
            dict(episode_packaging_config or {}).get(
                "fixed_prompt_overhead_reservation_tokens", 0
            )
        ),
        maximum_extraction_batches=maximum_extraction_batches,
        maximum_owned_events=resolve_owned_event_domain_bound(),
        model=model,
    )
    if window_decomposition["decomposed_parents"]:
        decomposition_path = (
            target.parent / "aeb_learner_window_decomposition.json"
        )
        decomposition_path.write_text(
            json.dumps(window_decomposition, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    window_decomposition_summary = {
        "schema_version": window_decomposition["schema_version"],
        "provider_bound_tokens": window_decomposition["provider_bound_tokens"],
        "decomposition_headroom_tokens":
            window_decomposition["decomposition_headroom_tokens"],
        "child_bound_tokens": window_decomposition["child_bound_tokens"],
        "logical_windows": window_decomposition["logical_windows"],
        "provider_windows": window_decomposition["provider_windows"],
        "decomposed_parent_count": len(window_decomposition["decomposed_parents"]),
        "decomposed_parents": [
            item["parent_window_id"] for item in window_decomposition["decomposed_parents"]
        ],
        "evidence_union_preserved": window_decomposition["evidence_union_preserved"],
        "duplicate_free": window_decomposition["duplicate_free"],
        "receipt_hash": window_decomposition["receipt_hash"],
        "receipt_artifact": (
            "aeb_learner_window_decomposition.json"
            if window_decomposition["decomposed_parents"] else None
        ),
    }
    batches = _rebatch_for_provider_context(
        view, batches, event_catalog, model=model,
        max_input_tokens=per_call_input_limit,
        max_batches=maximum_extraction_batches,
    )
    # Preserve the output contract even when an offline fixture monkeypatches
    # the provider-context planner with a historical multi-window layout.
    batches = tuple(
        [dict(window)] for batch in batches for window in batch
    )
    if len(batches) > maximum_extraction_batches:
        raise LearnerCallBudgetExceeded(
            f"{LEARNER_CALL_BUDGET_EXCEEDED}: compact capsule output requires "
            "more singleton extraction "
            f"batches than the frozen call budget permits: "
            f"{len(batches)}>{maximum_extraction_batches}"
        )

    extraction_requests = _capsule_extraction_requests(
        view, batches, event_catalog
    )
    linkage_contracts = [
        dict(request["immutable_semantic_linkage"])
        for request in extraction_requests
    ]
    event_graph_hashes = {
        str(contract["event_graph_hash"]) for contract in linkage_contracts
    }
    if len(event_graph_hashes) != 1:
        raise RuntimeError("event graph hash changed across learner batches")
    linkage_receipt = {
        "schema_version": IMMUTABLE_SEMANTIC_LINKAGE_SCHEMA,
        "event_graph_hash": next(iter(event_graph_hashes)),
        "episode_semantic_hashes": {
            window_id: str(episode["episode_semantic_hash"])
            for contract in linkage_contracts
            for window_id, episode in dict(contract["episodes"]).items()
        },
        "binding_cycle_semantic_hashes": dict(
            linkage_contracts[0]["binding_cycle_semantic_hashes"]
        ),
        "batch_semantic_contract_hashes": [
            str(contract["semantic_contract_hash"])
            for contract in linkage_contracts
        ],
        "provider_attempt_metadata_excluded": True,
        "ordered_primary_event_equality_required": True,
        "context_event_ids_are_non_owning": True,
    }
    if learner_episode is not None:
        linkage_receipt.update({
            "raw_binding_event_graph_hash": learner_episode.receipt[
                "raw_binding_event_graph_hash"
            ],
            "learner_projection_hash": learner_episode.receipt[
                "learner_projection_hash"
            ],
            "per_cycle_learner_projection_hashes": dict(
                learner_episode.receipt[
                    "per_cycle_learner_projection_hashes"
                ]
            ),
        })
    provider_request_receipts: list[dict[str, Any]] = []
    packaging_receipt = None
    for request in extraction_requests:
        validate_learning_payload(
            request, context="live_aeb_learning.capsule_request"
        )
    if learner_episode is not None:
        assert packaging_receipt_path is not None
        try:
            for request_index, request in enumerate(extraction_requests):
                fixed_request = {
                    **request,
                    "task_context": {},
                    "events": {},
                    "windows": [],
                }
                fixed_prompt_tokens = _provider_request_token_estimate(
                    fixed_request, model=model
                )
                final_request_tokens = _provider_request_token_estimate(
                    request, model=model
                )
                provider_request_receipts.append(request_budget_receipt(
                    final_request_tokens=final_request_tokens,
                    fixed_prompt_tokens=fixed_prompt_tokens,
                    config=episode_packaging_config,
                    request_index=request_index,
                ) | _provider_attempt_preflight(
                    request, model=model,
                    max_input_tokens=per_call_input_limit,
                ))
        except LearnerEpisodePackagingError as exc:
            failed_receipt = {
                **learner_episode.receipt,
                "status": "FAILED_CLOSED_BEFORE_PROVIDER_CONSTRUCTION",
                "provider_request_receipts": provider_request_receipts,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            packaging_receipt_path.write_text(
                json.dumps(failed_receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            raise
        packaging_receipt = {
            **learner_episode.receipt,
            "status": "PROVIDER_REQUEST_PREFLIGHT_PASSED",
            "immutable_semantic_linkage": linkage_receipt,
            "window_decomposition": window_decomposition_summary,
            "provider_request_receipts": provider_request_receipts,
            "maximum_final_request_estimate_tokens": max(
                item["final_request_estimate_tokens"]
                for item in provider_request_receipts
            ),
            "minimum_remaining_input_margin_tokens": min(
                item["remaining_input_margin_tokens"]
                for item in provider_request_receipts
            ),
        }
        packaging_receipt_path.write_text(
            json.dumps(packaging_receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    backend = (
        OpenAICompatibleSemanticBackend(
            frozen_model,
            timeout_seconds=float(frozen_learner["provider_timeout_seconds"]),
            max_output_tokens=int(
                frozen_learner["provider_output_cap_tokens"]
            ),
        )
        if learning_model_config is not None
        else OpenAISemanticBackend(model, max_output_tokens=5000)
    )
    manager = SemanticBackendManager(
        SemanticBackendConfig(
            provider=(
                str(frozen_model["provider"])
                if learning_model_config is not None else "openai"
            ),
            model=model,
            prompt_version=CAPSULE_SELECTION_SCHEMA,
            schema_version=LIVE_SCHEMA_VERSION,
            timeout_seconds=float(
                frozen_learner.get("provider_timeout_seconds", 30.0)
            ),
            max_invalid_json_retries=int(
                frozen_learner.get("structured_response_retries", 1)
            ),
            max_calls=max_semantic_calls,
            # Each request is independently bounded by _window_batches. This
            # allowance is cumulative across a task's bounded batches.
            max_input_tokens=max_total_estimated_input_tokens,
            max_output_tokens=int(
                frozen_learner.get(
                    "cumulative_output_allowance_tokens", 50_000
                )
            ),
            production=True),
        backend,
    )
    resumed_response_count = manager.seed_completed(
        tuple(resume_semantic_audits)
    )
    extraction_items: list[dict[str, Any]] = []
    batch_results: list[dict[str, Any]] = []
    capsule_materialization_receipts: list[dict[str, Any]] = []
    claim_type_normalization_receipts: list[dict[str, Any]] = []
    capsule_text_interning_receipts: list[dict[str, Any]] = []
    reference_canonicalization_receipts: list[dict[str, Any]] = []
    atomic_outbound_payloads: list[dict[str, Any]] = []
    try:
        for batch_index, (batch, request) in enumerate(zip(
            batches, extraction_requests, strict=True
        )):
            expected_linkage = {
                str(item["window_id"]): list(item["event_ids"])
                for item in batch
            }
            expected_targets = {
                str(batch[0]["window_id"]): list(
                    request["request_local_target_identities"]
                )
            }
            batch_normalization_receipts: list[dict[str, Any]] = []
            batch_interning_receipts: list[dict[str, Any]] = []
            audit_start = len(manager.audit)
            atomic = run_deterministic_slot_episode(
                request, structured_call=manager.structured_call,
            )
            extraction = atomic.materialized
            batch_reference_receipts = [{
                "schema_version": "aeb.structural_opportunity_reference_receipt.v1",
                "opportunity_id": opportunity.opportunity_id,
                "claim_type": opportunity.claim_type,
                "canonical_event_ids": list(opportunity.event_ids),
                "canonicalization": "RUNTIME_OWNED_STRUCTURAL_OPPORTUNITY",
                "canonicalization_events": [],
                "semantic_membership_preserved": True,
            } for opportunity in atomic.opportunities]
            atomic_outbound_payloads.extend(atomic.requests)
            compact_results = {
                str(batch[0]["window_id"]): {
                    "opportunities": [
                        {
                            "opportunity": opportunity.to_dict(),
                            "response": response,
                            "terminal_status": terminal,
                        }
                        for opportunity, response, terminal in zip(
                            atomic.opportunities, atomic.responses,
                            atomic.terminal_statuses, strict=True
                        )
                    ],
                    "assembly_audit": extraction.get("assembly_audit"),
                }
            }
            allowed = {item["window_id"]: item for item in batch}
            explicit_abstentions = []
            claim_type_normalization_receipts.extend({
                "batch_index": batch_index,
                **receipt,
            } for receipt in batch_normalization_receipts)
            capsule_text_interning_receipts.extend({
                "batch_index": batch_index,
                **receipt,
            } for receipt in batch_interning_receipts)
            reference_canonicalization_receipts.extend({
                "batch_index": batch_index,
                **receipt,
            } for receipt in batch_reference_receipts)
            for semantic_result in extraction["results"]:
                if semantic_result["status"] == "abstain":
                    explicit_abstentions.append({
                        "window_id": semantic_result["window_id"],
                        "reason": semantic_result["abstention_reason"],
                    })
                    continue
                item = semantic_result["item"]
                expected = allowed[item["window_id"]]
                if list(item["event_ids"]) != list(expected["event_ids"]):
                    raise SemanticResponseContractError(
                        "capsule output changed immutable event linkage"
                    )
                compact_item = compact_results[item["window_id"]]
                source_event_ids = list(expected["event_ids"])
                capsule_materialization_receipts.append({
                    "schema_version": DETERMINISTIC_SLOT_SCHEMA_VERSION,
                    "batch_index": batch_index,
                    "window_id": item["window_id"],
                    "compact_capsule_hash": stable_hash(compact_item),
                    "source_event_ids": source_event_ids,
                    "source_event_set_hash": stable_hash({
                        "schema_version": "aeb.capsule_source_event_set.v1",
                        "event_ids": source_event_ids,
                    }),
                    "materialized_capsule_hash": stable_hash(item),
                    "local_text_interning_receipt_hash": stable_hash(
                        batch_interning_receipts
                    ),
                    "local_text_owner_count": len(batch_interning_receipts),
                    "reference_canonicalization_receipt_hash": stable_hash(
                        batch_reference_receipts
                    ),
                    "reference_collection_count": len(batch_reference_receipts),
                    "reference_collections_canonicalized": sum(
                        receipt["canonicalization"]
                        == "REFERENCE_SET_CANONICALIZED"
                        for receipt in batch_reference_receipts
                    ),
                    "local_text_identity_count": len({
                        receipt["text_identity"]
                        for receipt in batch_interning_receipts
                    }),
                    "provider_overwrote_deterministic_fields": False,
                    "request_local_references_persisted": False,
                    "provider_authored_claim_type": False,
                    "provider_repeated_evidence": False,
                    "cross_claim_references": 0,
                })
                extraction_items.append(item)
            batch_results.append({
                "batch_index": batch_index,
                "window_count": len(batch),
                "status": extraction["status"],
                "capsule_items": sum(
                    item["status"] == "capsule"
                    for item in extraction["results"]
                ),
                "valid_abstentions": len(explicit_abstentions),
                "atomic_provider_failure_omissions": sum(
                    item["terminal_status"]
                    == "ATOMIC_OPPORTUNITY_REJECTED_PROVIDER_FAILURE"
                    for item in atomic.terminal_statuses
                ),
                "atomic_opportunity_terminal_statuses": list(
                    atomic.terminal_statuses
                ),
                "explicit_abstentions": explicit_abstentions,
                "all_windows_explicitly_adjudicated": True,
                "estimated_tokens": max(
                    1, len(json.dumps(request, default=str)) // 4
                ),
                "provider_estimated_tokens":
                    _provider_request_token_estimate(
                        request, model=model
                    ),
                "atomic_logical_calls": len(manager.audit) - audit_start,
            })
    except Exception as exc:
        semantic_contract_failure = next((
            dict(audit["semantic_contract_failure"])
            for audit in reversed(manager.audit)
            if isinstance(audit.get("semantic_contract_failure"), Mapping)
        ), None)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({
            "status": "failed_closed",
            "stage": "capsule_extraction",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "model": model,
            "prompt_version": CAPSULE_SELECTION_SCHEMA,
            "schema_version": LIVE_SCHEMA_VERSION,
            "backend_audit": backend.audit,
            "manager_audit": manager.audit,
            "resumed_semantic_audit": manager.resumed_audit,
            "resumed_response_count": resumed_response_count,
            "outbound_payloads": atomic_outbound_payloads,
            "episode_window_count": len(windows),
            "batch_results": batch_results,
            "outbound_window_selection_rule":
                "structured_decision_units_with_recurrence_grouping",
            "deterministic_or_mock_fallback": False,
            "immutable_semantic_linkage": linkage_receipt,
            "claim_type_contract": claim_type_contract(),
            "claim_type_contract_version": CLAIM_TYPE_CONTRACT_VERSION,
            "claim_type_normalization_receipts": (
                claim_type_normalization_receipts
            ),
            "reference_canonicalization_receipts": (
                reference_canonicalization_receipts
            ),
            "capsule_output_contract": deterministic_slot_contract_receipt(),
            "capsule_materialization_receipts": (
                capsule_materialization_receipts
            ),
            "semantic_failure_family": (
                "DETERMINISTIC_SLOT_PROVIDER_OUTPUT_TRUNCATION"
                if any(
                    attempt.get("output_failure_classification")
                    == PROVIDER_LENGTH_TRUNCATION
                    for audit in manager.audit
                    for attempt in audit.get("physical_attempts", ())
                ) else semantic_contract_failure["failure_family"]
                if semantic_contract_failure is not None
                else "DETERMINISTIC_SLOT_LEARNER_SCHEMA_FAILURE"
            ),
            "semantic_contract_failure": semantic_contract_failure,
            "provider_failure_classification": next((
                attempt.get("output_failure_classification")
                for audit in reversed(manager.audit)
                for attempt in reversed(audit.get("physical_attempts", ()))
                if attempt.get("output_failure_classification")
            ), None),
            "learning_outcome_classification": (
                SCHEMA_OR_GROUNDING_REJECTED_ABSTENTION
            ),
            "abstention_audit": {
                "raw_capsule_count": _raw_capsule_count(manager.audit),
                "schema_valid_capsule_count": len(extraction_items),
                "grounding_valid_capsule_count": 0,
                "accepted_experience_updates": 0,
                "abstention_reason": (
                    "capsule extraction response failed schema or claim-type "
                    "contract validation"
                ),
            },
        }, indent=2, sort_keys=True, default=str) + "\n")
        raise
    selected = []
    selected_semantic_keys: set[str] = set()
    grounding_reports = []
    selection_errors = []
    schema_valid_capsule_count = 0
    for semantic in extraction_items:
        window = window_by_id.get(str(semantic["window_id"]))
        if window is None:
            selection_errors.append("unknown_window_id")
            continue
        if list(semantic["event_ids"]) != list(window.event_ids):
            selection_errors.append(
                f"invalid_event_linkage:{window.episode_id}")
            continue
        semantic_payload = {
            key: value for key, value in semantic.items()
            if key not in {"window_id", "event_ids"}
        }
        deterministic_effects = _deterministic_binding_effects(
            view, window, binding_facts
        )
        if deterministic_effects:
            # Runtime ledger facts are authoritative for intervention identity
            # and immediate post-observation linkage.  Do not let a semantic
            # summary invent or overwrite those fields.
            semantic_payload["intervention_effects"] = deterministic_effects
        prepared = extractor.prepare_episode(view, window)
        try:
            built = extractor._build(  # exact production capsule constructor
                view, window, prepared, semantic_payload)
            schema_valid_capsule_count += 1
            verified, report = verify_capsule(built, view)
        except (KeyError, TypeError, ValueError) as exc:
            selection_errors.append(
                f"capsule_schema_validation:{type(exc).__name__}:{exc}")
            continue
        grounding_reports.append({
            "capsule_id": verified.capsule_id, **report})
        if report["valid"] and verified.capsule_quality_status.value in {
            "GROUNDED", "GROUNDED_WITH_AMBIGUITY",
        }:
            semantic_key = stable_hash({
                "episode_type": verified.episode_type,
                "event_ids": list(verified.event_ids),
                "grounded_claims": list(verified.grounded_claims),
                "inferred_claims": list(verified.inferred_claims),
                "summary": verified.task_outcome_summary,
            })
            if semantic_key in selected_semantic_keys:
                selection_errors.append(
                    f"duplicate_semantic_capsule:{verified.capsule_id}"
                )
                continue
            selected_semantic_keys.add(semantic_key)
            selected.append(verified)
    if len(selected) > capsule_task_bound:
        raise ValueError(
            "semantic capsule extraction exceeded task capsule bound: "
            f"{len(selected)}>{capsule_task_bound}"
        )

    if extraction_items and not selected:
        rejected = {
            "status": "failed_closed",
            "stage": "capsule_grounding",
            "error_type": "SchemaOrGroundingRejectedAbstention",
            "error": (
                "provider emitted capsules, but none passed capsule schema "
                "construction and grounding"
            ),
            "model": model,
            "prompt_version": CAPSULE_SELECTION_SCHEMA,
            "schema_version": LIVE_SCHEMA_VERSION,
            "claim_type_contract": claim_type_contract(),
            "claim_type_normalization_receipts": (
                claim_type_normalization_receipts
            ),
            "learning_outcome_classification": (
                SCHEMA_OR_GROUNDING_REJECTED_ABSTENTION
            ),
            "abstention_audit": {
                "raw_capsule_count": len(extraction_items),
                "schema_valid_capsule_count": schema_valid_capsule_count,
                "grounding_valid_capsule_count": 0,
                "accepted_experience_updates": 0,
                "abstention_reason": (
                    "all emitted capsules were rejected by schema "
                    "construction or grounding"
                ),
            },
            "grounding_reports": list(grounding_reports),
            "selection_errors": list(selection_errors),
            "backend_audit": backend.audit,
            "manager_audit": manager.audit,
            "resumed_semantic_audit": manager.resumed_audit,
            "resumed_response_count": resumed_response_count,
            "outbound_payloads": atomic_outbound_payloads,
            "immutable_semantic_linkage": linkage_receipt,
            "deterministic_or_mock_fallback": False,
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(
            rejected, indent=2, sort_keys=True, default=str
        ) + "\n")
        raise RuntimeError(SCHEMA_OR_GROUNDING_REJECTED_ABSTENTION)

    groups = group_capsules(
        learnable_view(item, expected_snapshot=runtime.task_input_snapshot)
        for item in selected
    )
    templates = {
        candidate.candidate_id: candidate.to_dict()
        for candidate in (deterministic_candidate(group) for group in groups)
    }
    if templates:
        atomic_review = _review_candidate_templates_atomically(
            manager=manager, task_id=task_id, benchmark=benchmark,
            templates=templates, model=model,
            per_call_input_limit=per_call_input_limit,
            task_bound=capsule_task_bound,
        )
    else:
        atomic_review = {
            "requests": [], "preflights": [], "terminal_statuses": [],
            "accepted_templates": {}, "schema_compilation": {
                "schema_version": ATOMIC_REVIEW_RESPONSE_SCHEMA,
                "runtime_revision": RUNTIME_REVISION_ID,
                "status": "NOT_EXECUTED_NO_GROUNDED_CANDIDATES",
                "canonical_group_count": 0,
            },
        }
    candidate_requests = list(atomic_review["requests"])
    candidate_request_preflight = list(atomic_review["preflights"])
    semantic_review_terminal_statuses = list(
        atomic_review["terminal_statuses"]
    )
    accepted_templates = dict(atomic_review["accepted_templates"])
    candidate_schema_compilation = dict(
        atomic_review["schema_compilation"]
    )
    candidates = tuple(
        CandidateBindingExperience.from_dict(item)
        for item in accepted_templates.values()
    )
    candidate_abstention_reason = (
        CandidateAbstentionReason.INSUFFICIENT_REUSABLE_SUPPORT.value
        if templates and not candidates else None
    )

    accepted_capsule_ids = {
        capsule_id
        for candidate in candidates
        for capsule_id in candidate.supporting_capsule_ids
    }
    induction_capsules = tuple(
        capsule for capsule in selected
        if capsule.capsule_id in accepted_capsule_ids
    )

    archive = EvidenceCapsuleArchive(runtime.root / "evidence_archive")
    manifest = archive.publish_task(
        task_id=task_id,
        task_stream_position=stream_position,
        trajectory_id=task_id,
        trajectory_hash=stable_hash(trajectory),
        task_completed=True,
        capsules=induction_capsules,
        extraction_version=CAPSULE_SELECTION_SCHEMA,
        prompt_version=CAPSULE_SELECTION_SCHEMA,
    )
    store_view = runtime.store.open_snapshot(runtime.task_input_snapshot)
    transaction = runtime.store.begin_post_task_transaction(
        task_id=task_id,
        task_stream_position=stream_position,
        task_outcome_reference=str(
            task_result.get("runtime_result_reference") or target),
        trajectory_hash=stable_hash(trajectory),
        binding_audit_hash=stable_hash({
            "task_id": task_id,
            "runtime_history_count": len(runtime_history),
                "input_snapshot_id": runtime.task_input_snapshot,
                "binding_event_count": len(binding_facts),
                "binding_event_ids": [
                    item["binding_event_id"] for item in binding_facts
                ],
            }),
        input_snapshot_id=runtime.task_input_snapshot,
    )
    if candidates:
        learner = BindingExperienceLearner(
            backend=_ReviewedCandidateBackend(candidates))
        learner_result = learner.learn_from_task(
            task_id=task_id,
            capsule_manifest_id=stable_hash(manifest),
            archive=archive,
            store=runtime.store,
            input_snapshot_id=store_view.snapshot_id,
            transaction=transaction,
        )
        output_snapshot = learner.commit_learning_result(transaction)
        mutation_proposals = list(learner_result.mutation_proposals)
        learner_decisions = list(learner_result.learner_decisions)
        learner_result_payload = learner_result.to_dict()
    else:
        output_snapshot = transaction.commit()
        mutation_proposals = []
        learner_decisions = []
        learner_result_payload = {
            "status": "ABSTAINED",
            "task_id": task_id,
            "input_snapshot_id": store_view.snapshot_id,
            "output_snapshot_id": output_snapshot.snapshot_id,
            "reason": "no independently reviewed candidate",
        }

    if mutation_proposals:
        learning_outcome_classification = VALID_EXPERIENCE_UPDATE
        abstention_reason = None
    elif not extraction_items:
        learning_outcome_classification = VALID_SEMANTIC_ABSTENTION
        abstention_reason = (
            "every episode window returned a schema-valid explicit semantic "
            "abstention"
        )
    else:
        learning_outcome_classification = VALID_SEMANTIC_ABSTENTION
        abstention_reason = (
            candidate_abstention_reason
            or "schema- and grounding-valid evidence produced no accepted "
               "experience update"
        )
    abstention_audit = {
        "raw_capsule_count": len(extraction_items),
        "schema_valid_capsule_count": schema_valid_capsule_count,
        "grounding_valid_capsule_count": len(selected),
        "accepted_experience_updates": len(mutation_proposals),
        "abstention_reason": abstention_reason,
    }
    learner_result_payload["learning_outcome_classification"] = (
        learning_outcome_classification
    )
    learner_result_payload["abstention_audit"] = abstention_audit

    result = {
        "task_id": task_id,
        "benchmark": benchmark,
        "model": model,
        "prompt_versions": [
            CAPSULE_SELECTION_SCHEMA,
            CANDIDATE_REVIEW_SCHEMA,
        ],
        "schema_version": LIVE_SCHEMA_VERSION,
        "claim_type_contract": claim_type_contract(),
        "claim_type_contract_version": CLAIM_TYPE_CONTRACT_VERSION,
        "claim_type_normalization_receipts": (
            claim_type_normalization_receipts
        ),
        "capsule_text_interning_receipts": capsule_text_interning_receipts,
        "capsule_text_interning_receipts_sha256": stable_hash(
            capsule_text_interning_receipts
        ),
        "reference_canonicalization_receipts": (
            reference_canonicalization_receipts
        ),
        "reference_canonicalization_receipts_sha256": stable_hash(
            reference_canonicalization_receipts
        ),
        "learning_outcome_classification": (
            learning_outcome_classification
        ),
        "abstention_audit": abstention_audit,
        "candidate_provider_schema_compilation":
            candidate_schema_compilation,
        "candidate_request_preflight": candidate_request_preflight,
        "runtime_revision": RUNTIME_REVISION_ID,
        "semantic_review_terminal_statuses": (
            semantic_review_terminal_statuses
        ),
        "semantic_review_health": {
            "evidence_groups_reviewed": len(
                semantic_review_terminal_statuses
            ),
            "REVIEW_ACCEPTED": sum(
                item["terminal_status"] == "REVIEW_ACCEPTED"
                for item in semantic_review_terminal_statuses
            ),
            "REVIEW_REJECTED": sum(
                item["terminal_status"] == "REVIEW_REJECTED"
                for item in semantic_review_terminal_statuses
            ),
            "REVIEW_REJECTED_PROVIDER_FAILURE": sum(
                item["terminal_status"]
                == "REVIEW_REJECTED_PROVIDER_FAILURE"
                for item in semantic_review_terminal_statuses
            ),
            "unmatched_groups": 0,
            "unreviewed_groups": 0,
            "implicit_acceptances": 0,
            "groups_conservatively_dropped": sum(
                item["terminal_status"]
                == "REVIEW_REJECTED_PROVIDER_FAILURE"
                for item in semantic_review_terminal_statuses
            ),
        },
        "atomic_extraction_health": {
            "opportunities_adjudicated": sum(
                len(item["atomic_opportunity_terminal_statuses"])
                for item in batch_results
            ),
            "ATOMIC_OPPORTUNITY_EMITTED": sum(
                terminal["terminal_status"]
                == "ATOMIC_OPPORTUNITY_EMITTED"
                for item in batch_results
                for terminal in item["atomic_opportunity_terminal_statuses"]
            ),
            "ATOMIC_OPPORTUNITY_ABSTAINED": sum(
                terminal["terminal_status"]
                == "ATOMIC_OPPORTUNITY_ABSTAINED"
                for item in batch_results
                for terminal in item["atomic_opportunity_terminal_statuses"]
            ),
            "ATOMIC_OPPORTUNITY_REJECTED_PROVIDER_FAILURE": sum(
                item["atomic_provider_failure_omissions"]
                for item in batch_results
            ),
            "accepted_semantic_output_from_provider_failures": 0,
        },
        "learner_resource_envelope": resource_envelope,
        "capsules_generated": len(extraction_items),
        "capsules_grounded_and_reliable": len(selected),
        "capsules_semantically_selected": len(induction_capsules),
        "candidates_created": len(candidates),
        "accepted_mutations": len(mutation_proposals),
        "rejected_unadjudicated_candidates": 0,
        "mutation_schema_adjudication_completed": True,
        "structurally_valid_candidate_experiences": len(candidates),
        "structurally_valid_mutation_proposals": len(
            mutation_proposals),
        "candidate_adjudication": learner_decisions,
        "candidate_abstention_reason": candidate_abstention_reason,
        "grounding_reports": list(grounding_reports),
        "selection_errors": selection_errors,
        "outbound_window_selection_rule":
            "structured_decision_units_with_recurrence_grouping",
        "event_payload_serialization": "once_per_batch_by_event_id",
        "capsule_output_contract": deterministic_slot_contract_receipt(),
        "capsule_output_materialization": {
            "schema_version": COMPACT_CAPSULE_OUTPUT_SCHEMA_VERSION,
            "provider_authored_fields": [
                "one atomic claim statement and confidence per opportunity",
                "type-specific basis and owner-inline relation metadata",
                "multi-action violation selection when mechanically required",
            ],
            "locally_materialized_fields": [
                "opportunity/type/evidence identity", "window_id", "event_ids",
                "claim_id", "collection", "inferred status", "summary",
                "singleton target and violating-action identities",
                "canonical evidence sets and their audit receipts",
            ],
            "accepted_partial_responses": 0,
        },
        "capsule_materialization_receipts": (
            capsule_materialization_receipts
        ),
        "immutable_semantic_linkage": linkage_receipt,
        "learner_episode_packaging": packaging_receipt,
        "learner_episode_packaging_artifact": (
            packaging_receipt_path.name if packaging_receipt_path else None
        ),
        "unique_events_packaged": len(event_catalog),
        "maximum_capsules_per_episode": MAX_CAPSULES_PER_EPISODE,
        "maximum_capsules_per_task": capsule_task_bound,
        "total_normalized_events": len(view.events),
        "binding_event_count": len(binding_facts),
        "binding_event_ids": [
            item["binding_event_id"] for item in binding_facts
        ],
        "binding_event_artifact": (
            binding_artifact.name if binding_facts else None
        ),
        "binding_event_artifact_sha256": (
            binding_artifact_sha256
        ),
        "binding_decision_cycle_count": len(cycle_facts),
        "binding_decision_cycle_ids": [
            item["decision_cycle_id"] for item in cycle_facts
        ],
        "compact_think_action_trajectory_sha256": stable_hash(trajectory),
        "episode_windows_generated": len(windows),
        "provider_windows_after_decomposition": len(prepared_windows),
        "window_decomposition": window_decomposition_summary,
        "episode_types": [
            window.episode_type.value for window in windows
        ],
        "windows_sent": sum(item["window_count"] for item in batch_results),
        "valid_episode_abstentions": sum(
            item["valid_abstentions"] for item in batch_results
        ),
        "episode_batches": batch_results,
        "outbound_payloads": atomic_outbound_payloads + candidate_requests,
        "capsule_manifest": manifest,
        "learner_result": learner_result_payload,
        "input_snapshot_id": runtime.task_input_snapshot,
        "output_snapshot_id": output_snapshot.snapshot_id,
        "records": [
            item.to_dict() for item in output_snapshot.experiences
            if item.latest_update_task_id == task_id
        ],
        "backend_audit": backend.audit,
        "manager_audit": manager.audit,
        "resumed_semantic_audit": manager.resumed_audit,
        "resumed_response_count": resumed_response_count,
        "deterministic_or_mock_fallback": False,
        "semantic_calls": len(backend.audit),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(
        result, indent=2, sort_keys=True, default=str) + "\n")
    return result
