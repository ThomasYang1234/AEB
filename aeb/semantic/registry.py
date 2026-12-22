"""One shared manager for capsule, learner, matching, and attribution calls."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable, Mapping

from aeb.core.schemas import stable_hash
from aeb.campaign.anti_leakage import (
    OfficialSignalLeakageError, validate_learning_payload,
)
from .audit import redact
from .backend import SemanticBackend
from .budget import SemanticBudget
from .cache import SemanticCache
from .config import SemanticBackendConfig
from .envelope import (
    SemanticResponseContractError, compliance_retry_request,
)


_SEMANTIC_HASH_OPERATIONAL_KEYS = {
    "_response_json_schema",
    "_provider_output_cap_tokens",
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

PROVIDER_OUTPUT_TRUNCATION_CONFIRMED = (
    "PROVIDER_OUTPUT_TRUNCATION_CONFIRMED"
)
PROVIDER_LENGTH_TRUNCATION = "PROVIDER_LENGTH_TRUNCATION"
LOCAL_OUTPUT_TRUNCATION_CONFIRMED = "LOCAL_OUTPUT_TRUNCATION_CONFIRMED"
MODEL_MALFORMED_JSON_WITHOUT_TRUNCATION = (
    "MODEL_MALFORMED_JSON_WITHOUT_TRUNCATION"
)
PROVIDER_STRUCTURED_OUTPUT_CONTRACT_FAILURE = (
    "PROVIDER_STRUCTURED_OUTPUT_CONTRACT_FAILURE"
)
_PROVIDER_LENGTH_REASONS = {
    "length", "max_tokens", "max_output_tokens", "token_limit",
}


def analyze_json_termination(text: str) -> dict[str, Any]:
    """Describe an answer body's lexical state without repairing it."""
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        parse_error = {
            "message": exc.msg,
            "line": exc.lineno,
            "column": exc.colno,
            "character_offset": exc.pos,
        }
    else:
        return {
            "valid_json": True,
            "parse_error": None,
            "ends_inside_string": False,
            "ends_inside_escape_sequence": False,
            "ends_inside_numeric_value": False,
            "open_object_count": 0,
            "open_array_count": 0,
            "closing_delimiters_visibly_missing": False,
        }

    stack: list[str] = []
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "{[":
            stack.append(character)
        elif character == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif character == "]" and stack and stack[-1] == "[":
            stack.pop()
    stripped = text.rstrip()
    numeric_tail = re.search(
        r"(?:^|[\[,:])\s*-?(?:0|[1-9]\d*)(?:\.\d*)?(?:[eE][+-]?\d*)?$",
        stripped,
    )
    return {
        "valid_json": False,
        "parse_error": parse_error,
        "ends_inside_string": in_string,
        "ends_inside_escape_sequence": in_string and escaped,
        "ends_inside_numeric_value": bool(numeric_tail) and not in_string,
        "open_object_count": stack.count("{"),
        "open_array_count": stack.count("["),
        "closing_delimiters_visibly_missing": bool(stack),
    }


def classify_structured_output_failure(
    text: str, *, provider_metadata: Mapping[str, Any] | None = None,
    structured_output_requested: bool = True,
    local_truncation_detected: bool = False,
) -> str | None:
    """Return the evidenced failure family; never infer length from a cap hit."""
    if analyze_json_termination(text)["valid_json"]:
        return None
    metadata = dict(provider_metadata or {})
    if local_truncation_detected:
        return LOCAL_OUTPUT_TRUNCATION_CONFIRMED
    reasons = {
        str(value).strip().lower()
        for value in (
            metadata.get("finish_reason"), metadata.get("stop_reason")
        )
        if value is not None
    }
    if metadata.get("provider_truncation_signal") is True or (
        reasons & _PROVIDER_LENGTH_REASONS
    ):
        return PROVIDER_OUTPUT_TRUNCATION_CONFIRMED
    if structured_output_requested:
        return PROVIDER_STRUCTURED_OUTPUT_CONTRACT_FAILURE
    return MODEL_MALFORMED_JSON_WITHOUT_TRUNCATION


def _backend_response_metadata(backend: SemanticBackend) -> dict[str, Any]:
    audit = getattr(backend, "audit", None)
    if not isinstance(audit, list) or not audit:
        return {}
    latest = audit[-1]
    if not isinstance(latest, Mapping):
        return {}
    return {
        str(key): value
        for key, value in latest.items()
        if key != "raw_structured_output"
    }


def semantic_request_projection(value: Any) -> Any:
    """Project a request onto evidence/instructions, excluding transport."""
    if isinstance(value, Mapping):
        return {
            str(key): semantic_request_projection(item)
            for key, item in sorted(value.items(), key=lambda row: str(row[0]))
            if str(key) not in _SEMANTIC_HASH_OPERATIONAL_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [semantic_request_projection(item) for item in value]
    return value


def semantic_request_hash(request: Mapping[str, Any]) -> str:
    return stable_hash(semantic_request_projection(request))


class SemanticBackendManager:
    PURPOSES = {
        "capsule_extraction", "experience_induction", "experience_matching",
        "outcome_attribution", "policy_experiment",
        "episode_semantic_discovery", "atomic_claim_elaboration",
        "semantic_review",
    }

    def __init__(self, config: SemanticBackendConfig, backend: SemanticBackend):
        self.config, self.backend = config, backend
        self.cache = SemanticCache()
        self.budget = SemanticBudget(
            config.max_calls, config.max_input_tokens, config.max_output_tokens
        )
        self.audit: list[dict[str, Any]] = []
        self.resumed_audit: list[dict[str, Any]] = []
        self.provider_call_count = 0

    def seed_completed(
        self, audits: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    ) -> int:
        """Seed only completed validated responses for fail-safe resume."""
        seeded = 0
        for raw in audits:
            item = dict(raw)
            request = item.get("request")
            response = item.get("response")
            if (
                item.get("status") != "ok"
                or not isinstance(request, Mapping)
                or not isinstance(response, Mapping)
            ):
                continue
            key = self.cache.key(
                provider=self.config.provider, model=self.config.model,
                prompt_version=self.config.prompt_version,
                schema_version=self.config.schema_version,
                request=request,
            )
            self.cache.put(key, response)
            self.resumed_audit.append(item)
            seeded += 1
        return seeded

    def structured_call(
        self, purpose: str, request: Mapping[str, Any],
        validator: Callable[[Mapping[str, Any]], Any],
    ) -> Any:
        if purpose not in self.PURPOSES:
            raise ValueError("unknown semantic purpose")
        try:
            validate_learning_payload(
                request, context=f"semantic_backend_request:{purpose}")
        except OfficialSignalLeakageError as exc:
            self.audit.append({
                "purpose": purpose,
                "status": "official_signal_leakage_rejected",
                "provider_call_executed": False,
                "request": redact(dict(request)),
                "violations": list(exc.violations),
            })
            raise
        key = self.cache.key(
            provider=self.config.provider, model=self.config.model,
            prompt_version=self.config.prompt_version,
            schema_version=self.config.schema_version, request=request,
        )
        cached = self.cache.get(key)
        immutable_semantic_request_hash = semantic_request_hash(request)
        if cached is not None:
            result = validator(cached)
            self.audit.append({
                "purpose": purpose, "cache_key": key,
                "status": "cache_hit", "provider_call_executed": False,
                "budget_charged": False, "request": redact(dict(request)),
                "response": redact(cached),
                "schema_compliance_retries": 0,
                "semantic_request_hash": immutable_semantic_request_hash,
                "semantic_request_hashes": [
                    immutable_semantic_request_hash
                ],
                "semantic_request_unchanged_across_attempts": True,
            })
            return result
        initial_input_tokens = max(1, len(json.dumps(request)) // 4)
        if initial_input_tokens > self.config.max_input_tokens:
            raise RuntimeError(
                "semantic request exceeds configured input-token preflight: "
                f"{initial_input_tokens}>{self.config.max_input_tokens}"
            )
        remaining_input_tokens = (
            self.config.max_input_tokens - self.budget.used[1]
        )
        if initial_input_tokens > remaining_input_tokens:
            raise RuntimeError(
                "semantic request exceeds remaining cumulative input-token "
                f"budget before provider call: {initial_input_tokens}>"
                f"{remaining_input_tokens}"
            )

        raw_responses: list[str] = []
        physical_attempts: list[dict[str, Any]] = []
        active_request = dict(request)
        contract_retries = 0
        attempted_input_tokens = 0
        attempted_output_tokens = 0
        provider_attempt_request_hashes: list[str] = []
        semantic_request_hashes: list[str] = []
        accepted_raw_response: dict[str, Any] | None = None
        try:
            while True:
                if self.provider_call_count >= self.config.max_calls:
                    raise RuntimeError(
                        "LEARNER_CALL_BUDGET_EXCEEDED: semantic provider "
                        "physical call limit exhausted"
                    )
                active_input_tokens = max(
                    1, len(json.dumps(active_request)) // 4
                )
                remaining_input_tokens = (
                    self.config.max_input_tokens - self.budget.used[1]
                )
                if active_input_tokens > remaining_input_tokens:
                    raise RuntimeError(
                        "semantic retry exceeds remaining cumulative "
                        "input-token budget before provider call: "
                        f"{active_input_tokens}>{remaining_input_tokens}"
                    )
                # Reserve every provider attempt before transmission. Invalid
                # JSON and schema retries consume call/input budget too.
                active_semantic_hash = semantic_request_hash(active_request)
                semantic_request_hashes.append(active_semantic_hash)
                if active_semantic_hash != immutable_semantic_request_hash:
                    raise RuntimeError(
                        "semantic evidence changed across provider attempts"
                    )
                provider_attempt_request_hashes.append(
                    stable_hash(active_request)
                )
                self.budget.reserve_call(active_input_tokens)
                attempted_input_tokens += active_input_tokens
                self.provider_call_count += 1
                text = self.backend.call(active_request)
                raw_responses.append(text)
                response_bytes = text.encode("utf-8")
                physical_attempt = {
                    "attempt_index": len(raw_responses) - 1,
                    "semantic_request_hash": active_semantic_hash,
                    "provider_attempt_request_hash": (
                        provider_attempt_request_hashes[-1]
                    ),
                    "raw_response_characters": len(text),
                    "raw_response_bytes": len(response_bytes),
                    "raw_response_sha256": hashlib.sha256(
                        response_bytes
                    ).hexdigest(),
                    "provider_metadata": _backend_response_metadata(
                        self.backend
                    ),
                }
                physical_attempts.append(physical_attempt)
                active_output_tokens = max(1, len(text) // 4)
                self.budget.charge_output(active_output_tokens)
                attempted_output_tokens += active_output_tokens
                try:
                    raw = json.loads(text)
                except json.JSONDecodeError as exc:
                    output_failure = classify_structured_output_failure(
                        text,
                        provider_metadata=physical_attempt[
                            "provider_metadata"
                        ],
                        structured_output_requested=True,
                    )
                    atomic_extraction = purpose in {
                        "episode_semantic_discovery", "atomic_claim_elaboration",
                    }
                    if (
                        (purpose == "capsule_extraction" or atomic_extraction)
                        and output_failure
                        == PROVIDER_OUTPUT_TRUNCATION_CONFIRMED
                    ):
                        output_failure = PROVIDER_LENGTH_TRUNCATION
                    physical_attempt.update({
                        "status": "malformed_json",
                        "json_termination": analyze_json_termination(text),
                        "output_failure_classification": output_failure,
                    })
                    retryable_length = (
                        (purpose == "capsule_extraction" or atomic_extraction)
                        and output_failure == PROVIDER_LENGTH_TRUNCATION
                        and (
                            atomic_extraction or isinstance(
                                request.get("capsule_output_contract"), Mapping
                            )
                        )
                    )
                    # Both atomic stages get the frozen single compliance
                    # retry for any malformed structured response.  They are
                    # deliberately small enough that malformed JSON is not
                    # treated as a reason to change evidence, schema, or cap.
                    retryable_atomic = atomic_extraction
                    retryable_induction = purpose in {
                        "experience_induction", "semantic_review",
                    }
                    if not (
                        retryable_length or retryable_atomic
                        or retryable_induction
                    ) or (
                        contract_retries >= min(
                        1, self.config.max_invalid_json_retries
                        )
                    ):
                        raise
                    contract_retries += 1
                    physical_attempt["retry_reason"] = (
                        PROVIDER_LENGTH_TRUNCATION
                        if retryable_length
                        else "MALFORMED_ATOMIC_STRUCTURED_OUTPUT"
                        if retryable_atomic
                        else "MALFORMED_ATOMIC_SEMANTIC_REVIEW_JSON"
                        if purpose == "semantic_review"
                        else "MALFORMED_FINAL_INDUCTION_JSON"
                    )
                    active_request = compliance_retry_request(request, exc)
                    continue
                if (
                    not isinstance(raw, Mapping)
                    and purpose != "semantic_review"
                ):
                    raise SemanticResponseContractError(
                        "semantic response must be a JSON object"
                    )
                try:
                    if not isinstance(raw, Mapping):
                        raise SemanticResponseContractError(
                            "semantic response must be a JSON object"
                        )
                    result = validator(raw)
                    accepted_raw_response = dict(raw)
                    physical_attempt["status"] = "accepted"
                    break
                except SemanticResponseContractError as exc:
                    structured_contract_failure = (
                        exc.audit_fields(physical_attempt=len(raw_responses))
                        if callable(getattr(exc, "audit_fields", None))
                        else None
                    )
                    provider_metadata = physical_attempt[
                        "provider_metadata"
                    ]
                    provider_reasons = {
                        str(value).strip().lower()
                        for value in (
                            provider_metadata.get("finish_reason"),
                            provider_metadata.get("stop_reason"),
                        )
                        if value is not None
                    }
                    schema_failure_classification = (
                        PROVIDER_LENGTH_TRUNCATION
                        if purpose in {
                            "capsule_extraction", "episode_semantic_discovery",
                            "atomic_claim_elaboration",
                        } and (
                            provider_metadata.get(
                                "provider_truncation_signal"
                            ) is True
                            or provider_reasons & _PROVIDER_LENGTH_REASONS
                        )
                        else "ORDINARY_SCHEMA_INVALID_RESPONSE"
                        if purpose in {
                            "capsule_extraction", "episode_semantic_discovery",
                            "atomic_claim_elaboration",
                        }
                        else "SCHEMA_CONTRACT_REJECTION"
                    )
                    physical_attempt.update({
                        "status": "schema_contract_rejected",
                        "output_failure_classification": (
                            schema_failure_classification
                        ),
                        "validator_error": f"{type(exc).__name__}: {exc}",
                        "semantic_contract_failure": structured_contract_failure,
                    })
                    if (
                        contract_retries >= min(
                            1, self.config.max_invalid_json_retries
                        )
                    ):
                        raise
                    contract_retries += 1
                    physical_attempt["retry_reason"] = (
                        schema_failure_classification
                    )
                    active_request = compliance_retry_request(request, exc)
        except Exception as exc:
            structured_contract_failure = (
                exc.audit_fields(physical_attempt=len(raw_responses))
                if callable(getattr(exc, "audit_fields", None))
                else None
            )
            self.audit.append({
                "purpose": purpose, "cache_key": key, "status": "failed_closed",
                "error_type": type(exc).__name__, "error": str(exc),
                "request": redact(dict(request)),
                "raw_responses": raw_responses,
                "input_tokens": attempted_input_tokens,
                "output_tokens": attempted_output_tokens,
                "budget_charged": bool(attempted_input_tokens),
                "schema_compliance_retries": contract_retries,
                "semantic_request_hash": immutable_semantic_request_hash,
                "semantic_request_hashes": semantic_request_hashes,
                "semantic_request_unchanged_across_attempts": (
                    bool(semantic_request_hashes)
                    and len(set(semantic_request_hashes)) == 1
                ),
                "provider_attempt_request_hashes": (
                    provider_attempt_request_hashes
                ),
                "physical_attempts": physical_attempts,
                "semantic_contract_failure": structured_contract_failure,
            })
            raise
        validated_response = (
            dict(result) if isinstance(result, Mapping)
            else {"value": result}
        )
        if accepted_raw_response is None:
            raise RuntimeError("semantic response accepted without raw envelope")
        # Cache the provider's raw parsed envelope, not a validator's
        # canonicalized projection. Cache hits and resumed responses must
        # cross the same parser/canonicalizer boundary and reproduce the same
        # normalization receipts.
        self.cache.put(key, accepted_raw_response)
        self.audit.append({
            "purpose": purpose, "cache_key": key, "status": "ok",
            "provider": self.config.provider, "model": self.config.model,
            "prompt_hash": stable_hash(self.config.prompt_version),
            "schema_hash": stable_hash(self.config.schema_version),
            "input_tokens": attempted_input_tokens,
            "output_tokens": attempted_output_tokens,
            "request": redact(dict(request)),
            "response": redact(accepted_raw_response),
            "validated_response": redact(validated_response),
            "raw_responses": raw_responses,
            "schema_compliance_retries": contract_retries,
            "semantic_request_hash": immutable_semantic_request_hash,
            "semantic_request_hashes": semantic_request_hashes,
            "semantic_request_unchanged_across_attempts": (
                bool(semantic_request_hashes)
                and len(set(semantic_request_hashes)) == 1
            ),
            "provider_attempt_request_hashes": (
                provider_attempt_request_hashes
            ),
            "physical_attempts": physical_attempts,
        })
        return result
