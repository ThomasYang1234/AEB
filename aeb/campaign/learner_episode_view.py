"""Deterministic, globally bounded AEB learner-evidence packaging.

This module is intentionally AEB-specific.  It projects agent-visible WebArena
execution and typed Binding evidence onto a fixed schema before the semantic
learner request is built.  It never serializes arbitrary BrowserGym objects.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from aeb.core.schemas import canonical_json, stable_hash


SCHEMA_VERSION = "aeb.learner_episode_view.v1.7.4"
LEGACY_OBSERVATION_SCHEMA_VERSION = "aeb.learner_episode_view.v1.7.1"
LEARNER_BINDING_PROJECTION_SCHEMA_VERSION = (
    "aeb.learner_binding_projection.v1"
)


class LearnerEpisodePackagingError(RuntimeError):
    """Raised before provider construction when the semantic floor cannot fit."""


@dataclass(frozen=True)
class LearnerEpisodeView:
    runtime_history: tuple[dict[str, Any], ...]
    compact_trajectory: str
    binding_events: tuple[dict[str, Any], ...]
    binding_cycles: tuple[dict[str, Any], ...]
    receipt: dict[str, Any]


_PAIR_RE = re.compile(
    r"<think>\s*\n?(.*?)\n?\s*</think>\s*"
    r"<action>\s*\n?(.*?)\n?\s*</action>",
    re.DOTALL,
)
_FINAL_RE = re.compile(
    r"<final_answer>\s*\n?(.*?)\n?\s*</final_answer>", re.DOTALL
)

_TIER_LIMITS = (
    {"think": 2_000, "action": 2_000, "visible_text": 4_000,
     "error": 2_000, "url": 1_000},
    {"think": 1_200, "action": 1_500, "visible_text": 2_500,
     "error": 1_500, "url": 800},
    {"think": 700, "action": 1_000, "visible_text": 1_400,
     "error": 1_000, "url": 600},
    {"think": 256, "action": 512, "visible_text": 512,
     "error": 512, "url": 384},
)
_PROJECTION_TIER_LIMITS = (
    {"think": 1_000, "action": 1_000, "visible_text": 2_000,
     "error": 1_000, "url": 600},
    {"think": 512, "action": 768, "visible_text": 1_000,
     "error": 768, "url": 512},
    {"think": 256, "action": 512, "visible_text": 512,
     "error": 512, "url": 384},
    {"think": 192, "action": 256, "visible_text": 384,
     "error": 384, "url": 256},
)

_HISTORY_METADATA_FIELDS = (
    "decision_id", "decision_cycle_id", "snapshot_id",
    "global_binding_plan_id", "retrieved_count",
    "retrieved_experience_ids", "applicable_count", "activated_count",
    "activated_experience_ids", "intervention_count", "binding_action",
    "pre_action_state", "post_proposal_state", "advice_packet_id",
    "advice_delivery_status", "binding_event_ids",
    "persistent_store_unchanged", "note",
    "parser_retry_count", "physical_model_call_count", "model_call_identity",
)
_RUNTIME_REFERENCE_FIELDS = (
    "state_before_reference", "state_after_reference",
    "observation_reference", "action_event_id", "observation_event_id",
    "immutable_ledger_reference", "store_snapshot_id",
)
_BINDING_EVENT_FIELDS = (
    "binding_event_id", "event_type", "task_id", "decision_id",
    "sequence_index", "experience_id",
    "experience_version", "obligation_instance_id", "binding_decision_id",
    "global_binding_plan_id", "binding_action", "proposed_action_id",
    "revised_action_id", "executed_action_id", "observation_reference",
    "state_before_reference", "state_after_reference",
    "utility_snapshot_hash", "control_budget_before", "control_budget_after",
    "ambiguity_flags", "source_payload_hash",
    "causal_utility_claim",
)
_BINDING_RUNTIME_FIELDS = (
    "decision_cycle_id",
    "experience_id", "experience_version", "retrieved_experience_ids",
    "activated_experience_ids", "pre_action_state", "post_proposal_state",
    "advice_packet_id", "advice_delivery_status", "advice_prepared",
    "advice_delivered", "advice_consumed", "advice_dropped",
    "advice_packet_hash", "experience_ids", "delivery_status",
    "prompt_message_id", "model_call_identity", "original_proposal",
    "proposed_action", "final_action", "executed_action",
    "same_cycle_escalation", "enforcement_applied", "fallback_used",
    "reason", "failure", "progress", "obligation_satisfied",
    "false_positive_signal", "environment_dispatch_ready",
    "proposal_features_present", "causal_utility_claim", "constraint",
    "lifecycle_before", "lifecycle_after", "transition",
    "phase", "effective_before_current_prompt", "prompt_payload_hash",
    "message_index", "step_action_cycle_index", "binding_phase",
    "decision_reason", "applicability_confidence", "violation_result",
    "violation_imminence", "satisfaction_result", "contradiction_flags",
    "new_control_level", "original_action_hash", "request_id",
    "validation", "conflict_resolution", "resolution",
)
_BINDING_CYCLE_FIELDS = (
    "schema_version", "decision_cycle_id", "task_id", "sequence_index",
    "store_snapshot_id", "retrieved_experience_ids",
    "activated_experience_ids", "pre_action_state", "advice_packet_id",
    "advice_delivery_status", "prompt_message_id", "post_proposal_state",
    "original_proposal", "executed_action", "binding_event_ids", "status",
)
_ROUTINE_BINDING_EVENT_TYPES = frozenset({
    "PRE_ACTION_PHASE_STARTED",
    "PRE_ACTION_PHASE_COMPLETED",
    "BINDING_NOOP_SELECTED",
    "POST_PROPOSAL_PHASE_STARTED",
    "POST_PROPOSAL_PHASE_COMPLETED",
    "FINAL_ACTION_SELECTED",
    "ENVIRONMENT_ACTION_EXECUTED",
    "POST_BINDING_OBSERVATION_LINKED",
})
_MATERIAL_BINDING_EVENT_TYPES = frozenset({
    "ADVICE_PREPARED",
    "ADVICE_DELIVERED",
    "ADVICE_CONSUMED_BY_MODEL_CALL",
    "ADVICE_DROPPED_NOT_DELIVERED",
    "ADVICE_RECONSIDERATION_REQUESTED",
    "ADVICE_FOLLOWED",
    "ADVICE_IGNORED",
    "ENFORCEMENT_PREPARED",
    "ENFORCEMENT_BLOCKED_ACTION",
    "ENFORCEMENT_REPLAN_REQUESTED",
    "ENFORCEMENT_REDIRECTED_ACTION",
    "ENFORCEMENT_FALLBACK",
    "BINDING_DOWNGRADED",
    "BINDING_RELEASED",
    "BINDING_CONFLICT_DETECTED",
    "BINDING_CONFLICT_RESOLVED",
    "BINDING_BUDGET_EXHAUSTED",
    "DECISION_CYCLE_ABORTED",
})
_MATERIAL_BINDING_FACT_FIELDS = (
    "experience_id", "experience_version", "experience_ids",
    "advice_packet_id", "advice_delivery_status", "advice_prepared",
    "advice_delivered", "advice_consumed", "advice_dropped",
    "advice_packet_hash", "delivery_status", "prompt_message_id",
    "same_cycle_escalation", "enforcement_applied", "fallback_used",
    "reason", "failure", "progress", "obligation_satisfied",
    "false_positive_signal", "environment_dispatch_ready",
    "proposal_features_present", "constraint", "lifecycle_before",
    "lifecycle_after", "transition", "decision_reason",
    "applicability_confidence", "violation_result",
    "violation_imminence", "satisfaction_result",
    "contradiction_flags", "new_control_level", "validation",
    "conflict_resolution", "resolution",
)
_OMITTED_OBSERVATION_FIELDS = frozenset({
    "screenshot", "image", "images", "axtree_object", "dom_object",
    "dom_txt", "pruned_html", "extra_element_properties", "goal_object",
    "chat_messages",
})


def _serialized_characters(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


def _cardinality(value: Any) -> int | None:
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        return len(value)
    return None


def _bounded_text(
    value: Any, limit: int, *, path: str, receipts: list[dict[str, Any]],
) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    marker = f"\n...[AEB_TRUNCATED sha256={digest} chars={len(text)}]...\n"
    if len(marker) >= limit:
        output = marker[:limit]
    else:
        available = limit - len(marker)
        head = (available + 1) // 2
        tail = available - head
        output = text[:head] + marker + (text[-tail:] if tail else "")
    receipts.append({
        "path": path,
        "reason": "deterministic_head_tail_text_limit",
        "original_characters": len(text),
        "retained_characters": len(output),
        "source_sha256": digest,
    })
    return output


def _bounded_identifiers(
    value: Any, *, path: str, maximum: int,
    receipts: list[dict[str, Any]], text_limit: int = 256,
) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (set, frozenset)):
        values = sorted(value, key=str)
    else:
        values = list(value) if isinstance(value, (list, tuple)) else [value]
    if len(values) > maximum:
        receipts.append({
            "path": path,
            "reason": "deterministic_collection_cardinality_limit",
            "original_items": len(values),
            "retained_items": maximum,
        })
        values = values[:maximum]
    return [
        _bounded_text(item, text_limit, path=f"{path}[{index}]", receipts=receipts)
        for index, item in enumerate(values)
    ]


def _bounded_known_value(
    value: Any, *, path: str, receipts: list[dict[str, Any]], depth: int = 0,
) -> Any:
    """Bound values only after their containing field passed a whitelist."""

    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _bounded_text(value, 1_000, path=path, receipts=receipts)
    if depth >= 2:
        return _bounded_text(value, 512, path=path, receipts=receipts)
    if isinstance(value, Mapping):
        items = sorted(value.items(), key=lambda item: str(item[0]))
        if len(items) > 16:
            receipts.append({
                "path": path,
                "reason": "deterministic_mapping_cardinality_limit",
                "original_items": len(items),
                "retained_items": 16,
            })
            items = items[:16]
        return {
            _bounded_text(key, 128, path=f"{path}.key", receipts=receipts):
            _bounded_known_value(
                item, path=f"{path}.{key}", receipts=receipts, depth=depth + 1
            )
            for key, item in items
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        items = (
            sorted(value, key=str)
            if isinstance(value, (set, frozenset)) else list(value)
        )
        if len(items) > 32:
            receipts.append({
                "path": path,
                "reason": "deterministic_sequence_cardinality_limit",
                "original_items": len(items),
                "retained_items": 32,
            })
            items = items[:32]
        return [
            _bounded_known_value(
                item, path=f"{path}[{index}]", receipts=receipts,
                depth=depth + 1,
            )
            for index, item in enumerate(items)
        ]
    return _bounded_text(
        f"{type(value).__module__}.{type(value).__qualname__}",
        256,
        path=path,
        receipts=receipts,
    )


def _parse_compact_trajectory(value: str) -> tuple[list[dict[str, str]], str | None]:
    pairs = [
        {"think": match.group(1), "action": match.group(2)}
        for match in _PAIR_RE.finditer(value)
    ]
    final = _FINAL_RE.search(value)
    return pairs, final.group(1) if final else None


def _render_compact_trajectory(
    pairs: Sequence[Mapping[str, str]], final_answer: str | None, *,
    limits: Mapping[str, int], receipts: list[dict[str, Any]],
) -> str:
    blocks = []
    for index, pair in enumerate(pairs):
        think = _bounded_text(
            pair.get("think"), int(limits["think"]),
            path=f"compact_trajectory.steps[{index}].think", receipts=receipts,
        )
        action = _bounded_text(
            pair.get("action"), int(limits["action"]),
            path=f"compact_trajectory.steps[{index}].action", receipts=receipts,
        )
        blocks.append(f"<think>\n{think}\n</think>\n<action>\n{action}\n</action>")
    output = "\n\n".join(blocks)
    if final_answer is not None:
        bounded_final = _bounded_text(
            final_answer, int(limits["action"]),
            path="compact_trajectory.final_answer", receipts=receipts,
        )
        output += f"\n\n<final_answer>\n{bounded_final}\n</final_answer>"
    return output


def _project_observation(
    raw: Any, *, index: int, think: str, limits: Mapping[str, int],
    receipts: list[dict[str, Any]],
) -> dict[str, Any]:
    observation = dict(raw) if isinstance(raw, Mapping) else {}
    visible_source = "axtree_txt" if observation.get("axtree_txt") else "dom_txt"
    visible = observation.get(visible_source, "")
    error = _bounded_text(
        observation.get("last_action_error"), int(limits["error"]),
        path=f"runtime_history[{index}].observation.last_action_error",
        receipts=receipts,
    )
    visible_text = _bounded_text(
        visible, int(limits["visible_text"]),
        path=f"runtime_history[{index}].observation.{visible_source}",
        receipts=receipts,
    )
    normalized_text = visible_text
    if error:
        normalized_text = f"{visible_text}\nAgent-visible action error: {error}".strip()
    omitted = []
    retained_source_fields = {
        "url", "open_pages_urls", "open_pages_titles", "active_page_index",
        "focused_element_bid", "last_action", "last_action_error",
        visible_source,
    }
    for key in sorted(observation):
        if key in retained_source_fields:
            continue
        omitted.append({
            "field": str(key),
            "reason": (
                "explicit_high_volume_nonessential_exclusion"
                if key in _OMITTED_OBSERVATION_FIELDS
                else "not_in_learner_observation_whitelist"
            ),
            "source_type": type(observation[key]).__name__,
            "source_cardinality": _cardinality(observation[key]),
        })
    if len(omitted) > 64:
        original_items = len(omitted)
        omitted = omitted[:64] + [{
            "field": "[remaining_unlisted_fields]",
            "reason": "deterministic_omission_receipt_cardinality_limit",
            "source_type": "multiple",
            "source_cardinality": original_items - 64,
        }]
    return {
        "schema_version": LEGACY_OBSERVATION_SCHEMA_VERSION,
        "logical_step_index": index,
        "learner_think": _bounded_text(
            think, int(limits["think"]),
            path=f"runtime_history[{index}].learner_think", receipts=receipts,
        ),
        "execution_status": "agent_visible_error" if error else "observation_received",
        "url": _bounded_text(
            observation.get("url"), int(limits["url"]),
            path=f"runtime_history[{index}].observation.url", receipts=receipts,
        ),
        "open_pages_urls": _bounded_identifiers(
            observation.get("open_pages_urls"),
            path=f"runtime_history[{index}].observation.open_pages_urls",
            maximum=8, text_limit=int(limits["url"]), receipts=receipts,
        ),
        "open_pages_titles": _bounded_identifiers(
            observation.get("open_pages_titles"),
            path=f"runtime_history[{index}].observation.open_pages_titles",
            maximum=8, text_limit=512, receipts=receipts,
        ),
        "active_page_index": _bounded_known_value(
            observation.get("active_page_index"),
            path=f"runtime_history[{index}].observation.active_page_index",
            receipts=receipts,
        ),
        "focused_element_bid": _bounded_text(
            observation.get("focused_element_bid"), 256,
            path=f"runtime_history[{index}].observation.focused_element_bid",
            receipts=receipts,
        ),
        "last_action": _bounded_text(
            observation.get("last_action"), int(limits["action"]),
            path=f"runtime_history[{index}].observation.last_action",
            receipts=receipts,
        ),
        "last_action_error": error,
        "visible_text_source": visible_source,
        "visible_text": visible_text,
        "text": normalized_text,
        "omission_receipt": omitted,
    }


def _project_history(
    runtime_history: Sequence[Mapping[str, Any]], pairs: Sequence[Mapping[str, str]],
    *, task_id: str, limits: Mapping[str, int], receipts: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    rows = []
    for index, (raw, pair) in enumerate(zip(runtime_history, pairs, strict=True)):
        metadata = dict(raw.get("metadata") or {})
        projected_metadata: dict[str, Any] = {}
        for field in _HISTORY_METADATA_FIELDS:
            if field not in metadata:
                continue
            if field.endswith("_ids"):
                projected_metadata[field] = _bounded_identifiers(
                    metadata[field], path=f"runtime_history[{index}].metadata.{field}",
                    maximum=32, receipts=receipts,
                )
            else:
                projected_metadata[field] = _bounded_known_value(
                    metadata[field], path=f"runtime_history[{index}].metadata.{field}",
                    receipts=receipts,
                )
        raw_refs = dict(raw.get("runtime_references") or {})
        refs = {
            field: _bounded_known_value(
                raw_refs[field], path=f"runtime_history[{index}].runtime_references.{field}",
                receipts=receipts,
            )
            for field in _RUNTIME_REFERENCE_FIELDS if field in raw_refs
        }
        proposed = _bounded_text(
            raw.get("proposed_action", raw.get("action")), int(limits["action"]),
            path=f"runtime_history[{index}].proposed_action", receipts=receipts,
        )
        executed = _bounded_text(
            raw.get("final_action", raw.get("action", proposed)),
            int(limits["action"]),
            path=f"runtime_history[{index}].final_action", receipts=receipts,
        )
        rows.append({
            "task_id": _bounded_text(
                raw.get("task_id") or task_id, 256,
                path=f"runtime_history[{index}].task_id", receipts=receipts,
            ),
            "proposed_action": proposed,
            "final_action": executed,
            "observation": _project_observation(
                raw.get("observation"), index=index,
                think=str(pair.get("think") or ""), limits=limits,
                receipts=receipts,
            ),
            "runtime_references": refs,
            "metadata": projected_metadata,
        })
    return tuple(rows)


def _project_binding_events(
    events: Sequence[Mapping[str, Any]], *, maximum: int,
    receipts: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    if len(events) > maximum:
        raise LearnerEpisodePackagingError(
            "binding-event semantic floor exceeds configured cardinality: "
            f"{len(events)}>{maximum}"
        )
    output = []
    for index, raw in enumerate(events):
        item = {
            field: _bounded_known_value(
                raw[field], path=f"binding_events[{index}].{field}", receipts=receipts,
            )
            for field in _BINDING_EVENT_FIELDS
            if field in raw and raw[field] is not None
        }
        facts = dict(raw.get("immediate_runtime_facts") or {})
        item["immediate_runtime_facts"] = {
            field: _bounded_known_value(
                facts[field],
                path=f"binding_events[{index}].immediate_runtime_facts.{field}",
                receipts=receipts,
            )
            for field in _BINDING_RUNTIME_FIELDS
            if field in facts and facts[field] is not None
        }
        output.append(item)
    return tuple(output)


def _project_binding_cycles(
    cycles: Sequence[Mapping[str, Any]], *, maximum: int,
    limits: Mapping[str, int], receipts: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    if len(cycles) > maximum:
        raise LearnerEpisodePackagingError(
            "binding-cycle semantic floor exceeds configured cardinality: "
            f"{len(cycles)}>{maximum}"
        )
    output = []
    for index, raw in enumerate(cycles):
        item: dict[str, Any] = {}
        for field in _BINDING_CYCLE_FIELDS:
            if field not in raw:
                continue
            if field in {"original_proposal", "executed_action"}:
                item[field] = _bounded_text(
                    raw[field], int(limits["action"]),
                    path=f"binding_cycles[{index}].{field}", receipts=receipts,
                )
            elif field.endswith("_ids"):
                item[field] = _bounded_identifiers(
                    raw[field], path=f"binding_cycles[{index}].{field}",
                    maximum=32, receipts=receipts,
                )
            else:
                item[field] = _bounded_known_value(
                    raw[field], path=f"binding_cycles[{index}].{field}",
                    receipts=receipts,
                )
        output.append(item)
    return tuple(output)


def _source_event_set_hash(events: Sequence[Mapping[str, Any]]) -> str:
    return stable_hash({
        "schema_version": LEARNER_BINDING_PROJECTION_SCHEMA_VERSION,
        "source_events": [
            {
                "binding_event_id": str(item["binding_event_id"]),
                "event_type": str(item["event_type"]),
                "sequence_index": int(item.get("sequence_index", 0)),
                "source_payload_hash": str(item.get("source_payload_hash") or ""),
            }
            for item in events
        ],
    })


def _is_material_binding_event(event: Mapping[str, Any]) -> bool:
    event_type = str(event.get("event_type") or "")
    if event_type in _MATERIAL_BINDING_EVENT_TYPES:
        return True
    if event_type in _ROUTINE_BINDING_EVENT_TYPES:
        return False
    facts = dict(event.get("immediate_runtime_facts") or {})
    return bool(
        event.get("experience_id")
        or event.get("obligation_instance_id")
        or event.get("revised_action_id")
        or event.get("binding_action") not in {None, "NOOP"}
        or any(
            facts.get(field) not in (None, False, (), [], {})
            for field in _MATERIAL_BINDING_FACT_FIELDS
        )
    )


def _project_material_binding_event(
    raw: Mapping[str, Any], *, index: int,
    receipts: list[dict[str, Any]],
) -> dict[str, Any]:
    identity_fields = (
        "binding_event_id", "event_type", "decision_id", "sequence_index",
        "experience_id", "experience_version", "obligation_instance_id",
        "binding_decision_id", "binding_action", "proposed_action_id",
        "revised_action_id", "executed_action_id", "observation_reference",
        "state_before_reference", "state_after_reference",
        "source_payload_hash", "ambiguity_flags",
    )
    item = {
        field: _bounded_known_value(
            raw[field],
            path=f"binding_projection.material_events[{index}].{field}",
            receipts=receipts,
        )
        for field in identity_fields
        if field in raw and raw[field] is not None
    }
    facts = dict(raw.get("immediate_runtime_facts") or {})
    relevant_facts = {
        field: _bounded_known_value(
            facts[field],
            path=(
                f"binding_projection.material_events[{index}]"
                f".material_runtime_facts.{field}"
            ),
            receipts=receipts,
        )
        for field in _MATERIAL_BINDING_FACT_FIELDS
        if field in facts and facts[field] is not None
    }
    if relevant_facts:
        item["material_runtime_facts"] = relevant_facts
    return item


def _compact_consequence(
    events: Sequence[Mapping[str, Any]], *, receipts: list[dict[str, Any]],
    path: str,
) -> dict[str, Any]:
    post = next((
        item for item in reversed(events)
        if item.get("event_type") == "POST_BINDING_OBSERVATION_LINKED"
    ), None)
    if post is None:
        return {"observation_linked": False}
    facts = dict(post.get("immediate_runtime_facts") or {})
    consequence = {
        "observation_linked": True,
        "observation_reference": _bounded_known_value(
            post.get("observation_reference"),
            path=f"{path}.observation_reference", receipts=receipts,
        ),
        "executed_action_id": _bounded_known_value(
            post.get("executed_action_id"),
            path=f"{path}.executed_action_id", receipts=receipts,
        ),
        "progress": _bounded_known_value(
            facts.get("progress"), path=f"{path}.progress", receipts=receipts,
        ),
        "failure": _bounded_known_value(
            facts.get("failure"), path=f"{path}.failure", receipts=receipts,
        ),
        "obligation_satisfied": _bounded_known_value(
            facts.get("obligation_satisfied"),
            path=f"{path}.obligation_satisfied", receipts=receipts,
        ),
        "false_positive_signal": _bounded_known_value(
            facts.get("false_positive_signal"),
            path=f"{path}.false_positive_signal", receipts=receipts,
        ),
    }
    return {
        key: value for key, value in consequence.items()
        if value is not None
    }


def _project_learner_binding_evidence(
    events: Sequence[Mapping[str, Any]], cycles: Sequence[Mapping[str, Any]],
    *, maximum_events: int, maximum_cycles: int, limits: Mapping[str, int],
    receipts: list[dict[str, Any]],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], dict[str, Any]]:
    """Project every raw event by cycle without truncating temporal coverage."""

    if len(events) > maximum_events:
        raise LearnerEpisodePackagingError(
            "binding-event semantic floor exceeds configured cardinality: "
            f"{len(events)}>{maximum_events}"
        )
    if len(cycles) > maximum_cycles:
        raise LearnerEpisodePackagingError(
            "binding-cycle semantic floor exceeds configured cardinality: "
            f"{len(cycles)}>{maximum_cycles}"
        )
    ordered_events = sorted(
        (dict(item) for item in events),
        key=lambda item: (
            int(item.get("sequence_index", 0)),
            str(item.get("binding_event_id", "")),
        ),
    )
    ordered_event_ids = [
        str(item.get("binding_event_id") or "") for item in ordered_events
    ]
    if (
        any(not item for item in ordered_event_ids)
        or len(ordered_event_ids) != len(set(ordered_event_ids))
    ):
        raise LearnerEpisodePackagingError(
            "binding projection requires unique canonical event identities"
        )
    by_cycle: dict[str, list[dict[str, Any]]] = {}
    for event in ordered_events:
        cycle_id = str(event.get("decision_cycle_id") or event.get("decision_id") or "")
        if not cycle_id:
            raise LearnerEpisodePackagingError(
                "binding event cannot be accounted without a decision cycle"
            )
        by_cycle.setdefault(cycle_id, []).append(event)
    cycle_ids = [str(item.get("decision_cycle_id") or "") for item in cycles]
    if len(cycle_ids) != len(set(cycle_ids)) or any(not item for item in cycle_ids):
        raise LearnerEpisodePackagingError(
            "binding cycle projection requires unique canonical cycle identities"
        )
    unowned = sorted(set(by_cycle) - set(cycle_ids))
    if unowned:
        raise LearnerEpisodePackagingError(
            f"binding events lack learner-visible cycle ownership: {unowned}"
        )

    material_events: list[dict[str, Any]] = []
    projected_cycles: list[dict[str, Any]] = []
    raw_cycle_hashes: dict[str, str] = {}
    learner_cycle_hashes: dict[str, str] = {}
    cycle_accounting: list[dict[str, Any]] = []
    accounted_ids: list[str] = []
    for index, raw_cycle in enumerate(cycles):
        cycle_id = str(raw_cycle["decision_cycle_id"])
        source_events = by_cycle.get(cycle_id, [])
        source_ids = [str(item["binding_event_id"]) for item in source_events]
        material = [item for item in source_events if _is_material_binding_event(item)]
        material_ids = [str(item["binding_event_id"]) for item in material]
        compact_ids = [item for item in source_ids if item not in set(material_ids)]
        projected_material = [
            _project_material_binding_event(
                item, index=len(material_events) + material_index,
                receipts=receipts,
            )
            for material_index, item in enumerate(material)
        ]
        material_events.extend(projected_material)
        source_event_set_hash = _source_event_set_hash(source_events)
        raw_cycle_hash = stable_hash({
            "schema_version": LEARNER_BINDING_PROJECTION_SCHEMA_VERSION,
            "raw_binding_cycle": dict(raw_cycle),
            "source_event_set_hash": source_event_set_hash,
        })
        proposal = _bounded_text(
            raw_cycle.get("original_proposal"), int(limits["action"]),
            path=f"binding_projection.cycles[{index}].proposal",
            receipts=receipts,
        )
        raw_executed_action = raw_cycle.get("executed_action")
        executed_action = (
            {"same_as_proposal": True}
            if str(raw_executed_action) == str(raw_cycle.get("original_proposal"))
            else _bounded_text(
                raw_executed_action, int(limits["action"]),
                path=f"binding_projection.cycles[{index}].executed_action",
                receipts=receipts,
            )
        )
        item = {
            "schema_version": LEARNER_BINDING_PROJECTION_SCHEMA_VERSION,
            "decision_cycle_id": cycle_id,
            "step_index": int(raw_cycle.get("sequence_index", index)),
            "store_snapshot_id": _bounded_text(
                raw_cycle.get("store_snapshot_id"), 256,
                path=f"binding_projection.cycles[{index}].store_snapshot_id",
                receipts=receipts,
            ),
            "retrieved_experience_ids": _bounded_identifiers(
                raw_cycle.get("retrieved_experience_ids"),
                path=f"binding_projection.cycles[{index}].retrieved_experience_ids",
                maximum=32, receipts=receipts,
            ),
            "activated_experience_ids": _bounded_identifiers(
                raw_cycle.get("activated_experience_ids"),
                path=f"binding_projection.cycles[{index}].activated_experience_ids",
                maximum=32, receipts=receipts,
            ),
            "retrieved_experience_count": len(
                raw_cycle.get("retrieved_experience_ids") or ()
            ),
            "activated_experience_count": len(
                raw_cycle.get("activated_experience_ids") or ()
            ),
            "pre_action_state": _bounded_known_value(
                raw_cycle.get("pre_action_state"),
                path=f"binding_projection.cycles[{index}].pre_action_state",
                receipts=receipts,
            ),
            "post_cycle_binding_state": _bounded_known_value(
                raw_cycle.get("post_proposal_state"),
                path=f"binding_projection.cycles[{index}].post_cycle_binding_state",
                receipts=receipts,
            ),
            "proposal": proposal,
            "executed_action": executed_action,
            "advice_packet_id": _bounded_known_value(
                raw_cycle.get("advice_packet_id"),
                path=f"binding_projection.cycles[{index}].advice_packet_id",
                receipts=receipts,
            ),
            "advice_delivery_status": _bounded_known_value(
                raw_cycle.get("advice_delivery_status"),
                path=f"binding_projection.cycles[{index}].advice_delivery_status",
                receipts=receipts,
            ),
            "prompt_message_id": _bounded_known_value(
                raw_cycle.get("prompt_message_id"),
                path=f"binding_projection.cycles[{index}].prompt_message_id",
                receipts=receipts,
            ),
            "compact_consequence": _compact_consequence(
                source_events, receipts=receipts,
                path=f"binding_projection.cycles[{index}].compact_consequence",
            ),
            "material_intervention": bool(material),
            "material_event_types": sorted({
                str(item["event_type"]) for item in material
            }),
            "raw_event_count": len(source_events),
            "explicit_material_event_ids": material_ids,
            "compactly_represented_event_ids": compact_ids,
            "source_event_set_hash": source_event_set_hash,
            "status": _bounded_known_value(
                raw_cycle.get("status"),
                path=f"binding_projection.cycles[{index}].status",
                receipts=receipts,
            ),
        }
        learner_cycle_hash = stable_hash(item)
        projected_cycles.append(item)
        raw_cycle_hashes[cycle_id] = raw_cycle_hash
        learner_cycle_hashes[cycle_id] = learner_cycle_hash
        cycle_accounting.append({
            "decision_cycle_id": cycle_id,
            "raw_event_count": len(source_events),
            "explicit_material_event_ids": material_ids,
            "compactly_represented_event_ids": compact_ids,
            "source_event_set_hash": source_event_set_hash,
        })
        accounted_ids.extend(source_ids)

    expected_ids = ordered_event_ids
    if (
        len(accounted_ids) != len(expected_ids)
        or set(accounted_ids) != set(expected_ids)
    ):
        raise LearnerEpisodePackagingError(
            "binding projection did not account for every raw event exactly once"
        )
    projection = {
        "schema_version": LEARNER_BINDING_PROJECTION_SCHEMA_VERSION,
        "raw_binding_event_count": len(ordered_events),
        "explicit_material_event_count": len(material_events),
        "compactly_represented_event_count": len(ordered_events) - len(material_events),
        "raw_binding_event_graph_hash": stable_hash({
            "schema_version": "aeb.raw_binding_event_graph.v1",
            "events": ordered_events,
        }),
        "raw_binding_cycle_semantic_hashes": raw_cycle_hashes,
        "per_cycle_learner_projection_hashes": learner_cycle_hashes,
        "cycle_accounting": cycle_accounting,
    }
    projection["learner_projection_hash"] = stable_hash({
        "schema_version": LEARNER_BINDING_PROJECTION_SCHEMA_VERSION,
        "material_events": material_events,
        "cycles": projected_cycles,
    })
    return tuple(material_events), tuple(projected_cycles), projection


def _project_compact_history(
    runtime_history: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, str]], *, task_id: str,
    limits: Mapping[str, int], receipts: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Retain execution semantics once while cycle views own Binding detail."""

    verbose = _project_history(
        runtime_history, pairs, task_id=task_id, limits=limits,
        receipts=receipts,
    )
    output = []
    for index, row in enumerate(verbose):
        observation = dict(row["observation"])
        metadata = dict(row.get("metadata") or {})
        raw_row = runtime_history[index]
        raw_proposed = raw_row.get("proposed_action", raw_row.get("action"))
        raw_final = raw_row.get(
            "final_action", raw_row.get("action", raw_proposed)
        )
        omission_fields = [
            str(item["field"])
            for item in observation.get("omission_receipt", ())
        ]
        output.append({
            "task_id": row["task_id"],
            "proposed_action": row["proposed_action"],
            "final_action": (
                {"same_as_proposed": True}
                if str(raw_final) == str(raw_proposed) else row["final_action"]
            ),
            "observation": {
                "schema_version": SCHEMA_VERSION,
                "logical_step_index": index,
                "execution_status": observation["execution_status"],
                "url": observation["url"],
                "focused_element_bid": observation["focused_element_bid"],
                "last_action_error": observation["last_action_error"],
                "visible_text_source": observation["visible_text_source"],
                "text": observation["text"],
                "learner_reasoning_excerpt": _bounded_text(
                    pairs[index].get("think"), min(int(limits["think"]), 192),
                    path=(
                        f"runtime_history[{index}].observation"
                        ".learner_reasoning_excerpt"
                    ),
                    receipts=receipts,
                ),
                "omitted_source_field_count": len(omission_fields),
            },
            "runtime_references": dict(row.get("runtime_references") or {}),
            "metadata": {
                field: metadata[field]
                for field in (
                    "decision_id",
                    "intervention_count", "binding_action",
                    "parser_retry_count",
                    "physical_model_call_count", "model_call_identity",
                )
                if field in metadata
            },
        })
    return tuple(output)


def _policy(config: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version", "maximum_logical_steps", "maximum_binding_events",
        "maximum_binding_cycles", "context_window_tokens",
        "provider_input_guard_tokens", "required_output_reserve_tokens",
        "safety_margin_tokens", "fixed_prompt_overhead_reservation_tokens",
        "minimum_evidence_budget_tokens", "conservative_characters_per_token",
        "maximum_primary_evidence_fraction",
    }
    missing = required - set(config)
    if missing:
        raise LearnerEpisodePackagingError(
            f"incomplete learner episode packaging policy: {sorted(missing)}"
        )
    value = dict(config)
    if value["schema_version"] != SCHEMA_VERSION:
        raise LearnerEpisodePackagingError("unsupported learner episode packaging schema")
    numeric = {
        key: int(value[key])
        for key in required - {"schema_version", "maximum_primary_evidence_fraction"}
    }
    if any(item <= 0 for item in numeric.values()):
        raise LearnerEpisodePackagingError("learner packaging numeric bounds must be positive")
    fraction = float(value["maximum_primary_evidence_fraction"])
    if not 0.0 < fraction <= 1.0:
        raise LearnerEpisodePackagingError("invalid maximum_primary_evidence_fraction")
    return {**value, **numeric, "maximum_primary_evidence_fraction": fraction}


def build_learner_episode_view(
    *, task_id: str, runtime_history: Sequence[Mapping[str, Any]],
    compact_trajectory: str, binding_events: Sequence[Mapping[str, Any]],
    binding_cycles: Sequence[Mapping[str, Any]], config: Mapping[str, Any],
) -> LearnerEpisodeView:
    """Build the only provider-eligible AEB WebArena learner episode view."""

    policy = _policy(config)
    if not runtime_history:
        raise LearnerEpisodePackagingError("learner episode has no logical action cycles")
    if len(runtime_history) > policy["maximum_logical_steps"]:
        raise LearnerEpisodePackagingError(
            "logical-step semantic floor exceeds configured cardinality: "
            f"{len(runtime_history)}>{policy['maximum_logical_steps']}"
        )
    pairs, final_answer = _parse_compact_trajectory(compact_trajectory)
    if len(pairs) != len(runtime_history):
        raise LearnerEpisodePackagingError(
            "compact think/action trajectory does not cover every logical cycle: "
            f"pairs={len(pairs)} cycles={len(runtime_history)}"
        )
    if len(binding_cycles) != len(runtime_history):
        raise LearnerEpisodePackagingError(
            "binding-cycle evidence does not cover every logical action cycle: "
            f"cycles={len(binding_cycles)} actions={len(runtime_history)}"
        )

    context_limit = min(
        policy["provider_input_guard_tokens"],
        policy["context_window_tokens"] - policy["required_output_reserve_tokens"],
    )
    evidence_budget = (
        context_limit
        - policy["safety_margin_tokens"]
        - policy["fixed_prompt_overhead_reservation_tokens"]
    )
    if evidence_budget < policy["minimum_evidence_budget_tokens"]:
        raise LearnerEpisodePackagingError(
            "learner episode minimum evidence budget cannot fit before provider "
            f"construction: {evidence_budget}<"
            f"{policy['minimum_evidence_budget_tokens']}"
        )
    maximum_characters = int(
        evidence_budget
        * policy["conservative_characters_per_token"]
        * policy["maximum_primary_evidence_fraction"]
    )

    ordered_raw_events = tuple(sorted(
        (dict(item) for item in binding_events),
        key=lambda item: (
            int(item.get("sequence_index", 0)),
            str(item.get("binding_event_id", "")),
        ),
    ))
    raw_by_cycle: dict[str, list[dict[str, Any]]] = {}
    for event in ordered_raw_events:
        cycle_id = str(
            event.get("decision_cycle_id") or event.get("decision_id") or ""
        )
        raw_by_cycle.setdefault(cycle_id, []).append(event)
    raw_binding_event_graph_hash = stable_hash({
        "schema_version": "aeb.raw_binding_event_graph.v1",
        "events": ordered_raw_events,
    })

    def finish(
        *, payload: Mapping[str, Any], receipts: list[dict[str, Any]],
        tier: int, projection_mode: str,
        projection: Mapping[str, Any],
    ) -> LearnerEpisodeView:
        projected_history = tuple(payload["runtime_history"])
        projected_trajectory = str(payload["compact_trajectory"])
        projected_events = tuple(payload["binding_events"])
        projected_cycles = tuple(payload["binding_cycles"])
        characters = len(canonical_json(payload))
        recorded_receipts = receipts[:4_096]
        if len(receipts) > len(recorded_receipts):
            recorded_receipts.append({
                "path": "$",
                "reason": "local_receipt_cardinality_limit",
                "original_items": len(receipts),
                "retained_items": len(recorded_receipts),
            })
        component_characters = {
            key: len(canonical_json(payload[key]))
            for key in (
                "runtime_history", "compact_trajectory",
                "binding_events", "binding_cycles",
            )
        }
        projection_hash = str(
            projection.get("learner_projection_hash") or stable_hash(payload)
        )
        receipt = {
                "schema_version": SCHEMA_VERSION,
                "status": "PACKAGED_BEFORE_PROVIDER_CONSTRUCTION",
                "task_id": task_id,
                "logical_step_count": len(projected_history),
                "compact_think_action_pair_count": len(pairs),
                "binding_event_count": len(projected_events),
                "raw_binding_event_count": len(ordered_raw_events),
                "binding_cycle_count": len(projected_cycles),
                "compaction_tier": tier,
                "binding_projection_mode": projection_mode,
                "tier_limits": dict(limits),
                "truncation_and_omission_receipt_count": len(receipts),
                "truncation_receipts": recorded_receipts,
                "excluded_observation_fields": sorted(
                    _OMITTED_OBSERVATION_FIELDS
                ),
                "input_serialized_characters": {
                    "runtime_history": _serialized_characters(runtime_history),
                    "compact_trajectory": len(compact_trajectory),
                    "binding_events": _serialized_characters(binding_events),
                    "binding_cycles": _serialized_characters(binding_cycles),
                },
                "output_serialized_characters": characters,
                "output_sha256": stable_hash(payload),
                "output_component_characters": component_characters,
                "raw_binding_event_graph_hash": raw_binding_event_graph_hash,
                "learner_projection_hash": projection_hash,
                "raw_binding_cycle_semantic_hashes": dict(
                    projection.get("raw_binding_cycle_semantic_hashes") or {}
                ),
                "per_cycle_learner_projection_hashes": dict(
                    projection.get("per_cycle_learner_projection_hashes") or {}
                ),
                "binding_event_accounting": list(
                    projection.get("cycle_accounting") or ()
                ),
                "explicit_material_binding_event_count": int(
                    projection.get("explicit_material_event_count", 0)
                ),
                "compactly_represented_binding_event_count": int(
                    projection.get("compactly_represented_event_count", 0)
                ),
                "budget_contract": {
                    "context_window_tokens": policy["context_window_tokens"],
                    "provider_input_guard_tokens": policy[
                        "provider_input_guard_tokens"
                    ],
                    "required_output_reserve_tokens": policy[
                        "required_output_reserve_tokens"
                    ],
                    "safety_margin_tokens": policy["safety_margin_tokens"],
                    "fixed_prompt_overhead_reservation_tokens": policy[
                        "fixed_prompt_overhead_reservation_tokens"
                    ],
                    "episode_evidence_budget_tokens": evidence_budget,
                    "minimum_evidence_budget_tokens": policy[
                        "minimum_evidence_budget_tokens"
                    ],
                    "conservative_characters_per_token": policy[
                        "conservative_characters_per_token"
                    ],
                    "maximum_primary_evidence_fraction": policy[
                        "maximum_primary_evidence_fraction"
                    ],
                    "maximum_primary_evidence_characters": maximum_characters,
                    "remaining_primary_evidence_characters": (
                        maximum_characters - characters
                    ),
                    "conservative_output_estimate_tokens": (
                        characters
                        + policy["conservative_characters_per_token"] - 1
                    ) // policy["conservative_characters_per_token"],
                },
                "temporal_coverage": {
                    "first_step": 0,
                    "last_step": len(projected_history) - 1,
                    "all_logical_steps_retained": True,
                },
                "official_benchmark_signals_included": False,
        }
        return LearnerEpisodeView(
            runtime_history=projected_history,
            compact_trajectory=projected_trajectory,
            binding_events=projected_events,
            binding_cycles=projected_cycles,
            receipt=receipt,
        )

    # Preserve full event fidelity and historical semantic identities whenever
    # it already fits. This makes the accepted short-task path byte-compatible
    # while using compact cycle projection only when cardinality requires it.
    legacy_last_payload: dict[str, Any] | None = None
    for tier, limits in enumerate(_TIER_LIMITS):
        receipts: list[dict[str, Any]] = []
        projected_history = _project_history(
            runtime_history, pairs, task_id=task_id,
            limits=limits, receipts=receipts,
        )
        projected_trajectory = _render_compact_trajectory(
            pairs, final_answer, limits=limits, receipts=receipts,
        )
        projected_events = _project_binding_events(
            ordered_raw_events, maximum=policy["maximum_binding_events"],
            receipts=receipts,
        )
        projected_cycles = _project_binding_cycles(
            binding_cycles, maximum=policy["maximum_binding_cycles"],
            limits=limits, receipts=receipts,
        )
        payload = {
            "runtime_history": projected_history,
            "compact_trajectory": projected_trajectory,
            "binding_events": projected_events,
            "binding_cycles": projected_cycles,
        }
        legacy_last_payload = payload
        if len(canonical_json(payload)) <= maximum_characters:
            cycle_accounting = []
            raw_cycle_hashes = {}
            learner_cycle_hashes = {}
            for raw_cycle, projected_cycle in zip(
                binding_cycles, projected_cycles, strict=True
            ):
                cycle_id = str(raw_cycle["decision_cycle_id"])
                source_events = raw_by_cycle.get(cycle_id, [])
                source_ids = [
                    str(item["binding_event_id"]) for item in source_events
                ]
                source_hash = _source_event_set_hash(source_events)
                raw_cycle_hashes[cycle_id] = stable_hash({
                    "schema_version": LEARNER_BINDING_PROJECTION_SCHEMA_VERSION,
                    "raw_binding_cycle": dict(raw_cycle),
                    "source_event_set_hash": source_hash,
                })
                learner_cycle_hashes[cycle_id] = stable_hash(projected_cycle)
                cycle_accounting.append({
                    "decision_cycle_id": cycle_id,
                    "raw_event_count": len(source_events),
                    "explicit_material_event_ids": source_ids,
                    "compactly_represented_event_ids": [],
                    "source_event_set_hash": source_hash,
                })
            return finish(
                payload=payload, receipts=receipts, tier=tier,
                projection_mode="FULL_EVENT_FIDELITY",
                projection={
                    "learner_projection_hash": stable_hash(payload),
                    "raw_binding_cycle_semantic_hashes": raw_cycle_hashes,
                    "per_cycle_learner_projection_hashes": learner_cycle_hashes,
                    "cycle_accounting": cycle_accounting,
                    "explicit_material_event_count": len(ordered_raw_events),
                    "compactly_represented_event_count": 0,
                },
            )

    last_payload: dict[str, Any] | None = None
    last_receipts: list[dict[str, Any]] = []
    for tier, limits in enumerate(_PROJECTION_TIER_LIMITS):
        receipts = []
        projected_history = _project_compact_history(
            runtime_history, pairs, task_id=task_id,
            limits=limits, receipts=receipts,
        )
        projected_trajectory = _render_compact_trajectory(
            pairs, final_answer, limits=limits, receipts=receipts,
        )
        projected_events, projected_cycles, projection = (
            _project_learner_binding_evidence(
                ordered_raw_events, binding_cycles,
                maximum_events=policy["maximum_binding_events"],
                maximum_cycles=policy["maximum_binding_cycles"],
                limits=limits, receipts=receipts,
            )
        )
        payload = {
            "runtime_history": projected_history,
            "compact_trajectory": projected_trajectory,
            "binding_events": projected_events,
            "binding_cycles": projected_cycles,
        }
        last_payload, last_receipts = payload, receipts
        if len(canonical_json(payload)) <= maximum_characters:
            return finish(
                payload=payload, receipts=receipts, tier=tier,
                projection_mode="CYCLE_ACCOUNTED_SEMANTIC_PROJECTION",
                projection=projection,
            )
    assert last_payload is not None
    # The complete cycle-accounted projection is a local ledger that is later
    # decomposed into provider-bound requests.  Retain the historical character
    # allowance in the receipt as diagnostics, but do not use it as a fatal
    # proxy for one provider request.
    return finish(
        payload=last_payload, receipts=last_receipts,
        tier=len(_PROJECTION_TIER_LIMITS) - 1,
        projection_mode="CYCLE_ACCOUNTED_SEMANTIC_PROJECTION",
        projection=projection,
    )


def request_budget_receipt(
    *, final_request_tokens: int, fixed_prompt_tokens: int,
    config: Mapping[str, Any], request_index: int,
) -> dict[str, Any]:
    """Validate one exact provider-bound request against the frozen contract."""

    policy = _policy(config)
    evidence_tokens = max(0, final_request_tokens - fixed_prompt_tokens)
    maximum_input = min(
        policy["provider_input_guard_tokens"],
        policy["context_window_tokens"]
        - policy["required_output_reserve_tokens"]
        - policy["safety_margin_tokens"],
    )
    if final_request_tokens > maximum_input:
        raise LearnerEpisodePackagingError(
            "final learner request exceeds provider/context safety contract "
            f"before provider construction: request={request_index} "
            f"tokens={final_request_tokens} limit={maximum_input}"
        )
    return {
        "request_index": request_index,
        "fixed_prompt_tokens": fixed_prompt_tokens,
        "episode_evidence_tokens": evidence_tokens,
        "required_output_reserve_tokens": policy[
            "required_output_reserve_tokens"
        ],
        "safety_margin_tokens": policy["safety_margin_tokens"],
        "final_request_estimate_tokens": final_request_tokens,
        "provider_input_guard_tokens": policy["provider_input_guard_tokens"],
        "context_window_tokens": policy["context_window_tokens"],
        "maximum_safe_input_tokens": maximum_input,
        "remaining_input_margin_tokens": maximum_input - final_request_tokens,
        "passes": True,
    }
