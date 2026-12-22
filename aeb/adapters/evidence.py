"""Shared adapter implementation for normalized action/observation evidence."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

from aeb.core.schemas import BindingAction, stable_hash
from aeb.learner.runtime_events import (
    GroundingStatus, NormalizedRuntimeEvent, RuntimeEventType, derive_event_id,
)


def _json_safe_runtime_value(value: Any) -> Any:
    """Normalize runtime evidence without embedding binary array payloads."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe_runtime_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_runtime_value(item) for item in value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return {
            "binary_sha256": hashlib.sha256(raw).hexdigest(),
            "binary_size_bytes": len(raw),
        }
    if (
        type(value).__module__.split(".", 1)[0] == "numpy"
        and hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "tobytes")
    ):
        raw = value.tobytes()
        return {
            "array_sha256": hashlib.sha256(raw).hexdigest(),
            "array_shape": [int(item) for item in value.shape],
            "array_dtype": str(value.dtype),
        }
    item = getattr(value, "item", None)
    if callable(item):
        try:
            scalar = item()
        except (TypeError, ValueError):
            scalar = value
        if scalar is not value:
            return _json_safe_runtime_value(scalar)
    return {
        "runtime_type": (
            f"{type(value).__module__}.{type(value).__qualname__}"
        ),
        "runtime_repr": repr(value)[:1000],
    }


def normalize_pair(adapter: Any, row: Mapping[str, Any], **context: Any) -> list[dict[str, Any]]:
    proposed_action = adapter.normalize_action(
        row.get("proposed_action", row.get("action")), **context
    )
    executed_action = adapter.normalize_action(
        row.get("final_action", row.get("action", row.get("proposed_action"))),
        **context,
    )
    observation = _json_safe_runtime_value(
        adapter.normalize_observation(row.get("observation"), **context)
    )
    base = int(row.get("decision_index", row.get("step", 0))) * 10
    common = {
        "schema_version": NormalizedRuntimeEvent.SCHEMA_VERSION,
        "benchmark": adapter.benchmark,
        "campaign_id": context["campaign_id"],
        "run_id": context["run_id"],
        "attempt_id": context["attempt_id"],
        "task_id": str(row.get("task_id", context.get("task_id"))),
        "trajectory_id": context["trajectory_id"],
        "decision_id": str(row.get("decision_id")) if row.get("decision_id") is not None else None,
        "timestamp": row.get("timestamp"),
        "producer_version": f"{adapter.version}-evidence-v1",
        "event_subtype": None,
        "task_phase": "execution",
        "state_before_reference": row.get("state_before_reference"),
        "state_after_reference": row.get("state_after_reference"),
        "store_snapshot_id": context["store_snapshot_id"],
        "retrieved_experience_ids": tuple(row.get("retrieved_experience_ids", ())),
        "activated_experience_ids": tuple(row.get("activated_experience_ids", ())),
        "binding_decision_id": row.get("binding_decision_id"),
        "binding_action": (
            BindingAction(row["binding_action"]) if row.get("binding_action") else None
        ),
        "intervention_applied": bool(row.get("intervention_applied", False)),
        "grounding_status": GroundingStatus.GROUNDED,
        "ambiguity_flags": tuple(
            flag for flag in (
                "parser_ambiguity" if row.get("parser_ambiguity") else None,
                "action_role_ambiguity" if row.get("action_role_ambiguity") else None,
            ) if flag
        ),
        "context_compaction_generation": int(
            row.get("context_compaction_generation", 0)
        ),
        "immutable_ledger_reference": context["immutable_ledger_reference"],
    }
    events: list[NormalizedRuntimeEvent] = []

    def add(kind: RuntimeEventType, sequence: int, payload: dict[str, Any], *,
            preceding: tuple[str, ...], actor: str, role: str | None,
            target_identity: str | None = None,
            producing: str | None = None, resulting: str | None = None,
            progress: bool | None = None, failure: bool | None = None,
            validation: str | None = None, finalization: str | None = None,
            state_change: bool | None = None) -> NormalizedRuntimeEvent:
        digest = stable_hash(payload)
        event_id = derive_event_id(
            attempt_id=common["attempt_id"], task_id=common["task_id"],
            sequence_index=sequence, event_type=kind, payload_hash=digest,
        )
        event = NormalizedRuntimeEvent(
            event_id=event_id, event_type=kind, sequence_index=sequence,
            normalized_payload=payload, payload_hash=digest,
            raw_payload_reference=(
                f"{context['immutable_ledger_reference']}#"
                f"{row.get('decision_id')}:{kind.value}"
            ),
            preceding_event_ids=preceding,
            producing_action_event_id=producing,
            resulting_observation_event_id=resulting,
            actor=actor, action_role=role,
            target_identity=target_identity,
            material_state_change=state_change, progress_signal=progress,
            failure_signal=failure, validation_signal=validation,
            finalization_signal=finalization,
            **common,
        )
        events.append(event)
        return event

    proposed = add(
        RuntimeEventType.ACTION_PROPOSED, base,
        {
            "action_type": proposed_action.action_type,
            "text": proposed_action.text,
            "target_id": proposed_action.target_id,
        },
        preceding=(), actor="agent", role="proposed_action",
        target_identity=proposed_action.target_id,
        finalization=(
            "attempt" if proposed_action.action_type == "final_answer" else None
        ),
    )
    executed = add(
        RuntimeEventType.ACTION_EXECUTED, base + 1,
        {
            "action_type": executed_action.action_type,
            "text": executed_action.text,
            "target_id": executed_action.target_id,
        },
        preceding=(proposed.event_id,), actor="agent", role="executed_action",
        target_identity=executed_action.target_id,
        finalization=(
            "attempt" if executed_action.action_type == "final_answer" else None
        ),
    )
    failure_signal = adapter.classify_failure_signal(observation)
    progress_signal = adapter.classify_progress_signal(observation)
    if (
        executed_action.action_type == "source_modification"
        and failure_signal is False
    ):
        progress_signal = True
    observed = add(
        RuntimeEventType.OBSERVATION_RECEIVED, base + 2, observation,
        preceding=(proposed.event_id, executed.event_id), actor="environment",
        role="resulting_observation", producing=executed.event_id,
        target_identity=executed_action.target_id,
        failure=failure_signal,
        progress=progress_signal,
        validation=adapter.classify_validation_signal({
            "action": executed_action, "observation": observation
        }),
        finalization=adapter.classify_finalization_signal(executed_action),
        state_change=bool(
            observation.get("url_changed") or observation.get("target_changed")
            or row.get("material_state_change")
        ),
    )
    # Preserve exact linkage in both directions by replacing the immutable
    # action records before serialization.
    events[0] = NormalizedRuntimeEvent(
        **{**proposed.__dict__, "resulting_observation_event_id": observed.event_id}
    )
    events[1] = NormalizedRuntimeEvent(
        **{**executed.__dict__, "resulting_observation_event_id": observed.event_id}
    )
    if observed.failure_signal is True:
        add(
            RuntimeEventType.TOOL_OR_ENVIRONMENT_FAILURE, base + 3,
            {"observation_event_id": observed.event_id, "failure": observation},
            preceding=tuple(item.event_id for item in events),
            actor="environment", role="failure_signal",
            producing=executed.event_id, failure=True,
        )
    if observed.progress_signal is True:
        add(
            RuntimeEventType.MATERIAL_STATE_CHANGE, base + 7,
            {
                "action_event_id": executed.event_id,
                "observation_event_id": observed.event_id,
                "change_source": (
                    "successful_source_modification"
                    if executed_action.action_type == "source_modification"
                    else "structured_progress_signal"
                ),
            },
            preceding=tuple(item.event_id for item in events),
            actor="environment", role="progress_signal",
            producing=executed.event_id, progress=True, state_change=True,
        )
    if executed_action.action_type == "validation":
        add(
            RuntimeEventType.VALIDATION_ATTEMPT, base + 4,
            {"action_event_id": executed.event_id},
            preceding=tuple(item.event_id for item in events),
            actor="agent", role="validation_attempt",
            producing=executed.event_id, validation="attempt",
        )
        add(
            RuntimeEventType.VALIDATION_RESULT, base + 5,
            {"observation_event_id": observed.event_id},
            preceding=tuple(item.event_id for item in events),
            actor="environment", role="validation_result",
            producing=executed.event_id,
            validation=("failed" if observed.failure_signal else "passed"),
        )
    if executed_action.action_type == "final_answer":
        add(
            RuntimeEventType.FINALIZATION_ATTEMPT, base + 6,
            {"action_event_id": executed.event_id},
            preceding=tuple(item.event_id for item in events),
            actor="agent", role="finalization_attempt",
            producing=executed.event_id, finalization="attempt",
        )
    return [item.to_dict() for item in events]


def append_task_outcome_events(
    normalized: list[dict[str, Any]], *,
    adapter: Any, task_outcome: Mapping[str, Any],
    learning_visible_only: bool = False,
) -> list[dict[str, Any]]:
    """Append immutable terminal evidence derived from the task result.

    Terminal status is evidence context, never a tool-failure inference.
    ``Submitted`` and ``LimitsExceeded`` therefore remain distinct values in
    one neutral TASK_TERMINATED event.
    """
    if not normalized:
        return normalized
    outcome = dict(task_outcome)
    last = NormalizedRuntimeEvent.from_dict(normalized[-1])
    sequence = max(item["sequence_index"] for item in normalized) + 10
    payload = {
        "exit_status": outcome.get("exit_status"),
        "completion_state": outcome.get("completion_state"),
        "timeout_or_limit": str(outcome.get("exit_status") or "").lower()
        in {
            "limitsexceeded", "aeblimitreached", "contextwindowexceedederror",
            "timeout", "timed_out", "step_limit",
        },
        "ambiguity_flags": list(outcome.get("ambiguity_flags", ())),
        "task_result_reference": outcome.get("runtime_result_reference"),
    }
    if not learning_visible_only:
        payload.update({
            "official_success": outcome.get("official_success"),
            "official_reward": outcome.get(
                "official_reward", outcome.get("reward")),
            "official_evaluation_unavailable": (
                outcome.get("official_success") is None),
            "task_result_reference": outcome.get(
                "official_result_reference"),
        })
    digest = stable_hash(payload)
    event_id = derive_event_id(
        attempt_id=last.attempt_id, task_id=last.task_id,
        sequence_index=sequence,
        event_type=RuntimeEventType.TASK_TERMINATED,
        payload_hash=digest,
    )
    terminal = NormalizedRuntimeEvent(
        **{
            **last.__dict__,
            "event_id": event_id,
            "event_type": RuntimeEventType.TASK_TERMINATED,
            "event_subtype": str(outcome.get("exit_status") or "unknown"),
            "decision_id": None,
            "sequence_index": sequence,
            "normalized_payload": payload,
            "payload_hash": digest,
            "raw_payload_reference": (
                (
                    outcome.get("runtime_result_reference")
                    if learning_visible_only else
                    outcome.get("official_result_reference")
                )
                or last.raw_payload_reference
            ),
            "preceding_event_ids": (last.event_id,),
            "producing_action_event_id": None,
            "resulting_observation_event_id": None,
            "actor": "environment",
            "action_role": "task_termination",
            "target_identity": None,
            "task_phase": "termination",
            "material_state_change": None,
            "progress_signal": None,
            "failure_signal": None,
            "validation_signal": None,
            "finalization_signal": None,
            "retrieved_experience_ids": (),
            "activated_experience_ids": (),
            "binding_decision_id": None,
            "binding_action": None,
            "intervention_applied": False,
        }
    )
    normalized.append(terminal.to_dict())
    return normalized
