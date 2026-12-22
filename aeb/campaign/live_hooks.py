"""Integrity-enforcing bridge between real agent loops and MethodRuntime."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from aeb.core.schemas import stable_hash

from .anti_leakage import validate_learning_payload
from .metrics import STREAM_TASK_ORDER
from .webarena_trajectory import (
    compact_step_from_agent_info, compact_trajectory_from_steps,
)
from .swebench_frontend_trajectory import (
    compact_step_from_agent_info as compact_swe_step_from_agent_info,
)
from .swebench_frontend_trajectory import (
    render_compact_trajectory as render_swe_compact_trajectory,
)

# Binding cycles that reached the environment and had their observation linked
# are the only cycles that constitute a completed logical action cycle.
COMPLETED_CYCLE_STATUS = "CONSEQUENCE_LINKED"
# Origins of a binding-cycle abort.  ``parser_format`` marks a recoverable
# MiniSWE action-parser failure: the model call happened, but no environment
# action was proposed, so the cycle is not a completed action cycle and is not
# by itself a fatal AEB learning-contract defect.
ABORT_ORIGIN_RUNTIME = "runtime"
ABORT_ORIGIN_PARSER_FORMAT = "parser_format"
ABORT_ORIGIN_PRE_ACTION = "pre_action"
RECOVERABLE_ABORT_ORIGINS = frozenset({
    ABORT_ORIGIN_PARSER_FORMAT, ABORT_ORIGIN_PRE_ACTION,
})


@dataclass(frozen=True)
class ProcessedAction:
    proposed_action: Any
    final_action: Any
    metadata: dict[str, Any]


@dataclass(frozen=True)
class PreparedActionCycle:
    decision_cycle_id: str
    advice_packet: Any | None
    pre_action_state: str


@dataclass
class LiveHookCounters:
    pre_action_cycle_count: int = 0
    advice_prepared_count: int = 0
    advice_delivered_count: int = 0
    advice_consumed_count: int = 0
    advice_dropped_count: int = 0
    # ``aborted_cycle_count`` counts every aborted cycle; the two dedicated
    # counters below separate recoverable parser-format aborts from genuine
    # runtime/protocol aborts so that a recoverable MiniSWE format error can
    # never be mistaken for a fatal AEB defect.
    aborted_cycle_count: int = 0
    parser_format_failure_count: int = 0
    parser_aborted_cycle_count: int = 0
    runtime_aborted_cycle_count: int = 0
    proposed_action_count: int = 0
    method_runtime_process_count: int = 0
    final_action_count: int = 0
    environment_action_count: int = 0
    observation_hook_count: int = 0
    finalize_task_count: int = 0
    post_task_learning_count: int = 0
    memory_commit_count: int = 0
    compact_step_count: int = 0


class LiveMethodRuntimeHook:
    """One task-local hook. It never owns or substitutes the environment."""

    def __init__(self, runtime, *, task_id: str, stream_position: int,
                 output_path: str | Path | None = None):
        self.runtime = runtime
        self.task_id = task_id
        self.stream_position = stream_position
        self.output_path = Path(output_path) if output_path else None
        self.counters = LiveHookCounters()
        self.events: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.compact_steps: list[dict[str, str]] = []
        self._pending_action_metadata: dict[str, Any] | None = None
        self._final_output: str | None = None
        self.prepared = False
        self.finalized = False
        self.stream_ordering: list[str] = []
        self.input_memory_state_id: str | None = None
        self.output_memory_state_id: str | None = None
        self.memory_items_before: int | None = None
        self.memory_items_after: int | None = None

    def _memory_item_count(self) -> int:
        store = getattr(self.runtime, "store", None)
        if store is not None:
            return len(store.current_snapshot().experiences)
        return 0

    def _memory_boundary(self) -> dict[str, Any]:
        return {
            "memory_input_state_id": self.input_memory_state_id,
            "memory_output_state_id": self.output_memory_state_id,
            "memory_items_before": self.memory_items_before,
            "memory_items_after": self.memory_items_after,
        }

    @property
    def memory_boundary(self) -> dict[str, Any]:
        """Public read-only view of the durable task memory boundary."""

        return self._memory_boundary()

    def _inspect_memory_state_id(self) -> str | None:
        inspect = getattr(self.runtime, "inspect_memory", None)
        if inspect is None:
            return None
        return getattr(inspect(), "current_state_id", None)

    def prepare_task(self) -> None:
        if not self.prepared:
            self.stream_ordering.extend(
                ["OPEN_PREVIOUS_MEMORY", "PREPARE_TASK"])
            self.runtime.prepare_task(self.task_id, self.stream_position)
            self.input_memory_state_id = self._inspect_memory_state_id()
            self.memory_items_before = self._memory_item_count()
            self.prepared = True
            self._record("TASK_PREPARED", self._memory_boundary())

    @property
    def supports_pre_action_binding(self) -> bool:
        method = getattr(self.runtime, "method", None)
        benchmark = getattr(self.runtime, "benchmark", None)
        enabled = getattr(method, "value", method) == "aeb_dynamic_binding"
        if not enabled:
            return False
        if benchmark == "webarena":
            return True
        if benchmark == "swebench":
            # SWE-Bench packages the same two-phase cycle through
            # ``aeb.campaign.swe_execution_packaging`` and the MiniSWE
            # agent's pre-query boundary.
            return True
        return False

    @property
    def _benchmark(self) -> str:
        return str(getattr(self.runtime, "benchmark", "") or "")

    def _compact_step(self, agent_info: Mapping[str, Any]):
        if self._benchmark == "swebench":
            step = compact_swe_step_from_agent_info(agent_info)
            if step is None:
                return None
            return {"think": step.think, "action": step.action}
        return compact_step_from_agent_info(agent_info)

    def record_final_output(self, final_output: str | None) -> None:
        """Retain the terminal submitted patch for learner trajectory rendering."""

        self._final_output = (
            str(final_output) if final_output not in (None, "") else None
        )
        self._record("FINAL_OUTPUT_RECORDED", {
            "submitted": self._final_output is not None,
            "characters": (
                len(self._final_output) if self._final_output else 0
            ),
        })

    def prepare_action_cycle(
        self, *, current_observation: Any,
        task_context: Mapping[str, Any] | None = None,
    ) -> PreparedActionCycle:
        if not self.supports_pre_action_binding:
            raise RuntimeError("runtime has no pre-action binding phase")
        self.prepare_task()
        cycle = self.runtime.prepare_action_cycle(
            current_observation=current_observation,
            runtime_history=tuple(self.history),
            task_context=dict(task_context or {}),
        )
        self.counters.pre_action_cycle_count += 1
        if cycle.advice_packet is not None:
            self.counters.advice_prepared_count += 1
        prepared = PreparedActionCycle(
            decision_cycle_id=cycle.decision_cycle_id,
            advice_packet=cycle.advice_packet,
            pre_action_state=cycle.pre_action_state.value,
        )
        self._record("BINDING_CYCLE_PREPARED", {
            "decision_cycle_id": prepared.decision_cycle_id,
            "pre_action_state": prepared.pre_action_state,
            "advice_packet_id": (
                prepared.advice_packet.advice_packet_id
                if prepared.advice_packet else None
            ),
        })
        return prepared

    @staticmethod
    def _message_payload(messages: Any) -> list[Any]:
        output = []
        for message in messages:
            if isinstance(message, tuple):
                output.append({"role": message[0], "content": message[1]})
            elif isinstance(message, Mapping):
                # MiniSWE carries its ordinary conversation as plain
                # role/content mappings; stringifying the mapping would escape
                # the rendered advice block and defeat the exact-boundary
                # check that WebArena performs on its message objects.
                output.append({
                    "role": str(message.get("role") or ""),
                    "content": str(message.get("content") or ""),
                })
            else:
                output.append({
                    "role": message.__class__.__name__,
                    "content": getattr(message, "content", str(message)),
                })
        return output

    @staticmethod
    def _contains_exact_rendered_block(value: Any, rendered: str) -> bool:
        if isinstance(value, str):
            return rendered in value
        if isinstance(value, Mapping):
            return any(
                LiveMethodRuntimeHook._contains_exact_rendered_block(
                    item, rendered
                )
                for item in value.values()
            )
        if isinstance(value, (list, tuple)):
            return any(
                LiveMethodRuntimeHook._contains_exact_rendered_block(
                    item, rendered
                )
                for item in value
            )
        return False

    def record_prompt_boundary(
        self, prepared: PreparedActionCycle, messages: Any,
    ) -> str | None:
        if prepared.advice_packet is None:
            return None
        payload = self._message_payload(messages)
        rendered = prepared.advice_packet.render()
        if not self._contains_exact_rendered_block(payload, rendered):
            self.drop_prepared_advice(
                prepared, reason="advice_packet_missing_from_final_prompt"
            )
            raise RuntimeError("prepared AEB advice missing from final prompt")
        prompt_hash = stable_hash(payload)
        prompt_message_id = "prompt_" + prompt_hash[:24]
        self.runtime.record_advice_delivery(
            prepared.decision_cycle_id,
            prompt_message_id=prompt_message_id,
            prompt_payload_hash=prompt_hash,
            message_index=len(payload) - 1,
        )
        self.counters.advice_delivered_count += 1
        self._record("ADVICE_PROMPT_BOUNDARY", {
            "decision_cycle_id": prepared.decision_cycle_id,
            "advice_packet_id": prepared.advice_packet.advice_packet_id,
            "prompt_message_id": prompt_message_id,
            "prompt_payload_hash": prompt_hash,
            "message_index": len(payload) - 1,
        })
        return prompt_message_id

    def record_model_call_consumed(
        self, prepared: PreparedActionCycle, *, model_call_identity: str,
    ) -> None:
        if prepared.advice_packet is None:
            return
        self.runtime.record_advice_consumed(
            prepared.decision_cycle_id,
            model_call_identity=model_call_identity,
        )
        self.counters.advice_consumed_count += 1
        self._record("ADVICE_MODEL_CALL_CONSUMPTION", {
            "decision_cycle_id": prepared.decision_cycle_id,
            "model_call_identity": model_call_identity,
        })

    def drop_prepared_advice(
        self, prepared: PreparedActionCycle, *, reason: str,
    ) -> None:
        if prepared.advice_packet is None:
            return
        self.runtime.task_binder.drop_prepared_advice(
            prepared.decision_cycle_id, reason=reason
        )
        self.counters.advice_dropped_count += 1
        self._record("ADVICE_NOT_DELIVERED", {
            "decision_cycle_id": prepared.decision_cycle_id,
            "reason": reason,
        })

    def abort_action_cycle(
        self, prepared: PreparedActionCycle, *, reason: str,
        origin: str = ABORT_ORIGIN_RUNTIME, **details: Any,
    ) -> None:
        """Abort one prepared cycle and classify why it was aborted.

        A MiniSWE action-parser failure (``origin="parser_format"``) is an
        ordinary, recoverable format error: the model call happened, but no
        environment action was proposed.  Such a cycle is recorded explicitly
        and excluded from completed-cycle evidence; it is never a fatal AEB
        learning-contract defect by itself.
        """

        self.runtime.abort_action_cycle(
            prepared.decision_cycle_id, reason=reason
        )
        self.counters.aborted_cycle_count += 1
        if origin == ABORT_ORIGIN_PARSER_FORMAT:
            self.counters.parser_aborted_cycle_count += 1
        else:
            self.counters.runtime_aborted_cycle_count += 1
        self._record("BINDING_CYCLE_ABORTED", {
            "decision_cycle_id": prepared.decision_cycle_id,
            "reason": reason,
            "origin": origin,
            "completed_environment_action": False,
            **{str(key): value for key, value in details.items()},
        })

    def record_parser_format_failure(
        self, prepared: PreparedActionCycle | None, *,
        reason: str, response_content: Any = None, **details: Any,
    ) -> None:
        """Record one recoverable MiniSWE action-parser failure explicitly.

        The failure is durable and auditable, is never presented as a
        completed binding cycle, and never contributes to the learner's
        completed-cycle parity requirement.
        """

        content = "" if response_content is None else str(response_content)
        payload = {
            "decision_cycle_id": (
                prepared.decision_cycle_id if prepared is not None else None
            ),
            "reason": reason,
            "origin": ABORT_ORIGIN_PARSER_FORMAT,
            "response_sha256": stable_hash(content),
            "response_characters": len(content),
            "environment_action_proposed": False,
            "recoverable_miniswe_format_error": True,
            "counts_as_completed_binding_cycle": False,
            **{str(key): value for key, value in details.items()},
        }
        self._record("PARSER_FORMAT_FAILURE_RECORDED", payload)
        self.counters.parser_format_failure_count += 1
        if prepared is not None:
            self.abort_action_cycle(
                prepared, reason=reason,
                origin=ABORT_ORIGIN_PARSER_FORMAT,
                response_sha256=payload["response_sha256"],
            )

    def parser_format_failures(self) -> tuple[dict[str, Any], ...]:
        """Durable record of recoverable action-parser failures."""

        return tuple(
            dict(event["payload"]) for event in self.events
            if event["event_type"] == "PARSER_FORMAT_FAILURE_RECORDED"
        )

    def _completed_cycle_ids(self) -> set[str]:
        """Cycle ids that reached the environment and linked an observation."""

        if self.finalized:
            return set(self._linked_ids)
        binder = getattr(self.runtime, "task_binder", None)
        cycles = dict(getattr(binder, "cycles", None) or {})
        return {
            str(cycle_id)
            for cycle_id, cycle in cycles.items()
            if getattr(cycle, "status", "") == COMPLETED_CYCLE_STATUS
        }

    def compact_trajectory(self) -> str:
        if self._benchmark == "swebench":
            return render_swe_compact_trajectory(
                self.compact_steps, final_output=self._final_output,
            )
        return compact_trajectory_from_steps(self.compact_steps).text

    def process_proposed_action(self, proposed_action: Any, *,
                                current_observation: Any,
                                task_context: Mapping[str, Any] | None = None,
                                decision_cycle_id: str | None = None,
                                ) -> ProcessedAction:
        if not self.prepared:
            raise RuntimeError("MethodRuntime task was not prepared")
        if self.finalized:
            raise RuntimeError("task already finalized")
        self.counters.proposed_action_count += 1
        if "EXECUTE_TASK" not in self.stream_ordering:
            self.stream_ordering.append("EXECUTE_TASK")
        context = {
            "task_id": self.task_id,
            "step": self.counters.proposed_action_count - 1,
            "current_observation": current_observation,
            **dict(task_context or {}),
        }
        self.runtime.before_agent_decision(context)
        final = self.runtime.process_proposed_action(
            proposed_action, current_observation=current_observation,
            runtime_history=tuple(self.history), task_context=context,
            decision_cycle_id=decision_cycle_id)
        final_action = getattr(final, "final_action", final)
        metadata = dict(
            getattr(final, "metadata", {})
            or getattr(self.runtime, "last_decision_metadata", {})
            or {}
        )
        self.counters.method_runtime_process_count += 1
        self.counters.final_action_count += 1
        processed = ProcessedAction(proposed_action, final_action, metadata)
        self._pending_action_metadata = dict(metadata)
        agent_info = dict(task_context or {}).get("agent_info")
        if isinstance(agent_info, Mapping):
            compact = self._compact_step({**agent_info, "action": final_action})
            if compact is not None:
                self.compact_steps.append(compact)
                self.counters.compact_step_count += 1
        self._record("ACTION_PROCESSED", {
            "proposed_action": proposed_action, "final_action": final_action,
            "metadata": metadata,
        })
        return processed

    def after_environment_observation(
        self, *, proposed_action: Any, final_action: Any,
        observation: Any, reward_or_status: Any = None,
        runtime_references: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        payload = {
            "task_id": self.task_id, "proposed_action": proposed_action,
            "final_action": final_action, "observation": observation,
            "reward_or_status": reward_or_status,
            "runtime_references": dict(runtime_references or {}),
        }
        pending_metadata = dict(self._pending_action_metadata or {})
        supplied_metadata = dict(metadata or {})
        conflicts = {
            key for key in pending_metadata.keys() & supplied_metadata.keys()
            if pending_metadata[key] != supplied_metadata[key]
        }
        if conflicts:
            raise RuntimeError(
                "environment observation Binder metadata conflicts with "
                f"pending action metadata: {sorted(conflicts)}"
            )
        combined_metadata = {**pending_metadata, **supplied_metadata}
        if combined_metadata:
            payload["metadata"] = combined_metadata
        self.runtime.after_environment_observation(payload)
        self.counters.environment_action_count += 1
        self._pending_action_metadata = None
        self.counters.observation_hook_count += 1
        self.history.append(payload)
        self._record("OBSERVATION_LINKED", payload)

    def finalize_task(self, result: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.finalized:
            raise RuntimeError("MethodRuntime finalized more than once")
        validate_learning_payload(
            result, context="LiveMethodRuntimeHook.finalize_task")
        self._linked_ids = self._completed_cycle_ids()
        finalized = self.runtime.finalize_task(dict(result))
        self.counters.finalize_task_count += 1
        self.finalized = True
        if "EXECUTE_TASK" not in self.stream_ordering:
            self.stream_ordering.append("EXECUTE_TASK")
        self.stream_ordering.extend([
            "FINALIZE_RUNTIME_TRAJECTORY",
            "CREATE_SANITIZED_LEARNING_VIEW",
        ])
        self._record("TASK_FINALIZED", dict(finalized))
        self.assert_integrity()
        self.flush()
        return finalized

    def mark_post_task_learning(self, *, committed: bool) -> None:
        self.counters.post_task_learning_count += 1
        self.counters.memory_commit_count += int(committed)
        self.output_memory_state_id = self._inspect_memory_state_id()
        self.memory_items_after = self._memory_item_count()
        self.stream_ordering.extend([
            "POST_TASK_MEMORY_LEARNING",
            "PERSIST_NEW_LOCAL_MEMORY_SNAPSHOT",
        ])
        self._record("POST_TASK_LEARNING", {
            "committed": committed,
            **self._memory_boundary(),
        })
        self.flush()

    def attach_reporting_only_result(self, reporting: Mapping[str, Any]) -> None:
        """Attach evaluator output after learning; never forward it to runtime."""
        if not self.finalized:
            raise RuntimeError("reporting result attached before task finalization")
        if "POST_TASK_MEMORY_LEARNING" not in self.stream_ordering:
            # Frozen evaluation performs no update.
            self.output_memory_state_id = self._inspect_memory_state_id()
            self.memory_items_after = self._memory_item_count()
            self.stream_ordering.extend([
                "POST_TASK_MEMORY_LEARNING",
                "PERSIST_NEW_LOCAL_MEMORY_SNAPSHOT",
            ])
        self.stream_ordering.extend([
            "RECORD_OR_ATTACH_REPORTING_ONLY_RESULT",
            "TASK_STREAM_POSITION_COMPLETED",
        ])
        if tuple(self.stream_ordering) != STREAM_TASK_ORDER:
            raise RuntimeError("live streaming task ordering violation")
        self._record("REPORTING_ONLY_RESULT_ATTACHED", {
            "reporting": dict(reporting),
            "not_visible_to_learning": True,
            "memory_boundary": self._memory_boundary(),
        })
        self.flush()

    @property
    def task_lifecycle_started(self) -> bool:
        """True only after the agent has entered the task decision lifecycle."""

        return self.prepared

    def learning_contract_defects(self) -> tuple[str, ...]:
        """Reasons the completed episode cannot be committed to memory.

        A task may validly end with no semantic memory write: the acting model
        may produce no usable action, the provider may fail mid-cycle, or the
        runtime may abort a cycle.  Those episodes keep their durable evidence
        but must never fabricate a binding experience, so the campaign records
        them as runtime/protocol defects instead of learning from them.

        Recoverable MiniSWE action-parser failures are deliberately excluded:
        they are recorded separately, they are not completed binding cycles,
        and they must not by themselves make the episode unlearnable.  Only
        genuine accounting/parity defects and non-parser aborts remain fatal.
        """

        defects: list[str] = []
        c = self.counters
        if c.runtime_aborted_cycle_count:
            defects.append(
                f"aborted_binding_cycles:{c.runtime_aborted_cycle_count}"
            )
        if c.pre_action_cycle_count != (
            c.method_runtime_process_count + c.aborted_cycle_count
        ):
            defects.append(
                "binding_cycle_completion_parity:"
                f"{c.pre_action_cycle_count}!="
                f"{c.method_runtime_process_count}+{c.aborted_cycle_count}"
            )
        if c.method_runtime_process_count != c.proposed_action_count:
            defects.append("action_hook_parity")
        if c.final_action_count != c.environment_action_count:
            defects.append("environment_action_parity")
        if c.environment_action_count != c.observation_hook_count:
            defects.append("observation_linkage_parity")
        if c.advice_delivered_count != c.advice_consumed_count:
            defects.append("advice_delivery_consumption_parity")
        if self._benchmark == "swebench":
            if len(self.compact_steps) != len(self.history):
                defects.append(
                    "compact_trajectory_cardinality:"
                    f"{len(self.compact_steps)}!={len(self.history)}"
                )
        return tuple(defects)

    def binding_cycle_evidence(self) -> tuple[dict[str, Any], ...]:
        """Learner-eligible cycles: exactly the completed action cycles.

        Parser-aborted and otherwise aborted cycles are excluded so that the
        learner's completed-cycle parity requirement equals the number of
        executed environment actions, matching the runtime history it learns
        from.
        """

        cycles = getattr(self.runtime, "binding_cycle_evidence", None)
        if not callable(cycles):
            return ()
        completed = self._completed_cycle_ids()
        return tuple(
            item for item in cycles()
            if str(item.get("decision_cycle_id")) in completed
        )

    def binding_event_evidence(self) -> tuple[dict[str, Any], ...]:
        """Learner-eligible binding events, restricted to completed cycles."""

        events = getattr(self.runtime, "binding_evidence", None)
        if not callable(events):
            return ()
        completed = self._completed_cycle_ids()
        return tuple(
            item for item in events()
            if str(
                item.get("decision_cycle_id") or item.get("decision_id")
            ) in completed
        )

    def record_preexecution_failure(self, failure: Mapping[str, Any]) -> None:
        """Audit startup failure without finalizing, learning, or reporting."""

        if self.prepared or self.finalized or any(asdict(self.counters).values()):
            raise RuntimeError(
                "pre-execution failure recorded after task lifecycle start"
            )
        if failure.get("task_lifecycle_started") is not False:
            raise ValueError("pre-execution failure must declare lifecycle false")
        self._record("PRE_EXECUTION_INFRASTRUCTURE_FAILURE", dict(failure))
        self.flush()

    def assert_integrity(self) -> None:
        c = self.counters
        if c.method_runtime_process_count != c.proposed_action_count:
            raise RuntimeError("MethodRuntime action-hook parity failure")
        if c.environment_action_count != c.final_action_count:
            raise RuntimeError("environment/final-action parity failure")
        if c.observation_hook_count != c.environment_action_count:
            raise RuntimeError("observation-hook parity failure")
        if self.finalized and c.finalize_task_count != 1:
            raise RuntimeError("task finalization count failure")
        if self.supports_pre_action_binding:
            completed_or_aborted = (
                c.method_runtime_process_count + c.aborted_cycle_count
            )
            if c.pre_action_cycle_count != completed_or_aborted:
                raise RuntimeError("BindingDecisionCycle completion parity failure")
            if c.aborted_cycle_count != (
                c.parser_aborted_cycle_count + c.runtime_aborted_cycle_count
            ):
                raise RuntimeError(
                    "BindingDecisionCycle abort-origin accounting failure"
                )
            if c.advice_delivered_count != c.advice_consumed_count:
                raise RuntimeError("advice delivery/consumption parity failure")

    def _record(self, event_type: str, payload: Mapping[str, Any]) -> None:
        self.events.append({
            "event_type": event_type, "task_id": self.task_id,
            "sequence": len(self.events), "payload": dict(payload),
        })

    def flush(self) -> None:
        if self.output_path is None:
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps({
            "task_id": self.task_id, "counters": asdict(self.counters),
            "integrity": {
                "action_hook_parity": (
                    self.counters.proposed_action_count
                    == self.counters.method_runtime_process_count),
                "environment_parity": (
                    self.counters.final_action_count
                    == self.counters.environment_action_count),
                "observation_parity": (
                    self.counters.environment_action_count
                    == self.counters.observation_hook_count),
            },
            # Keep private learner input in memory. Persist only allowlisted
            # control telemetry, never raw actions, prompts or observations.
            "events": [
                {"sequence": e["sequence"], "event_type": e["event_type"],
                 "binding_trace": e["payload"].get("metadata", {}).get("binding_trace")}
                for e in self.events
            ],
            "stream_ordering": self.stream_ordering,
            "task_lifecycle_started": self.task_lifecycle_started,
        }, indent=2, sort_keys=True, default=str) + "\n")
