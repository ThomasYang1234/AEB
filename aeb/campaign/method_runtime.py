"""Task and memory lifecycle for Adaptive Experience Binding."""

from __future__ import annotations

from abc import ABC
from pathlib import Path
from typing import Any, Mapping

from aeb.adapters import SWEBenchAdapter, WebArenaAdapter
from aeb.binder.binding_events import BindingEventLedger
from aeb.binder.activation_schemas import ActivationConfig
from aeb.binder.binding_schemas import (
    DynamicPolicyConfig, InterventionBudgetConfig,
)
from aeb.binder.dynamic_runtime import (
    CorrectedAEBMode,
    DynamicBinderRuntime,
)
from aeb.binder.retrieval_schemas import RetrievalConfig
from aeb.core.evolving_store import EvolvingBindingExperienceStore
from aeb.core.learned_experience import LearnedExperienceLifecycle
from aeb.core.learned_provider import LearnedBindingExperienceProvider
from aeb.core.schemas import BindingAction, stable_hash
from .integrity import tree_hash
from .schemas import CampaignPhase, MemoryType, MethodMemoryState, MethodName


LEARNING_PHASES = frozenset({
    CampaignPhase.STREAMING_TEST_TIME,
    CampaignPhase.EVOLVE,
    CampaignPhase.SYNTHETIC_VALIDATION,
})


class MethodRuntime(ABC):
    method: MethodName
    memory_type: MemoryType

    def initialize_campaign(self, campaign_id: str, benchmark: str,
                            phase: CampaignPhase) -> None:
        self.campaign_id, self.benchmark, self.phase = campaign_id, benchmark, phase

    def initialize_empty_memory(self) -> MethodMemoryState:
        raise NotImplementedError

    def load_frozen_memory(self) -> MethodMemoryState:
        raise NotImplementedError

    def open_task_memory(self, state_id: str | None = None) -> Any:
        raise NotImplementedError

    def prepare_task(self, task_id: str, stream_position: int) -> Any:
        self.current_task_id = task_id
        self.current_stream_position = stream_position
        return self.open_task_memory()

    def before_agent_decision(self, context: Mapping[str, Any]) -> Mapping[str, Any]:
        return context

    def process_proposed_action(self, action: Any, **kwargs: Any) -> Any:
        return action

    def after_environment_observation(self, observation: Mapping[str, Any]) -> None:
        return None

    def finalize_task(self, result: Mapping[str, Any]) -> Mapping[str, Any]:
        return result

    def post_task_learn(self, task_id: str, evidence: Mapping[str, Any]) -> str:
        if self.phase not in LEARNING_PHASES:
            raise RuntimeError("persistent learning disabled outside learning phase")
        raise NotImplementedError

    def freeze_memory(self) -> MethodMemoryState:
        state = self.inspect_memory()
        return MethodMemoryState(**{**state.__dict__, "read_only": True})

    def inspect_memory(self) -> MethodMemoryState:
        raise NotImplementedError

    def verify_integrity(self) -> dict[str, Any]:
        return {"valid": True, "state_hash": self.inspect_memory().state_hash}

    def close_campaign(self) -> None:
        return None


class AEBMethodRuntime(MethodRuntime):
    memory_type = MemoryType.AEB_BINDING_EXPERIENCE_STORE
    allowed_actions = tuple(BindingAction)

    def __init__(
        self, root: str | Path, *,
        retrieval_config: RetrievalConfig | None = None,
        activation_config: ActivationConfig | None = None,
        policy_config: DynamicPolicyConfig | None = None,
        intervention_budget_config: InterventionBudgetConfig | None = None,
    ):
        self.root = Path(root).resolve()
        self.store: EvolvingBindingExperienceStore | None = None
        self.read_only = False
        self.task_input_snapshot: str | None = None
        self.last_decision_metadata: dict[str, Any] = {}
        self.task_binder: DynamicBinderRuntime | None = None
        self.pending_binding_result: Any | None = None
        self.pending_binding_cycle_id: str | None = None
        self._completed_events = ()
        self._completed_cycles = ()
        self.last_decision_metadata = {}
        self._decision_sequence = 0
        self._task_start_retrieved_count = 0
        self.retrieval_config = retrieval_config
        self.activation_config = activation_config
        self.policy_config = policy_config
        self.intervention_budget_config = intervention_budget_config

    def initialize_empty_memory(self) -> MethodMemoryState:
        self.store = EvolvingBindingExperienceStore.initialize_empty(
            self.root, benchmark=getattr(self, "benchmark", "synthetic"),
            campaign_id=getattr(self, "campaign_id", "unassigned"))
        if self.store.current_snapshot().experiences:
            raise ValueError("main AEB method must start M_0=empty")
        return self.inspect_memory()

    def open_task_memory(self, state_id: str | None = None):
        if self.store is None:
            raise RuntimeError("AEB memory not initialized")
        snapshot = self.store.current_snapshot()
        if state_id and state_id != snapshot.snapshot_id:
            raise ValueError("AEB snapshot mismatch")
        self.task_input_snapshot = snapshot.snapshot_id
        return self.store.open_snapshot(snapshot.snapshot_id)

    def load_frozen_memory(self, snapshot_id=None) -> MethodMemoryState:
        from aeb.core.frozen import FrozenStore
        self.store = FrozenStore(self.root, snapshot_id, getattr(self, "benchmark", None))
        self.read_only = True
        return self.inspect_memory()

    def load_evolving_memory(self) -> MethodMemoryState:
        self.store = EvolvingBindingExperienceStore.open(self.root)
        self.read_only = False
        return self.inspect_memory()

    def retrieved_experiences(self) -> tuple:
        view = self.open_task_memory()
        return view.list_experiences(
            LearnedExperienceLifecycle.ACTIVE, include_retired=False)

    def prepare_task(self, task_id: str, stream_position: int) -> Any:
        view = super().prepare_task(task_id, stream_position)
        self._completed_events = ()
        self._completed_cycles = ()
        self.last_decision_metadata = {}
        self._decision_sequence = 0
        self.pending_binding_result = None
        self.pending_binding_cycle_id = None
        self.task_binder = None
        self._task_start_retrieved_count = len(view.list_experiences(
            LearnedExperienceLifecycle.ACTIVE, include_retired=False))
        adapter = (
            SWEBenchAdapter()
            if getattr(self, "benchmark", "") == "swebench"
            else WebArenaAdapter()
        )
        self.task_binder = DynamicBinderRuntime(
            view, task_id, adapter, mode=CorrectedAEBMode(self.method.value),
            retrieval_config=self.retrieval_config,
            activation_config=self.activation_config,
            policy_config=self.policy_config,
            budget_config=self.intervention_budget_config,
            event_ledger=BindingEventLedger(task_id),
        )
        return view

    def _normalized_history(self, raw_history: Any) -> list[dict[str, Any]]:
        normalized = []
        for index, item in enumerate(raw_history or ()):
            raw = dict(item)
            observation = raw.get("observation")
            final_action = raw.get("final_action")
            proposed_action = raw.get("proposed_action")
            adapter = self.task_binder.adapter
            if final_action is not None:
                raw["proposed_action_type"] = adapter.normalize_action(final_action).action_type
            status = adapter.normalize_observation(observation)
            # Keep large telemetry and earlier traces out of later context hashes.
            raw.pop("metadata", None)
            observation = {**(observation if isinstance(observation, Mapping) else {}),
                           "explicit_failure": status.get("explicit_failure")}
            if (raw.get("proposed_action_type") == "source_modification"
                    and status.get("explicit_failure") is False):
                # Same positive fact as adapters.evidence.normalize_pair.
                observation["source_modified"] = True
            normalized.append({
                **raw,
                "action": {
                    "action_type": raw.get("proposed_action_type"),
                    "text": str(final_action) if final_action is not None else None,
                },
                "observation": (
                    dict(observation)
                    if isinstance(observation, Mapping)
                    else {"text": str(observation or "")}
                ),
                "action_event_id": (
                    dict(raw.get("runtime_references") or {}).get("action_event_id")
                    or f"runtime_action_{index:06d}"
                ),
                "observation_event_id": (
                    dict(raw.get("runtime_references") or {}).get("observation_event_id")
                    or f"runtime_observation_{index:06d}"
                ),
            })
        return normalized

    def _raw_binding_state(
        self, *, raw_observation: Any, task_context: Mapping[str, Any],
        sequence: int,
    ) -> dict[str, Any]:
        observation = (
            dict(raw_observation)
            if isinstance(raw_observation, Mapping) else {}
        )
        goal = observation.get("goal")
        if not goal:
            for message in observation.get("chat_messages", ()):
                if (
                    isinstance(message, Mapping)
                    and message.get("role") == "user"
                    and str(message.get("message") or "").strip()
                ):
                    goal = str(message["message"])
                    break
        url = observation.get("url")
        return {
            "task_id": getattr(
                self, "current_task_id", task_context.get("task_id")
            ),
            "step": sequence,
            "run_id": getattr(self, "campaign_id", "campaign"),
            "task_phase": task_context.get("task_phase", "execution"),
            "repository_identity": task_context.get("repository_identity"),
            "parser_ambiguity": task_context.get("parser_ambiguity", False),
            "action_role_ambiguity": task_context.get("action_role_ambiguity", False),
            "site": task_context.get("site"),
            "url": url,
            "page_identity": url,
            "target_identity": task_context.get("target_identity"),
            "target_type": task_context.get("target_type"),
            "material_state_generation": task_context.get(
                "material_state_generation", sequence
            ),
            "observables": {
                "current_observation_text": str(raw_observation or ""),
                "site": task_context.get("site"),
                "url": url,
                "page_identity": url,
                "repository_identity": task_context.get("repository_identity"),
                "target_identity": task_context.get("target_identity"),
                "target_type": task_context.get("target_type"),
                "task_objective": goal,
            },
        }

    def _binding_context(
        self, *, raw_observation: Any, runtime_history: Any,
        task_context: Mapping[str, Any], sequence: int,
        decision_cycle_id: str, action: Any | None,
    ):
        if self.task_binder is None:
            raise RuntimeError("task-local Dynamic Binder was not prepared")
        runtime_history = tuple(runtime_history or ())
        history = self._normalized_history(runtime_history)
        raw_state = self._raw_binding_state(
            raw_observation=raw_observation,
            task_context=task_context,
            sequence=sequence,
        )
        state_ref = "runtime_state_" + stable_hash({
            "decision_cycle_id": decision_cycle_id,
            "observation": str(raw_observation or ""),
        })[:24]
        shared = {
            "campaign_id": getattr(self, "campaign_id", "campaign"),
            "run_id": getattr(self, "campaign_id", "campaign"),
            "attempt_id": f"stream-{getattr(self, 'current_stream_position', 0)}",
            "trajectory_id": str(getattr(self, "current_task_id", "task")),
            "decision_id": decision_cycle_id,
            "sequence_index": sequence,
            "store_snapshot_id": str(self.task_input_snapshot),
            "task_description_features": {
                "task_objective": raw_state["observables"].get(
                    "task_objective"
                ),
            },
            "immutable_event_references": tuple(
                [state_ref]
                + [
                    str(item["observation_event_id"])
                    for item in history if item.get("observation_event_id")
                ]
            ),
        }
        if action is not None and self.task_binder is not None:
            cycle = self.task_binder.cycles.get(decision_cycle_id)
            if (
                cycle is not None
                and cycle.pre_action_context.target_identity is not None
            ):
                # Only an actual pre-action target overrides the canonical
                # structured target parsed from the proposal/action.  Passing
                # an explicit None here suppresses BenchmarkAdapter's existing
                # action.target_id fallback.
                shared["binding_target_identity"] = (
                    cycle.pre_action_context.target_identity
                )
        if action is None:
            return self.task_binder.adapter.build_pre_action_binding_context(
                raw_state, history, **shared
            )
        # Check raw receipt shape before normalization adds inferred fields.
        if self.task_binder.adapter.benchmark == "swebench":
            shared["retry_receipts"] = runtime_history[-2:]
            shared["current_observation"] = raw_observation
        return self.task_binder.adapter.build_binding_runtime_context(
            raw_state, action, history, **shared
        )

    def prepare_action_cycle(
        self, *, current_observation: Any,
        runtime_history: Any = (),
        task_context: Mapping[str, Any] | None = None,
    ):
        if self.task_binder is None:
            raise RuntimeError("task-local Dynamic Binder was not prepared")
        if self.pending_binding_cycle_id is not None:
            raise RuntimeError("previous BindingDecisionCycle is incomplete")
        sequence = self._decision_sequence
        decision_cycle_id = (
            f"{getattr(self, 'campaign_id', 'campaign')}:"
            f"{getattr(self, 'current_task_id', 'task')}:{sequence:06d}"
        )
        context = self._binding_context(
            raw_observation=current_observation,
            runtime_history=runtime_history,
            task_context=dict(task_context or {}),
            sequence=sequence,
            decision_cycle_id=decision_cycle_id,
            action=None,
        )
        cycle = self.task_binder.prepare_action_cycle(context)
        self.pending_binding_cycle_id = decision_cycle_id
        self._decision_sequence += 1
        return cycle

    def record_advice_delivery(
        self, decision_cycle_id: str, *, prompt_message_id: str,
        prompt_payload_hash: str, message_index: int,
    ):
        if self.task_binder is None:
            raise RuntimeError("task-local Dynamic Binder was not prepared")
        return self.task_binder.record_advice_delivery(
            decision_cycle_id,
            prompt_message_id=prompt_message_id,
            prompt_payload_hash=prompt_payload_hash,
            message_index=message_index,
        )

    def record_advice_consumed(
        self, decision_cycle_id: str, *, model_call_identity: str,
    ):
        if self.task_binder is None:
            raise RuntimeError("task-local Dynamic Binder was not prepared")
        return self.task_binder.record_advice_consumed(
            decision_cycle_id, model_call_identity=model_call_identity
        )

    def abort_action_cycle(self, decision_cycle_id: str, *, reason: str) -> None:
        if self.task_binder is None:
            raise RuntimeError("task-local Dynamic Binder was not prepared")
        self.task_binder.abort_action_cycle(decision_cycle_id, reason=reason)
        if self.pending_binding_cycle_id == decision_cycle_id:
            self.pending_binding_cycle_id = None

    def binding_evidence(self) -> tuple[dict[str, Any], ...]:
        if self.task_binder is None:
            return self._completed_events
        return self.task_binder.events.evidence_capsule_inputs()

    def binding_cycle_evidence(self) -> tuple[dict[str, Any], ...]:
        if self.task_binder is None:
            return self._completed_cycles
        return tuple(
            self.task_binder.cycles[key].learning_summary()
            for key in sorted(
                self.task_binder.cycles,
                key=lambda value: self.task_binder.cycles[value].sequence_index,
            )
        )

    def process_proposed_action(self, action: Any, **kwargs: Any) -> Any:
        if self.task_binder is None:
            raise RuntimeError("task-local Dynamic Binder was not prepared")
        if self.pending_binding_result is not None:
            raise RuntimeError("previous Binder decision lacks observation linkage")

        decision_cycle_id = kwargs.get("decision_cycle_id")
        if decision_cycle_id is not None:
            if self.pending_binding_cycle_id != decision_cycle_id:
                raise RuntimeError("prepared BindingDecisionCycle identity mismatch")
            cycle = self.task_binder.cycles.get(str(decision_cycle_id))
            if cycle is None:
                raise RuntimeError("prepared BindingDecisionCycle is missing")
            task_context = dict(kwargs.get("task_context") or {})
            raw_observation = kwargs.get("current_observation")
            context = self._binding_context(
                raw_observation=raw_observation,
                runtime_history=kwargs.get("runtime_history"),
                task_context=task_context,
                sequence=cycle.sequence_index,
                decision_cycle_id=str(decision_cycle_id),
                action=action,
            )
            proposed = self.task_binder.adapter.normalize_action(action)
            result = self.task_binder.complete_action_cycle(
                str(decision_cycle_id), context, proposed
            )
            self.pending_binding_result = result
            activation = result.activation
            binding_action = result.execution_result.binding_action_executed
            if binding_action not in self.allowed_actions:
                raise RuntimeError(
                    f"{self.method.value} violated action ceiling: "
                    f"{binding_action.value}"
                )
            receipt = cycle.delivery_receipt
            self.last_decision_metadata = {
                "snapshot_id": self.task_input_snapshot,
                "decision_id": str(decision_cycle_id),
                "decision_cycle_id": str(decision_cycle_id),
                "retrieved_count": len(activation["retrieval_results"]),
                "retrieved_experience_ids": [
                    item.experience_id
                    for item in activation["retrieval_results"]
                ],
                "applicable_count": sum(
                    item.applicability_status.value in {
                        "APPLICABLE", "ALREADY_SATISFIED"
                    }
                    for item in activation["assessments"]
                ),
                "activated_count": len(
                    activation["activation_record"].activated_experience_ids
                ),
                "activated_experience_ids": list(
                    activation["activation_record"].activated_experience_ids
                ),
                "intervention_count": int(binding_action not in {
                    BindingAction.NOOP, BindingAction.RELEASE,
                }),
                "pre_action_state": cycle.pre_action_state.value,
                "post_proposal_state": binding_action.value,
                "binding_action": binding_action.value,
                "advice_packet_id": (
                    cycle.advice_packet.advice_packet_id
                    if cycle.advice_packet else None
                ),
                "advice_delivery_status": (
                    receipt.status.value if receipt else None
                ),
                "global_binding_plan_id": result.global_plan.global_binding_plan_id,
                "binding_event_ids": list(result.binding_event_ids),
                "persistent_store_unchanged": result.persistent_store_unchanged,
                "note": "two_phase_binding_decision_cycle",
            }
            from aeb.binder.diagnostics import diagnose
            self.last_decision_metadata["binding_trace"] = diagnose(self.task_binder, result)
            if self.last_decision_metadata["advice_delivery_status"] == "CONSUMED":
                self.last_decision_metadata["intervention_count"] = 1
            return result.final_action.text

        if self.pending_binding_cycle_id is not None:
            raise RuntimeError("prepared cycle requires its decision_cycle_id")
        sequence = self._decision_sequence
        task_context = dict(kwargs.get("task_context") or {})
        raw_observation = kwargs.get("current_observation")
        raw_state = {
            "task_id": getattr(self, "current_task_id", task_context.get("task_id")),
            "step": sequence,
            "run_id": getattr(self, "campaign_id", "campaign"),
            "task_phase": task_context.get("task_phase", "execution"),
            "observables": {
                "current_observation_text": str(raw_observation or ""),
            },
            **{
                key: value for key, value in task_context.items()
                if key not in {"current_observation"}
            },
        }
        history = self._normalized_history(kwargs.get("runtime_history"))
        decision_id = (
            f"{getattr(self, 'campaign_id', 'campaign')}:"
            f"{getattr(self, 'current_task_id', 'task')}:{sequence:06d}"
        )
        state_ref = "runtime_state_" + stable_hash({
            "decision_id": decision_id,
            "observation": str(raw_observation or ""),
        })[:24]
        context = self.task_binder.adapter.build_binding_runtime_context(
            raw_state, action, history,
            campaign_id=getattr(self, "campaign_id", "campaign"),
            run_id=getattr(self, "campaign_id", "campaign"),
            attempt_id=f"stream-{getattr(self, 'current_stream_position', 0)}",
            trajectory_id=str(getattr(self, "current_task_id", "task")),
            decision_id=decision_id,
            sequence_index=sequence,
            store_snapshot_id=str(self.task_input_snapshot),
            immutable_event_references=tuple(
                [state_ref]
                + [
                    str(item["observation_event_id"])
                    for item in history if item.get("observation_event_id")
                ]
            ),
        )
        proposed = self.task_binder.adapter.normalize_action(action)
        result = self.task_binder.process_decision(context, proposed)
        self.pending_binding_result = result
        self._decision_sequence += 1
        activation = result.activation
        binding_action = result.execution_result.binding_action_executed
        if binding_action not in self.allowed_actions:
            raise RuntimeError(
                f"{self.method.value} violated action ceiling: {binding_action.value}"
            )
        self.last_decision_metadata = {
            "snapshot_id": self.task_input_snapshot,
            "decision_id": decision_id,
            "retrieved_count": len(activation["retrieval_results"]),
            "applicable_count": sum(
                item.applicability_status.value in {
                    "APPLICABLE", "ALREADY_SATISFIED"
                }
                for item in activation["assessments"]
            ),
            "activated_count": len(
                activation["activation_record"].activated_experience_ids
            ),
            "intervention_count": int(binding_action not in {
                BindingAction.NOOP, BindingAction.RELEASE,
            }),
            "binding_action": binding_action.value,
            "global_binding_plan_id": result.global_plan.global_binding_plan_id,
            "binding_event_ids": list(result.binding_event_ids),
            "persistent_store_unchanged": result.persistent_store_unchanged,
            "note": "corrected_dynamic_runtime_decision",
        }
        return result.final_action.text

    def after_environment_observation(
        self, observation: Mapping[str, Any]
    ) -> None:
        if self.task_binder is None or self.pending_binding_result is None:
            raise RuntimeError("environment observation has no Binder decision")
        if ("final_action" in observation and
                observation["final_action"] != self.pending_binding_result.final_action.text):
            raise RuntimeError("executor_action_mismatch")
        raw_observation = observation.get("observation")
        adapter = self.task_binder.adapter
        normalized = adapter.normalize_observation(raw_observation)
        # Link precisely the same three-valued signals used on the next step.
        linked = adapter._decision_signals(self._normalized_history([observation]))
        refs = dict(observation.get("runtime_references") or {})
        observation_ref = (
            refs.get("observation_event_id")
            or "runtime_observation_" + stable_hash({
                "decision": self.pending_binding_result.context.decision_id,
                "observation": str(raw_observation or ""),
            })[:24]
        )
        state_after_ref = (
            refs.get("state_after_reference")
            or "runtime_state_after_" + stable_hash({
                "observation_reference": observation_ref,
            })[:24]
        )
        observation_event_id = self.task_binder.link_observation(
            self.pending_binding_result,
            observation_reference=str(observation_ref),
            state_after_reference=str(state_after_ref),
            progress=linked["progress_signal"],
            failure=linked["failure_signal"],
            sequence_index=self._decision_sequence,
        )
        decision_cycle_id = self.pending_binding_result.context.decision_id
        cycle = self.task_binder.cycles.get(decision_cycle_id)
        if cycle is not None:
            cycle.binding_event_ids.append(observation_event_id)
            cycle.status = "CONSEQUENCE_LINKED"
        trace = self.last_decision_metadata.get("binding_trace")
        if trace is not None:
            trace.update(linked=True, failure=normalized.get("explicit_failure"),
                         progress=linked["progress_signal"])
            if trace["reason"] == "redirect_ready":
                trace["reason"] = "redirect_observation_linked"
        self.pending_binding_result = None
        self.pending_binding_cycle_id = None
        return None

    def finalize_task(self, result: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.pending_binding_result is not None:
            raise RuntimeError("task finalized before final observation linkage")
        if self.pending_binding_cycle_id is not None:
            raise RuntimeError("task finalized with an incomplete decision cycle")
        summary = {
            **dict(result),
            "aeb_runtime": {
                "method": self.method.value,
                "snapshot_id": self.task_input_snapshot,
                "decisions": self._decision_sequence,
                "binding_events": (
                    len(self.task_binder.events.events)
                    if self.task_binder is not None else 0
                ),
                "persistent_learning_during_task": False,
                "learned_control_enabled": (
                    any(
                        cycle.pre_action_state is not BindingAction.NOOP
                        or (
                            cycle.post_proposal_result is not None
                            and (
                                cycle.post_proposal_result.execution_result
                                .binding_action_executed
                                is not BindingAction.NOOP
                            )
                        )
                        for cycle in (
                            self.task_binder.cycles.values()
                            if self.task_binder is not None else ()
                        )
                    )
                ),
                "binding_decision_cycle_schema": (
                    "aeb.binding_decision_cycle.v1"
                ),
            },
        }

        self._completed_events = self.binding_evidence()
        self._completed_cycles = self.binding_cycle_evidence()
        self.task_binder = None
        self.last_decision_metadata = {}
        self._decision_sequence = 0
        return summary

    def post_task_learn(self, task_id: str, evidence: Mapping[str, Any]) -> str:
        if self.read_only or self.phase not in LEARNING_PHASES:
            raise RuntimeError("AEB Store writes disabled outside learning phase")
        if self.store is None:
            raise RuntimeError("AEB memory not initialized")
        records = tuple(evidence.get("records", ()))
        snapshot = self.store.begin_task(task_id).complete(records)
        return snapshot.snapshot_id

    def freeze_memory(self) -> MethodMemoryState:
        return self.load_frozen_memory(self.store.current_snapshot().snapshot_id)

    def inspect_memory(self) -> MethodMemoryState:
        if self.store is None:
            state_id, sequence, digest = "M_000000", 0, stable_hash([])
        else:
            snap = self.store.current_snapshot()
            state_id, sequence = snap.snapshot_id, snap.sequence
            digest = snap.sha256 if self.read_only else tree_hash(self.root)
        return MethodMemoryState(
            method=self.method, memory_type=self.memory_type,
            memory_root=str(self.root), initial_state_id="M_000000",
            current_state_id=state_id, state_sequence=sequence,
            state_hash=digest, read_only=self.read_only,
            owner_campaign_id=getattr(self, "campaign_id", "unassigned"),
            benchmark=getattr(self, "benchmark", "synthetic"),
            provenance={"implementation": "corrected_evolving_store",
                        "initialization": "empty_learned_store",
                        "external_memory_inputs": 0},
        )


class AEBDynamicBindingRuntime(AEBMethodRuntime):
    method = MethodName.AEB_DYNAMIC_BINDING
    allowed_actions = tuple(BindingAction)


def runtime_for(method: MethodName | str, root: str | Path, **kwargs: Any) -> MethodRuntime:
    MethodName(method)
    return AEBDynamicBindingRuntime(root, **kwargs)
