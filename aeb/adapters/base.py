"""Common benchmark adapter contract. The core imports only this protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from aeb.core.schemas import NormalizedAction, NormalizedState
from aeb.core.schemas import stable_hash
from aeb.binder.runtime_context import BindingRuntimeContext
from aeb.learner.runtime_events import NormalizedRuntimeEvent


class BenchmarkAdapter(ABC):
    benchmark: str
    version: str

    @property
    @abstractmethod
    def capabilities(self) -> set[str]: ...

    @abstractmethod
    def normalize_state(self, raw_state: Any, **context: Any) -> NormalizedState: ...

    @abstractmethod
    def normalize_action(self, raw_action: Any, **context: Any) -> NormalizedAction: ...

    @abstractmethod
    def normalize_observation(self, raw_observation: Any, **context: Any) -> dict[str, Any]: ...

    @abstractmethod
    def get_failure_state(self, history: list[dict[str, Any]]) -> dict[str, Any]: ...

    @abstractmethod
    def get_progress_state(self, history: list[dict[str, Any]]) -> dict[str, Any]: ...

    @abstractmethod
    def get_validation_state(self, history: list[dict[str, Any]]) -> dict[str, Any]: ...

    @abstractmethod
    def get_finalization_state(self, action: NormalizedAction) -> dict[str, Any]: ...

    @abstractmethod
    def execute_advice(self, action: NormalizedAction, guidance: str) -> NormalizedAction: ...

    @abstractmethod
    def execute_enforcement(
        self, action: NormalizedAction, constraint: dict[str, Any]
    ) -> NormalizedAction | None: ...

    @abstractmethod
    def supports_action(self, action: str) -> bool: ...

    @abstractmethod
    def extract_official_result(self, raw_result: Any) -> dict[str, Any]: ...

    @abstractmethod
    def build_audit_context(self, **context: Any) -> dict[str, Any]: ...

    def normalize_runtime_event(
        self, raw_event: Any, **context: Any
    ) -> NormalizedRuntimeEvent:
        raise NotImplementedError

    def build_trajectory_evidence_view(self, events: Any, **context: Any) -> Any:
        raise NotImplementedError

    def classify_progress_signal(self, event: Any) -> bool | None:
        raise NotImplementedError

    def classify_failure_signal(self, event: Any) -> bool | None:
        raise NotImplementedError

    def classify_validation_signal(self, event: Any) -> str | None:
        raise NotImplementedError

    def classify_finalization_signal(self, event: Any) -> str | None:
        raise NotImplementedError

    def extract_task_outcome(self, raw_result: Any) -> dict[str, Any]:
        return self.extract_official_result(raw_result)

    def extract_environment_obligation_signals(
        self, raw_event: Any
    ) -> tuple[dict[str, Any], ...]:
        return ()

    def extract_binding_event_references(self, raw_event: Any) -> dict[str, Any]:
        raw = dict(raw_event or {})
        return {
            "binding_decision_id": raw.get("binding_decision_id"),
            "retrieved_experience_ids": tuple(raw.get("retrieved_experience_ids", ())),
            "activated_experience_ids": tuple(raw.get("activated_experience_ids", ())),
        }

    # Corrected Interaction-6 action contract.  These methods are capability
    # guards and pure builders/validators; the shared Binder never invents a
    # benchmark action.
    def supports_advice_delivery(self, **context: Any) -> bool:
        return bool(self.capabilities & {"advice_delivery", "advice_context"})

    def deliver_advice(
        self, action: NormalizedAction, guidance: str, **context: Any
    ) -> NormalizedAction:
        if not self.supports_advice_delivery(**context):
            raise ValueError("adapter does not support advice delivery")
        return self.execute_advice(action, guidance)

    def supports_enforcement(self, **context: Any) -> bool:
        return bool(self.capabilities & {
            "enforcement", "block_finalization", "mandatory_replan",
            "safe_redirect",
        })

    def validate_enforcement_constraint(
        self, action: NormalizedAction, constraint: dict[str, Any],
        **context: Any,
    ) -> tuple[bool, str]:
        if not self.supports_enforcement(**context):
            return False, "adapter_enforcement_unsupported"
        if not isinstance(constraint, dict) or not constraint.get("kind"):
            return False, "invalid_enforcement_constraint"
        return True, "constraint_structurally_valid"

    def build_mandatory_replan_request(
        self, action: NormalizedAction, constraint: dict[str, Any],
        message: str, **context: Any,
    ) -> dict[str, Any]:
        valid, reason = self.validate_enforcement_constraint(
            action, constraint, **context
        )
        if not valid:
            raise ValueError(reason)
        return {
            "original_action_type": action.action_type,
            "constraint": dict(constraint),
            "message": message,
            "mandatory": True,
        }

    def validate_reconsidered_action(
        self, original: NormalizedAction, revised: NormalizedAction,
        constraint: dict[str, Any] | None = None, **context: Any,
    ) -> tuple[bool, str]:
        if not revised.action_type or not isinstance(revised.text, str):
            return False, "invalid_reconsidered_action"
        if revised.text == original.text and constraint:
            return False, "reconsidered_action_still_violates_constraint"
        return True, "reconsidered_action_valid"

    def build_safe_redirect(
        self, action: NormalizedAction, constraint: dict[str, Any],
        **context: Any,
    ) -> NormalizedAction | None:
        valid, _ = self.validate_enforcement_constraint(
            action, constraint, **context
        )
        return self.execute_enforcement(action, constraint) if valid else None

    def can_execute_redirect(
        self, action: NormalizedAction, **context: Any
    ) -> tuple[bool, str]:
        return (
            bool(action.action_type and isinstance(action.text, str)),
            "redirect_valid" if action.action_type else "redirect_invalid",
        )

    def execute_or_return_action(
        self, action: NormalizedAction, **context: Any
    ) -> NormalizedAction:
        """Return the validated action; environment execution stays outside AEB."""
        return action

    def record_proposed_and_executed_actions(
        self, proposed: NormalizedAction, executed: NormalizedAction,
        **context: Any,
    ) -> dict[str, Any]:
        return {
            "proposed_action": {
                "action_type": proposed.action_type, "text": proposed.text,
                "target_id": proposed.target_id,
            },
            "executed_action": {
                "action_type": executed.action_type, "text": executed.text,
                "target_id": executed.target_id,
            },
        }

    def list_supported_observable_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self.capabilities))

    def _decision_signals(self, history, proposal=None):
        """Use the last executed action and its linked outcome, never stdout."""
        row = history[-1] if history else {}
        obs = row.get("observation") or {}
        failure = obs.get("explicit_failure")
        failure = failure if isinstance(failure, bool) else None
        keys = (("url_changed", "target_changed", "material_progress")
                if self.benchmark == "webarena" else
                ("source_modified", "diff_seen", "material_progress",
                 "relevant_repair_or_state_change"))
        progress = obs.get("material_progress")
        if any(obs.get(k) is True for k in keys):
            progress = True
        elif not isinstance(progress, bool):
            progress = None
        previous = row.get("action", {}).get("text")
        repeat = None
        if previous and proposal and proposal.text and failure is not None:
            repeat = failure and previous == proposal.text
        return {"failure_signal": failure, "progress_signal": progress,
                "repeats_failed_proposal": repeat}

    def expose_runtime_observables(
        self, raw_state: Any, proposed_action: Any,
        history: list[dict[str, Any]], **context: Any,
    ) -> dict[str, Any]:
        state = self.normalize_state(raw_state, **context)
        action = self.normalize_action(proposed_action, **context)
        progress = self.get_progress_state(history)
        failure = self.get_failure_state(history)
        validation = self.get_validation_state(history)
        finalization = self.get_finalization_state(action)
        return {
            **progress,
            **failure,
            **validation,
            **finalization,
            **state.observables,
            # Stable cross-benchmark aliases used by induced executable
            # predicates.  Adapter-specific fields remain available too.
            "task_phase": self.classify_task_phase(raw_state),
            "proposed_action_type": action.action_type,
            "proposed_action_target": action.target_id,
            "action_role": action.action_type,
            "target_identity": (
                action.target_id or state.observables.get("target_identity")
            ),
            **self._decision_signals(history, action),
        }

    def expose_pre_action_observables(
        self, raw_state: Any, history: list[dict[str, Any]], **context: Any,
    ) -> dict[str, Any]:
        """Expose only facts available before the acting model proposes.

        This deliberately does not normalize, classify, or proxy an action.
        Proposal-dependent fields are absent rather than filled with sentinel
        values that a learned predicate could mistake for evidence.
        """

        state = self.normalize_state(raw_state, **context)
        progress = self.get_progress_state(history)
        failure = self.get_failure_state(history)
        validation = self.get_validation_state(history)
        return {
            **progress,
            **failure,
            **validation,
            **state.observables,
            "task_phase": self.classify_task_phase(raw_state),
            "target_identity": state.observables.get("target_identity"),
            **self._decision_signals(history),
        }

    def normalize_target_identity(self, raw_target: Any) -> str | None:
        return None if raw_target is None else str(raw_target)

    def classify_task_scope(self, raw_state: Any) -> dict[str, Any]:
        raw = dict(raw_state or {})
        return dict(raw.get("task_scope", {"task_id": raw.get("task_id")}))

    def classify_task_phase(self, raw_state: Any) -> str:
        return str(dict(raw_state or {}).get("task_phase", "execution"))

    def classify_proposed_action(self, raw_action: Any, **context: Any) -> dict[str, Any]:
        action = self.normalize_action(raw_action, **context)
        return {
            "action_type": action.action_type, "text": action.text,
            "target_id": action.target_id, "irreversible": action.irreversible,
        }

    def get_material_state_generation(self, raw_state: Any) -> int:
        raw = dict(raw_state or {})
        return int(raw.get("material_state_generation", raw.get("state_generation", 0)))

    def resolve_predicate_feature(
        self, feature_key: str, runtime_context: BindingRuntimeContext,
    ) -> tuple[bool, Any]:
        values = runtime_context.feature_map()
        return (feature_key in values, values.get(feature_key))

    def validate_experience_runtime_compatibility(self, experience: Any) -> tuple[bool, tuple[str, ...]]:
        required = set(
            tuple(getattr(experience, "state_features", ()))
            + tuple(getattr(experience, "action_features", ()))
            + tuple(getattr(experience, "observation_features", ()))
        )
        supported = set(self.list_supported_observable_keys())
        missing = tuple(sorted(required - supported))
        return not missing, missing

    def build_binding_runtime_context(
        self, raw_state: Any, proposed_action: Any,
        history: list[dict[str, Any]], **context: Any,
    ) -> BindingRuntimeContext:
        state = self.normalize_state(raw_state, **context)
        action = self.normalize_action(proposed_action, **context)
        observables = self.expose_runtime_observables(
            raw_state, proposed_action, history, **context
        )
        actions = tuple(
            str(item.get("action_event_id")) for item in history
            if item.get("action_event_id")
        )
        observations = tuple(
            str(item.get("observation_event_id")) for item in history
            if item.get("observation_event_id")
        )
        proposed_id = str(context.get("proposed_action_id") or (
            "proposed_" + stable_hash({
                "decision": context.get("decision_id"), "action": action.text,
            })[:24]
        ))
        return BindingRuntimeContext.build(
            benchmark=self.benchmark,
            campaign_id=str(context.get("campaign_id", "campaign")),
            run_id=str(context.get("run_id", state.run_id or "run")),
            attempt_id=str(context.get("attempt_id", "attempt")),
            task_id=state.task_id,
            trajectory_id=str(context.get("trajectory_id", "trajectory")),
            decision_id=str(context["decision_id"]),
            sequence_index=int(context.get("sequence_index", state.step)),
            store_snapshot_id=str(context["store_snapshot_id"]),
            adapter_version=self.version,
            task_description_features=dict(context.get("task_description_features", {})),
            task_scope=self.classify_task_scope(raw_state),
            task_phase=self.classify_task_phase(raw_state),
            environment_capabilities=tuple(sorted(self.capabilities)),
            official_result_state={"available": False, "value": None},
            normalized_state=observables,
            target_identity=self.normalize_target_identity(
                context.get(
                    "binding_target_identity",
                    action.target_id or state.observables.get("target_identity"),
                )
            ),
            target_type=state.observables.get("target_type"),
            material_state_generation=self.get_material_state_generation(raw_state),
            repository_or_page_state_identity=state.observables.get(
                "repository_or_page_state_identity"
            ),
            progress_state=self.get_progress_state(history),
            failure_state=self.get_failure_state(history),
            validation_state=self.get_validation_state(history),
            finalization_state=self.get_finalization_state(action),
            proposed_action_id=proposed_id,
            proposed_action_type=action.action_type,
            proposed_action_target=action.target_id,
            proposed_action_features=self.classify_proposed_action(
                proposed_action, **context
            ),
            reversibility=("irreversible" if action.irreversible else "reversible"),
            finalizing_or_irreversible=action.irreversible,
            recent_action_event_ids=actions,
            recent_observation_event_ids=observations,
            recent_state_changes=tuple(
                item for item in history if item.get("material_state_change")
            ),
            recent_failures=tuple(
                item for item in history
                if item.get("observation", {}).get("explicit_failure")
            ),
            recent_validations=tuple(
                item for item in history
                if item.get("action", {}).get("action_type") == "validation"
            ),
            recent_progress=tuple(
                item for item in history if item.get("material_progress")
            ),
            recent_binding_events=tuple(context.get("recent_binding_events", ())),
            previously_retrieved_experience_ids=tuple(
                context.get("previously_retrieved_experience_ids", ())
            ),
            currently_activated_experience_ids=tuple(
                context.get("currently_activated_experience_ids", ())
            ),
            active_obligation_instances=tuple(
                context.get("active_obligation_instances", ())
            ),
            deferred_or_conflicted_experience_ids=tuple(
                context.get("deferred_or_conflicted_experience_ids", ())
            ),
            immutable_event_references=tuple(
                context.get("immutable_event_references", actions + observations)
            ),
            payload_hashes=dict(context.get("payload_hashes", {})),
            missing_observable_flags=tuple(context.get("missing_observable_flags", ())),
            ambiguity_flags=tuple(
                tuple(context.get("ambiguity_flags", ()))
                + (("parser_ambiguity",) if state.parser_ambiguity else ())
                + (("action_role_ambiguity",) if state.action_role_ambiguity else ())
            ),
        )

    def build_pre_action_binding_context(
        self, raw_state: Any, history: list[dict[str, Any]], **context: Any,
    ) -> BindingRuntimeContext:
        """Build the action-independent half of one binding decision cycle."""

        state = self.normalize_state(raw_state, **context)
        observables = self.expose_pre_action_observables(
            raw_state, history, **context
        )
        actions = tuple(
            str(item.get("action_event_id")) for item in history
            if item.get("action_event_id")
        )
        observations = tuple(
            str(item.get("observation_event_id")) for item in history
            if item.get("observation_event_id")
        )
        return BindingRuntimeContext.build(
            benchmark=self.benchmark,
            campaign_id=str(context.get("campaign_id", "campaign")),
            run_id=str(context.get("run_id", state.run_id or "run")),
            attempt_id=str(context.get("attempt_id", "attempt")),
            task_id=state.task_id,
            trajectory_id=str(context.get("trajectory_id", "trajectory")),
            decision_id=str(context["decision_id"]),
            sequence_index=int(context.get("sequence_index", state.step)),
            store_snapshot_id=str(context["store_snapshot_id"]),
            adapter_version=self.version,
            task_description_features=dict(
                context.get("task_description_features", {})
            ),
            task_scope=self.classify_task_scope(raw_state),
            task_phase=self.classify_task_phase(raw_state),
            environment_capabilities=tuple(sorted(self.capabilities)),
            official_result_state={"available": False, "value": None},
            normalized_state=observables,
            target_identity=self.normalize_target_identity(
                state.observables.get("target_identity")
            ),
            target_type=state.observables.get("target_type"),
            material_state_generation=self.get_material_state_generation(
                raw_state
            ),
            repository_or_page_state_identity=state.observables.get(
                "repository_or_page_state_identity"
            ),
            progress_state=self.get_progress_state(history),
            failure_state=self.get_failure_state(history),
            validation_state=self.get_validation_state(history),
            finalization_state={},
            proposed_action_id=None,
            proposed_action_type=None,
            proposed_action_target=None,
            proposed_action_features={},
            reversibility="unknown_before_proposal",
            finalizing_or_irreversible=False,
            recent_action_event_ids=actions,
            recent_observation_event_ids=observations,
            recent_state_changes=tuple(
                item for item in history if item.get("material_state_change")
            ),
            recent_failures=tuple(
                item for item in history
                if item.get("observation", {}).get("explicit_failure")
            ),
            recent_validations=tuple(
                item for item in history
                if item.get("action", {}).get("action_type") == "validation"
            ),
            recent_progress=tuple(
                item for item in history if item.get("material_progress")
            ),
            recent_binding_events=tuple(
                context.get("recent_binding_events", ())
            ),
            previously_retrieved_experience_ids=tuple(
                context.get("previously_retrieved_experience_ids", ())
            ),
            currently_activated_experience_ids=tuple(
                context.get("currently_activated_experience_ids", ())
            ),
            active_obligation_instances=tuple(
                context.get("active_obligation_instances", ())
            ),
            deferred_or_conflicted_experience_ids=tuple(
                context.get("deferred_or_conflicted_experience_ids", ())
            ),
            immutable_event_references=tuple(
                context.get("immutable_event_references", actions + observations)
            ),
            payload_hashes=dict(context.get("payload_hashes", {})),
            missing_observable_flags=tuple(
                context.get("missing_observable_flags", ())
            ),
            ambiguity_flags=tuple(
                tuple(context.get("ambiguity_flags", ()))
                + (("parser_ambiguity",) if state.parser_ambiguity else ())
                + (("action_role_ambiguity",) if state.action_role_ambiguity else ())
            ),
        )
