"""Task-local binding state and intervention budget accounting."""

from __future__ import annotations

from dataclasses import replace

from aeb.core.schemas import BindingAction, stable_hash
from .binding_schemas import (
    BindingControlLevel, InterventionBudgetConfig, TaskLocalBindingState,
)
from .obligations import ObligationInstance


LEVEL_FOR_ACTION = {
    BindingAction.NOOP: None,
    BindingAction.ADVISE: BindingControlLevel.ADVISORY,
    BindingAction.ENFORCE: BindingControlLevel.ENFORCING,
    BindingAction.DOWNGRADE: BindingControlLevel.RELAXED,
    BindingAction.RELEASE: BindingControlLevel.RELEASED,
}


class TaskLocalBindingStateRegistry:
    """Mutable only within one task; never writes persistent Store state."""

    def __init__(
        self, task_id: str, config: InterventionBudgetConfig | None = None
    ) -> None:
        self.task_id = task_id
        self.config = config or InterventionBudgetConfig()
        self._states: dict[str, TaskLocalBindingState] = {}
        self.total_advice = 0
        self.total_enforcement = 0
        self.total_reconsiderations = 0
        self.total_redirects = 0
        self.total_control_cost = 0.0
        self.target_interventions: dict[str, int] = {}
        self._cycle_actions: dict[tuple[str, str], BindingAction] = {}
        self._cycle_control_cost: dict[tuple[str, str], float] = {}

    @staticmethod
    def _action_cost(action: BindingAction) -> float:
        return {
            BindingAction.ADVISE: 1.0,
            BindingAction.ENFORCE: 3.0,
            BindingAction.DOWNGRADE: 0.25,
        }.get(action, 0.0)

    def get_or_create(self, obligation: ObligationInstance) -> TaskLocalBindingState:
        if obligation.task_id != self.task_id:
            raise ValueError("binding state cannot cross tasks")
        key = obligation.obligation_instance_id
        if key not in self._states:
            self._states[key] = TaskLocalBindingState(
                binding_state_id="bstate_" + stable_hash({
                    "task": self.task_id, "obligation": key,
                })[:24],
                experience_id=obligation.experience_id,
                experience_version=obligation.experience_version,
                obligation_instance_id=key,
                task_id=self.task_id,
                target_identity=obligation.target_identity,
                activation_sequence_index=obligation.activation_sequence_index,
                current_control_level=BindingControlLevel.NONE,
                previous_binding_actions=(),
                advice_count=0, enforcement_count=0, downgrade_count=0,
                release_count=0, consecutive_block_count=0,
                advice_ignored_count=0, progress_after_binding_count=0,
                failure_after_binding_count=0,
                last_binding_decision_id=None, last_binding_event_id=None,
                current_status="ACTIVE",
                control_budget_remaining=self.config.maximum_combined_control_cost,
                created_at_sequence=obligation.activation_sequence_index,
                updated_at_sequence=obligation.activation_sequence_index,
            )
        return self._states[key]

    def all(self) -> tuple[TaskLocalBindingState, ...]:
        return tuple(self._states[key] for key in sorted(self._states))

    def permitted_by_budget(
        self, state: TaskLocalBindingState, action: BindingAction, *,
        decision_cycle_id: str | None = None,
    ) -> tuple[bool, str | None]:
        target_key = state.target_identity or "<none>"
        cycle_key = (
            (decision_cycle_id, state.obligation_instance_id)
            if decision_cycle_id else None
        )
        prior_action = self._cycle_actions.get(cycle_key) if cycle_key else None
        prior_cost = self._cycle_control_cost.get(cycle_key, 0.0) if cycle_key else 0.0
        interventions = (
            len({
                cycle for cycle, obligation in self._cycle_actions
                if obligation == state.obligation_instance_id
                and self._cycle_actions[(cycle, obligation)] in {
                    BindingAction.ADVISE, BindingAction.ENFORCE,
                }
            })
            if decision_cycle_id else
            state.advice_count + state.enforcement_count
        )
        if action is BindingAction.ADVISE:
            if self.total_advice >= self.config.maximum_advice_deliveries:
                return False, "task_advice_budget_exhausted"
        if action is BindingAction.ENFORCE:
            if self.total_enforcement >= self.config.maximum_enforcement_blocks:
                return False, "task_enforcement_budget_exhausted"
            if state.consecutive_block_count >= self.config.maximum_consecutive_blocks:
                return False, "consecutive_block_budget_exhausted"
        if action in {BindingAction.ADVISE, BindingAction.ENFORCE}:
            if (
                prior_action not in {BindingAction.ADVISE, BindingAction.ENFORCE}
                and interventions >= self.config.per_experience_intervention_budget
            ):
                return False, "experience_intervention_budget_exhausted"
            if (
                prior_action not in {BindingAction.ADVISE, BindingAction.ENFORCE}
                and self.target_interventions.get(target_key, 0)
                >= self.config.per_target_intervention_budget
            ):
                return False, "target_intervention_budget_exhausted"
        cost = max(0.0, self._action_cost(action) - prior_cost)
        if self.total_control_cost + cost > self.config.maximum_combined_control_cost:
            return False, "combined_control_budget_exhausted"
        return True, None

    def record(
        self, obligation_id: str, action: BindingAction, *,
        sequence_index: int, binding_decision_id: str,
        binding_event_id: str | None = None, advice_ignored: bool = False,
        blocked: bool = False, redirected: bool = False,
        decision_cycle_id: str | None = None,
    ) -> TaskLocalBindingState:
        state = self._states[obligation_id]
        cycle_key = (
            (decision_cycle_id, obligation_id)
            if decision_cycle_id else None
        )
        prior_action = self._cycle_actions.get(cycle_key) if cycle_key else None
        if prior_action is action:
            raise RuntimeError("binding action recorded twice in one decision cycle")
        advice = state.advice_count + (action is BindingAction.ADVISE)
        enforce = state.enforcement_count + (action is BindingAction.ENFORCE)
        downgrade = state.downgrade_count + (action is BindingAction.DOWNGRADE)
        release = state.release_count + (action is BindingAction.RELEASE)
        consecutive = (
            state.consecutive_block_count + 1 if blocked
            else state.consecutive_block_count if action in {BindingAction.NOOP, BindingAction.ADVISE}
            else 0
        )
        level = LEVEL_FOR_ACTION[action] or state.current_control_level
        status = "RELEASED" if action is BindingAction.RELEASE else state.current_status
        prior_cost = self._cycle_control_cost.get(cycle_key, 0.0) if cycle_key else 0.0
        action_cost = self._action_cost(action)
        cost = max(0.0, action_cost - prior_cost)
        if action is BindingAction.ADVISE:
            self.total_advice += 1
        elif action is BindingAction.ENFORCE:
            self.total_enforcement += 1
        if redirected:
            self.total_redirects += 1
        self.total_control_cost += cost
        if (
            action in {BindingAction.ADVISE, BindingAction.ENFORCE}
            and prior_action not in {BindingAction.ADVISE, BindingAction.ENFORCE}
        ):
            key = state.target_identity or "<none>"
            self.target_interventions[key] = self.target_interventions.get(key, 0) + 1
        if cycle_key:
            self._cycle_actions[cycle_key] = action
            self._cycle_control_cost[cycle_key] = max(prior_cost, action_cost)
        updated = replace(
            state, current_control_level=level,
            previous_binding_actions=state.previous_binding_actions + (action,),
            advice_count=int(advice), enforcement_count=int(enforce),
            downgrade_count=int(downgrade), release_count=int(release),
            consecutive_block_count=consecutive,
            advice_ignored_count=state.advice_ignored_count + int(advice_ignored),
            last_binding_decision_id=binding_decision_id,
            last_binding_event_id=binding_event_id, current_status=status,
            control_budget_remaining=max(
                0.0, self.config.maximum_combined_control_cost
                - self.total_control_cost
            ),
            updated_at_sequence=sequence_index,
        )
        self._states[obligation_id] = updated
        return updated

    def finish_dispatch(self, blocked: bool, primary_id: str | None) -> None:
        # Pre-query advice is not a dispatch. A real unblocked dispatch
        # ends a consecutive run, including for any secondary obligation.
        for key, state in tuple(self._states.items()):
            if state.consecutive_block_count and (not blocked or key != primary_id):
                self._states[key] = replace(state, consecutive_block_count=0)

    def record_reconsideration(self) -> None:
        if self.total_reconsiderations >= self.config.maximum_reconsiderations:
            raise RuntimeError("reconsideration budget exhausted")
        self.total_reconsiderations += 1

    def observe_after_binding(
        self, obligation_id: str, *, progress: bool | None,
        failure: bool | None, sequence_index: int,
    ) -> TaskLocalBindingState:
        state = self._states[obligation_id]
        updated = replace(
            state,
            progress_after_binding_count=state.progress_after_binding_count + int(progress is True),
            failure_after_binding_count=state.failure_after_binding_count + int(failure is True),
            consecutive_block_count=0 if progress is True else state.consecutive_block_count,
            updated_at_sequence=sequence_index,
        )
        self._states[obligation_id] = updated
        return updated
