"""Corrected task-local Dynamic Experience Binder orchestration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
from typing import Any

from aeb.adapters.base import BenchmarkAdapter
from aeb.core.evolving_store import StoreReadView
from aeb.core.schemas import BindingAction, NormalizedAction
from .binding_cycle import (
    AdviceDeliveryReceipt, AdviceDeliveryStatus, AdvicePacket,
    BindingDecisionCycle,
)
from .activation_schemas import ActivationConfig
from .binding_arbitration import arbitrate_binding_decisions
from .binding_events import BindingEventLedger, BindingEventType
from .binding_executor import ReconsiderationAgent, execute_binding_plan
from .binding_schemas import (
    DynamicPolicyConfig, ExperienceBindingDecision, InterventionBudgetConfig,
)
from .binding_state import TaskLocalBindingStateRegistry
from .dynamic_policy import DeterministicDynamicPolicy
from .retrieval_schemas import RetrievalConfig
from .runtime_context import BindingRuntimeContext
from .selective_runtime import SelectiveActivationRuntime


class CorrectedAEBMode(str, Enum):
    AEB_DYNAMIC_BINDING = "aeb_dynamic_binding"


@dataclass(frozen=True)
class DynamicRuntimeResult:
    context: BindingRuntimeContext
    activation: dict[str, Any]
    experience_decisions: tuple[ExperienceBindingDecision, ...]
    global_plan: Any
    execution_result: Any
    proposed_action: NormalizedAction
    final_action: NormalizedAction
    binding_event_ids: tuple[str, ...]
    persistent_store_unchanged: bool


class DynamicBinderRuntime:
    """One-task Binder over an exact immutable M_(t-1) StoreReadView."""

    def __init__(
        self, view: StoreReadView, task_id: str, adapter: BenchmarkAdapter, *,
        mode: CorrectedAEBMode | str = CorrectedAEBMode.AEB_DYNAMIC_BINDING,
        retrieval_config: RetrievalConfig | None = None,
        activation_config: ActivationConfig | None = None,
        policy_config: DynamicPolicyConfig | None = None,
        budget_config: InterventionBudgetConfig | None = None,
        event_ledger: BindingEventLedger | None = None,
    ) -> None:
        self.view, self.task_id, self.adapter = view, task_id, adapter
        self.mode = CorrectedAEBMode(mode)
        self._snapshot_identity = (view.snapshot_id, view.snapshot_hash)
        self.activation_runtime = SelectiveActivationRuntime(
            view, task_id, retrieval_config=retrieval_config,
            activation_config=activation_config,
            supported_observables=adapter.list_supported_observable_keys(),
        )
        self.policy = DeterministicDynamicPolicy(policy_config)
        self.binding_states = TaskLocalBindingStateRegistry(task_id, budget_config)
        self.events = event_ledger or BindingEventLedger(task_id)
        self.cycles: dict[str, BindingDecisionCycle] = {}

    def _assert_context(
        self, context: BindingRuntimeContext, *, proposal_expected: bool,
    ) -> None:
        if context.task_id != self.task_id:
            raise RuntimeError("dynamic runtime cannot cross tasks")
        if context.proposal_available is not proposal_expected:
            phase = "post-proposal" if proposal_expected else "pre-action"
            raise RuntimeError(f"invalid proposal availability for {phase} phase")
        if (self.view.snapshot_id, self.view.snapshot_hash) != self._snapshot_identity:
            raise RuntimeError("persistent Store identity changed during task")

    def _emit_cycle_event(
        self, event_type: BindingEventType, context: BindingRuntimeContext, *,
        decision: ExperienceBindingDecision | None = None,
        binding_action: BindingAction | None = None,
        payload: dict[str, Any] | None = None,
    ) -> str:
        experience = (
            self.view.get_experience(decision.experience_id)
            if decision else None
        )
        event = self.events.emit(
            event_type=event_type,
            task_id=context.task_id,
            decision_id=context.decision_id,
            sequence_index=context.sequence_index,
            experience_id=decision.experience_id if decision else None,
            experience_version=(experience.experience_version if experience else None),
            obligation_instance_id=(
                decision.obligation_instance_id if decision else None
            ),
            binding_decision_id=(
                decision.binding_decision_id if decision else None
            ),
            global_binding_plan_id=None,
            proposed_action_id=context.proposed_action_id,
            revised_action_id=None,
            executed_action_id=None,
            binding_action=binding_action,
            state_before_reference=(
                context.immutable_event_references[-1]
                if context.immutable_event_references else None
            ),
            state_after_reference=None,
            observation_reference=None,
            utility_snapshot_hash=None,
            control_budget_before=max(
                0.0,
                self.binding_states.config.maximum_combined_control_cost
                - self.binding_states.total_control_cost,
            ),
            control_budget_after=max(
                0.0,
                self.binding_states.config.maximum_combined_control_cost
                - self.binding_states.total_control_cost,
            ),
            payload={
                "immutable_runtime_event_references": list(
                    context.immutable_event_references
                ),
                "decision_cycle_id": context.decision_id,
                **dict(payload or {}),
            },
            ambiguity_flags=tuple(context.ambiguity_flags),
        )
        return event.binding_event_id

    def _decision_inputs(self, activation):
        record = activation["activation_record"]
        assessments = {
            item.experience_id: item for item in activation["assessments"]
        }
        obligations = {
            item.experience_id: item
            for item in self.activation_runtime.registry.existing()
        }
        terminal_instance_ids = set(
            record.satisfied_obligation_instance_ids
            + record.no_longer_applicable_instance_ids
        )
        candidate_ids = list(record.activated_experience_ids)
        candidate_ids.extend(
            item.experience_id for item in obligations.values()
            if item.obligation_instance_id in terminal_instance_ids
            and item.experience_id not in candidate_ids
        )
        return candidate_ids, assessments, obligations

    def _phase_decisions(
        self, activation, context: BindingRuntimeContext, *,
        pre_action: bool,
        cycle: BindingDecisionCycle | None = None,
    ) -> tuple[tuple[ExperienceBindingDecision, ...], dict[str, Any]]:
        record = activation["activation_record"]
        candidate_ids, assessments, obligations = self._decision_inputs(activation)
        decisions: list[ExperienceBindingDecision] = []
        experiences: dict[str, Any] = {}
        pre_by_experience = {
            item.experience_id: item
            for item in (cycle.pre_action_decisions if cycle else ())
        }
        for experience_id in candidate_ids:
            if experience_id not in assessments:
                # An expired instance may be outside this retrieval.
                continue
            experience = self.view.get_experience(experience_id)
            assessment = assessments.get(experience_id)
            obligation = obligations.get(experience_id)
            if experience is None or assessment is None or obligation is None:
                raise RuntimeError("activation references do not resolve")
            state = self.binding_states.get_or_create(obligation)
            if state.current_status == "RELEASED":
                continue
            decision = self.policy.decide(
                experience, assessment, obligation, context, state,
                activation_decision_id=record.activation_decision_id,
                activated_experience_ids=record.activated_experience_ids,
                adapter_capabilities=tuple(sorted(self.adapter.capabilities)),
                budget_check=lambda binding_state, action: (
                    self.binding_states.permitted_by_budget(
                        binding_state, action,
                        decision_cycle_id=context.decision_id,
                    )
                ),
            )
            if pre_action:
                if decision.selected_binding_action is BindingAction.ENFORCE:
                    fallback = (
                        BindingAction.ADVISE
                        if BindingAction.ADVISE in decision.permitted_binding_actions
                        else BindingAction.NOOP
                    )
                    decision = replace(
                        decision,
                        selected_binding_action=fallback,
                        decision_reason=(
                            "pre_action_phase_defers_proposal_enforcement"
                        ),
                        required_execution_capability=(
                            "advice_delivery"
                            if fallback is BindingAction.ADVISE else None
                        ),
                        expected_control_cost=(
                            self.policy.config.advice_cost
                            if fallback is BindingAction.ADVISE else 0.0
                        ),
                    )
            else:
                previous = pre_by_experience.get(experience_id)
                if previous and previous.selected_binding_action in {
                    BindingAction.DOWNGRADE, BindingAction.RELEASE,
                }:
                    decision = replace(
                        decision,
                        selected_binding_action=BindingAction.NOOP,
                        decision_reason="pre_action_lifecycle_transition_controls_cycle",
                        required_execution_capability=None,
                        expected_control_cost=0.0,
                    )
                elif decision.selected_binding_action is BindingAction.ADVISE:
                    if (
                        previous is None
                        or previous.selected_binding_action is not BindingAction.ADVISE
                    ):
                        decision = replace(
                            decision,
                            selected_binding_action=BindingAction.NOOP,
                            decision_reason="post_proposal_advice_is_too_late",
                            required_execution_capability=None,
                            expected_control_cost=0.0,
                        )
                    else:
                        decision = replace(
                            decision,
                            decision_reason="same_cycle_advice_already_delivered",
                            expected_control_cost=0.0,
                        )
                elif (
                    decision.selected_binding_action is BindingAction.ENFORCE
                    and previous is not None
                    and previous.selected_binding_action is BindingAction.ADVISE
                ):
                    decision = replace(
                        decision,
                        decision_reason="same_cycle_advice_to_enforce_escalation",
                        expected_control_cost=max(
                            0.0,
                            self.policy.config.enforce_cost
                            - self.policy.config.advice_cost,
                        ),
                    )
            decisions.append(decision)
            experiences[experience_id] = experience
            self._emit_considered(
                decision, context,
                phase="PRE_ACTION" if pre_action else "POST_PROPOSAL",
            )
        return tuple(decisions), experiences

    def prepare_action_cycle(
        self, context: BindingRuntimeContext, *,
        system_prompt: bytes = b"", agent_prompt: bytes = b"",
    ) -> BindingDecisionCycle:
        """Retrieve, activate, and resolve advice/lifecycle before acting."""

        self._assert_context(context, proposal_expected=False)
        if context.decision_id in self.cycles:
            raise RuntimeError("duplicate BindingDecisionCycle")
        start_id = self._emit_cycle_event(
            BindingEventType.PRE_ACTION_PHASE_STARTED, context,
            payload={"proposal_features_present": False},
        )
        activation = self.activation_runtime.process(
            context,
            system_prompt=system_prompt,
            agent_prompt=agent_prompt,
            proposed_action=None,
            include_action_features=False,
        )
        decisions, experiences = self._phase_decisions(
            activation, context, pre_action=True
        )
        event_ids = [start_id]
        transition_ids: list[str] = []
        for decision in decisions:
            action = decision.selected_binding_action
            if action not in {BindingAction.DOWNGRADE, BindingAction.RELEASE}:
                continue
            event_type = (
                BindingEventType.BINDING_DOWNGRADED
                if action is BindingAction.DOWNGRADE
                else BindingEventType.BINDING_RELEASED
            )
            event_id = self._emit_cycle_event(
                event_type, context, decision=decision,
                binding_action=action,
                payload={
                    "phase": "PRE_ACTION",
                    "reason": decision.decision_reason,
                    "effective_before_current_prompt": True,
                },
            )
            self.binding_states.record(
                decision.obligation_instance_id,
                action,
                sequence_index=context.sequence_index,
                binding_decision_id=decision.binding_decision_id,
                binding_event_id=event_id,
                decision_cycle_id=context.decision_id,
            )
            transition_ids.append(decision.binding_decision_id)
            event_ids.append(event_id)
        advisers = tuple(sorted(
            (
                item for item in decisions
                if item.selected_binding_action is BindingAction.ADVISE
            ),
            key=lambda item: (-item.decision_confidence, item.experience_id),
        ))
        advice_packet = None
        if advisers:
            advice_packet = AdvicePacket.build(
                decision_cycle_id=context.decision_id,
                task_id=context.task_id,
                sequence_index=context.sequence_index,
                store_snapshot_id=context.store_snapshot_id,
                experience_references=tuple({
                    "experience_id": item.experience_id,
                    "experience_version": item.experience_version,
                    "binding_decision_id": item.binding_decision_id,
                    "source_task_ids": list(
                        experiences[item.experience_id].source_task_ids
                    ),
                } for item in advisers),
                guidance_items=tuple(
                    experiences[item.experience_id].advice_template
                    or experiences[item.experience_id].reusable_guidance
                    for item in advisers
                ),
            )
            event_ids.append(self._emit_cycle_event(
                BindingEventType.ADVICE_PREPARED,
                context,
                decision=advisers[0],
                binding_action=BindingAction.ADVISE,
                payload={
                    "advice_packet_id": advice_packet.advice_packet_id,
                    "advice_packet_hash": advice_packet.content_hash,
                    "experience_ids": [
                        item.experience_id for item in advisers
                    ],
                    "delivery_status": AdviceDeliveryStatus.PREPARED.value,
                },
            ))
        state = (
            BindingAction.ADVISE if advice_packet else
            BindingAction.DOWNGRADE if any(
                item.selected_binding_action is BindingAction.DOWNGRADE
                for item in decisions
            ) else
            BindingAction.RELEASE if any(
                item.selected_binding_action is BindingAction.RELEASE
                for item in decisions
            ) else BindingAction.NOOP
        )
        event_ids.append(self._emit_cycle_event(
            BindingEventType.PRE_ACTION_PHASE_COMPLETED,
            context,
            binding_action=state,
            payload={
                "pre_action_state": state.value,
                "retrieved_experience_ids": [
                    item.experience_id
                    for item in activation["retrieval_results"]
                ],
                "activated_experience_ids": list(
                    activation["activation_record"].activated_experience_ids
                ),
                "advice_packet_id": (
                    advice_packet.advice_packet_id if advice_packet else None
                ),
            },
        ))
        cycle = BindingDecisionCycle(
            decision_cycle_id=context.decision_id,
            task_id=context.task_id,
            sequence_index=context.sequence_index,
            store_snapshot_id=context.store_snapshot_id,
            pre_action_context=context,
            activation=activation,
            pre_action_decisions=decisions,
            pre_action_state=state,
            advice_packet=advice_packet,
            lifecycle_transition_ids=tuple(transition_ids),
            binding_event_ids=event_ids,
            delivery_receipt=(
                AdviceDeliveryReceipt(
                    status=AdviceDeliveryStatus.PREPARED,
                    decision_cycle_id=context.decision_id,
                    advice_packet_id=advice_packet.advice_packet_id,
                ) if advice_packet else
                AdviceDeliveryReceipt(
                    status=AdviceDeliveryStatus.NOT_REQUIRED,
                    decision_cycle_id=context.decision_id,
                    advice_packet_id=None,
                )
            ),
        )
        self.cycles[context.decision_id] = cycle
        return cycle

    def record_advice_delivery(
        self, decision_cycle_id: str, *, prompt_message_id: str,
        prompt_payload_hash: str, message_index: int,
    ) -> AdviceDeliveryReceipt:
        cycle = self.cycles[decision_cycle_id]
        if cycle.advice_packet is None:
            return cycle.delivery_receipt
        if cycle.delivery_receipt.status is not AdviceDeliveryStatus.PREPARED:
            raise RuntimeError("advice delivery boundary recorded more than once")
        receipt = AdviceDeliveryReceipt(
            status=AdviceDeliveryStatus.DELIVERED,
            decision_cycle_id=decision_cycle_id,
            advice_packet_id=cycle.advice_packet.advice_packet_id,
            prompt_message_id=prompt_message_id,
            prompt_payload_hash=prompt_payload_hash,
            message_index=message_index,
        )
        cycle.delivery_receipt = receipt
        advisers = [
            item for item in cycle.pre_action_decisions
            if item.selected_binding_action is BindingAction.ADVISE
        ]
        primary = advisers[0]
        event_id = self._emit_cycle_event(
            BindingEventType.ADVICE_DELIVERED,
            cycle.pre_action_context,
            decision=primary,
            binding_action=BindingAction.ADVISE,
            payload={
                "advice_packet_id": cycle.advice_packet.advice_packet_id,
                "prompt_message_id": prompt_message_id,
                "prompt_payload_hash": prompt_payload_hash,
                "message_index": message_index,
                "step_action_cycle_index": cycle.sequence_index,
                "experience_ids": [item.experience_id for item in advisers],
                "delivery_status": receipt.status.value,
            },
        )
        self.binding_states.record(
            primary.obligation_instance_id,
            BindingAction.ADVISE,
            sequence_index=cycle.sequence_index,
            binding_decision_id=primary.binding_decision_id,
            binding_event_id=event_id,
            decision_cycle_id=decision_cycle_id,
        )
        cycle.binding_event_ids.append(event_id)
        cycle.status = "ADVICE_DELIVERED"
        return receipt

    def record_advice_consumed(
        self, decision_cycle_id: str, *, model_call_identity: str,
    ) -> AdviceDeliveryReceipt:
        cycle = self.cycles[decision_cycle_id]
        if cycle.advice_packet is None:
            return cycle.delivery_receipt
        if cycle.delivery_receipt.status is not AdviceDeliveryStatus.DELIVERED:
            raise RuntimeError("advice was not delivered at the prompt boundary")
        receipt = replace(
            cycle.delivery_receipt,
            status=AdviceDeliveryStatus.CONSUMED,
        )
        cycle.delivery_receipt = receipt
        advisers = [
            item for item in cycle.pre_action_decisions
            if item.selected_binding_action is BindingAction.ADVISE
        ]
        event_id = self._emit_cycle_event(
            BindingEventType.ADVICE_CONSUMED_BY_MODEL_CALL,
            cycle.pre_action_context,
            decision=advisers[0],
            binding_action=BindingAction.ADVISE,
            payload={
                "advice_packet_id": cycle.advice_packet.advice_packet_id,
                "prompt_message_id": receipt.prompt_message_id,
                "model_call_identity": model_call_identity,
                "delivery_status": receipt.status.value,
            },
        )
        cycle.binding_event_ids.append(event_id)
        cycle.status = "ACTING_MODEL_CALLED"
        return receipt

    def drop_prepared_advice(
        self, decision_cycle_id: str, *, reason: str,
    ) -> AdviceDeliveryReceipt:
        cycle = self.cycles[decision_cycle_id]
        if cycle.advice_packet is None:
            return cycle.delivery_receipt
        if cycle.delivery_receipt.status is not AdviceDeliveryStatus.PREPARED:
            raise RuntimeError("delivered advice cannot be reclassified as dropped")
        receipt = AdviceDeliveryReceipt(
            status=AdviceDeliveryStatus.DROPPED,
            decision_cycle_id=decision_cycle_id,
            advice_packet_id=cycle.advice_packet.advice_packet_id,
            reason=reason,
        )
        cycle.delivery_receipt = receipt
        advisers = [
            item for item in cycle.pre_action_decisions
            if item.selected_binding_action is BindingAction.ADVISE
        ]
        event_id = self._emit_cycle_event(
            BindingEventType.ADVICE_DROPPED_NOT_DELIVERED,
            cycle.pre_action_context,
            decision=advisers[0],
            binding_action=BindingAction.ADVISE,
            payload={
                "advice_packet_id": cycle.advice_packet.advice_packet_id,
                "reason": reason,
                "delivery_status": receipt.status.value,
            },
        )
        cycle.binding_event_ids.append(event_id)
        cycle.status = "ABORTED_BEFORE_MODEL_CALL"
        return receipt

    def abort_action_cycle(
        self, decision_cycle_id: str, *, reason: str,
    ) -> None:
        cycle = self.cycles[decision_cycle_id]
        if cycle.status == "PRE_ACTION_COMPLETE" and cycle.advice_packet:
            self.drop_prepared_advice(decision_cycle_id, reason=reason)
        event_id = self._emit_cycle_event(
            BindingEventType.DECISION_CYCLE_ABORTED,
            cycle.pre_action_context,
            binding_action=cycle.pre_action_state,
            payload={"reason": reason, "environment_action_executed": False},
        )
        cycle.binding_event_ids.append(event_id)
        cycle.status = "ABORTED"

    def complete_action_cycle(
        self, decision_cycle_id: str, context: BindingRuntimeContext,
        proposed_action: NormalizedAction,
    ) -> DynamicRuntimeResult:
        """Complete proposal-risk evaluation and execution in the same cycle."""

        self._assert_context(context, proposal_expected=True)
        cycle = self.cycles[decision_cycle_id]
        if context.decision_id != cycle.decision_cycle_id:
            raise RuntimeError("post-proposal phase crossed decision cycles")
        if cycle.status in {"ABORTED", "POST_PROPOSAL_COMPLETE"}:
            raise RuntimeError("BindingDecisionCycle is not completable")
        if (
            cycle.advice_packet is not None
            and cycle.delivery_receipt.status
            is not AdviceDeliveryStatus.CONSUMED
        ):
            raise RuntimeError("prepared advice did not reach the acting model")
        start_id = self._emit_cycle_event(
            BindingEventType.POST_PROPOSAL_PHASE_STARTED,
            context,
            binding_action=cycle.pre_action_state,
            payload={
                "original_proposal": proposed_action.text,
                "pre_action_state": cycle.pre_action_state.value,
            },
        )
        cycle.binding_event_ids.append(start_id)
        activation = self.activation_runtime.complete_with_proposal(
            cycle.activation,
            context,
            proposed_action=proposed_action.text.encode(),
        )
        decisions, experiences = self._phase_decisions(
            activation, context, pre_action=False, cycle=cycle
        )
        record = activation["activation_record"]
        plan = arbitrate_binding_decisions(
            decisions,
            experiences,
            proposed_action,
            task_id=context.task_id,
            decision_id=context.decision_id,
            snapshot_id=context.store_snapshot_id,
            conflict_groups=record.conflict_groups,
            remaining_control_budget=max(
                0.0,
                self.binding_states.config.maximum_combined_control_cost
                - self.binding_states.total_control_cost,
            ),
            proposed_action_id=context.proposed_action_id,
            policy_version=self.policy.config.policy_version,
        )
        if plan.conflict_resolution.get("conflict_detected"):
            self._emit_plan_event(
                BindingEventType.BINDING_CONFLICT_DETECTED,
                plan,
                context,
                {"conflict_resolution": plan.conflict_resolution},
            )
            self._emit_plan_event(
                BindingEventType.BINDING_CONFLICT_RESOLVED,
                plan,
                context,
                {"resolution": plan.conflict_resolution.get("resolution")},
            )
        receipt = asdict(cycle.delivery_receipt)
        receipt["status"] = cycle.delivery_receipt.status.value
        execution, final_action = execute_binding_plan(
            plan,
            proposed_action,
            {item.binding_decision_id: item for item in decisions},
            experiences,
            context,
            self.adapter,
            self.binding_states,
            self.events,
            advice_delivery_receipt=receipt,
        )
        unchanged = (
            self.view.snapshot_id, self.view.snapshot_hash
        ) == self._snapshot_identity
        if not unchanged:
            raise RuntimeError("persistent Store mutation detected")
        result = DynamicRuntimeResult(
            context=context,
            activation=activation,
            experience_decisions=decisions,
            global_plan=plan,
            execution_result=execution,
            proposed_action=proposed_action,
            final_action=final_action,
            binding_event_ids=(),
            persistent_store_unchanged=True,
        )
        cycle.proposed_action = proposed_action
        cycle.post_proposal_context = context
        cycle.post_proposal_result = result
        cycle.binding_event_ids.extend(execution.created_event_ids)
        complete_id = self._emit_cycle_event(
            BindingEventType.POST_PROPOSAL_PHASE_COMPLETED,
            context,
            binding_action=execution.binding_action_executed,
            payload={
                "pre_action_state": cycle.pre_action_state.value,
                "post_proposal_state": execution.binding_action_executed.value,
                "original_proposal": proposed_action.text,
                "executed_action": final_action.text,
                "same_cycle_escalation": (
                    cycle.pre_action_state is BindingAction.ADVISE
                    and execution.binding_action_executed
                    is BindingAction.ENFORCE
                ),
            },
        )
        cycle.binding_event_ids.append(complete_id)
        cycle.status = "POST_PROPOSAL_COMPLETE"
        result = replace(
            result,
            binding_event_ids=tuple(cycle.binding_event_ids),
        )
        cycle.post_proposal_result = result
        return result

    def process_decision(
        self, context: BindingRuntimeContext, proposed_action: NormalizedAction, *,
        system_prompt: bytes = b"", agent_prompt: bytes = b"",
        reconsideration_agent: ReconsiderationAgent | None = None,
    ) -> DynamicRuntimeResult:
        self._assert_context(context, proposal_expected=True)
        if context.task_id != self.task_id:
            raise RuntimeError("dynamic runtime cannot cross tasks")
        if (self.view.snapshot_id, self.view.snapshot_hash) != self._snapshot_identity:
            raise RuntimeError("persistent Store identity changed during task")
        raw_bytes = proposed_action.text.encode()
        activation = self.activation_runtime.process(
            context, system_prompt=system_prompt, agent_prompt=agent_prompt,
            proposed_action=raw_bytes,
        )
        record = activation["activation_record"]
        assessments = {item.experience_id: item for item in activation["assessments"]}
        obligations = {
            item.experience_id: item
            for item in self.activation_runtime.registry.existing()
        }
        terminal_instance_ids = set(
            record.satisfied_obligation_instance_ids
            + record.no_longer_applicable_instance_ids
        )
        candidate_ids = list(record.activated_experience_ids)
        candidate_ids.extend(
            item.experience_id for item in obligations.values()
            if item.obligation_instance_id in terminal_instance_ids
            and item.experience_id not in candidate_ids
        )

        decisions: list[ExperienceBindingDecision] = []
        experiences = {}
        for experience_id in candidate_ids:
            if experience_id not in assessments:
                # An expired instance may be outside this retrieval.
                continue
            experience = self.view.get_experience(experience_id)
            assessment = assessments.get(experience_id)
            obligation = obligations.get(experience_id)
            if experience is None or assessment is None or obligation is None:
                raise RuntimeError("activation references do not resolve")
            state = self.binding_states.get_or_create(obligation)
            if state.current_status == "RELEASED":
                continue
            decision = self.policy.decide(
                experience, assessment, obligation, context, state,
                activation_decision_id=record.activation_decision_id,
                activated_experience_ids=record.activated_experience_ids,
                adapter_capabilities=tuple(sorted(self.adapter.capabilities)),
                budget_check=self.binding_states.permitted_by_budget,
            )
            decisions.append(decision)
            experiences[experience_id] = experience
            self._emit_considered(decision, context)

        plan = arbitrate_binding_decisions(
            decisions, experiences, proposed_action,
            task_id=context.task_id, decision_id=context.decision_id,
            snapshot_id=context.store_snapshot_id,
            conflict_groups=record.conflict_groups,
            remaining_control_budget=max(
                0.0,
                self.binding_states.config.maximum_combined_control_cost
                - self.binding_states.total_control_cost,
            ),
            proposed_action_id=context.proposed_action_id,
            policy_version=self.policy.config.policy_version,
        )
        if plan.conflict_resolution.get("conflict_detected"):
            self._emit_plan_event(
                BindingEventType.BINDING_CONFLICT_DETECTED, plan, context,
                {"conflict_resolution": plan.conflict_resolution},
            )
            self._emit_plan_event(
                BindingEventType.BINDING_CONFLICT_RESOLVED, plan, context,
                {"resolution": plan.conflict_resolution.get("resolution")},
            )
        result, final_action = execute_binding_plan(
            plan, proposed_action,
            {item.binding_decision_id: item for item in decisions},
            experiences, context, self.adapter, self.binding_states, self.events,
            reconsideration_agent=reconsideration_agent,
        )
        if proposed_action.text.encode() != raw_bytes:
            raise RuntimeError("proposed action mutated in Binder")
        unchanged = (
            self.view.snapshot_id, self.view.snapshot_hash
        ) == self._snapshot_identity
        if not unchanged:
            raise RuntimeError("persistent Store mutation detected")
        return DynamicRuntimeResult(
            context=context, activation=activation,
            experience_decisions=tuple(decisions), global_plan=plan,
            execution_result=result, proposed_action=proposed_action,
            final_action=final_action,
            binding_event_ids=result.created_event_ids,
            persistent_store_unchanged=True,
        )

    def link_observation(
        self, result: DynamicRuntimeResult, *,
        observation_reference: str, state_after_reference: str,
        progress: bool | None, failure: bool | None,
        sequence_index: int,
    ) -> str:
        if not observation_reference or not state_after_reference:
            raise RuntimeError("post-binding observation linkage incomplete")
        event = self.events.emit(
            event_type=BindingEventType.POST_BINDING_OBSERVATION_LINKED,
            task_id=self.task_id, decision_id=result.context.decision_id,
            sequence_index=sequence_index,
            experience_id=result.global_plan.primary_experience_id,
            experience_version=(
                self.view.get_experience(
                    result.global_plan.primary_experience_id
                ).experience_version
                if result.global_plan.primary_experience_id else None
            ),
            obligation_instance_id=(
                next((
                    item.obligation_instance_id
                    for item in result.experience_decisions
                    if item.experience_id == result.global_plan.primary_experience_id
                ), None)
            ),
            binding_decision_id=(
                next((
                    item.binding_decision_id
                    for item in result.experience_decisions
                    if item.experience_id == result.global_plan.primary_experience_id
                ), None)
            ),
            global_binding_plan_id=result.global_plan.global_binding_plan_id,
            proposed_action_id=result.global_plan.proposed_action_id,
            revised_action_id=None,
            executed_action_id=result.execution_result.environment_action_id,
            binding_action=result.execution_result.binding_action_executed,
            state_before_reference=result.context.immutable_event_references[-1],
            state_after_reference=state_after_reference,
            observation_reference=observation_reference,
            utility_snapshot_hash=None,
            control_budget_before=max(
                0.0, self.binding_states.config.maximum_combined_control_cost
                - self.binding_states.total_control_cost
            ),
            control_budget_after=max(
                0.0, self.binding_states.config.maximum_combined_control_cost
                - self.binding_states.total_control_cost
            ),
            payload={
                "immutable_runtime_event_references": (
                    list(result.context.immutable_event_references)
                    + [observation_reference]
                ),
                "decision_cycle_id": result.context.decision_id,
                "progress": progress, "failure": failure,
                "causal_utility_claim": False,
            },
            ambiguity_flags=tuple(result.context.ambiguity_flags),
        )
        self.binding_states.finish_dispatch(result.execution_result.enforcement_blocked_original,
                                            event.obligation_instance_id)
        for decision in result.experience_decisions:
            if decision.obligation_instance_id in {
                state.obligation_instance_id for state in self.binding_states.all()
            }:
                self.binding_states.observe_after_binding(
                    decision.obligation_instance_id, progress=progress,
                    failure=failure, sequence_index=sequence_index,
                )
        return event.binding_event_id

    def _emit_considered(self, decision, context, *, phase="ATOMIC"):
        self.events.emit(
            event_type=BindingEventType.BINDING_CONSIDERED,
            task_id=context.task_id, decision_id=context.decision_id,
            sequence_index=context.sequence_index,
            experience_id=decision.experience_id,
            experience_version=decision.experience_version,
            obligation_instance_id=decision.obligation_instance_id,
            binding_decision_id=decision.binding_decision_id,
            global_binding_plan_id=None,
            proposed_action_id=context.proposed_action_id,
            revised_action_id=None, executed_action_id=None,
            binding_action=decision.selected_binding_action,
            state_before_reference=(
                context.immutable_event_references[-1]
                if context.immutable_event_references else None
            ),
            state_after_reference=None, observation_reference=None,
            utility_snapshot_hash=None,
            control_budget_before=decision.expected_control_cost,
            control_budget_after=decision.expected_control_cost,
            payload={
                "immutable_runtime_event_references": list(
                    context.immutable_event_references
                ),
                "decision_cycle_id": context.decision_id,
                "binding_phase": phase,
                "decision_reason": decision.decision_reason,
                "applicability_confidence": decision.applicability_confidence,
                "violation_result": decision.violation_result,
                "violation_imminence": decision.violation_imminence,
                "satisfaction_result": decision.satisfaction_result,
                "contradiction_flags": list(decision.contradiction_flags),
                "causal_utility_claim": False,
            },
            ambiguity_flags=decision.ambiguity_flags,
        )

    def _emit_plan_event(self, event_type, plan, context, payload):
        self.events.emit(
            event_type=event_type, task_id=context.task_id,
            decision_id=context.decision_id,
            sequence_index=context.sequence_index,
            experience_id=plan.primary_experience_id,
            experience_version=None, obligation_instance_id=None,
            binding_decision_id=None,
            global_binding_plan_id=plan.global_binding_plan_id,
            proposed_action_id=plan.proposed_action_id,
            revised_action_id=None, executed_action_id=None,
            binding_action=plan.primary_binding_action,
            state_before_reference=(
                context.immutable_event_references[-1]
                if context.immutable_event_references else None
            ),
            state_after_reference=None, observation_reference=None,
            utility_snapshot_hash=None,
            control_budget_before=0.0, control_budget_after=0.0,
            payload={
                "immutable_runtime_event_references": list(
                    context.immutable_event_references
                ),
                "decision_cycle_id": context.decision_id,
                **payload,
            },
            ambiguity_flags=tuple(context.ambiguity_flags),
        )
