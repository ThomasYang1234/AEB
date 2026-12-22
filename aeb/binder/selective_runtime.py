"""Non-intervening retrieval/applicability/activation orchestration."""

from __future__ import annotations

from dataclasses import replace

from aeb.core.evolving_store import StoreReadView
from aeb.core.schemas import stable_hash
from .activation import activate_for_decision
from .activation_registry import RuntimeActivationRegistry
from .activation_schemas import ActivationConfig
from .applicability import assess_applicability
from .retrieval import RetrievalEngine
from .retrieval_audit import SelectiveActivationAudit
from .retrieval_schemas import RetrievalConfig
from .runtime_context import BindingRuntimeContext


class SelectiveActivationRuntime:
    """Produces signals for Interaction 6 while preserving prompt/action bytes."""

    def __init__(
        self, view: StoreReadView, task_id: str, *,
        retrieval_config: RetrievalConfig | None = None,
        activation_config: ActivationConfig | None = None,
        supported_observables=(), audit: SelectiveActivationAudit | None = None,
    ):
        self.view = view
        self.task_id = task_id
        self.retrieval_config = retrieval_config or RetrievalConfig()
        self.activation_config = activation_config or ActivationConfig()
        self.supported_observables = tuple(supported_observables)
        self.retriever = RetrievalEngine()
        self.registry = RuntimeActivationRegistry(
            task_id,
            obligation_expiry_steps=self.activation_config.obligation_expiry_steps,
        )
        self.audit = audit or SelectiveActivationAudit()

    def process(
        self, context: BindingRuntimeContext, *,
        system_prompt: bytes = b"", agent_prompt: bytes = b"",
        proposed_action: bytes | None = None,
        include_action_features: bool = True,
    ):
        before = (system_prompt, agent_prompt, proposed_action)
        results, retrieval_audit = self.retriever.retrieve(
            self.view, context, self.retrieval_config
        )
        self.audit.append("EXPERIENCE_RETRIEVAL", retrieval_audit.to_dict())
        assessments = tuple(
            assess_applicability(
                self.view.get_experience(item.experience_id), item, context,
                supported_observables=self.supported_observables,
                include_action_features=include_action_features,
            )
            for item in results
        )
        for item in assessments:
            self.audit.append("EXPERIENCE_APPLICABILITY", item.to_dict())
        activation, instances = activate_for_decision(
            results, assessments, context, self.activation_config,
            store_read_view=self.view,
            existing_instances=self.registry.existing(),
        )
        activation, signals = self.registry.apply(
            activation, instances, assessments, context
        )
        self.audit.append("EXPERIENCE_ACTIVATION", activation.to_dict())
        after = (system_prompt, agent_prompt, proposed_action)
        if before != after:
            raise RuntimeError("selective activation violated non-interference")
        return {
            "retrieval_results": results, "retrieval_audit": retrieval_audit,
            "assessments": assessments, "activation_record": activation,
            "obligation_instances": instances, "signals": signals,
            "system_prompt": system_prompt, "agent_prompt": agent_prompt,
            "proposed_action": proposed_action, "intervention": None,
        }

    def complete_with_proposal(
        self, pre_action_activation, context: BindingRuntimeContext, *,
        proposed_action: bytes,
    ):
        """Complete one activation lineage with real proposal-only features.

        Retrieval is never rerun. The provisional pre-action activation record
        is replaced by its proposal-complete form under the same activation ID,
        so accounting observes one retrieval and one activation per cycle.
        """

        if not context.proposal_available:
            raise ValueError("post-proposal completion requires a real proposal")
        pre_record = pre_action_activation["activation_record"]
        if pre_record.decision_id != context.decision_id:
            raise ValueError("activation completion crossed decision cycles")
        results = tuple(pre_action_activation["retrieval_results"])
        assessments = tuple(
            assess_applicability(
                self.view.get_experience(item.experience_id), item, context,
                supported_observables=self.supported_observables,
                include_action_features=True,
            )
            for item in results
        )
        for item in assessments:
            self.audit.append(
                "EXPERIENCE_POST_PROPOSAL_APPLICABILITY", item.to_dict()
            )
        completed, instances = activate_for_decision(
            results, assessments, context, self.activation_config,
            store_read_view=self.view,
            existing_instances=self.registry.existing(),
        )
        completed = replace(
            completed,
            activation_decision_id=pre_record.activation_decision_id,
        )
        raw = completed.to_dict()
        raw.pop("audit_hash")
        completed = replace(completed, audit_hash=stable_hash(raw))
        if (
            not self.registry.records
            or self.registry.records[-1].activation_decision_id
            != pre_record.activation_decision_id
        ):
            raise RuntimeError("pre-action activation lineage is unavailable")
        self.registry.records.pop()
        if self.registry.transitions:
            self.registry.transitions.pop()
        completed, signals = self.registry.apply(
            completed, instances, assessments, context
        )
        self.audit.append("EXPERIENCE_ACTIVATION_COMPLETED", completed.to_dict())
        return {
            **dict(pre_action_activation),
            "pre_action_assessments": tuple(
                pre_action_activation["assessments"]
            ),
            "assessments": assessments,
            "activation_record": completed,
            "obligation_instances": instances,
            "signals": signals,
            "proposed_action": proposed_action,
        }
