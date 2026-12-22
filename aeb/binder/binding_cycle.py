"""Typed two-phase identity for one AEB environment-action decision cycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from aeb.core.schemas import BindingAction, canonical_json, stable_hash


BINDING_DECISION_CYCLE_SCHEMA_VERSION = "aeb.binding_decision_cycle.v1"
ADVICE_PACKET_SCHEMA_VERSION = "aeb.current_action_advice.v1"


class AdviceDeliveryStatus(str, Enum):
    NOT_REQUIRED = "NOT_REQUIRED"
    PREPARED = "ADVICE_PREPARED"
    DELIVERED = "ADVICE_DELIVERED"
    CONSUMED = "ADVICE_CONSUMED_BY_MODEL_CALL"
    DROPPED = "ADVICE_DROPPED_NOT_DELIVERED"


@dataclass(frozen=True)
class AdvicePacket:
    advice_packet_id: str
    decision_cycle_id: str
    task_id: str
    sequence_index: int
    store_snapshot_id: str
    experience_references: tuple[dict[str, Any], ...]
    guidance_items: tuple[str, ...]
    semantics: str = (
        "Experience-derived, non-binding guidance for this action cycle only. "
        "The acting model retains full proposal authority."
    )
    schema_version: str = ADVICE_PACKET_SCHEMA_VERSION

    @classmethod
    def build(
        cls, *, decision_cycle_id: str, task_id: str, sequence_index: int,
        store_snapshot_id: str,
        experience_references: tuple[Mapping[str, Any], ...],
        guidance_items: tuple[str, ...],
    ) -> "AdvicePacket":
        references = tuple(dict(item) for item in experience_references)
        guidance = tuple(
            dict.fromkeys(" ".join(str(item).split()) for item in guidance_items)
        )
        guidance = tuple(item for item in guidance if item)
        payload = {
            "decision_cycle_id": decision_cycle_id,
            "task_id": task_id,
            "sequence_index": sequence_index,
            "store_snapshot_id": store_snapshot_id,
            "experience_references": references,
            "guidance_items": guidance,
            "schema_version": ADVICE_PACKET_SCHEMA_VERSION,
        }
        return cls(
            advice_packet_id="advpkt_" + stable_hash(payload)[:24],
            decision_cycle_id=decision_cycle_id,
            task_id=task_id,
            sequence_index=sequence_index,
            store_snapshot_id=store_snapshot_id,
            experience_references=references,
            guidance_items=guidance,
        )

    def render(self) -> str:
        """Render a dedicated typed block, never general memory/history."""

        payload = {
            "schema_version": self.schema_version,
            "advice_packet_id": self.advice_packet_id,
            "decision_cycle_id": self.decision_cycle_id,
            "scope": "CURRENT_ACTION_ONLY",
            "binding_strength": "NON_BINDING",
            "semantics": self.semantics,
            "experience_references": list(self.experience_references),
            "guidance_items": list(self.guidance_items),
        }
        return "\n\n<AEB_ADVICE_PACKET>\n" + canonical_json(payload) + (
            "\n</AEB_ADVICE_PACKET>"
        )

    @property
    def content_hash(self) -> str:
        return stable_hash({
            "packet_id": self.advice_packet_id,
            "rendered": self.render(),
        })


@dataclass(frozen=True)
class AdviceDeliveryReceipt:
    status: AdviceDeliveryStatus
    decision_cycle_id: str
    advice_packet_id: str | None
    prompt_message_id: str | None = None
    prompt_payload_hash: str | None = None
    message_index: int | None = None
    reason: str | None = None


@dataclass
class BindingDecisionCycle:
    """Mutable task-local envelope; persistent Store content stays immutable."""

    decision_cycle_id: str
    task_id: str
    sequence_index: int
    store_snapshot_id: str
    pre_action_context: Any
    activation: dict[str, Any]
    pre_action_decisions: tuple[Any, ...]
    pre_action_state: BindingAction
    advice_packet: AdvicePacket | None
    lifecycle_transition_ids: tuple[str, ...] = ()
    binding_event_ids: list[str] = field(default_factory=list)
    delivery_receipt: AdviceDeliveryReceipt | None = None
    proposed_action: Any | None = None
    post_proposal_context: Any | None = None
    post_proposal_result: Any | None = None
    status: str = "PRE_ACTION_COMPLETE"
    schema_version: str = BINDING_DECISION_CYCLE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not all((
            self.decision_cycle_id, self.task_id, self.store_snapshot_id,
        )):
            raise ValueError("BindingDecisionCycle identity is incomplete")
        if self.sequence_index < 0:
            raise ValueError("BindingDecisionCycle sequence cannot be negative")
        if getattr(self.pre_action_context, "proposal_available", True):
            raise ValueError("pre-action phase received proposal-dependent context")

    def learning_summary(self) -> dict[str, Any]:
        receipt = self.delivery_receipt
        result = self.post_proposal_result
        return {
            "schema_version": self.schema_version,
            "decision_cycle_id": self.decision_cycle_id,
            "task_id": self.task_id,
            "sequence_index": self.sequence_index,
            "store_snapshot_id": self.store_snapshot_id,
            "retrieved_experience_ids": [
                item.experience_id
                for item in self.activation.get("retrieval_results", ())
            ],
            "activated_experience_ids": list(
                self.activation["activation_record"].activated_experience_ids
            ),
            "pre_action_state": self.pre_action_state.value,
            "advice_packet_id": (
                self.advice_packet.advice_packet_id
                if self.advice_packet else None
            ),
            "advice_delivery_status": (
                receipt.status.value if receipt else None
            ),
            "prompt_message_id": receipt.prompt_message_id if receipt else None,
            "post_proposal_state": (
                result.execution_result.binding_action_executed.value
                if result else None
            ),
            "original_proposal": (
                getattr(self.proposed_action, "text", None)
            ),
            "executed_action": (
                result.final_action.text if result else None
            ),
            "binding_event_ids": list(self.binding_event_ids),
            "status": self.status,
        }
