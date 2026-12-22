"""SWE-Bench execution packaging for the authoritative Full AEB cycle.

WebArena's authoritative Full AEB runtime prepares one ``AdvicePacket`` before
the acting model samples, reserves the rendered advice block inside the
*current* ordinary action prompt, and only then re-fits the lower-priority base
context (see ``WebArena/agents/legacy/agent.py::_fit_current_action_prompt``).
The post-proposal half of the same cycle then enforces, downgrades, or releases
the binding.

MiniSWE has no prompt-construction call site with a token fitter; its base
context is compacted by ``aeb.runtime.context_guard.ModelInputContextGuard``
immediately before the provider request.  This module reproduces the same
semantics with the minimum benchmark-specific adaptation:

* the advice block is rendered by the frozen ``AdvicePacket`` contract and
  typed into the current ordinary agent prompt (never a memory section);
* its cost is reserved before the base context is allowed to be compacted, and
  the exact rendered block must still be present in the packaged payload;
* the base context stays the shrinkable, lower-priority payload, because the
  context guard protects the newest messages that carry the advice;
* identical accounting fields are emitted so the WebArena and SWE packaging
  receipts can be compared field by field.

Nothing here decides control.  It only packages an already-decided advice
packet; ``aeb.binder`` remains the sole owner of binding semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

from aeb.core.schemas import stable_hash


PACKAGING_VERSION = "aeb.swebench_execution_packaging.v1"
WEBARENA_PACKAGING_POLICY = "reserve_advice_then_refit_lower_priority_base_context"
ADVICE_MESSAGE_ROLE = "user"


class ExecutionPackagingError(RuntimeError):
    """The current-cycle advice packet could not be packaged fail-closed."""

    def __init__(self, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = dict(details)


@dataclass(frozen=True)
class PackagingReceipt:
    """Comparable receipt for one packaged current-action prompt."""

    schema_version: str
    decision_cycle_id: str | None
    advice_packet_id: str | None
    advice_block_sha256: str | None
    advice_delivered: bool
    delivery_status: str
    advice_tokens: int
    base_tokens_before: int
    packaged_tokens: int
    reserved_advice_tokens: int
    safe_input_budget: int
    prompt_message_index: int | None
    prompt_payload_hash: str | None
    packaging_policy: str = WEBARENA_PACKAGING_POLICY
    additional_model_calls: int = 0
    general_memory_history: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _estimator_default(messages: Sequence[Mapping[str, Any]]) -> int:
    from aeb.runtime.context_guard import conservative_token_estimate

    return conservative_token_estimate(messages)


def _payload_hash(messages: Sequence[Mapping[str, Any]]) -> str:
    return stable_hash([
        {
            "role": str(dict(message).get("role") or ""),
            "content": str(dict(message).get("content") or ""),
        }
        for message in messages
    ])


def _contains_exact(value: Any, rendered: str) -> bool:
    if isinstance(value, str):
        return rendered in value
    if isinstance(value, Mapping):
        return any(_contains_exact(item, rendered) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_exact(item, rendered) for item in value)
    return False


def package_current_action_messages(
    messages: Sequence[Mapping[str, Any]],
    advice_packet: Any | None,
    *,
    decision_cycle_id: str | None = None,
    safe_input_budget: int | None = None,
    fixed_overhead_reservation_tokens: int = 20_000,
    estimator: Callable[[Sequence[Mapping[str, Any]]], int] | None = None,
) -> tuple[list[dict[str, Any]], PackagingReceipt]:
    """Return the current-action prompt with the advice packet reserved.

    ``messages`` is the ordinary MiniSWE conversation.  When an advice packet
    is present the rendered block is typed into the current ordinary prompt
    (the newest user message, or a new user message when the newest message is
    an assistant/action turn).  The caller performs the provider call and must
    then record consumption through the live hook.
    """

    payload = [dict(message) for message in messages]
    estimate = estimator or _estimator_default
    base_tokens = estimate(payload)
    if advice_packet is None:
        return payload, PackagingReceipt(
            schema_version=PACKAGING_VERSION,
            decision_cycle_id=decision_cycle_id,
            advice_packet_id=None,
            advice_block_sha256=None,
            advice_delivered=False,
            delivery_status="NOT_REQUIRED",
            advice_tokens=0,
            base_tokens_before=base_tokens,
            packaged_tokens=base_tokens,
            reserved_advice_tokens=0,
            safe_input_budget=int(safe_input_budget or 0),
            prompt_message_index=None,
            prompt_payload_hash=None,
        )

    rendered = advice_packet.render()
    advice_tokens = estimate([
        {"role": ADVICE_MESSAGE_ROLE, "content": rendered},
    ])
    budget = int(safe_input_budget or 0)
    if budget and advice_tokens + int(fixed_overhead_reservation_tokens) > budget:
        raise ExecutionPackagingError(
            "advice_packet_exceeds_reserved_prompt_budget",
            advice_tokens=advice_tokens,
            fixed_overhead_reservation_tokens=int(
                fixed_overhead_reservation_tokens
            ),
            safe_input_budget=budget,
        )

    message_index = len(payload) - 1
    if message_index < 0 or str(payload[-1].get("role")) != ADVICE_MESSAGE_ROLE:
        payload.append({"role": ADVICE_MESSAGE_ROLE, "content": rendered})
        message_index = len(payload) - 1
    else:
        payload[message_index] = {
            **payload[message_index],
            "content": str(payload[message_index].get("content") or "") + rendered,
        }

    if not _contains_exact(payload, rendered):
        raise ExecutionPackagingError(
            "advice_packet_missing_from_packaged_current_action_prompt",
            advice_packet_id=advice_packet.advice_packet_id,
        )
    packaged_tokens = estimate(payload)
    return payload, PackagingReceipt(
        schema_version=PACKAGING_VERSION,
        decision_cycle_id=decision_cycle_id or advice_packet.decision_cycle_id,
        advice_packet_id=advice_packet.advice_packet_id,
        advice_block_sha256=stable_hash(rendered),
        advice_delivered=True,
        delivery_status="PREPARED_FOR_PROMPT_BOUNDARY",
        advice_tokens=advice_tokens,
        base_tokens_before=base_tokens,
        packaged_tokens=packaged_tokens,
        reserved_advice_tokens=advice_tokens,
        safe_input_budget=budget,
        prompt_message_index=message_index,
        prompt_payload_hash=_payload_hash(payload),
    )


@dataclass(frozen=True)
class PreparedSWECycle:
    """Agent-side handle joining the pre-action and post-proposal halves."""

    decision_cycle_id: str
    sequence_index: int
    advice_packet_id: str | None
    pre_action_state: str
    receipt: PackagingReceipt | None = None

    def with_receipt(self, receipt: PackagingReceipt) -> "PreparedSWECycle":
        return replace(self, receipt=receipt)


@dataclass
class PackagingCounters:
    """Physical packaging accounting, deliberately separate from Steps."""

    cycle_prepare_count: int = 0
    advice_prepared_count: int = 0
    prompt_boundary_count: int = 0
    advice_delivered_count: int = 0
    advice_not_required_count: int = 0
    packaging_refused_count: int = 0
    packaging_refusal_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "packaging_refusal_reasons": list(self.packaging_refusal_reasons),
        }
