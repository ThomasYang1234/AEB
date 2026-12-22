"""Read-only integrity audits for binding decisions, plans, and events."""

from __future__ import annotations

from typing import Any, Iterable

from .binding_events import BindingEvent, BindingEventType


def audit_binding_chain(events: Iterable[BindingEvent]) -> dict[str, Any]:
    rows = tuple(events)
    ids = [item.binding_event_id for item in rows]
    decisions = sorted({item.decision_id for item in rows})
    problems: list[str] = []
    if len(ids) != len(set(ids)):
        problems.append("duplicate_binding_event_id")
    if [item.sequence_index for item in rows] != sorted(
        item.sequence_index for item in rows
    ):
        problems.append("event_ordering_regression")
    for decision_id in decisions:
        subset = [item for item in rows if item.decision_id == decision_id]
        types = {item.event_type for item in subset}
        if BindingEventType.FINAL_ACTION_SELECTED not in types:
            problems.append(f"{decision_id}:missing_final_action")
        if BindingEventType.ENVIRONMENT_ACTION_EXECUTED not in types:
            problems.append(f"{decision_id}:missing_environment_dispatch")
    causal_claims = [
        item.binding_event_id for item in rows
        if item.payload.get("causal_utility_claim") is True
    ]
    if causal_claims:
        problems.append("runtime_causal_utility_claim")
    return {
        "event_count": len(rows), "decision_count": len(decisions),
        "event_type_counts": {
            kind.value: sum(item.event_type is kind for item in rows)
            for kind in BindingEventType
        },
        "causal_utility_claim_event_ids": causal_claims,
        "problems": problems, "passed": not problems,
    }


def audit_store_identity(before: tuple[str, str], after: tuple[str, str]) -> dict[str, Any]:
    return {
        "snapshot_before": before[0], "hash_before": before[1],
        "snapshot_after": after[0], "hash_after": after[1],
        "persistent_store_unchanged": before == after,
    }
