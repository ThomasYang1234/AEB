"""Fail-closed grounding checks for attribution inputs."""

from __future__ import annotations

from typing import Iterable, Mapping

from aeb.binder.binding_events import BindingEvent
from aeb.core.evolving_store import StoreReadView
from aeb.core.schemas import stable_hash
from .attribution_schemas import BindingOutcomeAttribution, BindingOutcomeWindow


FORBIDDEN_LEAKAGE = ("H1", "H4", "H5", "canonical_seed", "reasoningbank")


def verify_window(
    window: BindingOutcomeWindow, events: Iterable[BindingEvent],
    view: StoreReadView,
) -> tuple[bool, tuple[str, ...]]:
    problems = []
    by_id = {x.binding_event_id: x for x in events}
    if stable_hash(list(window.local_window_event_ids)) != window.event_window_hash:
        problems.append("event_window_hash_mismatch")
    if window.input_snapshot_id != view.snapshot_id:
        problems.append("Store_snapshot_mismatch")
    experience = view.get_experience(
        window.experience_id, window.experience_version
    )
    if experience is None:
        problems.append("unresolved_experience_version")
    linked = [by_id[x] for x in window.local_window_event_ids if x in by_id]
    if any(x.task_id != window.task_id for x in linked):
        problems.append("cross_task_event")
    considered = next((
        x for x in linked
        if x.event_type.value == "BINDING_CONSIDERED"
        and x.binding_decision_id == window.binding_decision_id
    ), None)
    if considered is None:
        problems.append("missing_binding_considered_event")
    elif considered.binding_action is not window.binding_action:
        problems.append("binding_action_mismatch")
    observed = next((
        x for x in linked
        if x.event_type.value == "POST_BINDING_OBSERVATION_LINKED"
        and x.binding_decision_id == window.binding_decision_id
    ), None)
    if observed is None:
        problems.append("missing_post_binding_observation_event")
    elif observed.observation_reference != window.immediate_observation_event_id:
        problems.append("immediate_observation_reference_mismatch")
    if not window.immediate_observation_event_id:
        problems.append("missing_immediate_observation")
    if any(token.lower() in str(window.to_dict()).lower()
           for token in FORBIDDEN_LEAKAGE):
        problems.append("hypothesis_or_foreign_memory_leakage")
    return not problems, tuple(problems)


def verify_attribution(
    attribution: BindingOutcomeAttribution,
    window: BindingOutcomeWindow,
) -> tuple[bool, tuple[str, ...]]:
    problems = []
    if attribution.outcome_window_id != window.outcome_window_id:
        problems.append("window_reference_mismatch")
    refs = set(attribution.grounding_references)
    if not set(window.local_window_event_ids) & refs:
        problems.append("grounding_references_missing")
    for claim in attribution.directly_observed_claims:
        if not claim.get("event_ids"):
            problems.append("unsupported_direct_claim")
        if any(word in str(claim).lower() for word in (
            "caused success", "prevented task failure", "official success inferred",
        )):
            problems.append("causal_overclaim")
    return not problems, tuple(sorted(set(problems)))
