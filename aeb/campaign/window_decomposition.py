"""Deterministic bounded decomposition of oversized learner episode windows.

The authoritative learner already bounds *text* per evidence field through the
tier projection in :mod:`aeb.campaign.learner_episode_view`.  What the
WebArena-scale lineage never needed is a bound on *cardinality*: a recurrence
grouping window may legally contain every occurrence of a repeated action, and
at the SWE-Bench 250-step ceiling such a window can exceed the provider-safe
per-request input bound even after every field has been projected.

This module adds that missing SWE-scale behaviour without weakening any guard:

* a window that already fits is returned unchanged;
* a window that does not fit is decomposed, in immutable occurrence order, into
  deterministic bounded sub-windows that each satisfy the provider-safe bound;
* the original logical episode identity and every immutable event identity are
  retained (as provenance and as real referenced events, exactly once);
* shared context is assigned by an explicit, auditable rule;
* a single occurrence that cannot fit on its own still fails closed.

No provider call, no Docker, no network access happens here.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

from aeb.core.schemas import stable_hash
from aeb.learner.episode_segmentation import EpisodeWindow
from aeb.semantic.compact_capsule_output import (
    MAX_WEBARENA_EVENT_SET_DOMAIN,
)


DECOMPOSITION_SCHEMA_VERSION = "aeb.learner_window_decomposition.v1"
SUB_WINDOW_ID_TEMPLATE = "{parent}#dec{sub_index:03d}of{count:03d}"


class OversizedWindowNotDecomposable(RuntimeError):
    """A single immutable occurrence cannot fit inside the provider bound."""


def resolve_owned_event_domain_bound(
    provider_wire_bound: int = MAX_WEBARENA_EVENT_SET_DOMAIN,
) -> int:
    """The provider-wire owned-event domain bound already in force.

    ``request_local_reference_domains`` refuses a request whose owned event
    domain is empty, non-unique, or larger than this bound.  It is derived by
    the frozen semantic wire contract from the declared runtime step ceiling
    and the normalized events-per-step factor; it is therefore not a new
    threshold, but it *is* a WebArena-scale bound that SWE-scale recurrence
    windows can exceed, so the decomposition must respect it too.
    """

    return int(provider_wire_bound)


def bounded_window_tokens(
    window: Mapping[str, Any],
    event_catalog: Mapping[str, Mapping[str, Any]] | None,
    already_counted: Iterable[str] = (),
) -> tuple[int, set[str]]:
    """Exact per-window preflight estimate used by the authoritative batching.

    ``bounded_tokens = len(json(window)) // 4 + sum(len(json(event)) // 4)`` over
    the referenced events not already sent in the current batch.  The formula is
    shared verbatim with ``_window_batches`` so the decomposition can never
    drift from the guard it protects.
    """

    referenced = set(window.get("event_ids", ()))
    referenced.update(window.get("prior_context_event_ids", ()))
    referenced.update(window.get("subsequent_context_event_ids", ()))
    new_ids = referenced - set(already_counted)
    event_tokens = 0
    if event_catalog is not None:
        event_tokens = sum(
            max(1, len(json.dumps(event_catalog[event_id], default=str)) // 4)
            for event_id in new_ids
        )
    tokens = max(1, len(json.dumps(window, default=str)) // 4) + event_tokens
    return tokens, referenced


def _ordered_unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values))


def _filtered(values: Iterable[str], allowed: set[str]) -> list[str]:
    return [str(value) for value in values if str(value) in allowed]


def _partition_units(
    view: Any, window: Mapping[str, Any],
) -> tuple[list[list[str]], str]:
    """Narrowest-first atomic units, in deterministic authoritative order.

    Order of preference (the first level that yields more than one unit wins):

    1. ``occurrence groups`` — the recurrence identities the segmenter recorded;
    2. ``binding-cycle groups`` — owned events grouped by their decision cycle,
       which is the narrowest *semantic* unit for non-recurrence windows;
    3. ``owned-event groups`` — one unit per owned event, which lets the
       deterministic packer form contiguous groups of any size, so a window is
       only ever declared unsplittable when a single immutable event plus its
       required context cannot fit on its own.

    Every level preserves immutable event identity and ordering; the caller
    records which level was used in the decomposition receipt.
    """

    groups = [
        _ordered_unique(group)
        for group in (window.get("occurrence_event_ids") or ())
    ]
    groups = [group for group in groups if group]
    if len(groups) > 1:
        return groups, "OCCURRENCE_GROUPS"

    cycle_order: list[str] = []
    cycle_groups: dict[str, list[str]] = {}
    for event_id in window.get("event_ids", ()):
        event_id = str(event_id)
        decision_id = view.get_event(event_id).decision_id
        key = str(decision_id) if decision_id is not None else "__no_decision_cycle__"
        if key not in cycle_groups:
            cycle_groups[key] = []
            cycle_order.append(key)
        cycle_groups[key].append(event_id)
    if len([key for key in cycle_order if key != "__no_decision_cycle__"]) > 1:
        return [cycle_groups[key] for key in cycle_order], "BINDING_CYCLE_GROUPS"

    return [
        [str(event_id)] for event_id in window.get("event_ids", ())
    ], "OWNED_EVENT_GROUPS"


def _decision_ids(view: Any, event_ids: Iterable[str]) -> set[str]:
    found = set()
    for event_id in event_ids:
        decision_id = view.get_event(event_id).decision_id
        if decision_id is not None:
            found.add(str(decision_id))
    return found


def linkage_reserve_tokens(window: Mapping[str, Any], view: Any) -> int:
    """Deterministic reserve for the immutable-linkage fields added post hoc.

    ``_attach_immutable_semantic_linkage`` adds one 64-character SHA-256 per
    referenced binding cycle plus the episode/event graph hashes.  The
    decomposition must reserve that exact, content-independent cost or the
    final provider window could drift above the bound it was planned against.
    """

    referenced = set(window.get("event_ids", ()))
    referenced.update(window.get("prior_context_event_ids", ()))
    referenced.update(window.get("subsequent_context_event_ids", ()))
    cycles = {
        str(view.get_event(event_id).decision_id)
        for event_id in referenced
        if view.get_event(event_id).decision_id is not None
    }
    declared = {str(item) for item in window.get("binding_cycle_ids", ())}
    return 34 * len(cycles | declared) + 64


def _child_payload(
    view: Any,
    parent: Mapping[str, Any],
    *,
    primary_ids: list[str],
    occurrence_groups: list[list[str]],
    prior_ids: list[str],
    subsequent_ids: list[str],
    representative_ids: list[str],
) -> dict[str, Any]:
    """Build one provider-bound child window payload from its parent."""

    allowed = set(primary_ids) | set(prior_ids) | set(subsequent_ids)
    child = {
        key: value for key, value in parent.items()
        if key not in {
            "window_id", "event_ids", "representative_event_ids",
            "occurrence_event_ids", "recurrence_count",
            "first_sequence_index", "last_sequence_index",
            "prior_context_event_ids", "subsequent_context_event_ids",
            "proposed_action_event_ids", "executed_action_event_ids",
            "immediate_observation_event_ids",
            "structured_environment_status", "truncation_flags",
            "binding_event_ids", "binding_events",
            "binding_cycle_ids", "binding_cycles",
            "episode_semantic_hash", "event_graph_hash",
            "binding_cycle_semantic_hashes",
        }
    }
    child.update({
        "window_id": None,  # filled once the child count is known
        "event_ids": list(primary_ids),
        "representative_event_ids": list(representative_ids),
        "occurrence_event_ids": [list(group) for group in occurrence_groups],
        "recurrence_count": len(occurrence_groups),
        "prior_context_event_ids": list(prior_ids),
        "subsequent_context_event_ids": list(subsequent_ids),
        "proposed_action_event_ids": _filtered(
            parent.get("proposed_action_event_ids", ()), allowed),
        "executed_action_event_ids": _filtered(
            parent.get("executed_action_event_ids", ()), allowed),
        "immediate_observation_event_ids": _filtered(
            parent.get("immediate_observation_event_ids", ()), allowed),
        "structured_environment_status": [
            dict(item) for item in (parent.get("structured_environment_status") or ())
            if str(item.get("observation_event_id")) in allowed
        ],
        "truncation_flags": [
            "payload_excerpt_truncated:%s" % event_id
            for event_id in _filtered(
                [str(item).rsplit(":", 1)[-1]
                 for item in parent.get("truncation_flags", ())],
                allowed,
            )
        ],
    })

    # ---- partition the delivered binding-cycle projection exactly once
    child_decisions = _decision_ids(
        view, [*primary_ids, *prior_ids, *subsequent_ids]
    )
    parent_cycle_ids = [str(item) for item in parent.get("binding_cycle_ids", ())]
    parent_cycles_by_id = {
        str(item.get("decision_cycle_id")): item
        for item in parent.get("binding_cycles", ())
    }
    if parent_cycle_ids or parent_cycles_by_id:
        keep = [
            cycle_id for cycle_id in parent_cycle_ids
            if cycle_id in child_decisions
        ]
        if not keep:
            keep = sorted(
                cycle_id for cycle_id in parent_cycles_by_id
                if cycle_id in child_decisions
            )
        child["binding_cycle_ids"] = keep
        child["binding_cycles"] = [
            dict(parent_cycles_by_id[cycle_id])
            for cycle_id in keep if cycle_id in parent_cycles_by_id
        ]
    if "binding_events" in parent:
        child["binding_events"] = [
            dict(item) for item in parent.get("binding_events", ())
            if str(item.get("decision_id")) in child_decisions
        ]
        child["binding_event_ids"] = [
            str(item.get("binding_event_id"))
            for item in child["binding_events"]
        ]
    elif "binding_event_ids" in parent:
        child["binding_event_ids"] = []
    return child


def decompose_oversized_prepared_windows(
    view: Any,
    prepared_windows: Sequence[Mapping[str, Any]],
    window_by_id: Mapping[str, Any],
    event_catalog: Mapping[str, Mapping[str, Any]],
    *,
    provider_bound_tokens: int,
    decomposition_headroom_tokens: int = 0,
    maximum_provider_windows: int | None = None,
    maximum_owned_events: int | None = None,
    request_estimator: Any = None,
    post_process: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Decompose windows that alone exceed the provider-safe per-request bound.

    ``post_process`` is applied to a decomposed parent's children before the
    final bound verification, so any fields the production pipeline attaches
    after decomposition are measured against the bound rather than assumed.

    ``request_estimator`` reports the authoritative conservative token estimate
    of the *provider request form* for a candidate child (the same estimate the
    per-call input guard uses).  When supplied, the decomposition converges on
    that estimate instead of only on the batch-preflight approximation.
    """

    if int(provider_bound_tokens) <= 0:
        raise ValueError("provider bound must be positive")
    child_bound = int(provider_bound_tokens) - int(decomposition_headroom_tokens)
    if child_bound <= 0:
        raise OversizedWindowNotDecomposable(
            "decomposition headroom leaves no provider-safe evidence budget: "
            f"{provider_bound_tokens}-{decomposition_headroom_tokens}"
        )
    owned_bound = (
        int(maximum_owned_events)
        if maximum_owned_events is not None
        else resolve_owned_event_domain_bound()
    )
    if owned_bound <= 0:
        raise ValueError("owned event domain bound must be positive")
    # Children are packed against the provider bound *minus the frozen prompt
    # overhead reservation*, which is the same headroom the weak child bound
    # already uses.  This preserves a comfortable margin (no child merely
    # under 120000) without introducing a new arbitrary threshold, while the
    # hard certification checks below still use the real provider bound.
    authoritative_pack_limit = max(
        1, int(provider_bound_tokens) - int(decomposition_headroom_tokens)
    )

    output: list[dict[str, Any]] = []
    by_id = dict(window_by_id)
    receipt: dict[str, Any] = {
        "schema_version": DECOMPOSITION_SCHEMA_VERSION,
        "provider_bound_tokens": int(provider_bound_tokens),
        "authoritative_pack_limit_tokens": authoritative_pack_limit,
        "decomposition_headroom_tokens": int(decomposition_headroom_tokens),
        "child_bound_tokens": child_bound,
        "maximum_owned_events": owned_bound,
        "logical_windows": len(prepared_windows),
        "provider_windows": 0,
        "decomposed_parents": [],
        "unchanged_windows": [],
        "evidence_union_preserved": True,
        "duplicate_free": True,
        "deterministic_ordering": True,
    }

    for window in prepared_windows:
        parent_tokens, parent_referenced = bounded_window_tokens(window, event_catalog)
        parent_owned = len([str(item) for item in window.get("event_ids", ())])
        # The authoritative predicate.  ``bounded_window_tokens`` is a cheap
        # diagnostic pre-filter only: it is NOT sufficient to certify a window
        # provider-safe, because the real request form also carries the task
        # context, the immutable-linkage contract, the request-local reference
        # domains and the conservative per-request tokenisation.  Every window —
        # including one that would previously have taken an "unchanged" fast
        # path — must be certified by the same estimator the final provider
        # preflight uses, taking the larger of the initial and compliance-retry
        # forms.
        authoritative_tokens = (
            int(request_estimator(window)) if request_estimator is not None else 0
        )
        exceeds_provider_bound = (
            request_estimator is not None
            and authoritative_tokens > int(provider_bound_tokens)
        )
        if (
            not exceeds_provider_bound
            and parent_tokens <= child_bound
            and parent_owned <= owned_bound
        ):
            output.append(dict(window))
            receipt["unchanged_windows"].append({
                "window_id": window["window_id"],
                "window_level_estimated_tokens": parent_tokens,
                "owned_events": parent_owned,
                "authoritative_max_attempt_tokens": authoritative_tokens,
                "authoritative_estimator_applied": request_estimator is not None,
                "certified_safe_by": (
                    "AUTHORITATIVE_PROVIDER_ATTEMPT_ESTIMATOR"
                    if request_estimator is not None else "WINDOW_LEVEL_ONLY"
                ),
            })
            continue
        receipt.setdefault("decomposition_trigger", []).append({
            "window_id": window["window_id"],
            "window_level_estimated_tokens": parent_tokens,
            "child_bound_tokens": child_bound,
            "owned_events": parent_owned,
            "owned_event_bound": owned_bound,
            "authoritative_max_attempt_tokens": authoritative_tokens,
            "provider_bound_tokens": int(provider_bound_tokens),
            "reason": (
                "AUTHORITATIVE_PROVIDER_ATTEMPT_BOUND" if exceeds_provider_bound
                else "WINDOW_LEVEL_TOKEN_BOUND" if parent_tokens > child_bound
                else "OWNED_EVENT_BOUND"
            ),
        })

        units, partition_level = _partition_units(view, window)
        if not units:
            raise OversizedWindowNotDecomposable(
                f"oversized window {window['window_id']} has no splittable occurrence unit"
            )
        parent_primary = [str(item) for item in window.get("event_ids", ())]
        units_cover = {event_id for unit in units for event_id in unit}
        residual_primary = [
            event_id for event_id in parent_primary if event_id not in units_cover
        ]
        shared_prior = _ordered_unique([
            *[str(item) for item in window.get("prior_context_event_ids", ())],
            *[str(item) for item in window.get("representative_event_ids", ())],
        ])
        shared_subsequent = [
            str(item) for item in window.get("subsequent_context_event_ids", ())
        ]
        parent_id = str(window["window_id"])
        parent_episode = by_id.get(parent_id)

        def assemble(candidate_units, *, first: bool) -> dict[str, Any]:
            primary = _ordered_unique(
                [event_id for unit in candidate_units for event_id in unit]
            )
            if first:
                primary = _ordered_unique([*residual_primary, *primary])
            return _child_payload(
                view,
                window,
                primary_ids=primary,
                occurrence_groups=list(candidate_units),
                prior_ids=shared_prior if first else [],
                subsequent_ids=[],
                representative_ids=(
                    shared_prior if first
                    else list(window.get("representative_event_ids", ()))[:1]
                ),
            )

        # ---- deterministic bounded packing in immutable occurrence order.
        # The packing predicate IS the authoritative provider-safety predicate
        # (initial + compliance-retry attempt estimate over the real request
        # form), so a child can never be packed against one estimator and then
        # rejected by another one later.
        def with_trailing_context(payload: Mapping[str, Any]) -> dict[str, Any]:
            """Conservative trial: measure a child as if it were the last one.

            The trailing shared context is attached to the final child after
            packing, so every packing decision reserves that cost up front.
            """

            trial = dict(payload)
            existing = set(trial["event_ids"]) | set(trial["prior_context_event_ids"])
            trial["subsequent_context_event_ids"] = [
                event_id for event_id in shared_subsequent if event_id not in existing
            ]
            return trial

        def acceptable(payload: Mapping[str, Any]) -> bool:
            window_level = bounded_window_tokens(payload, event_catalog)[0]
            if window_level > child_bound:
                return False
            if len(payload.get("event_ids", ())) > owned_bound:
                return False
            if request_estimator is None:
                return True
            return int(request_estimator(payload)) <= authoritative_pack_limit

        def pack() -> list[list[list[str]]]:
            plan: list[list[list[str]]] = []
            current: list[list[str]] = []
            for unit in units:
                solo = assemble([unit], first=not plan)
                if not acceptable(solo):
                    raise OversizedWindowNotDecomposable(
                        "single immutable occurrence exceeds the provider-safe "
                        "bound: "
                        f"{parent_id} unit_events={len(unit)} "
                        f"owned={len(solo['event_ids'])} "
                        f"authoritative_max_attempt="
                        f"{int(request_estimator(solo)) if request_estimator else 0} "
                        f"limit={int(provider_bound_tokens)}"
                    )
                if not current:
                    current = [unit]
                    continue
                trial = with_trailing_context(assemble([*current, unit], first=not plan))
                if not acceptable(trial):
                    plan.append(current)
                    current = [unit]
                else:
                    current = [*current, unit]
            if current:
                plan.append(current)
            return plan

        def finalize(units_plan):
            assembled = [
                assemble(group, first=index == 0)
                for index, group in enumerate(units_plan)
            ]
            count = len(assembled)
            normalized: list[dict[str, Any]] = []
            for index, child in enumerate(assembled):
                child["window_id"] = SUB_WINDOW_ID_TEMPLATE.format(
                    parent=parent_id, sub_index=index, count=count)
                child["parent_window_id"] = parent_id
                child["sub_window_index"] = index
                child["sub_window_count"] = count
                child["decomposition_schema_version"] = DECOMPOSITION_SCHEMA_VERSION
                if index == count - 1:
                    existing = (
                        set(child["event_ids"]) | set(child["prior_context_event_ids"])
                    )
                    child["subsequent_context_event_ids"] = [
                        event_id for event_id in shared_subsequent
                        if event_id not in existing
                    ]
                normalized.append(child)
            # final binding-cycle partition over the *complete* child evidence
            # (shared context may carry the only occurrence of a cycle's events)
            declared = [str(item) for item in window.get("binding_cycle_ids", ())]
            cycles_by_id = {
                str(item.get("decision_cycle_id")): item
                for item in window.get("binding_cycles", ())
            }
            for child in normalized:
                decisions = _decision_ids(view, [
                    *child["event_ids"],
                    *child["prior_context_event_ids"],
                    *child["subsequent_context_event_ids"],
                ])
                keep = [cycle_id for cycle_id in declared if cycle_id in decisions]
                child["binding_cycle_ids"] = keep
                child["binding_cycles"] = [
                    dict(cycles_by_id[cycle_id])
                    for cycle_id in keep if cycle_id in cycles_by_id
                ]
                referenced = (
                    set(child["event_ids"])
                    | set(child["prior_context_event_ids"])
                    | set(child["subsequent_context_event_ids"])
                )
                child["decomposition"] = {
                    "schema_version": DECOMPOSITION_SCHEMA_VERSION,
                    "parent_window_id": parent_id,
                    "parent_episode_type": window.get("episode_type"),
                    "sub_window_index": index,
                    "sub_window_count": count,
                    "retained_referenced_event_count": len(referenced),
                    "retained_occurrence_group_count":
                        len(child["occurrence_event_ids"]),
                    "receipt": "aeb_learner_window_decomposition.json",
                }
            return normalized

        def verified(children_payload):
            measured = list(post_process(children_payload)) if post_process else children_payload
            over = []
            for child in measured:
                window_level, _ = bounded_window_tokens(child, event_catalog)
                authoritative = (
                    int(request_estimator(child)) if request_estimator else 0
                )
                if (
                    window_level > child_bound
                    or len(child["event_ids"]) > owned_bound
                    or (request_estimator is not None
                        and authoritative > int(provider_bound_tokens))
                ):
                    over.append({
                        "window_id": child["window_id"],
                        "window_level_estimated_tokens": window_level,
                        "authoritative_max_attempt_tokens": authoritative,
                        "owned_events": len(child["event_ids"]),
                    })
            return measured, over

        children: list[dict[str, Any]] = []
        over: list[dict[str, Any]] = []
        for _attempt in range(8):
            children = finalize(pack())
            children, over = verified(children)
            if not over:
                break
            # Deterministic contraction: the authoritative predicate could not be
            # satisfied after post-processing, so tighten the owned-event
            # cardinality of the largest offending child by one and re-pack.
            worst_owned = max(item["owned_events"] for item in over)
            if worst_owned <= 1:
                raise OversizedWindowNotDecomposable(
                    "decomposition cannot satisfy the authoritative provider "
                    f"envelope for {parent_id}: {json.dumps(over[:3], sort_keys=True)}"
                )
            owned_bound = min(owned_bound, worst_owned - 1)
        else:
            raise OversizedWindowNotDecomposable(
                "decomposition did not converge inside the authoritative "
                f"provider envelope: {parent_id} over="
                f"{[item['window_id'] for item in over]}"
            )

        # ---- integrity gates before anything can reach a provider
        duplicates: list[str] = []
        union: set[str] = set()
        for child in children:
            referenced = (
                set(child["event_ids"])
                | set(child["prior_context_event_ids"])
                | set(child["subsequent_context_event_ids"])
            )
            for event_id in referenced:
                if event_id in union:
                    duplicates.append(event_id)
                union.add(event_id)
        if union != parent_referenced or duplicates:
            receipt["evidence_union_preserved"] = union == parent_referenced
            receipt["duplicate_free"] = not duplicates
            raise OversizedWindowNotDecomposable(
                "decomposition integrity failure for %s: missing=%s duplicated=%s"
                % (parent_id, sorted(parent_referenced - union), sorted(set(duplicates)))
            )
        cycle_ids = [
            cycle_id for child in children
            for cycle_id in child.get("binding_cycle_ids", ())
        ]
        if len(cycle_ids) != len(set(cycle_ids)):
            raise OversizedWindowNotDecomposable(
                "binding cycle delivered more than once across children: %s" % parent_id
            )
        parent_cycle_ids = {str(item) for item in window.get("binding_cycle_ids", ())}
        if parent_cycle_ids and set(cycle_ids) != parent_cycle_ids:
            raise OversizedWindowNotDecomposable(
                "binding cycle projection lost across children: %s missing=%s"
                % (parent_id, sorted(parent_cycle_ids - set(cycle_ids)))
            )

        count = len(children)
        child_audit: list[dict[str, Any]] = []
        for index, child in enumerate(children):
            child_tokens, referenced = bounded_window_tokens(child, event_catalog)
            if child_tokens > child_bound:
                raise OversizedWindowNotDecomposable(
                    f"decomposed child still exceeds bound: {child['window_id']} "
                    f"{child_tokens}>{child_bound}"
                )
            final_tokens, final_referenced = bounded_window_tokens(child, event_catalog)
            if final_tokens > child_bound:
                raise OversizedWindowNotDecomposable(
                    f"decomposed child with provenance exceeds bound: "
                    f"{child['window_id']} {final_tokens}>{child_bound}"
                )
            child_tokens, referenced = final_tokens, final_referenced
            # Authoritative certification of the emitted child: the same
            # estimator the final provider preflight uses, over the exact final
            # request form (post linkage, post provenance).
            authoritative_child_tokens = (
                int(request_estimator(child)) if request_estimator is not None else 0
            )
            if (
                request_estimator is not None
                and authoritative_child_tokens > int(provider_bound_tokens)
            ):
                raise OversizedWindowNotDecomposable(
                    "decomposed child still exceeds the authoritative provider "
                    f"attempt bound: {child['window_id']} "
                    f"{authoritative_child_tokens}>{int(provider_bound_tokens)}"
                )
            child_audit.append({
                "window_id": child["window_id"],
                "sub_window_index": index,
                "estimated_tokens": child_tokens,
                "authoritative_max_attempt_tokens": authoritative_child_tokens,
                "authoritative_estimator_applied": request_estimator is not None,
                "owned_event_count": len(child["event_ids"]),
                "owned_event_bound": owned_bound,
                "referenced_event_count": len(referenced),
                "referenced_event_ids": sorted(referenced),
                "occurrence_group_count": len(child["occurrence_event_ids"]),
                "occurrence_event_ids": [
                    list(group) for group in child["occurrence_event_ids"]],
                "shared_prior_context_event_ids":
                    list(child["prior_context_event_ids"]),
                "shared_subsequent_context_event_ids":
                    list(child["subsequent_context_event_ids"]),
                "binding_cycle_ids": list(child.get("binding_cycle_ids", ())),
            })
            sequence_indexes = [
                int(view.get_event(event_id).sequence_index)
                for event_id in child["event_ids"]
            ]
            from aeb.learner.episode_segmentation import EpisodeType

            episode_type = (
                parent_episode.episode_type
                if parent_episode is not None
                else EpisodeType(str(window.get("episode_type")))
            )
            by_id[child["window_id"]] = EpisodeWindow(
                episode_id=child["window_id"],
                episode_type=episode_type,
                event_ids=tuple(child["event_ids"]),
                start_event_id=child["event_ids"][0],
                end_event_id=child["event_ids"][-1],
                target_identity=(
                    parent_episode.target_identity if parent_episode else None
                ),
                task_phase=(
                    parent_episode.task_phase if parent_episode else "unknown"
                ),
                segmentation_reasons=tuple(
                    list(parent_episode.segmentation_reasons if parent_episode else ())
                    + ["oversized_window_decomposition:%s" % parent_id]
                ),
                event_window_hash=stable_hash({
                    "schema_version": DECOMPOSITION_SCHEMA_VERSION,
                    "parent_window_id": parent_id,
                    "sub_window_index": index,
                    "sub_window_count": count,
                    "event_ids": child["event_ids"],
                    "occurrence_event_ids": child["occurrence_event_ids"],
                    "prior_context_event_ids": child["prior_context_event_ids"],
                    "subsequent_context_event_ids":
                        child["subsequent_context_event_ids"],
                }),
                representative_event_ids=tuple(child["representative_event_ids"]),
                occurrence_event_ids=tuple(
                    tuple(group) for group in child["occurrence_event_ids"]),
                recurrence_count=child["recurrence_count"],
                first_sequence_index=min(sequence_indexes),
                last_sequence_index=max(sequence_indexes),
                prior_context_event_ids=tuple(child["prior_context_event_ids"]),
                subsequent_context_event_ids=tuple(
                    child["subsequent_context_event_ids"]),
                outcome_variation=tuple(
                    parent_episode.outcome_variation if parent_episode else ()
                ),
                task_outcome_included=(
                    parent_episode.task_outcome_included if parent_episode else False
                ),
                semantic_group_key=None,
            )

        receipt["decomposed_parents"].append({
            "parent_window_id": parent_id,
            "episode_type": window.get("episode_type"),
            "partition_level": partition_level,
            "parent_window_level_estimated_tokens": parent_tokens,
            "parent_authoritative_max_attempt_tokens": authoritative_tokens,
            "parent_estimated_tokens": parent_tokens,
            "child_count": count,
            "parent_referenced_event_count": len(parent_referenced),
            "parent_referenced_event_ids": sorted(parent_referenced),
            "parent_occurrence_group_count": len(units),
            "shared_prior_context_event_ids": sorted(shared_prior),
            "shared_subsequent_context_event_ids": sorted(shared_subsequent),
            "children": child_audit,
        })
        output.extend(children)

    receipt["provider_windows"] = len(output)
    if maximum_provider_windows is not None and len(output) > int(maximum_provider_windows):
        raise OversizedWindowNotDecomposable(
            "decomposition exceeds the declared provider window budget: "
            f"{len(output)}>{maximum_provider_windows}"
        )
    receipt["receipt_hash"] = stable_hash(receipt)
    return output, by_id, receipt
