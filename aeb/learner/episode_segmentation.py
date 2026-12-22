"""Decision-unit episode segmentation with recurrence and recovery context."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from collections import Counter, defaultdict
from typing import Any, Iterable

from aeb.core.schemas import stable_hash
from .runtime_events import RuntimeEventType, TrajectoryEvidenceView


SEGMENTER_VERSION = "aeb-generic-segmenter-v2"


class EpisodeType(str, Enum):
    FAILURE_EPISODE = "FAILURE_EPISODE"
    RECOVERY_EPISODE = "RECOVERY_EPISODE"
    PROGRESS_EPISODE = "PROGRESS_EPISODE"
    VALIDATION_EPISODE = "VALIDATION_EPISODE"
    FINALIZATION_EPISODE = "FINALIZATION_EPISODE"
    INTERVENTION_EPISODE = "INTERVENTION_EPISODE"
    OBLIGATION_EPISODE = "OBLIGATION_EPISODE"
    SUCCESS_EPISODE = "SUCCESS_EPISODE"
    TERMINATION_EPISODE = "TERMINATION_EPISODE"
    MIXED_EPISODE = "MIXED_EPISODE"


@dataclass(frozen=True)
class EpisodeWindow:
    episode_id: str
    episode_type: EpisodeType
    event_ids: tuple[str, ...]
    start_event_id: str
    end_event_id: str
    target_identity: str | None
    task_phase: str
    segmentation_reasons: tuple[str, ...]
    event_window_hash: str
    representative_event_ids: tuple[str, ...] = ()
    occurrence_event_ids: tuple[tuple[str, ...], ...] = ()
    recurrence_count: int = 1
    first_sequence_index: int | None = None
    last_sequence_index: int | None = None
    prior_context_event_ids: tuple[str, ...] = ()
    subsequent_context_event_ids: tuple[str, ...] = ()
    outcome_variation: tuple[str, ...] = ()
    task_outcome_included: bool = False
    semantic_group_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "episode_type": self.episode_type.value,
            "event_ids": list(self.event_ids),
            "segmentation_reasons": list(self.segmentation_reasons),
            "representative_event_ids": list(self.representative_event_ids),
            "occurrence_event_ids": [
                list(item) for item in self.occurrence_event_ids
            ],
            "prior_context_event_ids": list(self.prior_context_event_ids),
            "subsequent_context_event_ids": list(
                self.subsequent_context_event_ids
            ),
            "outcome_variation": list(self.outcome_variation),
        }


EVENT_EPISODE = {
    RuntimeEventType.TOOL_OR_ENVIRONMENT_FAILURE: EpisodeType.FAILURE_EPISODE,
    RuntimeEventType.RECOVERY_OBSERVED: EpisodeType.RECOVERY_EPISODE,
    RuntimeEventType.MATERIAL_STATE_CHANGE: EpisodeType.PROGRESS_EPISODE,
    RuntimeEventType.VALIDATION_ATTEMPT: EpisodeType.VALIDATION_EPISODE,
    RuntimeEventType.VALIDATION_RESULT: EpisodeType.VALIDATION_EPISODE,
    RuntimeEventType.FINALIZATION_ATTEMPT: EpisodeType.FINALIZATION_EPISODE,
    RuntimeEventType.FINALIZATION_RESULT: EpisodeType.FINALIZATION_EPISODE,
    RuntimeEventType.INTERVENTION_EXECUTED: EpisodeType.INTERVENTION_EPISODE,
    RuntimeEventType.BINDING_EVENT_OBSERVED: EpisodeType.INTERVENTION_EPISODE,
    RuntimeEventType.ADVICE_FOLLOWED: EpisodeType.INTERVENTION_EPISODE,
    RuntimeEventType.ADVICE_IGNORED: EpisodeType.INTERVENTION_EPISODE,
    RuntimeEventType.ENFORCEMENT_APPLIED: EpisodeType.INTERVENTION_EPISODE,
    RuntimeEventType.ENFORCEMENT_BLOCKAGE: EpisodeType.INTERVENTION_EPISODE,
    RuntimeEventType.BINDING_DOWNGRADED: EpisodeType.INTERVENTION_EPISODE,
    RuntimeEventType.BINDING_RELEASED: EpisodeType.INTERVENTION_EPISODE,
    RuntimeEventType.OBLIGATION_SATISFIED: EpisodeType.OBLIGATION_EPISODE,
    RuntimeEventType.OBLIGATION_VIOLATED: EpisodeType.OBLIGATION_EPISODE,
    RuntimeEventType.EXPERIENCE_RETRIEVED: EpisodeType.OBLIGATION_EPISODE,
    RuntimeEventType.EXPERIENCE_APPLICABILITY_ASSESSED:
        EpisodeType.OBLIGATION_EPISODE,
    RuntimeEventType.EXPERIENCE_ACTIVATED: EpisodeType.OBLIGATION_EPISODE,
    RuntimeEventType.ACTIVATION_CONFLICT: EpisodeType.OBLIGATION_EPISODE,
    RuntimeEventType.OBLIGATION_NO_LONGER_APPLICABLE:
        EpisodeType.OBLIGATION_EPISODE,
    RuntimeEventType.TASK_COMPLETED: EpisodeType.SUCCESS_EPISODE,
    RuntimeEventType.TASK_FAILED: EpisodeType.TERMINATION_EPISODE,
    RuntimeEventType.TASK_LIMIT_REACHED: EpisodeType.TERMINATION_EPISODE,
    RuntimeEventType.TASK_TERMINATED: EpisodeType.TERMINATION_EPISODE,
}


class DeterministicEpisodeSegmenter:
    """Segment complete action/observation units rather than event radii.

    ``context_before`` and ``context_after`` are retained as public
    configuration, but are interpreted as decision units.  Repeated equivalent
    actions are represented once with all immutable occurrence IDs.
    """

    def __init__(
        self, *, context_before: int = 1, context_after: int = 1,
        max_events: int = 1_024,
    ):
        if min(context_before, context_after) < 0 or max_events < 1:
            raise ValueError("invalid segmentation bounds")
        self.context_before = context_before
        self.context_after = context_after
        self.max_events = max_events

    @staticmethod
    def _ordered_unique(values: Iterable[str]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(values))

    @staticmethod
    def _action_signature(unit: tuple[Any, ...]) -> str | None:
        action = next((
            item for item in unit
            if item.event_type is RuntimeEventType.ACTION_EXECUTED
        ), None)
        if action is None:
            return None
        payload = action.normalized_payload
        text = " ".join(str(payload.get("text") or "").split())
        return stable_hash({
            "action_type": payload.get("action_type"),
            "target_id": payload.get("target_id"),
            "text": text,
        })

    @staticmethod
    def _outcome_signature(unit: tuple[Any, ...]) -> str:
        observation = next((
            item for item in unit
            if item.event_type is RuntimeEventType.OBSERVATION_RECEIVED
        ), None)
        if observation is None:
            terminal = next((
                item for item in unit
                if item.event_type is RuntimeEventType.TASK_TERMINATED
            ), None)
            return str(
                (terminal.normalized_payload if terminal else {}).get(
                    "exit_status", "no_observation"
                )
            )
        payload = observation.normalized_payload
        return "|".join(str(item) for item in (
            payload.get("returncode"),
            payload.get("execution_status"),
            observation.failure_signal,
            observation.progress_signal,
            observation.validation_signal,
        ))

    @staticmethod
    def _unit_types(unit: tuple[Any, ...]) -> set[EpisodeType]:
        kinds = {
            EVENT_EPISODE[item.event_type]
            for item in unit if item.event_type in EVENT_EPISODE
        }
        if any(item.failure_signal is True for item in unit):
            kinds.add(EpisodeType.FAILURE_EPISODE)
        if any(item.progress_signal is True for item in unit):
            kinds.add(EpisodeType.PROGRESS_EPISODE)
        if any(item.validation_signal is not None for item in unit):
            kinds.add(EpisodeType.VALIDATION_EPISODE)
        if any(item.finalization_signal is not None for item in unit):
            kinds.add(EpisodeType.FINALIZATION_EPISODE)
        if any(
            item.event_type is RuntimeEventType.TASK_TERMINATED
            and item.normalized_payload.get("official_success") is True
            for item in unit
        ):
            kinds.add(EpisodeType.SUCCESS_EPISODE)
        return kinds

    def _window(
        self, view: TrajectoryEvidenceView, *,
        kind: EpisodeType, primary_units: tuple[tuple[Any, ...], ...],
        representative_units: tuple[tuple[Any, ...], ...] | None = None,
        occurrence_groups: tuple[tuple[tuple[Any, ...], ...], ...] | None = None,
        prior: tuple[Any, ...] = (), subsequent: tuple[Any, ...] = (),
        reasons: Iterable[str], semantic_group_key: str | None = None,
    ) -> EpisodeWindow:
        occurrence_groups = occurrence_groups or (primary_units,)
        occurrence_ids = tuple(self._ordered_unique(
            item.event_id for unit in group for item in unit
        ) for group in occurrence_groups)
        representative_units = representative_units or primary_units[:1]
        representative_ids = self._ordered_unique(
            item.event_id
            for unit in representative_units for item in unit
        )
        all_ids = self._ordered_unique(
            item.event_id
            for unit in primary_units + representative_units
            for item in unit
        )
        if len(all_ids) > self.max_events:
            raise RuntimeError(
                "semantic episode exceeds configured immutable-event bound: "
                f"{len(all_ids)}>{self.max_events}"
            )
        events = [view.get_event(item) for item in all_ids]
        targets = {
            item.target_identity for item in events if item.target_identity
        }
        outcomes = tuple(sorted({
            self._outcome_signature(unit) for unit in primary_units
        }))
        # EvidenceCapsule v1 defines event_window_hash as the immutable ordered
        # event-ID list. Recurrence metadata remains separately authenticated
        # through the episode ID and semantic_group_key.
        window_hash = stable_hash(list(all_ids))
        episode_id = "episode_" + stable_hash({
            "trajectory": events[0].trajectory_id,
            "window": window_hash,
            "type": kind.value,
            "representative_event_ids": list(representative_ids),
            "occurrences": [list(item) for item in occurrence_ids],
        })[:20]
        return EpisodeWindow(
            episode_id=episode_id,
            episode_type=kind,
            event_ids=all_ids,
            start_event_id=all_ids[0],
            end_event_id=all_ids[-1],
            target_identity=(
                next(iter(targets)) if len(targets) == 1 else None
            ),
            task_phase=events[-1].task_phase,
            segmentation_reasons=tuple(sorted(set(reasons))),
            event_window_hash=window_hash,
            representative_event_ids=representative_ids,
            occurrence_event_ids=occurrence_ids,
            recurrence_count=len(occurrence_groups),
            first_sequence_index=min(item.sequence_index for item in events),
            last_sequence_index=max(item.sequence_index for item in events),
            prior_context_event_ids=tuple(item.event_id for item in prior),
            subsequent_context_event_ids=tuple(
                item.event_id for item in subsequent
            ),
            outcome_variation=outcomes,
            task_outcome_included=any(
                item.event_type is RuntimeEventType.TASK_TERMINATED
                for item in events
            ),
            semantic_group_key=semantic_group_key,
        )

    def segment(self, view: TrajectoryEvidenceView) -> tuple[EpisodeWindow, ...]:
        grouped_events: dict[str, list[Any]] = {}
        order: list[str] = []
        for event in view.events:
            key = (
                f"decision:{event.decision_id}"
                if event.decision_id is not None
                else f"event:{event.event_id}"
            )
            if key not in grouped_events:
                grouped_events[key] = []
                order.append(key)
            grouped_events[key].append(event)
        units = tuple(tuple(grouped_events[key]) for key in order)
        unit_types = tuple(self._unit_types(unit) for unit in units)

        signature_units: dict[str, list[int]] = defaultdict(list)
        for index, unit in enumerate(units):
            signature = self._action_signature(unit)
            if signature is not None:
                signature_units[signature].append(index)

        windows: list[EpisodeWindow] = []
        recurrent_indexes: set[int] = set()
        for signature, indexes in sorted(signature_units.items()):
            if len(indexes) < 2:
                continue
            recurrent_indexes.update(indexes)
            occurrences = tuple(units[index] for index in indexes)
            kinds = set().union(*(unit_types[index] for index in indexes))
            retained_kinds = sorted(
                kinds or {EpisodeType.MIXED_EPISODE},
                key=lambda item: item.value,
            )
            first, last = indexes[0], indexes[-1]
            representative = (units[first],)
            if first + 1 < len(units):
                representative += (units[first + 1],)
            for kind in retained_kinds:
                windows.append(self._window(
                    view, kind=kind, primary_units=occurrences,
                    representative_units=representative,
                    occurrence_groups=tuple(
                        (unit,) for unit in occurrences
                    ),
                    prior=(
                        units[first - 1] if first > 0 else ()
                    ),
                    subsequent=(
                        units[last + 1] if last + 1 < len(units) else ()
                    ),
                    reasons=(
                        "semantically_repeated_action",
                        f"recurrence_count:{len(indexes)}",
                    ),
                    semantic_group_key=signature,
                ))

        recovery_groups: dict[
            str, list[tuple[int, tuple[Any, ...], tuple[Any, ...]]]
        ] = defaultdict(list)
        for index, unit in enumerate(units[:-1]):
            following = units[index + 1]
            following_has_action_observation = (
                any(
                    item.event_type is RuntimeEventType.ACTION_EXECUTED
                    for item in following
                )
                and any(
                    item.event_type is RuntimeEventType.OBSERVATION_RECEIVED
                    for item in following
                )
            )
            if (
                EpisodeType.FAILURE_EPISODE in unit_types[index]
                and EpisodeType.FAILURE_EPISODE not in unit_types[index + 1]
                and following_has_action_observation
            ):
                pair_key = stable_hash({
                    "failure_action": self._action_signature(unit),
                    "recovery_action": self._action_signature(following),
                })
                recovery_groups[pair_key].append(
                    (index, unit, following)
                )
        for pair_key, occurrences in sorted(recovery_groups.items()):
            first_index = occurrences[0][0]
            last_index = occurrences[-1][0] + 1
            primary_units = tuple(
                unit
                for _, failure_unit, recovery_unit in occurrences
                for unit in (failure_unit, recovery_unit)
            )
            windows.append(self._window(
                view, kind=EpisodeType.RECOVERY_EPISODE,
                primary_units=primary_units,
                representative_units=(
                    occurrences[0][1], occurrences[0][2]
                ),
                occurrence_groups=tuple(
                    (failure_unit, recovery_unit)
                    for _, failure_unit, recovery_unit in occurrences
                ),
                prior=(
                    units[first_index - 1] if first_index > 0 else ()
                ),
                subsequent=(
                    units[last_index + 1]
                    if last_index + 1 < len(units) else ()
                ),
                reasons=(
                    "failure_followed_by_nonfailure_action_observation",
                    f"recurrence_count:{len(occurrences)}",
                ),
                semantic_group_key=pair_key,
            ))

        for index, unit in enumerate(units):
            kinds = unit_types[index]
            previous = units[index - 1] if index > 0 else ()
            following = units[index + 1] if index + 1 < len(units) else ()

            if index in recurrent_indexes:
                continue
            for kind in sorted(kinds, key=lambda item: item.value):
                primary = (unit,)
                representative = (unit,)
                if (
                    kind in {
                        EpisodeType.FAILURE_EPISODE,
                        EpisodeType.FINALIZATION_EPISODE,
                    }
                    and following
                ):
                    primary += (following,)
                    representative += (following,)
                windows.append(self._window(
                    view, kind=kind, primary_units=primary,
                    representative_units=representative,
                    prior=previous, subsequent=following,
                    reasons=(
                        "structured_decision_unit",
                        *(item.event_type.value for item in unit
                          if EVENT_EPISODE.get(item.event_type) is kind),
                    ),
                ))

        if not windows:
            bounded_units = units[:max(1, self.context_after + 1)]
            windows.append(self._window(
                view, kind=EpisodeType.MIXED_EPISODE,
                primary_units=bounded_units,
                representative_units=bounded_units,
                reasons=("bounded_trajectory_without_structured_trigger",),
            ))

        # Exact semantic duplicates are removed; distinct episode types are
        # intentionally retained even when their evidence overlaps.
        deduplicated: dict[tuple[str, str], EpisodeWindow] = {}
        for window in windows:
            key = (window.episode_type.value, window.event_window_hash)
            deduplicated.setdefault(key, window)
        return tuple(sorted(
            deduplicated.values(),
            key=lambda item: (
                item.first_sequence_index
                if item.first_sequence_index is not None else -1,
                item.episode_type.value,
                item.episode_id,
            ),
        ))
