"""Two-stage deterministic preparation and semantic capsule synthesis."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

from aeb.core.schemas import stable_hash
from .capsule_grounding import verify_capsule
from .capsule_prompts import CAPSULE_PROMPT_VERSION
from .capsule_semantic_backend import CapsuleSemanticBackend
from .episode_segmentation import (
    SEGMENTER_VERSION, DeterministicEpisodeSegmenter, EpisodeWindow,
)
from .evidence_capsule import (
    CAPSULE_PRODUCER_VERSION, CAPSULE_SCHEMA_VERSION,
    CapsuleQualityStatus, EvidenceCapsule, InterventionEffect,
    derive_capsule_id,
)
from .runtime_events import RuntimeEventType, TrajectoryEvidenceView


EXTRACTOR_VERSION = "aeb-capsule-extractor-v2-binding-linkage"


class EvidenceCapsuleExtractor:
    def __init__(
        self, backend: CapsuleSemanticBackend,
        *, segmenter: DeterministicEpisodeSegmenter | None = None,
    ):
        self.backend = backend
        self.segmenter = segmenter or DeterministicEpisodeSegmenter()
        self.config_hash = stable_hash({
            "extractor": EXTRACTOR_VERSION,
            "segmenter": SEGMENTER_VERSION,
            "backend": backend.backend_id,
            "prompt": CAPSULE_PROMPT_VERSION,
        })

    def prepare_episode(
        self, view: TrajectoryEvidenceView, window: EpisodeWindow
    ) -> dict[str, Any]:
        events = [view.get_event(event_id) for event_id in window.event_ids]
        return {
            "episode": window.to_dict(),
            "events": [item.to_dict() for item in events],
            "task_outcome": dict(view.task_outcome),
            "task_result_reference": view.task_result_reference,
            "payload_references": {
                item.event_id: item.raw_payload_reference for item in events
            },
            "payload_hashes": {
                item.event_id: item.payload_hash for item in events
            },
        }

    def extract(
        self, view: TrajectoryEvidenceView, *,
        attribution_records: tuple[Any, ...] = (),
        calibration_archive_reference: str | None = None,
    ) -> tuple[tuple[EvidenceCapsule, ...], tuple[dict[str, Any], ...]]:
        capsules = []
        reports = []
        for window in self.segmenter.segment(view):
            prepared = self.prepare_episode(view, window)
            semantic = self.backend.extract(prepared)
            capsule = self._build(
                view, window, prepared, semantic,
                attribution_records=attribution_records,
                calibration_archive_reference=calibration_archive_reference,
            )
            verified, report = verify_capsule(capsule, view)
            capsules.append(verified)
            reports.append({"capsule_id": verified.capsule_id, **report})
        return tuple(capsules), tuple(reports)

    def _build(
        self, view: TrajectoryEvidenceView, window: EpisodeWindow,
        prepared: Mapping[str, Any], semantic: Mapping[str, Any],
        *, attribution_records: tuple[Any, ...] = (),
        calibration_archive_reference: str | None = None,
    ) -> EvidenceCapsule:
        events = [view.get_event(event_id) for event_id in window.event_ids]
        grounded = tuple(semantic.get("grounded_claims", ()))
        inferred = tuple(semantic.get("inferred_claims", ()))
        claim_map = {
            str(claim["claim_id"]): tuple(claim.get("event_ids", ()))
            for claim in grounded + inferred
            if claim.get("claim_id")
        }
        outcome = view.task_outcome
        official_success = outcome.get("official_success")
        reward = outcome.get("official_reward", outcome.get("reward"))
        interventions = tuple(
            InterventionEffect.from_dict(item)
            for item in semantic.get("intervention_effects", ())
        )
        capsule_id = derive_capsule_id(
            task_id=events[0].task_id,
            trajectory_id=events[0].trajectory_id,
            episode_id=window.episode_id,
            event_window_hash=window.event_window_hash,
            extraction_config_hash=self.config_hash,
        )
        categories = lambda *types: tuple(
            item.event_id for item in events if item.event_type in types
        )
        attribution_ids = tuple(
            item.attribution_id for item in attribution_records
            if item.task_id == events[0].task_id
            and set(item.grounding_references) & set(window.event_ids)
        )
        return EvidenceCapsule(
            capsule_id=capsule_id,
            capsule_version=1,
            schema_version=CAPSULE_SCHEMA_VERSION,
            benchmark=events[0].benchmark,
            campaign_id=events[0].campaign_id,
            run_id=events[0].run_id,
            attempt_id=events[0].attempt_id,
            task_id=events[0].task_id,
            trajectory_id=events[0].trajectory_id,
            input_store_snapshot_id=events[0].store_snapshot_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            producer_version=CAPSULE_PRODUCER_VERSION,
            extraction_config_hash=self.config_hash,
            episode_id=window.episode_id,
            episode_type=window.episode_type.value,
            start_event_id=window.start_event_id,
            end_event_id=window.end_event_id,
            event_ids=window.event_ids,
            event_window_hash=window.event_window_hash,
            task_phase=window.task_phase,
            target_identity=window.target_identity,
            task_outcome_summary=dict(semantic.get("summary", {})),
            environment_exit_status=outcome.get("exit_status"),
            official_result_reference=outcome.get("official_result_reference"),
            official_success=(
                bool(official_success) if official_success is not None else None
            ),
            reward=(float(reward) if isinstance(reward, (int, float)) else None),
            completion_state=str(outcome.get("completion_state", "unknown")),
            outcome_ambiguity=tuple(outcome.get("ambiguity_flags", ())),
            key_runtime_event_ids=window.event_ids,
            action_event_ids=categories(
                RuntimeEventType.ACTION_PROPOSED,
                RuntimeEventType.ACTION_EXECUTED,
            ),
            observation_event_ids=categories(RuntimeEventType.OBSERVATION_RECEIVED),
            state_change_event_ids=categories(RuntimeEventType.MATERIAL_STATE_CHANGE),
            validation_event_ids=categories(
                RuntimeEventType.VALIDATION_ATTEMPT,
                RuntimeEventType.VALIDATION_RESULT,
            ),
            finalization_event_ids=categories(
                RuntimeEventType.FINALIZATION_ATTEMPT,
                RuntimeEventType.FINALIZATION_RESULT,
            ),
            observed_violations=tuple(semantic.get("observed_violations", ())),
            satisfied_obligations=tuple(semantic.get("satisfied_obligations", ())),
            intervention_effects=interventions,
            possible_failure_causes=tuple(
                semantic.get("possible_failure_causes", ())
            ),
            observed_recoveries=tuple(semantic.get("observed_recoveries", ())),
            material_progress_events=tuple(
                item.event_id for item in events if item.progress_signal is True
            ),
            regression_events=tuple(
                item.event_id for item in events
                if item.material_state_change is True and item.failure_signal is True
            ),
            grounded_claims=grounded,
            inferred_claims=inferred,
            claim_to_event_map=claim_map,
            payload_hashes=dict(prepared["payload_hashes"]),
            missing_evidence_flags=tuple(semantic.get("missing_evidence_flags", ())),
            contradictory_evidence_flags=tuple(
                semantic.get("contradictory_evidence_flags", ())
            ),
            ambiguity_flags=tuple(semantic.get("ambiguity_flags", ())),
            extraction_method="two_stage_post_task",
            deterministic_segmenter_version=SEGMENTER_VERSION,
            semantic_extractor_version=self.backend.backend_id,
            semantic_model=getattr(self.backend, "model", None),
            semantic_prompt_version=CAPSULE_PROMPT_VERSION,
            extraction_confidence=float(semantic.get("confidence", 0.0)),
            capsule_quality_status=CapsuleQualityStatus.INCOMPLETE,
            binding_outcome_attribution_ids=attribution_ids,
            calibration_archive_reference=(
                calibration_archive_reference if attribution_ids else None
            ),
        )
