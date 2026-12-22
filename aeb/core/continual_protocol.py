"""Continual task-stream state machine for corrected AEB Idea 1.6."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .evolving_store import (
    EvolvingBindingExperienceStore,
    StoreReadView,
    StoreSnapshot,
    StoreTransaction,
    TaskStoreSession,
)
from .learned_experience import (
    BindingExperienceRecord,
    BindingOutcomeRecord,
    ExperienceEvidenceRecord,
    ExperienceMutationProposal,
)
from .learned_provider import LearnedBindingExperienceProvider


class CampaignState(str, Enum):
    CAMPAIGN_INITIALIZED = "CAMPAIGN_INITIALIZED"
    TASK_READY = "TASK_READY"
    TASK_RUNNING = "TASK_RUNNING"
    TASK_COMPLETED = "TASK_COMPLETED"
    TRAJECTORY_FINALIZED = "TRAJECTORY_FINALIZED"
    BINDING_EVENTS_FINALIZED = "BINDING_EVENTS_FINALIZED"
    OUTCOME_WINDOWS_CREATED = "OUTCOME_WINDOWS_CREATED"
    OUTCOMES_ATTRIBUTED = "OUTCOMES_ATTRIBUTED"
    CAPSULE_EXTRACTION_RUNNING = "CAPSULE_EXTRACTION_RUNNING"
    CAPSULES_PUBLISHED = "CAPSULES_PUBLISHED"
    LEARNER_RUNNING = "LEARNER_RUNNING"
    MUTATIONS_PROPOSED = "MUTATIONS_PROPOSED"
    MUTATIONS_ADJUDICATED = "MUTATIONS_ADJUDICATED"
    LEARNING_STAGED = "LEARNING_STAGED"
    STORE_COMMITTED = "STORE_COMMITTED"
    NEXT_TASK_READY = "NEXT_TASK_READY"
    CAMPAIGN_COMPLETED = "CAMPAIGN_COMPLETED"
    CAMPAIGN_FAILED = "CAMPAIGN_FAILED"


class ContinualCampaign:
    """Enforces M_(t-1) -> task t -> post-task transaction -> M_t."""

    def __init__(
        self,
        store: EvolvingBindingExperienceStore,
        *,
        benchmark: str,
        campaign_id: str,
    ):
        metadata = store._metadata()
        if metadata["benchmark"] not in {"unspecified", benchmark}:
            raise ValueError("benchmark campaigns require independent Store roots")
        if metadata["campaign_id"] not in {"unassigned_campaign", campaign_id}:
            raise ValueError("campaign identity does not match Store root")
        self.store = store
        self.benchmark = benchmark
        self.campaign_id = campaign_id
        self.state = CampaignState.CAMPAIGN_INITIALIZED
        self.task_id: str | None = None
        self.task_stream_position: int | None = None
        self.input_view: StoreReadView | None = None
        self.transaction: StoreTransaction | None = None
        self._completed_provenance: dict[str, str] | None = None
        self.capsule_manifest_reference: str | None = None
        self.calibration_integrity: dict[str, str] = {}
        self.attempt_lineage: list[dict[str, str | int | None]] = []

    def prepare_task(
        self, task_id: str, task_stream_position: int,
        *, expected_snapshot_id: str | None = None,
        resume_of_attempt_id: str | None = None,
    ) -> StoreReadView:
        if self.state not in {
            CampaignState.CAMPAIGN_INITIALIZED,
            CampaignState.STORE_COMMITTED,
            CampaignState.NEXT_TASK_READY,
        }:
            raise RuntimeError(f"cannot prepare task from {self.state.value}")
        snapshot = self.store.current_snapshot()
        if expected_snapshot_id and snapshot.snapshot_id != expected_snapshot_id:
            self.state = CampaignState.CAMPAIGN_FAILED
            raise RuntimeError("resume snapshot does not match exact prior snapshot")
        if task_stream_position != snapshot.manifest.task_stream_position + 1:
            self.state = CampaignState.CAMPAIGN_FAILED
            raise ValueError("task stream position is not contiguous")
        self.task_id = task_id
        self.task_stream_position = task_stream_position
        self.input_view = self.store.open_snapshot(snapshot.snapshot_id)
        self.attempt_lineage.append({
            "task_id": task_id,
            "task_stream_position": task_stream_position,
            "input_snapshot_id": snapshot.snapshot_id,
            "resume_of_attempt_id": resume_of_attempt_id,
        })
        self.state = CampaignState.TASK_READY
        return self.input_view

    def start_task(self) -> LearnedBindingExperienceProvider:
        self._require(CampaignState.TASK_READY)
        assert self.input_view is not None
        self.state = CampaignState.TASK_RUNNING
        return LearnedBindingExperienceProvider(self.input_view)

    def complete_task(
        self, *, task_outcome_reference: str, trajectory_hash: str,
        binding_audit_hash: str,
    ) -> None:
        self._require(CampaignState.TASK_RUNNING)
        assert self.input_view is not None
        assert self.task_id is not None and self.task_stream_position is not None
        self.state = CampaignState.TASK_COMPLETED
        self._completed_provenance = {
            "task_outcome_reference": task_outcome_reference,
            "trajectory_hash": trajectory_hash,
            "binding_audit_hash": binding_audit_hash,
        }

    def finalize_trajectory(self, *, integrity_verified: bool) -> None:
        self._require(CampaignState.TASK_COMPLETED)
        if not integrity_verified:
            self.state = CampaignState.CAMPAIGN_FAILED
            raise ValueError("trajectory integrity failed; capsule learning blocked")
        self.state = CampaignState.TRAJECTORY_FINALIZED

    def start_capsule_extraction(self) -> None:
        self._require(
            CampaignState.TRAJECTORY_FINALIZED,
            CampaignState.OUTCOMES_ATTRIBUTED,
        )
        self.state = CampaignState.CAPSULE_EXTRACTION_RUNNING

    def finalize_binding_events(self, *, manifest_hash: str) -> None:
        self._require(CampaignState.TRAJECTORY_FINALIZED)
        if not manifest_hash:
            raise ValueError("binding event manifest hash required")
        self.calibration_integrity["binding_events"] = manifest_hash
        self.state = CampaignState.BINDING_EVENTS_FINALIZED

    def mark_outcome_windows_created(self, *, windows_hash: str) -> None:
        self._require(CampaignState.BINDING_EVENTS_FINALIZED)
        if not windows_hash:
            raise ValueError("outcome window hash required")
        self.calibration_integrity["outcome_windows"] = windows_hash
        self.state = CampaignState.OUTCOME_WINDOWS_CREATED

    def mark_outcomes_attributed(
        self, *, attribution_hash: str, grounding_succeeded: bool,
    ) -> None:
        self._require(CampaignState.OUTCOME_WINDOWS_CREATED)
        if not grounding_succeeded:
            self.state = CampaignState.CAMPAIGN_FAILED
            raise RuntimeError("attribution failure blocks signed calibration")
        if not attribution_hash:
            raise ValueError("attribution hash required")
        self.calibration_integrity["attributions"] = attribution_hash
        self.state = CampaignState.OUTCOMES_ATTRIBUTED

    def publish_capsules(
        self, *, capsule_manifest_reference: str,
        extraction_succeeded: bool, zero_capsule_manifest: bool = False,
    ) -> StoreTransaction:
        self._require(CampaignState.CAPSULE_EXTRACTION_RUNNING)
        if not extraction_succeeded:
            self.state = CampaignState.CAMPAIGN_FAILED
            raise RuntimeError("capsule extraction failed; semantic learning blocked")
        if not capsule_manifest_reference:
            raise ValueError("published or explicit zero-capsule manifest is required")
        self.capsule_manifest_reference = capsule_manifest_reference
        assert self._completed_provenance is not None
        assert self.input_view is not None
        assert self.task_id is not None and self.task_stream_position is not None
        self.state = CampaignState.CAPSULES_PUBLISHED
        self.transaction = self.store.begin_post_task_transaction(
            task_id=self.task_id,
            task_stream_position=self.task_stream_position,
            task_outcome_reference=self._completed_provenance["task_outcome_reference"],
            trajectory_hash=self._completed_provenance["trajectory_hash"],
            binding_audit_hash=self._completed_provenance["binding_audit_hash"],
            input_snapshot_id=self.input_view.snapshot_id,
        )
        return self.transaction

    def start_learner(self) -> None:
        self._require(CampaignState.CAPSULES_PUBLISHED)
        self.state = CampaignState.LEARNER_RUNNING

    def mark_mutations_proposed(self, *, learner_succeeded: bool) -> None:
        self._require(CampaignState.LEARNER_RUNNING)
        if not learner_succeeded:
            self.state = CampaignState.CAMPAIGN_FAILED
            raise RuntimeError("learner failed; Store mutation blocked")
        self.state = CampaignState.MUTATIONS_PROPOSED

    def mark_mutations_adjudicated(self, *, adjudication_succeeded: bool) -> None:
        self._require(CampaignState.MUTATIONS_PROPOSED)
        if not adjudication_succeeded:
            self.state = CampaignState.CAMPAIGN_FAILED
            raise RuntimeError("mutation adjudication failed; Store mutation blocked")
        self.state = CampaignState.MUTATIONS_ADJUDICATED

    def stage_learning(
        self,
        *,
        evidence: Iterable[ExperienceEvidenceRecord] = (),
        binding_outcomes: Iterable[BindingOutcomeRecord] = (),
        mutations: Iterable[ExperienceMutationProposal] = (),
    ) -> None:
        self._require(CampaignState.MUTATIONS_ADJUDICATED, CampaignState.LEARNING_STAGED)
        assert self.transaction is not None
        for item in evidence:
            self.transaction.stage_evidence(item)
        for item in binding_outcomes:
            self.transaction.stage_binding_outcome(item)
        for item in mutations:
            self.transaction.stage_mutation(item)
        self.state = CampaignState.LEARNING_STAGED

    def commit_store(self) -> StoreSnapshot:
        self._require(
            CampaignState.MUTATIONS_ADJUDICATED,
            CampaignState.LEARNING_STAGED,
        )
        assert self.transaction is not None
        try:
            snapshot = self.transaction.commit()
        except Exception:
            self.state = CampaignState.CAMPAIGN_FAILED
            raise
        self.state = CampaignState.STORE_COMMITTED
        return snapshot

    def ready_next_task(self) -> None:
        self._require(CampaignState.STORE_COMMITTED)
        self.state = CampaignState.NEXT_TASK_READY

    def complete_campaign(self) -> None:
        self._require(
            CampaignState.CAMPAIGN_INITIALIZED,
            CampaignState.STORE_COMMITTED,
            CampaignState.NEXT_TASK_READY,
        )
        self.state = CampaignState.CAMPAIGN_COMPLETED

    def fail_campaign(self) -> None:
        self.state = CampaignState.CAMPAIGN_FAILED

    def _require(self, *states: CampaignState) -> None:
        if self.state not in states:
            raise RuntimeError(
                f"state {self.state.value} not in {[item.value for item in states]}"
            )


@dataclass
class ContinualTaskBoundary:
    """Interaction-1 compatibility facade; new code should use ContinualCampaign."""

    session: TaskStoreSession

    @classmethod
    def start(
        cls, store: EvolvingBindingExperienceStore, task_id: str
    ) -> "ContinualTaskBoundary":
        return cls(store.begin_task(task_id))

    @property
    def input_snapshot(self) -> StoreSnapshot:
        return self.session.input_snapshot

    def runtime_provider(self) -> LearnedBindingExperienceProvider:
        return LearnedBindingExperienceProvider(self.session)

    def stage_learner_output(
        self, experiences: Iterable[BindingExperienceRecord]
    ) -> None:
        self.session.stage(experiences)

    def finish_task(self) -> StoreSnapshot:
        return self.session.complete()
