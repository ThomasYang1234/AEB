"""Durable, versioned Binding Experience Store for continual AEB.

The store validates and persists learner proposals.  It deliberately contains
no semantic learner, activation policy, or binding policy.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4

from .learned_experience import (
    BINDING_OUTCOME_SCHEMA_VERSION,
    EVIDENCE_SCHEMA_VERSION,
    LEARNED_EXPERIENCE_PRODUCER_VERSION,
    LEARNED_EXPERIENCE_SCHEMA_VERSION,
    MUTATION_SCHEMA_VERSION,
    SNAPSHOT_MANIFEST_SCHEMA_VERSION,
    TASK_COMMIT_SCHEMA_VERSION,
    BindingExperienceRecord,
    BindingOutcomeRecord,
    ExperienceEvidenceRecord,
    ExperienceMutationProposal,
    LearnedExperienceLifecycle,
    MutationOperation,
    StoreSnapshotManifest,
    TaskCommitManifest,
    validate_persistent_transition,
)
from .schemas import BindingAction, canonical_json, stable_hash


STORE_SCHEMA_VERSION = "aeb.evolving_binding_experience_store.v2"
STORE_METADATA_SCHEMA_VERSION = "aeb.evolving_store_metadata.v2"
INDEX_SCHEMA_VERSION = "aeb.evolving_store_indexes.v1"
RECORD_REFS_SCHEMA_VERSION = "aeb.evolving_store_record_refs.v1"
DEFAULT_SOURCE_DENYLIST = (
    "reasoningbank", "canonical_seed", "canonical-seed", "oracle",
    "manual_insert", "manually_inserted", "frozenreasoningbank", "test_fixture",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _snapshot_id(sequence: int) -> str:
    return f"M_{sequence:06d}"


def _json_bytes(value: Any) -> bytes:
    return (canonical_json(value) + "\n").encode()


def _fsync_dir(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        # Some filesystems do not permit directory fsync. File fsync still ran.
        pass


def _atomic_json(path: Path, value: Any, *, immutable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    with temporary.open("wb") as handle:
        handle.write(_json_bytes(value))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_dir(path.parent)
    if immutable:
        os.chmod(path, 0o444)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid or unreadable store JSON: {path}") from exc


def _manifest_hash(raw: Mapping[str, Any]) -> str:
    payload = dict(raw)
    payload["snapshot_hash"] = ""
    return stable_hash(payload)


def _tokens(value: Any) -> tuple[str, ...]:
    text = canonical_json(value).lower()
    token = ""
    output: set[str] = set()
    for char in text:
        if char.isalnum() or char in {"_", "-"}:
            token += char
        elif token:
            if len(token) > 1:
                output.add(token)
            token = ""
    if token and len(token) > 1:
        output.add(token)
    return tuple(sorted(output))


@dataclass(frozen=True)
class StoreSnapshot:
    manifest: StoreSnapshotManifest
    path: Path
    experiences: tuple[BindingExperienceRecord, ...]
    evidence_record_ids: tuple[str, ...]
    binding_outcome_record_ids: tuple[str, ...]
    mutation_ids: tuple[str, ...]
    indexes: Mapping[str, Any]

    @property
    def snapshot_id(self) -> str:
        return self.manifest.snapshot_id

    @property
    def sequence(self) -> int:
        return self.manifest.snapshot_sequence

    @property
    def parent_snapshot_id(self) -> str | None:
        return self.manifest.parent_snapshot_id

    @property
    def completed_task_id(self) -> str | None:
        return self.manifest.task_id

    @property
    def sha256(self) -> str:
        return self.manifest.snapshot_hash


class StoreReadView:
    """Immutable, deterministic view over one committed snapshot."""

    def __init__(self, store: "EvolvingBindingExperienceStore", snapshot: StoreSnapshot):
        self._store = store
        self.snapshot = snapshot
        self.snapshot_id = snapshot.snapshot_id
        self.snapshot_hash = snapshot.sha256
        self._by_id = {item.experience_id: item for item in snapshot.experiences}

    @property
    def experiences(self) -> tuple[BindingExperienceRecord, ...]:
        return self.snapshot.experiences

    def get_experience(
        self, experience_id: str, version: int | None = None
    ) -> BindingExperienceRecord | None:
        if version is None:
            return self._by_id.get(experience_id)
        return self._store._load_experience(experience_id, version)

    def list_experiences(
        self,
        lifecycle: LearnedExperienceLifecycle | str | None = None,
        *,
        include_retired: bool = True,
    ) -> tuple[BindingExperienceRecord, ...]:
        status = LearnedExperienceLifecycle(lifecycle) if lifecycle else None
        return tuple(
            item for item in self.experiences
            if (status is None or item.lifecycle_status is status)
            and (include_retired or item.lifecycle_status is not LearnedExperienceLifecycle.RETIRED)
        )

    def _from_index(self, name: str, key: str) -> tuple[BindingExperienceRecord, ...]:
        ids = self.snapshot.indexes.get(name, {}).get(key, [])
        return tuple(self._by_id[item] for item in ids if item in self._by_id)

    def query_by_benchmark_scope(self, benchmark: str) -> tuple[BindingExperienceRecord, ...]:
        return self._from_index("benchmark_scope", benchmark)

    def query_by_target_scope(self, scope: str) -> tuple[BindingExperienceRecord, ...]:
        return self._from_index("target_scope", scope)

    def query_by_trigger_features(
        self, features: Iterable[str]
    ) -> tuple[BindingExperienceRecord, ...]:
        ids: set[str] = set()
        index = self.snapshot.indexes.get("trigger_features", {})
        for feature in sorted(set(features)):
            ids.update(index.get(feature.lower(), []))
        return tuple(self._by_id[item] for item in sorted(ids))

    def query_by_supported_action(
        self, action: BindingAction | str
    ) -> tuple[BindingExperienceRecord, ...]:
        return self._from_index("supported_action", BindingAction(action).value)

    def query_candidate_pool(
        self,
        *,
        benchmark: str | None = None,
        target_scope: str | None = None,
        trigger_features: Iterable[str] = (),
        supported_action: BindingAction | str | None = None,
        lifecycles: Iterable[LearnedExperienceLifecycle | str] = (
            LearnedExperienceLifecycle.CANDIDATE,
            LearnedExperienceLifecycle.ACTIVE,
            LearnedExperienceLifecycle.WEAKENED,
        ),
        limit: int | None = None,
    ) -> tuple[BindingExperienceRecord, ...]:
        allowed = {LearnedExperienceLifecycle(item) for item in lifecycles}
        candidates = {
            item.experience_id: item for item in self.experiences
            if item.lifecycle_status in allowed
        }
        filters: list[set[str]] = []
        if benchmark is not None:
            filters.append({x.experience_id for x in self.query_by_benchmark_scope(benchmark)})
        if target_scope is not None:
            filters.append({x.experience_id for x in self.query_by_target_scope(target_scope)})
        trigger_features = tuple(trigger_features)
        if trigger_features:
            filters.append({x.experience_id for x in self.query_by_trigger_features(trigger_features)})
        if supported_action is not None:
            filters.append({x.experience_id for x in self.query_by_supported_action(supported_action)})
        if filters:
            eligible = set.intersection(*filters)
            candidates = {key: value for key, value in candidates.items() if key in eligible}
        ordered = sorted(
            candidates.values(),
            key=lambda item: (-item.confidence, -item.successful_use_count, item.experience_id),
        )
        return tuple(ordered[:limit] if limit is not None else ordered)

    def get_relations(self, experience_id: str) -> dict[str, Any]:
        item = self._by_id.get(experience_id)
        if item is None:
            return {}
        return {
            key: getattr(item, key)
            for key in (
                "duplicate_of", "generalizes", "specializes", "conflicts_with",
                "compatible_with", "supersedes",
            )
        }

    def get_evidence_history(self, experience_id: str) -> tuple[ExperienceEvidenceRecord, ...]:
        item = self._by_id.get(experience_id)
        if item is None:
            return ()
        allowed = set(self.snapshot.evidence_record_ids)
        return tuple(
            record for record in (
                self._store._load_evidence(evidence_id)
                for evidence_id in item.evidence_record_ids
                if evidence_id in allowed
            )
            if record is not None
        )

    def get_binding_outcome_history(
        self, experience_id: str
    ) -> tuple[BindingOutcomeRecord, ...]:
        item = self._by_id.get(experience_id)
        if item is None:
            return ()
        allowed = set(self.snapshot.binding_outcome_record_ids)
        return tuple(
            record for record in (
                self._store._load_outcome(outcome_id)
                for outcome_id in item.binding_outcome_record_ids
                if outcome_id in allowed
            )
            if record is not None
        )

    def get_lineage(self, experience_id: str) -> tuple[dict[str, Any], ...]:
        item = self._by_id.get(experience_id)
        if item is None:
            return ()
        lineage: list[dict[str, Any]] = []
        for version in range(1, item.experience_version + 1):
            record = self._store._load_experience(experience_id, version)
            if record:
                lineage.append({
                    "experience_id": experience_id,
                    "version": version,
                    "content_hash": record.content_hash,
                    "lifecycle": record.lifecycle_status.value,
                    "parent_experience_ids": list(record.parent_experience_ids),
                    "mutation_history_ids": list(record.mutation_history_ids),
                })
        return tuple(lineage)

    def get_snapshot_statistics(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "snapshot_hash": self.snapshot_hash,
            "experience_count": len(self.experiences),
            "lifecycle_counts": dict(self.snapshot.manifest.record_count_by_lifecycle),
            "evidence_record_count": len(self.snapshot.evidence_record_ids),
            "binding_outcome_record_count": len(self.snapshot.binding_outcome_record_ids),
            "mutation_count": len(self.snapshot.mutation_ids),
        }


class StoreTransaction:
    """Post-task staging area. Its contents are never visible to read views."""

    def __init__(
        self,
        store: "EvolvingBindingExperienceStore",
        input_snapshot: StoreSnapshot,
        manifest: TaskCommitManifest,
        path: Path,
    ):
        self.store = store
        self.input_snapshot = input_snapshot
        self.manifest = manifest
        self.path = path
        self._evidence: dict[str, ExperienceEvidenceRecord] = {}
        self._outcomes: dict[str, BindingOutcomeRecord] = {}
        self._mutations: dict[str, ExperienceMutationProposal] = {}
        self._closed = False

    @property
    def transaction_id(self) -> str:
        return self.manifest.transaction_id

    def read_view(self) -> StoreReadView:
        return StoreReadView(self.store, self.input_snapshot)

    def stage_evidence(self, record: ExperienceEvidenceRecord) -> None:
        self._assert_open()
        self.store._validate_authorized_record(record.to_dict())
        self._evidence[record.evidence_id] = record
        self._persist_staged("evidence", record.evidence_id, record.to_dict())

    def stage_binding_outcome(self, record: BindingOutcomeRecord) -> None:
        self._assert_open()
        self.store._validate_authorized_record(record.to_dict())
        self._outcomes[record.binding_outcome_id] = record
        self._persist_staged("binding_outcomes", record.binding_outcome_id, record.to_dict())

    def stage_mutation(self, proposal: ExperienceMutationProposal) -> None:
        self._assert_open()
        if proposal.task_id != self.manifest.task_id:
            raise ValueError("mutation task_id does not match transaction")
        self.store.validate_mutation(proposal, self.read_view(), self)
        self._mutations[proposal.mutation_id] = proposal
        self._persist_staged("mutations", proposal.mutation_id, proposal.to_dict())
        self._rewrite_manifest(commit_status="pending")

    def commit(self) -> StoreSnapshot:
        self._assert_open()
        result = self.store.commit(self)
        self._closed = True
        return result

    def abort(self, reason: str = "explicit_abort") -> None:
        self._assert_open()
        self.store.abort(self, reason)
        self._closed = True

    def _assert_open(self) -> None:
        if self._closed:
            raise RuntimeError("transaction is already closed")

    def _persist_staged(self, category: str, record_id: str, value: Any) -> None:
        _atomic_json(self.path / "staged" / category / f"{record_id}.json", value)

    def _rewrite_manifest(self, **changes: Any) -> None:
        staged = tuple(sorted(self._mutations))
        self.manifest = replace(
            self.manifest,
            staged_mutation_ids=staged,
            **changes,
        )
        _atomic_json(self.path / "commit_manifest.json", self.manifest.to_dict())


class StoreCheckpointManager:
    """Integrity and recovery facade kept separate from semantic store operations."""

    def __init__(self, store: "EvolvingBindingExperienceStore"):
        self.store = store

    def write_immutable_checkpoint(
        self,
        manifest: StoreSnapshotManifest,
        record_refs: Mapping[str, Any],
        indexes: Mapping[str, Any],
        temporary_dir: Path,
    ) -> Path:
        _atomic_json(temporary_dir / "record_refs.json", record_refs, immutable=True)
        _atomic_json(temporary_dir / "indexes.json", indexes, immutable=True)
        _atomic_json(temporary_dir / "manifest.json", manifest.to_dict(), immutable=True)
        _fsync_dir(temporary_dir)
        destination = self.store.snapshots_dir / manifest.snapshot_id
        if destination.exists():
            raise FileExistsError(f"immutable snapshot already exists: {manifest.snapshot_id}")
        os.replace(temporary_dir, destination)
        _fsync_dir(self.store.snapshots_dir)
        os.chmod(destination, 0o555)
        return destination

    def detect_incomplete_transactions(self) -> tuple[str, ...]:
        if not self.store.pending_dir.exists():
            return ()
        return tuple(sorted(path.name for path in self.store.pending_dir.iterdir() if path.is_dir()))

    def verify_hashes(self, snapshot_id: str) -> dict[str, Any]:
        return self.store.verify_integrity(snapshot_id)

    def restore_latest_clean_snapshot(self) -> StoreSnapshot:
        return self.store.recover_latest_clean_snapshot()


class EvolvingBindingExperienceStore:
    """AEB-only persistent store with immutable snapshots and fail-closed commits."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.metadata_path = self.root / "store_metadata.json"
        self.legacy_manifest_path = self.root / "store_manifest.json"
        self.snapshots_dir = self.root / "snapshots"
        self.records_dir = self.root / "records"
        self.experience_dir = self.records_dir / "experiences"
        self.evidence_dir = self.records_dir / "evidence"
        self.outcomes_dir = self.records_dir / "binding_outcomes"
        self.mutations_dir = self.records_dir / "mutations"
        self.transactions_dir = self.root / "transactions"
        self.pending_dir = self.transactions_dir / "pending"
        self.committed_dir = self.transactions_dir / "committed"
        self.aborted_dir = self.transactions_dir / "aborted"
        self.integrity_dir = self.root / "integrity"
        self.checkpoints = StoreCheckpointManager(self)

    @property
    def manifest_path(self) -> Path:
        """Compatibility alias for callers that inspected Interaction-1 metadata."""
        return self.metadata_path

    @classmethod
    def initialize_empty(
        cls,
        root: str | Path,
        *,
        benchmark: str = "unspecified",
        campaign_id: str = "unassigned_campaign",
        run_id: str = "unassigned_run",
        config_hash: str = "unconfigured",
        code_hash: str = "unrecorded",
        learner_version: str = "deferred",
        policy_version: str = "deferred",
        test_mode: bool = False,
    ) -> "EvolvingBindingExperienceStore":
        store = cls(root)
        if store.root.exists() and any(store.root.iterdir()):
            raise FileExistsError(f"store already exists: {store.root}")
        for path in (
            store.snapshots_dir, store.experience_dir, store.evidence_dir,
            store.outcomes_dir, store.mutations_dir, store.pending_dir,
            store.committed_dir, store.aborted_dir, store.integrity_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        refs = {
            "schema_version": RECORD_REFS_SCHEMA_VERSION,
            "experiences": {},
            "evidence": [],
            "binding_outcomes": [],
            "mutations": [],
            "record_hashes": {
                "experiences": {}, "evidence": {},
                "binding_outcomes": {}, "mutations": {},
            },
        }
        indexes = store._build_indexes(())
        raw_manifest = {
            "snapshot_id": _snapshot_id(0),
            "schema_version": SNAPSHOT_MANIFEST_SCHEMA_VERSION,
            "snapshot_sequence": 0,
            "parent_snapshot_id": None,
            "parent_snapshot_hash": None,
            "snapshot_hash": "",
            "task_id": None,
            "task_stream_position": 0,
            "benchmark": benchmark,
            "campaign_id": campaign_id,
            "run_id": run_id,
            "store_schema_version": STORE_SCHEMA_VERSION,
            "learner_version": learner_version,
            "policy_version": policy_version,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "experience_versions": {},
            "mutation_ids": [],
            "record_count_by_lifecycle": {item.value: 0 for item in LearnedExperienceLifecycle},
            "evidence_record_count": 0,
            "binding_outcome_record_count": 0,
            "mutation_count": 0,
            "created_at": _now(),
            "clean_commit": True,
            "integrity_status": "verified",
        }
        raw_manifest["snapshot_hash"] = _manifest_hash(raw_manifest)
        manifest = StoreSnapshotManifest.from_dict(raw_manifest)
        temporary = store.snapshots_dir / f".{manifest.snapshot_id}.{uuid4().hex}.tmp"
        temporary.mkdir()
        store.checkpoints.write_immutable_checkpoint(manifest, refs, indexes, temporary)
        metadata = {
            "schema_version": STORE_METADATA_SCHEMA_VERSION,
            "store_schema_version": STORE_SCHEMA_VERSION,
            "initial_state": "M_0_empty",
            "initial_snapshot_id": manifest.snapshot_id,
            "current_snapshot_id": manifest.snapshot_id,
            "current_snapshot_hash": manifest.snapshot_hash,
            "benchmark": benchmark,
            "campaign_id": campaign_id,
            "run_id": run_id,
            "config_hash": config_hash,
            "code_hash": code_hash,
            "learner_version": learner_version,
            "policy_version": policy_version,
            "test_mode": bool(test_mode),
            "online_writes_during_task": False,
            "created_at": _now(),
        }
        _atomic_json(store.metadata_path, metadata)
        return store

    @classmethod
    def open(cls, root: str | Path) -> "EvolvingBindingExperienceStore":
        store = cls(root)
        if store.legacy_manifest_path.exists() and not store.metadata_path.exists():
            raise ValueError(
                "incompatible Interaction-1/paper_grade_runtime_v1 store; "
                "silent migration is forbidden"
            )
        store._metadata()
        incomplete = store.checkpoints.detect_incomplete_transactions()
        if incomplete:
            # Detection is intentionally non-mutating. Call recover explicitly.
            store._write_integrity_observation("interrupted_transactions", {
                "detected_at": _now(), "transaction_ids": list(incomplete)
            })
        return store

    def _metadata(self) -> dict[str, Any]:
        if not self.metadata_path.exists():
            raise ValueError("not an EvolvingBindingExperienceStore")
        data = _read_json(self.metadata_path)
        if (
            data.get("schema_version") != STORE_METADATA_SCHEMA_VERSION
            or data.get("store_schema_version") != STORE_SCHEMA_VERSION
        ):
            raise ValueError(
                "AEB provider accepts only the corrected evolving store; "
                "ReasoningBank, canonical seed, and legacy stores are incompatible"
            )
        return data

    def open_snapshot(self, snapshot_id: str | None = None) -> StoreReadView:
        return StoreReadView(self, self.load_snapshot(snapshot_id))

    def load_snapshot(self, snapshot_id: str | None = None) -> StoreSnapshot:
        metadata = self._metadata()
        target = snapshot_id or metadata["current_snapshot_id"]
        path = self.snapshots_dir / target
        raw_manifest = _read_json(path / "manifest.json")
        manifest = StoreSnapshotManifest.from_dict(raw_manifest)
        refs = _read_json(path / "record_refs.json")
        indexes = _read_json(path / "indexes.json")
        experiences: list[BindingExperienceRecord] = []
        for experience_id, version in sorted(refs.get("experiences", {}).items()):
            record = self._load_experience(experience_id, int(version))
            if record is None:
                raise ValueError(
                    f"missing experience record {experience_id} v{version} "
                    f"referenced by {target}"
                )
            experiences.append(record)
        return StoreSnapshot(
            manifest=manifest,
            path=path,
            experiences=tuple(experiences),
            evidence_record_ids=tuple(refs.get("evidence", [])),
            binding_outcome_record_ids=tuple(refs.get("binding_outcomes", [])),
            mutation_ids=tuple(refs.get("mutations", [])),
            indexes=indexes,
        )

    def current_snapshot(self) -> StoreSnapshot:
        return self.load_snapshot()

    def list_snapshots(self) -> tuple[StoreSnapshotManifest, ...]:
        output = []
        for path in sorted(self.snapshots_dir.glob("M_[0-9][0-9][0-9][0-9][0-9][0-9]")):
            output.append(StoreSnapshotManifest.from_dict(_read_json(path / "manifest.json")))
        return tuple(sorted(output, key=lambda item: item.snapshot_sequence))

    def begin_post_task_transaction(
        self,
        *,
        task_id: str,
        task_stream_position: int,
        task_outcome_reference: str,
        trajectory_hash: str,
        binding_audit_hash: str,
        input_snapshot_id: str | None = None,
        task_completed: bool = True,
        resume_of_transaction_id: str | None = None,
    ) -> StoreTransaction:
        if not task_completed:
            raise ValueError("store transactions may begin only after task completion")
        if not all((task_id, task_outcome_reference, trajectory_hash, binding_audit_hash)):
            raise ValueError("complete task provenance is required")
        current = self.current_snapshot()
        expected = input_snapshot_id or current.snapshot_id
        if expected != current.snapshot_id:
            raise RuntimeError("transaction input must be the current verified snapshot")
        if task_stream_position != current.manifest.task_stream_position + 1:
            raise ValueError("task_stream_position must advance exactly by one")
        for manifest in self._committed_manifests():
            if (
                manifest.task_id == task_id
                or manifest.task_stream_position == task_stream_position
            ):
                if not resume_of_transaction_id or resume_of_transaction_id != manifest.transaction_id:
                    raise RuntimeError("duplicate task-stream commit rejected")
        transaction_id = f"tx_{task_stream_position:06d}_{stable_hash({'task_id': task_id, 'input': expected, 'nonce': uuid4().hex})[:16]}"
        path = self.pending_dir / transaction_id
        path.mkdir(parents=True)
        manifest = TaskCommitManifest(
            transaction_id=transaction_id,
            schema_version=TASK_COMMIT_SCHEMA_VERSION,
            input_snapshot_id=current.snapshot_id,
            output_snapshot_id=None,
            task_id=task_id,
            task_stream_position=task_stream_position,
            staged_mutation_ids=(),
            accepted_mutation_ids=(),
            rejected_mutation_ids=(),
            rejection_reasons={},
            task_outcome_reference=task_outcome_reference,
            trajectory_hash=trajectory_hash,
            binding_audit_hash=binding_audit_hash,
            started_at=_now(),
            committed_at=None,
            commit_status="pending",
            resume_of_transaction_id=resume_of_transaction_id,
        )
        _atomic_json(path / "commit_manifest.json", manifest.to_dict())
        return StoreTransaction(self, current, manifest, path)

    def validate_mutation(
        self,
        proposal: ExperienceMutationProposal,
        read_view: StoreReadView | None = None,
        transaction: StoreTransaction | None = None,
    ) -> BindingExperienceRecord | None:
        view = read_view or self.open_snapshot()
        if proposal.schema_version != MUTATION_SCHEMA_VERSION:
            raise ValueError("unsupported mutation schema")
        self._validate_authorized_record(proposal.to_dict())
        for target_id, expected_version in sorted(proposal.expected_parent_versions.items()):
            current = view.get_experience(target_id)
            if current is None or current.experience_version != expected_version:
                raise ValueError(f"optimistic version mismatch for {target_id}")
        missing_targets = [
            target for target in proposal.target_experience_ids
            if view.get_experience(target) is None
        ]
        if missing_targets:
            raise ValueError(f"unknown mutation target(s): {missing_targets}")
        proposed = (
            BindingExperienceRecord.from_dict(proposal.proposed_record)
            if proposal.proposed_record is not None else None
        )
        if proposed is not None:
            self._validate_authorized_record(proposed.to_dict())
            if proposal.operation is MutationOperation.CREATE:
                if view.get_experience(proposed.experience_id) is not None:
                    raise ValueError("CREATE experience_id already exists")
                if proposed.experience_version != 1:
                    raise ValueError("CREATE must start at experience_version 1")
                if proposed.originating_snapshot_id != view.snapshot_id:
                    raise ValueError("CREATE originating_snapshot_id must equal input snapshot")
            else:
                if proposed.experience_id not in proposal.target_experience_ids:
                    raise ValueError("proposed record must preserve a target identity")
                previous = view.get_experience(proposed.experience_id)
                assert previous is not None
                validate_persistent_transition(previous, proposed)
            duplicate = next(
                (
                    item for item in view.experiences
                    if item.semantic_identity_key == proposed.semantic_identity_key
                    and item.experience_id != proposed.experience_id
                ),
                None,
            )
            explicit_duplicate = (
                proposal.operation is MutationOperation.MERGE
                or proposed.duplicate_of is not None
                or duplicate is None
            )
            if not explicit_duplicate:
                raise ValueError(
                    f"duplicate semantic identity requires MERGE or duplicate relation: "
                    f"{duplicate.experience_id}"
                )
            if proposal.operation in {
                MutationOperation.MERGE, MutationOperation.GENERALIZE,
                MutationOperation.SPECIALIZE,
            } and not proposed.parent_experience_ids:
                raise ValueError(f"{proposal.operation.value} requires explicit parent lineage")
            if proposal.operation is MutationOperation.RETIRE:
                if proposed.lifecycle_status is not LearnedExperienceLifecycle.RETIRED:
                    raise ValueError("RETIRE must produce retired lifecycle")
        if transaction is not None:
            evidence_available = (
                set(view.snapshot.evidence_record_ids) | set(transaction._evidence)
            )
            outcomes_available = (
                set(view.snapshot.binding_outcome_record_ids) | set(transaction._outcomes)
            )
            if not set(proposal.evidence_record_ids) <= evidence_available:
                raise ValueError("mutation references unavailable evidence")
            if not set(proposal.binding_outcome_record_ids) <= outcomes_available:
                raise ValueError("mutation references unavailable binding outcomes")
        return proposed

    def stage_mutation(
        self, transaction: StoreTransaction, proposal: ExperienceMutationProposal
    ) -> None:
        transaction.stage_mutation(proposal)

    def commit(self, transaction: StoreTransaction) -> StoreSnapshot:
        if transaction.store is not self:
            raise ValueError("foreign transaction")
        current = self.current_snapshot()
        if current.snapshot_id != transaction.input_snapshot.snapshot_id:
            raise RuntimeError("store advanced while transaction was pending")
        accepted: list[str] = []
        records = {item.experience_id: item for item in current.experiences}
        for proposal in sorted(transaction._mutations.values(), key=lambda item: item.mutation_id):
            proposed = self.validate_mutation(proposal, transaction.read_view(), transaction)
            if proposed is not None:
                records[proposed.experience_id] = proposed
            accepted.append(proposal.mutation_id)
        self._validate_record_set(records.values())
        sequence = current.sequence + 1
        snapshot_id = _snapshot_id(sequence)
        refs = {
            "schema_version": RECORD_REFS_SCHEMA_VERSION,
            "experiences": {
                key: records[key].experience_version for key in sorted(records)
            },
            "evidence": sorted(set(current.evidence_record_ids) | set(transaction._evidence)),
            "binding_outcomes": sorted(
                set(current.binding_outcome_record_ids) | set(transaction._outcomes)
            ),
            "mutations": sorted(set(current.mutation_ids) | set(transaction._mutations)),
        }
        refs["record_hashes"] = {
            "experiences": {
                f"{key}@{records[key].experience_version}":
                    stable_hash(records[key].to_dict())
                for key in sorted(records)
            },
            "evidence": {
                record_id: stable_hash(
                    (
                        transaction._evidence[record_id].to_dict()
                        if record_id in transaction._evidence
                        else self._load_evidence(record_id).to_dict()
                    )
                )
                for record_id in refs["evidence"]
            },
            "binding_outcomes": {
                record_id: stable_hash(
                    (
                        transaction._outcomes[record_id].to_dict()
                        if record_id in transaction._outcomes
                        else self._load_outcome(record_id).to_dict()
                    )
                )
                for record_id in refs["binding_outcomes"]
            },
            "mutations": {
                record_id: stable_hash(
                    (
                        transaction._mutations[record_id].to_dict()
                        if record_id in transaction._mutations
                        else ExperienceMutationProposal.from_dict(
                            _read_json(self.mutations_dir / f"{record_id}.json")
                        ).to_dict()
                    )
                )
                for record_id in refs["mutations"]
            },
        }
        indexes = self._build_indexes(records.values())
        lifecycle_counts = {
            lifecycle.value: sum(
                item.lifecycle_status is lifecycle for item in records.values()
            )
            for lifecycle in LearnedExperienceLifecycle
        }
        raw_manifest = {
            "snapshot_id": snapshot_id,
            "schema_version": SNAPSHOT_MANIFEST_SCHEMA_VERSION,
            "snapshot_sequence": sequence,
            "parent_snapshot_id": current.snapshot_id,
            "parent_snapshot_hash": current.sha256,
            "snapshot_hash": "",
            "task_id": transaction.manifest.task_id,
            "task_stream_position": transaction.manifest.task_stream_position,
            "benchmark": current.manifest.benchmark,
            "campaign_id": current.manifest.campaign_id,
            "run_id": current.manifest.run_id,
            "store_schema_version": STORE_SCHEMA_VERSION,
            "learner_version": self._metadata()["learner_version"],
            "policy_version": self._metadata()["policy_version"],
            "config_hash": self._metadata()["config_hash"],
            "code_hash": self._metadata()["code_hash"],
            "experience_versions": refs["experiences"],
            "mutation_ids": accepted,
            "record_count_by_lifecycle": lifecycle_counts,
            "evidence_record_count": len(refs["evidence"]),
            "binding_outcome_record_count": len(refs["binding_outcomes"]),
            "mutation_count": len(accepted),
            "created_at": _now(),
            "clean_commit": True,
            "integrity_status": "verified",
        }
        raw_manifest["snapshot_hash"] = _manifest_hash(raw_manifest)
        manifest = StoreSnapshotManifest.from_dict(raw_manifest)

        # Persist immutable records first. They remain unreachable if publication
        # is interrupted and integrity reports them as unreferenced.
        for record in transaction._evidence.values():
            self._write_immutable_record(
                self.evidence_dir / f"{record.evidence_id}.json", record.to_dict()
            )
        for record in transaction._outcomes.values():
            self._write_immutable_record(
                self.outcomes_dir / f"{record.binding_outcome_id}.json", record.to_dict()
            )
        for proposal in transaction._mutations.values():
            self._write_immutable_record(
                self.mutations_dir / f"{proposal.mutation_id}.json", proposal.to_dict()
            )
        for record in records.values():
            if record.experience_id in {
                item.experience_id
                for item in (
                    BindingExperienceRecord.from_dict(p.proposed_record)
                    for p in transaction._mutations.values()
                    if p.proposed_record is not None
                )
            }:
                path = (
                    self.experience_dir / record.experience_id
                    / f"v{record.experience_version:06d}.json"
                )
                self._write_immutable_record(path, record.to_dict())

        temporary_snapshot = self.snapshots_dir / f".{snapshot_id}.{uuid4().hex}.tmp"
        temporary_snapshot.mkdir()
        self.checkpoints.write_immutable_checkpoint(
            manifest, refs, indexes, temporary_snapshot
        )
        report = self.verify_integrity(snapshot_id)
        if not report["valid"]:
            quarantine = self.integrity_dir / "quarantine"
            quarantine.mkdir(parents=True, exist_ok=True)
            os.replace(
                self.snapshots_dir / snapshot_id,
                quarantine / f"{snapshot_id}.{transaction.transaction_id}",
            )
            failed_manifest = replace(
                transaction.manifest,
                staged_mutation_ids=tuple(sorted(transaction._mutations)),
                rejected_mutation_ids=tuple(sorted(transaction._mutations)),
                rejection_reasons={
                    item: "integrity_validation_failed"
                    for item in sorted(transaction._mutations)
                },
                committed_at=_now(),
                commit_status="quarantined",
            )
            _atomic_json(
                transaction.path / "commit_manifest.json",
                failed_manifest.to_dict(),
            )
            os.replace(
                transaction.path,
                self.aborted_dir / transaction.transaction_id,
            )
            raise RuntimeError(
                f"candidate snapshot failed integrity: {report['errors']}"
            )
        commit_manifest = replace(
            transaction.manifest,
            output_snapshot_id=snapshot_id,
            staged_mutation_ids=tuple(sorted(transaction._mutations)),
            accepted_mutation_ids=tuple(accepted),
            committed_at=_now(),
            commit_status="committed",
        )
        _atomic_json(transaction.path / "commit_manifest.json", commit_manifest.to_dict())
        destination = self.committed_dir / transaction.transaction_id
        os.replace(transaction.path, destination)
        _fsync_dir(self.committed_dir)

        metadata = self._metadata()
        metadata["current_snapshot_id"] = snapshot_id
        metadata["current_snapshot_hash"] = manifest.snapshot_hash
        metadata["updated_at"] = _now()
        _atomic_json(self.metadata_path, metadata)
        transaction.manifest = commit_manifest
        return self.load_snapshot(snapshot_id)

    def abort(self, transaction: StoreTransaction, reason: str = "explicit_abort") -> None:
        if transaction.store is not self:
            raise ValueError("foreign transaction")
        manifest = replace(
            transaction.manifest,
            staged_mutation_ids=tuple(sorted(transaction._mutations)),
            rejected_mutation_ids=tuple(sorted(transaction._mutations)),
            rejection_reasons={
                mutation_id: reason for mutation_id in sorted(transaction._mutations)
            },
            committed_at=_now(),
            commit_status="aborted",
        )
        _atomic_json(transaction.path / "commit_manifest.json", manifest.to_dict())
        os.replace(transaction.path, self.aborted_dir / transaction.transaction_id)
        _fsync_dir(self.aborted_dir)
        transaction.manifest = manifest

    def verify_integrity(self, snapshot_id: str | None = None) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []
        manifests = self.list_snapshots()
        if not manifests:
            return {"valid": False, "errors": ["no snapshots"], "warnings": []}
        seen_sequences: set[int] = set()
        previous: StoreSnapshotManifest | None = None
        for manifest in manifests:
            if manifest.snapshot_sequence in seen_sequences:
                errors.append(f"duplicate snapshot sequence {manifest.snapshot_sequence}")
            seen_sequences.add(manifest.snapshot_sequence)
            if _manifest_hash(manifest.to_dict()) != manifest.snapshot_hash:
                errors.append(f"snapshot hash mismatch: {manifest.snapshot_id}")
            if previous is None:
                if (
                    manifest.snapshot_id != _snapshot_id(0)
                    or manifest.parent_snapshot_id is not None
                    or manifest.experience_versions
                ):
                    errors.append("M_0 must be empty and parentless")
            else:
                if manifest.parent_snapshot_id != previous.snapshot_id:
                    errors.append(f"broken parent id: {manifest.snapshot_id}")
                if manifest.parent_snapshot_hash != previous.snapshot_hash:
                    errors.append(f"broken parent hash: {manifest.snapshot_id}")
                if manifest.task_stream_position != previous.task_stream_position + 1:
                    errors.append(f"task-stream position regression/gap: {manifest.snapshot_id}")
            try:
                snapshot = self.load_snapshot(manifest.snapshot_id)
            except ValueError as exc:
                errors.append(str(exc))
                previous = manifest
                continue
            expected_counts = {
                lifecycle.value: sum(
                    item.lifecycle_status is lifecycle for item in snapshot.experiences
                )
                for lifecycle in LearnedExperienceLifecycle
            }
            if expected_counts != manifest.record_count_by_lifecycle:
                errors.append(f"lifecycle count mismatch: {manifest.snapshot_id}")
            if self._build_indexes(snapshot.experiences) != snapshot.indexes:
                errors.append(f"index mismatch: {manifest.snapshot_id}")
            refs = _read_json(snapshot.path / "record_refs.json")
            parent_mutations: set[str] = set()
            if manifest.parent_snapshot_id:
                parent_refs = _read_json(
                    self.snapshots_dir / manifest.parent_snapshot_id
                    / "record_refs.json"
                )
                parent_mutations = set(parent_refs.get("mutations", []))
            introduced_mutations = tuple(sorted(
                set(refs.get("mutations", [])) - parent_mutations
            ))
            if introduced_mutations != tuple(sorted(manifest.mutation_ids)):
                errors.append(f"mutation manifest mismatch: {manifest.snapshot_id}")
            if manifest.mutation_count != len(manifest.mutation_ids):
                errors.append(f"mutation count mismatch: {manifest.snapshot_id}")
            if len(refs.get("evidence", [])) != manifest.evidence_record_count:
                errors.append(f"evidence count mismatch: {manifest.snapshot_id}")
            if len(refs.get("binding_outcomes", [])) != manifest.binding_outcome_record_count:
                errors.append(f"binding outcome count mismatch: {manifest.snapshot_id}")
            hashes = refs.get("record_hashes", {})
            for item in snapshot.experiences:
                key = f"{item.experience_id}@{item.experience_version}"
                if hashes.get("experiences", {}).get(key) != stable_hash(item.to_dict()):
                    errors.append(
                        f"experience record hash mismatch: {manifest.snapshot_id}:{key}"
                    )
            for category, ids, directory, loader in (
                ("evidence", refs.get("evidence", []), self.evidence_dir,
                 ExperienceEvidenceRecord.from_dict),
                ("binding_outcomes", refs.get("binding_outcomes", []), self.outcomes_dir,
                 BindingOutcomeRecord.from_dict),
                ("mutations", refs.get("mutations", []), self.mutations_dir,
                 ExperienceMutationProposal.from_dict),
            ):
                for record_id in ids:
                    path = directory / f"{record_id}.json"
                    if not path.exists():
                        errors.append(
                            f"missing {category} record: {manifest.snapshot_id}:{record_id}"
                        )
                        continue
                    try:
                        raw_record = _read_json(path)
                        loader(raw_record)
                        if hashes.get(category, {}).get(record_id) != stable_hash(raw_record):
                            errors.append(
                                f"{category} record hash mismatch: "
                                f"{manifest.snapshot_id}:{record_id}"
                            )
                    except ValueError as exc:
                        errors.append(str(exc))
            for item in snapshot.experiences:
                try:
                    self._validate_authorized_record(item.to_dict())
                except ValueError as exc:
                    errors.append(f"unauthorized record {item.experience_id}: {exc}")
            previous = manifest
        referenced_paths: set[Path] = set()
        for manifest in manifests:
            try:
                snapshot = self.load_snapshot(manifest.snapshot_id)
            except ValueError:
                continue
            for item in snapshot.experiences:
                referenced_paths.add(
                    self.experience_dir / item.experience_id
                    / f"v{item.experience_version:06d}.json"
                )
            referenced_paths.update(
                self.evidence_dir / f"{item}.json"
                for item in snapshot.evidence_record_ids
            )
            referenced_paths.update(
                self.outcomes_dir / f"{item}.json"
                for item in snapshot.binding_outcome_record_ids
            )
            referenced_paths.update(
                self.mutations_dir / f"{item}.json"
                for item in snapshot.mutation_ids
            )
        all_record_paths = set(self.records_dir.glob("**/*.json"))
        for path in sorted(all_record_paths - referenced_paths):
            errors.append(f"unknown/unreferenced record: {path.relative_to(self.root)}")
        target = snapshot_id or self._metadata()["current_snapshot_id"]
        if target not in {item.snapshot_id for item in manifests}:
            errors.append(f"unknown requested snapshot: {target}")
        incomplete = self.checkpoints.detect_incomplete_transactions()
        if incomplete:
            warnings.append(f"incomplete transactions quarantined: {', '.join(incomplete)}")
        report = {
            "valid": not errors,
            "snapshot_id": target,
            "snapshot_count": len(manifests),
            "latest_clean_snapshot_id": (
                manifests[-1].snapshot_id if not errors else self._latest_clean_id(manifests)
            ),
            "errors": errors,
            "warnings": warnings,
            "incomplete_transactions": list(incomplete),
            "checked_at": _now(),
        }
        self._write_integrity_observation(f"verify_{target}", report)
        return report

    def recover_latest_clean_snapshot(self) -> StoreSnapshot:
        manifests = self.list_snapshots()
        for manifest in reversed(manifests):
            report = self._verify_snapshot_isolated(manifest)
            if report["valid"]:
                return self.load_snapshot(manifest.snapshot_id)
        raise RuntimeError("no verified clean snapshot is recoverable")

    def get_experience(
        self, experience_id: str, version: int | None = None,
        snapshot_id: str | None = None,
    ) -> BindingExperienceRecord | None:
        return self.open_snapshot(snapshot_id).get_experience(experience_id, version)

    def list_experiences(
        self, snapshot_id: str | None = None,
        lifecycle: LearnedExperienceLifecycle | str | None = None,
    ) -> tuple[BindingExperienceRecord, ...]:
        return self.open_snapshot(snapshot_id).list_experiences(lifecycle)

    def get_snapshot_statistics(self, snapshot_id: str | None = None) -> dict[str, Any]:
        return self.open_snapshot(snapshot_id).get_snapshot_statistics()

    def query_by_benchmark_scope(
        self, benchmark: str, snapshot_id: str | None = None
    ) -> tuple[BindingExperienceRecord, ...]:
        return self.open_snapshot(snapshot_id).query_by_benchmark_scope(benchmark)

    def query_by_target_scope(
        self, target_scope: str, snapshot_id: str | None = None
    ) -> tuple[BindingExperienceRecord, ...]:
        return self.open_snapshot(snapshot_id).query_by_target_scope(target_scope)

    def query_by_trigger_features(
        self, features: Iterable[str], snapshot_id: str | None = None
    ) -> tuple[BindingExperienceRecord, ...]:
        return self.open_snapshot(snapshot_id).query_by_trigger_features(features)

    def query_by_supported_action(
        self, action: BindingAction | str, snapshot_id: str | None = None
    ) -> tuple[BindingExperienceRecord, ...]:
        return self.open_snapshot(snapshot_id).query_by_supported_action(action)

    def query_candidate_pool(
        self, *, snapshot_id: str | None = None, **criteria: Any
    ) -> tuple[BindingExperienceRecord, ...]:
        return self.open_snapshot(snapshot_id).query_candidate_pool(**criteria)

    def get_relations(
        self, experience_id: str, snapshot_id: str | None = None
    ) -> dict[str, Any]:
        return self.open_snapshot(snapshot_id).get_relations(experience_id)

    def get_evidence_history(
        self, experience_id: str, snapshot_id: str | None = None
    ) -> tuple[ExperienceEvidenceRecord, ...]:
        return self.open_snapshot(snapshot_id).get_evidence_history(experience_id)

    def get_binding_outcome_history(
        self, experience_id: str, snapshot_id: str | None = None
    ) -> tuple[BindingOutcomeRecord, ...]:
        return self.open_snapshot(snapshot_id).get_binding_outcome_history(experience_id)

    def get_lineage(
        self, experience_id: str, snapshot_id: str | None = None
    ) -> tuple[dict[str, Any], ...]:
        return self.open_snapshot(snapshot_id).get_lineage(experience_id)

    def diff_snapshots(self, left: str, right: str) -> dict[str, Any]:
        first = self.load_snapshot(left)
        second = self.load_snapshot(right)
        a = first.manifest.experience_versions
        b = second.manifest.experience_versions
        return {
            "left": left,
            "right": right,
            "added": {key: b[key] for key in sorted(set(b) - set(a))},
            "removed": {key: a[key] for key in sorted(set(a) - set(b))},
            "changed": {
                key: {"from": a[key], "to": b[key]}
                for key in sorted(set(a) & set(b)) if a[key] != b[key]
            },
            "new_mutation_ids": sorted(set(second.mutation_ids) - set(first.mutation_ids)),
        }

    def _load_experience(
        self, experience_id: str, version: int
    ) -> BindingExperienceRecord | None:
        path = self.experience_dir / experience_id / f"v{version:06d}.json"
        return BindingExperienceRecord.from_dict(_read_json(path)) if path.exists() else None

    def _load_evidence(self, evidence_id: str) -> ExperienceEvidenceRecord | None:
        path = self.evidence_dir / f"{evidence_id}.json"
        return ExperienceEvidenceRecord.from_dict(_read_json(path)) if path.exists() else None

    def _load_outcome(self, outcome_id: str) -> BindingOutcomeRecord | None:
        path = self.outcomes_dir / f"{outcome_id}.json"
        return BindingOutcomeRecord.from_dict(_read_json(path)) if path.exists() else None

    def _write_immutable_record(self, path: Path, raw: Mapping[str, Any]) -> None:
        if path.exists():
            if _read_json(path) != dict(raw):
                raise ValueError(f"immutable record collision: {path}")
            return
        _atomic_json(path, raw, immutable=True)

    def _validate_authorized_record(self, raw: Mapping[str, Any]) -> None:
        text = canonical_json(raw).lower()
        if any(token in text for token in DEFAULT_SOURCE_DENYLIST):
            if not self._metadata().get("test_mode", False):
                raise ValueError("unauthorized ReasoningBank/seed/oracle/manual source")
        producer = str(raw.get("producer_version", raw.get("proposer_version", "")))
        if producer and not producer.startswith("aeb-"):
            raise ValueError("record producer is not an authorized AEB producer")

    def _validate_record_set(self, records: Iterable[BindingExperienceRecord]) -> None:
        identities: dict[str, str] = {}
        for item in records:
            self._validate_authorized_record(item.to_dict())
            other = identities.get(item.semantic_identity_key)
            if other and other != item.experience_id and item.duplicate_of != other:
                raise ValueError(
                    f"duplicate semantic identity without explicit relation: {other}"
                )
            identities[item.semantic_identity_key] = item.experience_id

    def _build_indexes(
        self, records: Iterable[BindingExperienceRecord]
    ) -> dict[str, Any]:
        indexes: dict[str, dict[str, list[str]]] = {
            "lifecycle": {}, "benchmark_scope": {}, "target_scope": {},
            "supported_action": {}, "trigger_features": {},
            "confidence_range": {}, "semantic_identity": {},
            "relation_graph": {}, "recency_usage": {},
        }
        for item in sorted(records, key=lambda value: value.experience_id):
            def add(index: str, key: str) -> None:
                indexes[index].setdefault(key, []).append(item.experience_id)
            add("lifecycle", item.lifecycle_status.value)
            for key in item.benchmark_scope:
                add("benchmark_scope", key)
            for key in _tokens(item.target_scope):
                add("target_scope", key)
            for action in item.supported_binding_actions:
                add("supported_action", action.value)
            for key in sorted(set(item.state_features + item.action_features + item.observation_features) | set(_tokens(item.trigger_conditions))):
                add("trigger_features", key.lower())
            bucket = min(9, int(item.confidence * 10))
            add("confidence_range", f"{bucket / 10:.1f}-{(bucket + 1) / 10:.1f}")
            add("semantic_identity", item.semantic_identity_key)
            indexes["relation_graph"][item.experience_id] = sorted(set(
                ([item.duplicate_of] if item.duplicate_of else [])
                + list(item.generalizes) + list(item.specializes)
                + list(item.conflicts_with) + list(item.compatible_with)
                + list(item.supersedes)
            ))
            indexes["recency_usage"][item.experience_id] = [
                item.updated_at,
                item.successful_use_count + item.failed_use_count,
                item.experience_version,
            ]
        for name in (
            "lifecycle", "benchmark_scope", "target_scope", "supported_action",
            "trigger_features", "confidence_range", "semantic_identity",
            "relation_graph",
        ):
            index = indexes[name]
            for key, value in tuple(index.items()):
                if isinstance(value, list):
                    index[key] = sorted(set(value))
        return {"schema_version": INDEX_SCHEMA_VERSION, **indexes}

    def _committed_manifests(self) -> tuple[TaskCommitManifest, ...]:
        output = []
        for path in sorted(self.committed_dir.glob("*/commit_manifest.json")):
            output.append(TaskCommitManifest.from_dict(_read_json(path)))
        return tuple(output)

    def _verify_snapshot_isolated(
        self, manifest: StoreSnapshotManifest
    ) -> dict[str, Any]:
        errors: list[str] = []
        chain = [
            item for item in self.list_snapshots()
            if item.snapshot_sequence <= manifest.snapshot_sequence
        ]
        previous: StoreSnapshotManifest | None = None
        for item in chain:
            try:
                if _manifest_hash(item.to_dict()) != item.snapshot_hash:
                    errors.append(f"snapshot hash mismatch: {item.snapshot_id}")
                if previous is None:
                    if item.snapshot_sequence != 0 or item.experience_versions:
                        errors.append("M_0 is not empty")
                elif (
                    item.parent_snapshot_id != previous.snapshot_id
                    or item.parent_snapshot_hash != previous.snapshot_hash
                ):
                    errors.append(f"broken parent lineage: {item.snapshot_id}")
                snapshot = self.load_snapshot(item.snapshot_id)
                if self._build_indexes(snapshot.experiences) != snapshot.indexes:
                    errors.append(f"index mismatch: {item.snapshot_id}")
                refs = _read_json(snapshot.path / "record_refs.json")
                hashes = refs.get("record_hashes", {})
                for record in snapshot.experiences:
                    key = f"{record.experience_id}@{record.experience_version}"
                    if hashes.get("experiences", {}).get(key) != stable_hash(
                        record.to_dict()
                    ):
                        errors.append(f"experience hash mismatch: {item.snapshot_id}:{key}")
                for category, ids, directory, loader in (
                    ("evidence", snapshot.evidence_record_ids, self.evidence_dir,
                     ExperienceEvidenceRecord.from_dict),
                    ("binding_outcomes", snapshot.binding_outcome_record_ids,
                     self.outcomes_dir, BindingOutcomeRecord.from_dict),
                    ("mutations", snapshot.mutation_ids, self.mutations_dir,
                     ExperienceMutationProposal.from_dict),
                ):
                    for record_id in ids:
                        path = directory / f"{record_id}.json"
                        if not path.exists():
                            errors.append(
                                f"missing {category}: {item.snapshot_id}:{record_id}"
                            )
                            continue
                        raw = _read_json(path)
                        loader(raw)
                        if hashes.get(category, {}).get(record_id) != stable_hash(raw):
                            errors.append(
                                f"{category} hash mismatch: {item.snapshot_id}:{record_id}"
                            )
                previous = item
            except (ValueError, OSError) as exc:
                errors.append(str(exc))
        if not chain or chain[-1].snapshot_id != manifest.snapshot_id:
            errors.append("snapshot lineage is incomplete")
        return {"valid": not errors, "errors": errors}

    def _latest_clean_id(
        self, manifests: Sequence[StoreSnapshotManifest]
    ) -> str | None:
        for manifest in reversed(manifests):
            if self._verify_snapshot_isolated(manifest)["valid"]:
                return manifest.snapshot_id
        return None

    def _write_integrity_observation(self, name: str, value: Mapping[str, Any]) -> None:
        self.integrity_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(char if char.isalnum() or char in "_-" else "_" for char in name)
        _atomic_json(self.integrity_dir / f"{safe}.json", value)

    # Interaction-1 compatibility. This adapter still commits only after the
    # caller declares task completion and is intentionally absent from main CLI.
    def begin_task(self, task_id: str) -> "TaskStoreSession":
        return TaskStoreSession(self, task_id, self.current_snapshot())


class TaskStoreSession:
    """Deprecated compatibility adapter around a post-task transaction."""

    def __init__(
        self, store: EvolvingBindingExperienceStore, task_id: str,
        input_snapshot: StoreSnapshot,
    ):
        self.store = store
        self.task_id = task_id
        self.input_snapshot = input_snapshot
        self.pending_updates: list[BindingExperienceRecord] = []
        self.completed = False

    def readable_experiences(self) -> tuple[BindingExperienceRecord, ...]:
        return self.input_snapshot.experiences

    def stage(self, experiences: Iterable[BindingExperienceRecord]) -> None:
        if self.completed:
            raise RuntimeError("task session is already complete")
        self.pending_updates.extend(experiences)

    def complete(
        self, experiences: Iterable[BindingExperienceRecord] | None = None
    ) -> StoreSnapshot:
        if self.completed:
            raise RuntimeError("task session is already complete")
        if experiences is not None:
            self.stage(experiences)
        tx = self.store.begin_post_task_transaction(
            task_id=self.task_id,
            task_stream_position=self.input_snapshot.sequence + 1,
            task_outcome_reference=f"compat:{self.task_id}",
            trajectory_hash=stable_hash({"task_id": self.task_id, "kind": "compat"}),
            binding_audit_hash=stable_hash({"task_id": self.task_id, "binding": "compat"}),
            input_snapshot_id=self.input_snapshot.snapshot_id,
        )
        for item in self.pending_updates:
            operation = (
                MutationOperation.CREATE
                if self.input_snapshot.manifest.experience_versions.get(item.experience_id) is None
                else MutationOperation.UPDATE_BINDING_SEMANTICS
            )
            proposal = ExperienceMutationProposal(
                mutation_id=f"compat_{stable_hash(item.to_dict())[:20]}",
                schema_version=MUTATION_SCHEMA_VERSION,
                operation=operation,
                target_experience_ids=(() if operation is MutationOperation.CREATE else (item.experience_id,)),
                proposed_record=item.to_dict(),
                evidence_record_ids=(),
                binding_outcome_record_ids=(),
                reason="Interaction-1 compatibility adapter",
                proposer_version=LEARNED_EXPERIENCE_PRODUCER_VERSION,
                task_id=self.task_id,
                expected_parent_versions=(
                    {} if operation is MutationOperation.CREATE else {
                        item.experience_id:
                            self.input_snapshot.manifest.experience_versions[item.experience_id]
                    }
                ),
                preconditions={"task_completed": True},
                created_at=_now(),
            )
            tx.stage_mutation(proposal)
        snapshot = tx.commit()
        self.completed = True
        return snapshot

