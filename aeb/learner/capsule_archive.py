"""Immutable Evidence Capsule archive, separate from the experience Store."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from aeb.core.schemas import canonical_json, stable_hash
from .evidence_capsule import CapsuleQualityStatus, EvidenceCapsule


ARCHIVE_SCHEMA_VERSION = "aeb.evidence_capsule_archive.v1"


def _atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temp.open("w") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


class EvidenceCapsuleArchive:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.capsules_root = self.root / "evidence_capsules"
        self.index_root = self.root / "capsule_indexes"
        self.quarantine = self.root / "quarantine"
        for path in (self.capsules_root, self.index_root, self.quarantine):
            path.mkdir(parents=True, exist_ok=True)

    def publish_task(
        self, *, task_id: str, task_stream_position: int,
        trajectory_id: str, trajectory_hash: str, task_completed: bool,
        capsules: Iterable[EvidenceCapsule],
        extraction_version: str, prompt_version: str,
    ) -> dict[str, Any]:
        if not task_completed:
            raise ValueError("capsules may be published only after task completion")
        capsules = tuple(sorted(capsules, key=lambda item: item.capsule_id))
        task_root = self.capsules_root / f"task_{task_stream_position:06d}"
        if task_root.exists():
            raise FileExistsError("immutable task capsule publication already exists")
        if any(item.task_id != task_id or item.trajectory_id != trajectory_id for item in capsules):
            raise ValueError("cross-task capsule publication")
        duplicate_ids = [
            item.capsule_id for item in capsules if self.get_capsule(item.capsule_id)
        ]
        if duplicate_ids:
            raise ValueError(f"duplicate capsules: {duplicate_ids}")
        invalid = [
            item for item in capsules
            if item.capsule_quality_status in {
                CapsuleQualityStatus.CORRUPTED, CapsuleQualityStatus.REJECTED
            }
        ]
        if invalid:
            quarantine = self.quarantine / f"task_{task_stream_position:06d}"
            quarantine.mkdir()
            _atomic(quarantine / "rejected_capsules.json", [
                item.to_dict() for item in invalid
            ])
            raise ValueError("corrupted/rejected capsules quarantined")
        temp = self.capsules_root / f".task_{task_stream_position:06d}.{uuid4().hex}.tmp"
        temp.mkdir()
        rows = [item.to_dict() for item in capsules]
        jsonl = "".join(canonical_json(item) + "\n" for item in rows)
        (temp / "capsules.jsonl").write_text(jsonl)
        capsule_hash = stable_hash(rows)
        manifest = {
            "schema_version": ARCHIVE_SCHEMA_VERSION,
            "task_id": task_id,
            "task_stream_position": task_stream_position,
            "trajectory_id": trajectory_id,
            "trajectory_hash": trajectory_hash,
            "capsule_count": len(capsules),
            "capsule_ids": [item.capsule_id for item in capsules],
            "capsules_hash": capsule_hash,
            "zero_capsule_manifest": not capsules,
            "extraction_version": extraction_version,
            "prompt_version": prompt_version,
            "published_after_task_completion": True,
        }
        _atomic(temp / "capsule_manifest.json", manifest)
        _atomic(temp / "integrity.json", {
            "valid": True, "capsules_hash": capsule_hash,
            "trajectory_hash": trajectory_hash,
        })
        os.replace(temp, task_root)
        for path in task_root.iterdir():
            if path.is_file():
                os.chmod(path, 0o444)
        self._write_indexes()
        return manifest

    def _all(self) -> tuple[EvidenceCapsule, ...]:
        output = []
        for path in sorted(self.capsules_root.glob("task_*/capsules.jsonl")):
            for line in path.read_text().splitlines():
                if line:
                    output.append(EvidenceCapsule.from_dict(json.loads(line)))
        return tuple(sorted(output, key=lambda item: item.capsule_id))

    def get_capsule(self, capsule_id: str) -> EvidenceCapsule | None:
        return next((item for item in self._all() if item.capsule_id == capsule_id), None)

    def list_task_capsules(self, task_id: str) -> tuple[EvidenceCapsule, ...]:
        return tuple(item for item in self._all() if item.task_id == task_id)

    def _query(self, predicate: Any) -> tuple[EvidenceCapsule, ...]:
        return tuple(item for item in self._all() if predicate(item))

    def query_by_episode_type(self, value: str) -> tuple[EvidenceCapsule, ...]:
        return self._query(lambda item: item.episode_type == value)

    def query_by_target(self, value: str) -> tuple[EvidenceCapsule, ...]:
        return self._query(lambda item: item.target_identity == value)

    def query_by_outcome(self, value: str) -> tuple[EvidenceCapsule, ...]:
        return self._query(lambda item: item.completion_state == value)

    def query_with_violations(self) -> tuple[EvidenceCapsule, ...]:
        return self._query(lambda item: bool(item.observed_violations))

    def query_with_satisfied_obligations(self) -> tuple[EvidenceCapsule, ...]:
        return self._query(lambda item: bool(item.satisfied_obligations))

    def query_with_interventions(self) -> tuple[EvidenceCapsule, ...]:
        return self._query(lambda item: bool(item.intervention_effects))

    def query_grounded_only(self) -> tuple[EvidenceCapsule, ...]:
        return self._query(lambda item: item.capsule_quality_status is CapsuleQualityStatus.GROUNDED)

    def _write_indexes(self) -> None:
        fields = {
            "benchmark": lambda x: x.benchmark,
            "task": lambda x: x.task_id,
            "episode_type": lambda x: x.episode_type,
            "target_identity": lambda x: x.target_identity or "null",
            "task_outcome": lambda x: x.completion_state,
            "violation_presence": lambda x: str(bool(x.observed_violations)).lower(),
            "satisfaction_presence": lambda x: str(bool(x.satisfied_obligations)).lower(),
            "intervention_presence": lambda x: str(bool(x.intervention_effects)).lower(),
            "quality_status": lambda x: x.capsule_quality_status.value,
            "extraction_version": lambda x: x.semantic_extractor_version,
        }
        index: dict[str, dict[str, list[str]]] = {key: {} for key in fields}
        index["failure_cause_keywords"] = {}
        index["task_stream_position"] = {}
        for capsule in self._all():
            for name, getter in fields.items():
                index[name].setdefault(str(getter(capsule)), []).append(capsule.capsule_id)
            for cause in capsule.possible_failure_causes:
                for token in str(cause.get("claim", "")).lower().split():
                    if len(token) > 3:
                        index["failure_cause_keywords"].setdefault(token, []).append(capsule.capsule_id)
        for manifest_path in sorted(
            self.capsules_root.glob("task_*/capsule_manifest.json")
        ):
            manifest = json.loads(manifest_path.read_text())
            index["task_stream_position"].setdefault(
                str(manifest["task_stream_position"]), []
            ).extend(manifest["capsule_ids"])
        for mapping in index.values():
            for key in mapping:
                mapping[key] = sorted(set(mapping[key]))
        _atomic(self.index_root / "indexes.json", {
            "schema_version": ARCHIVE_SCHEMA_VERSION, "indexes": index
        })

    def verify_archive_integrity(self) -> dict[str, Any]:
        errors = []
        positions = []
        seen = set()
        for task_root in sorted(self.capsules_root.glob("task_*")):
            manifest = json.loads((task_root / "capsule_manifest.json").read_text())
            rows = [
                json.loads(line) for line in (task_root / "capsules.jsonl").read_text().splitlines()
                if line
            ]
            positions.append(manifest["task_stream_position"])
            if stable_hash(rows) != manifest["capsules_hash"]:
                errors.append(f"capsule_hash_mismatch:{task_root.name}")
            if len(rows) != manifest["capsule_count"]:
                errors.append(f"capsule_count_mismatch:{task_root.name}")
            for row in rows:
                try:
                    capsule = EvidenceCapsule.from_dict(row)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
                if capsule.capsule_id in seen:
                    errors.append(f"duplicate_capsule:{capsule.capsule_id}")
                seen.add(capsule.capsule_id)
        if positions != sorted(set(positions)):
            errors.append("task_stream_position_invalid")
        return {"valid": not errors, "errors": errors, "capsule_count": len(seen)}
