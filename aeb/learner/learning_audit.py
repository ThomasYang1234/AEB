"""Append-only learning audit and retained-evidence pool."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from aeb.core.schemas import canonical_json, stable_hash


class RetainedEvidencePool:
    """Evidence outside active memory, available only to later learners."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "retained_evidence.jsonl"

    def retain(
        self, *, group_id: str, capsule_ids: tuple[str, ...],
        ambiguity_flags: tuple[str, ...], reason: str,
        input_snapshot_id: str,
    ) -> dict[str, Any]:
        existing = self.read()
        row = {
            "retained_id": "retained_" + stable_hash({
                "group_id": group_id, "capsule_ids": capsule_ids,
                "snapshot": input_snapshot_id,
            })[:24],
            "group_id": group_id, "capsule_ids": list(capsule_ids),
            "ambiguity_flags": list(ambiguity_flags), "reason": reason,
            "input_snapshot_id": input_snapshot_id,
            "runtime_visible": False, "active_experience": False,
            "reopenable": True,
        }
        if any(item["retained_id"] == row["retained_id"] for item in existing):
            return row
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            payload = (canonical_json(row) + "\n").encode()
            os.write(descriptor, payload)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return row

    def read(self) -> tuple[dict[str, Any], ...]:
        if not self.path.exists():
            return ()
        return tuple(
            json.loads(line) for line in self.path.read_text().splitlines() if line
        )


def learning_audit_hash(value: Mapping[str, Any]) -> str:
    return stable_hash(value)
