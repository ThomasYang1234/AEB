"""Append-only local audit sink for retrieval and activation telemetry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aeb.core.schemas import canonical_json, stable_hash


class SelectiveActivationAudit:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.rows: list[dict[str, Any]] = []

    def append(self, event_type: str, payload: dict[str, Any]):
        row = {
            "event_type": event_type, "payload": payload,
            "payload_hash": stable_hash(payload),
            "intervention_applied": False,
            "binding_action": None,
        }
        self.rows.append(row)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as handle:
                handle.write(canonical_json(row) + "\n")
        return row

    def read(self):
        if self.path and self.path.exists():
            return tuple(json.loads(x) for x in self.path.read_text().splitlines() if x)
        return tuple(self.rows)
