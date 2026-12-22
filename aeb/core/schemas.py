"""Versioned, benchmark-neutral schemas for the paper-grade AEB 1.6 runtime."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any


class BindingAction(str, Enum):
    NOOP = "NOOP"
    ADVISE = "ADVISE"
    ENFORCE = "ENFORCE"
    DOWNGRADE = "DOWNGRADE"
    RELEASE = "RELEASE"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


@dataclass(frozen=True)
class NormalizedAction:
    action_type: str
    text: str
    target_id: str | None = None
    irreversible: bool = False
    raw: Any = None


@dataclass(frozen=True)
class NormalizedState:
    benchmark: str
    task_id: str
    step: int
    observables: dict[str, Any]
    parser_ambiguity: bool = False
    action_role_ambiguity: bool = False
    run_id: str | None = None
