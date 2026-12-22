"""Runtime activation records distinct from persistent lifecycle."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from aeb.core.schemas import stable_hash


class RuntimeActivationState(str, Enum):
    RETRIEVED = "RETRIEVED"; INACTIVE = "INACTIVE"
    ACTIVATED = "ACTIVATED"; DEFERRED = "DEFERRED"
    NO_LONGER_APPLICABLE = "NO_LONGER_APPLICABLE"
    SATISFIED = "SATISFIED"; CONFLICTED = "CONFLICTED"


@dataclass(frozen=True)
class ActivationConfig:
    maximum_retrieved_experiences: int = 20
    maximum_assessed_experiences: int = 20
    maximum_simultaneously_activated_experiences: int = 4
    maximum_activated_experiences_per_target: int = 2
    maximum_total_estimated_control_risk: float = 3.0
    minimum_applicability_confidence: float = 0.35
    obligation_expiry_steps: int = 12
    version: str = "aeb-selective-activation-v1"


@dataclass(frozen=True)
class RuntimeActivationRecord:
    activation_decision_id: str
    task_id: str
    decision_id: str
    snapshot_id: str
    context_hash: str
    retrieved_experience_ids: tuple[str, ...]
    assessed_experience_ids: tuple[str, ...]
    activated_experience_ids: tuple[str, ...]
    inactive_experience_ids: tuple[str, ...]
    deferred_experience_ids: tuple[str, ...]
    conflicted_experience_ids: tuple[str, ...]
    created_obligation_instance_ids: tuple[str, ...]
    continued_obligation_instance_ids: tuple[str, ...]
    satisfied_obligation_instance_ids: tuple[str, ...]
    no_longer_applicable_instance_ids: tuple[str, ...]
    selected_subset_reason: str
    activation_budget: dict[str, Any]
    activation_scores: dict[str, float]
    conflict_groups: tuple[tuple[str, ...], ...]
    missing_observable_summary: dict[str, tuple[str, ...]]
    audit_hash: str
    activation_version: str

    @classmethod
    def build(cls, **raw):
        raw["audit_hash"] = stable_hash(raw)
        return cls(**raw)

    def to_dict(self): return asdict(self)
