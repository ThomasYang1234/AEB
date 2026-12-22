"""Typed retrieval records for exact immutable Store snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from aeb.core.schemas import stable_hash


@dataclass(frozen=True)
class RetrievalConfig:
    maximum_retrieved_experiences: int = 20
    include_weakened: bool = True
    weakened_maximum_binding_strength: str = "ADVISE"
    relation_expansion: bool = True
    version: str = "aeb-selective-retrieval-v1"


@dataclass(frozen=True)
class RetrievalResult:
    experience_id: str
    experience_version: int
    snapshot_id: str
    retrieval_rank: int
    factor_scores: dict[str, float]
    matched_features: tuple[str, ...]
    unmatched_features: tuple[str, ...]
    lifecycle: str
    confidence: float
    permitted_maximum_binding_strength: str
    provenance: dict[str, Any]
    retrieval_reason: str

    def to_dict(self): return asdict(self)


@dataclass(frozen=True)
class RetrievalAuditRecord:
    decision_id: str
    snapshot_id: str
    context_hash: str
    cache_key: str
    cache_hit: bool
    cache_invalidation_reason: str | None
    eligible_count: int
    returned_count: int
    result_ids: tuple[str, ...]
    retrieval_version: str
    audit_hash: str

    @classmethod
    def build(cls, **raw):
        raw["audit_hash"] = stable_hash(raw)
        return cls(**raw)

    def to_dict(self): return asdict(self)
