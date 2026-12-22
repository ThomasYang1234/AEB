"""Strict, hashable schemas for continual self-evolution campaigns."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, Mapping

from aeb.core.schemas import canonical_json

CAMPAIGN_SCHEMA_VERSION = "aeb.continual_campaign.v1"


class MethodName(str, Enum):
    AEB_DYNAMIC_BINDING = "aeb_dynamic_binding"


class CampaignPhase(str, Enum):
    STREAMING_TEST_TIME = "STREAMING_TEST_TIME"
    EVOLVE = "EVOLVE"
    FROZEN_EVALUATION = "FROZEN_EVALUATION"
    SYNTHETIC_VALIDATION = "SYNTHETIC_VALIDATION"


class MemoryType(str, Enum):
    AEB_BINDING_EXPERIENCE_STORE = "AEB_BINDING_EXPERIENCE_STORE"


METHOD_MEMORY = {
    MethodName.AEB_DYNAMIC_BINDING: MemoryType.AEB_BINDING_EXPERIENCE_STORE,
}


class Strict:
    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, tuple):
                return [convert(item) for item in value]
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            return value
        return convert(asdict(self))

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def _raw(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        expected = {item.name for item in fields(cls)}
        if set(raw) != expected:
            raise ValueError(
                f"{cls.__name__} fields mismatch: "
                f"missing={sorted(expected-set(raw))}, "
                f"unknown={sorted(set(raw)-expected)}"
            )
        return dict(raw)


@dataclass(frozen=True)
class MethodMemoryState(Strict):
    method: MethodName
    memory_type: MemoryType
    memory_root: str
    initial_state_id: str | None
    current_state_id: str | None
    state_sequence: int
    state_hash: str
    read_only: bool
    owner_campaign_id: str
    benchmark: str
    provenance: dict[str, Any]

    def __post_init__(self) -> None:
        if METHOD_MEMORY[self.method] is not self.memory_type:
            raise ValueError("method and memory type mismatch")
        if self.state_sequence < 0:
            raise ValueError("memory state sequence cannot be negative")
        text = canonical_json(self.provenance).lower()
        if self.memory_type is MemoryType.AEB_BINDING_EXPERIENCE_STORE and (
            "reasoningbank" in text or "canonical_seed" in text
        ):
            raise ValueError("foreign memory provenance cannot enter AEB")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "MethodMemoryState":
        value = cls._raw(raw)
        value["method"] = MethodName(value["method"])
        value["memory_type"] = MemoryType(value["memory_type"])
        return cls(**value)
