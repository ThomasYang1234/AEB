"""Safe structured predicate schemas for learned Binding Experiences."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, Mapping


PREDICATE_SCHEMA_VERSION = "aeb.executable_predicate.v1"


class PredicateOperator(str, Enum):
    EXISTS = "EXISTS"; NOT_EXISTS = "NOT_EXISTS"
    TRUE = "TRUE"; FALSE = "FALSE"; EQ = "EQ"; NEQ = "NEQ"
    IN = "IN"; NOT_IN = "NOT_IN"; GT = "GT"; GTE = "GTE"
    LT = "LT"; LTE = "LTE"; CONTAINS = "CONTAINS"
    MATCHES = "MATCHES"; CHANGED = "CHANGED"; UNCHANGED = "UNCHANGED"
    OCCURRED = "OCCURRED"; OCCURRED_AFTER = "OCCURRED_AFTER"
    COUNT_GTE = "COUNT_GTE"


class PredicateComposition(str, Enum):
    ALL = "ALL"; ANY = "ANY"; NOT = "NOT"


class TriState(str, Enum):
    TRUE = "TRUE"; FALSE = "FALSE"; UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ExecutablePredicate:
    predicate_id: str
    feature_key: str
    operator: PredicateOperator
    expected_value: Any
    target_binding: str | None
    temporal_scope: dict[str, Any]
    required: bool
    confidence: float
    source_capsule_ids: tuple[str, ...]
    ambiguity_behavior: str
    schema_version: str = PREDICATE_SCHEMA_VERSION

    def __post_init__(self):
        if self.schema_version != PREDICATE_SCHEMA_VERSION:
            raise ValueError("invalid predicate schema")
        if not self.predicate_id or not self.feature_key:
            raise ValueError("predicate identity and feature are required")
        if not 0 <= self.confidence <= 1:
            raise ValueError("predicate confidence must be in [0,1]")
        if self.ambiguity_behavior not in {"UNKNOWN", "FALSE"}:
            raise ValueError("unsafe ambiguity behavior")

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["operator"] = self.operator.value
        raw["source_capsule_ids"] = list(self.source_capsule_ids)
        return raw

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExecutablePredicate":
        unknown = set(raw) - {x.name for x in fields(cls)}
        if unknown:
            raise ValueError(f"unknown predicate fields:{sorted(unknown)}")
        value = dict(raw)
        value["operator"] = PredicateOperator(value["operator"])
        value["source_capsule_ids"] = tuple(value.get("source_capsule_ids", ()))
        return cls(**value)


@dataclass(frozen=True)
class PredicateExpression:
    composition: PredicateComposition
    predicates: tuple[ExecutablePredicate | "PredicateExpression", ...]

    def __post_init__(self):
        if self.composition is PredicateComposition.NOT and len(self.predicates) != 1:
            raise ValueError("NOT requires exactly one child")
        if not self.predicates:
            raise ValueError("predicate expression cannot be empty")


def predicate_from_mapping(raw: Mapping[str, Any], *, prefix: str = "predicate"):
    """Parse canonical or safe legacy field predicates; never executable text."""
    if not isinstance(raw, Mapping):
        raise ValueError("predicate must be structured")
    upper = {str(k).upper(): v for k, v in raw.items()}
    for key in ("ALL", "ANY", "NOT"):
        if key in upper:
            children = upper[key]
            if key == "NOT":
                children = [children]
            if not isinstance(children, (list, tuple)):
                raise ValueError("composition children must be a list")
            return PredicateExpression(
                PredicateComposition(key),
                tuple(
                    predicate_from_mapping(item, prefix=f"{prefix}.{i}")
                    for i, item in enumerate(children)
                ),
            )
    if "operator" in raw:
        value = dict(raw)
        value.setdefault("predicate_id", prefix)
        value.setdefault("expected_value", None)
        value.setdefault("target_binding", None)
        value.setdefault("temporal_scope", {})
        value.setdefault("required", True)
        value.setdefault("confidence", 1.0)
        value.setdefault("source_capsule_ids", ())
        value.setdefault("ambiguity_behavior", "UNKNOWN")
        value.setdefault("schema_version", PREDICATE_SCHEMA_VERSION)
        return ExecutablePredicate.from_dict(value)
    field = raw.get("field") or raw.get("observable")
    aliases = (
        ("equals", "EQ"), ("eq", "EQ"), ("gte", "GTE"), ("gt", "GT"),
        ("lte", "LTE"), ("lt", "LT"), ("in", "IN"), ("contains", "CONTAINS"),
        ("truthy", "TRUE"),
    )
    if not field:
        raise ValueError("non-executable predicate representation")
    operator, expected = "EXISTS", None
    for key, op in aliases:
        if key in raw:
            operator, expected = op, raw[key]
            if key == "truthy" and raw[key] is False:
                operator = "FALSE"
            break
    return ExecutablePredicate(
        predicate_id=prefix, feature_key=str(field),
        operator=PredicateOperator(operator), expected_value=expected,
        target_binding=raw.get("target_binding"),
        temporal_scope=dict(raw.get("temporal_scope", {})),
        required=bool(raw.get("required", True)),
        confidence=float(raw.get("confidence", 1.0)),
        source_capsule_ids=tuple(raw.get("source_capsule_ids", ())),
        ambiguity_behavior=str(raw.get("ambiguity_behavior", "UNKNOWN")),
    )
