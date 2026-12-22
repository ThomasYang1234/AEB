"""Deterministic tri-state evaluation without arbitrary code execution."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from .predicates import (
    ExecutablePredicate, PredicateComposition, PredicateExpression,
    PredicateOperator, TriState, predicate_from_mapping,
)


@dataclass(frozen=True)
class PredicateEvaluation:
    predicate_id: str
    result: TriState
    feature_key: str | None
    actual_value: Any
    expected_value: Any
    evidence_references: tuple[str, ...]
    reason: str


def _resolve(values: Mapping[str, Any], key: str) -> tuple[bool, Any]:
    if key in values:
        return True, values[key]
    current: Any = values
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _leaf(item: ExecutablePredicate, values: Mapping[str, Any]) -> PredicateEvaluation:
    exists, actual = _resolve(values, item.feature_key)
    if item.target_binding is not None:
        if isinstance(actual, Mapping) and item.target_binding in actual:
            actual = actual[item.target_binding]
        else:
            exists, actual = False, None
    op, expected = item.operator, item.expected_value
    if op is PredicateOperator.NOT_EXISTS:
        result = TriState.TRUE if not exists or actual is None else TriState.FALSE
    elif op is PredicateOperator.EXISTS:
        result = TriState.TRUE if exists and actual is not None else (
            TriState.UNKNOWN if item.required else TriState.FALSE
        )
    elif not exists or actual is None:
        result = TriState.UNKNOWN
    else:
        try:
            if op is PredicateOperator.TRUE: answer = actual is True
            elif op is PredicateOperator.FALSE: answer = actual is False
            elif op is PredicateOperator.EQ: answer = actual == expected
            elif op is PredicateOperator.NEQ: answer = actual != expected
            elif op is PredicateOperator.IN: answer = actual in expected
            elif op is PredicateOperator.NOT_IN: answer = actual not in expected
            elif op is PredicateOperator.GT: answer = actual > expected
            elif op is PredicateOperator.GTE: answer = actual >= expected
            elif op is PredicateOperator.LT: answer = actual < expected
            elif op is PredicateOperator.LTE: answer = actual <= expected
            elif op is PredicateOperator.CONTAINS: answer = expected in actual
            elif op is PredicateOperator.MATCHES:
                answer = bool(re.search(str(expected), str(actual)))
            elif op is PredicateOperator.CHANGED:
                answer = bool(actual.get("changed")) if isinstance(actual, Mapping) else bool(actual)
            elif op is PredicateOperator.UNCHANGED:
                answer = not (bool(actual.get("changed")) if isinstance(actual, Mapping) else bool(actual))
            elif op is PredicateOperator.OCCURRED: answer = bool(actual)
            elif op is PredicateOperator.OCCURRED_AFTER:
                answer = (
                    isinstance(actual, Mapping)
                    and actual.get("sequence_index", -1) > int(expected)
                )
            elif op is PredicateOperator.COUNT_GTE: answer = len(actual) >= int(expected)
            else: raise ValueError("unsupported operator")
            result = TriState.TRUE if answer else TriState.FALSE
        except (TypeError, ValueError, re.error):
            result = TriState.UNKNOWN
    return PredicateEvaluation(
        item.predicate_id, result, item.feature_key, actual, expected,
        tuple(item.source_capsule_ids),
        "evaluated" if result is not TriState.UNKNOWN else "observable_missing_or_incompatible",
    )


def evaluate_predicate(
    expression: ExecutablePredicate | PredicateExpression | Mapping[str, Any],
    values: Mapping[str, Any],
) -> tuple[TriState, tuple[PredicateEvaluation, ...]]:
    if isinstance(expression, Mapping):
        expression = predicate_from_mapping(expression)
    if isinstance(expression, ExecutablePredicate):
        result = _leaf(expression, values)
        return result.result, (result,)
    parts = [evaluate_predicate(item, values) for item in expression.predicates]
    states = [item[0] for item in parts]
    audits = tuple(x for item in parts for x in item[1])
    if expression.composition is PredicateComposition.NOT:
        state = {
            TriState.TRUE: TriState.FALSE, TriState.FALSE: TriState.TRUE,
            TriState.UNKNOWN: TriState.UNKNOWN,
        }[states[0]]
    elif expression.composition is PredicateComposition.ALL:
        state = (
            TriState.FALSE if TriState.FALSE in states else
            TriState.UNKNOWN if TriState.UNKNOWN in states else TriState.TRUE
        )
    else:
        state = (
            TriState.TRUE if TriState.TRUE in states else
            TriState.UNKNOWN if TriState.UNKNOWN in states else TriState.FALSE
        )
    return state, audits
