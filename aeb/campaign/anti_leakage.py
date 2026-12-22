"""Fail-closed official benchmark signal isolation for online learning."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ANTI_LEAKAGE_POLICY_VERSION = "aeb-official-signal-isolation-v1"

FORBIDDEN_LEARNING_FIELDS = frozenset({
    "official_success",
    "official_reward",
    "official_resolved",
    "official_evaluator_result",
    "benchmark_success",
    "webarena_reward",
    "swebench_resolved",
    "evaluator_result",
    "evaluator_router_result",
    "resolved",
    "resolution_status",
    "benchmark_label",
    "ground_truth",
    "ground_truth_answer",
    "reference_answer",
    "reference_patch",
    "gold_patch",
    "expected_result",
    "hidden_benchmark_label",
})


class OfficialSignalLeakageError(ValueError):
    """Raised when a reporting-only benchmark signal reaches learning."""

    def __init__(self, violations: list[dict[str, str]]):
        self.violations = tuple(violations)
        details = ", ".join(
            f"{item['path']}={item['field']}" for item in violations
        )
        super().__init__(f"reporting-only benchmark signal rejected: {details}")


def _normalized_field(value: Any) -> str:
    text = re.sub(r"(?<!^)(?=[A-Z])", "_", str(value))
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    return value


def find_official_signal_violations(
    payload: Any, *, path: str = "$",
) -> list[dict[str, str]]:
    """Recursively inspect objects, dataclasses, containers, and JSON strings.

    Ordinary observation text is not keyword-scanned. A string is recursively
    inspected only when it is valid serialized JSON, so phrases such as
    "the command succeeded" remain valid runtime observations.
    """

    violations: list[dict[str, str]] = []
    active: set[int] = set()

    def visit(value: Any, current: str) -> None:
        value = _plain(value)
        if isinstance(value, Mapping):
            identity = id(value)
            if identity in active:
                return
            active.add(identity)
            try:
                for key, item in value.items():
                    normalized = _normalized_field(key)
                    child = f"{current}.{key}"
                    if normalized in FORBIDDEN_LEARNING_FIELDS:
                        violations.append({
                            "path": child,
                            "field": normalized,
                            "policy_version": ANTI_LEAKAGE_POLICY_VERSION,
                        })
                    visit(item, child)
            finally:
                active.remove(identity)
            return
        if isinstance(value, (list, tuple, set, frozenset)):
            identity = id(value)
            if identity in active:
                return
            active.add(identity)
            try:
                for index, item in enumerate(value):
                    visit(item, f"{current}[{index}]")
            finally:
                active.remove(identity)
            return
        if isinstance(value, (bytes, bytearray)):
            try:
                value = value.decode("utf-8")
            except UnicodeDecodeError:
                return
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped or stripped[0] not in "[{":
                return
            try:
                decoded = json.loads(stripped)
            except (json.JSONDecodeError, TypeError):
                return
            visit(decoded, f"{current}<serialized_json>")

    visit(payload, path)
    return violations


def validate_learning_payload(
    payload: Any, *, context: str,
    audit_path: str | Path | None = None,
) -> Any:
    """Return payload unchanged when safe; reject and audit otherwise."""

    violations = find_official_signal_violations(payload)
    if not violations:
        return payload
    if audit_path is not None:
        target = Path(audit_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "event": "OFFICIAL_SIGNAL_LEAKAGE_REJECTED",
                "context": context,
                "policy_version": ANTI_LEAKAGE_POLICY_VERSION,
                "violations": violations,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }, sort_keys=True) + "\n")
    raise OfficialSignalLeakageError(violations)
