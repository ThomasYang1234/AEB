"""Typed separation of learning-visible and reporting-only task outcomes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping

from .anti_leakage import validate_learning_payload


@dataclass(frozen=True)
class LearningVisibleTaskOutcome:
    task_id: str
    benchmark: str
    trajectory: Any = None
    actions: tuple[Any, ...] = ()
    observations: tuple[Any, ...] = ()
    structured_return_codes: tuple[Any, ...] = ()
    environment_execution_failures: tuple[Any, ...] = ()
    terminal_runtime_status: str | None = None
    submitted: bool | None = None
    limits_exceeded: bool | None = None
    timeout: bool | None = None
    step_limit: bool | None = None
    self_verification_result: Any = None
    llm_judge_result: Any = None
    binding_events: tuple[Any, ...] = ()
    runtime_integrity_fields: Mapping[str, Any] = field(default_factory=dict)
    runtime_payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_learning_payload(
            asdict(self), context="LearningVisibleTaskOutcome")

    def to_learning_payload(self) -> dict[str, Any]:
        # Keep structured runtime objects intact for the production learner.
        # ``dataclasses.asdict`` recursively converts BindingExperienceRecord
        # objects and would alter the Store transaction contract.
        payload = {
            item.name: getattr(self, item.name) for item in fields(self)
        }
        validate_learning_payload(
            payload, context="LearningVisibleTaskOutcome.to_learning_payload")
        return payload


@dataclass(frozen=True)
class ReportingOnlyTaskOutcome:
    task_id: str
    benchmark: str
    official_success: bool | None = None
    official_reward: float | None = None
    evaluator_result: Any = None
    swebench_resolved: bool | None = None
    reporting_metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_reporting_payload(self) -> dict[str, Any]:
        return asdict(self)
