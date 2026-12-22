"""SWE-Bench normalization adapter for the existing mini-swe-agent integration."""

from __future__ import annotations

import re
from typing import Any

from .base import BenchmarkAdapter
from aeb.core.schemas import NormalizedAction, NormalizedState
from .evidence import append_task_outcome_events, normalize_pair
from aeb.learner.runtime_events import (
    NormalizedRuntimeEvent, TrajectoryEvidenceView,
)


VALIDATION_RE = re.compile(
    r"(pytest|tox|unittest|npm test|cargo test|mvn test|"
    r"python(?:3)?\s+-m\s+(?:pytest|unittest)|"
    r"python(?:3)?\s+-c\s+[\"'][^\"']*(?:assert|from\s+\w+|import\s+\w+))",
    re.I,
)
MODIFY_RE = re.compile(r"(apply_patch|sed\s+-i|>\s*\S+|tee\s+\S+)", re.I)
FINAL_RE = re.compile(
    r"(^|\s)(submit|final_answer)(\s|$)|"
    r"MINI_SWE_AGENT_FINAL_OUTPUT|COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    re.I,
)


class SWEBenchAdapter(BenchmarkAdapter):
    benchmark = "swebench"
    version = "aeb-swebench-adapter-v1"

    def __init__(self):
        self.advice: list[str] = []

    @property
    def capabilities(self) -> set[str]:
        return {
            "advice_context", "advice_delivery", "enforcement",
            "mandatory_replan", "safe_redirect", "block_finalization",
            "replace_with_inspection", "validation_tracking",
        }

    def list_supported_observable_keys(self) -> tuple[str, ...]:
        return (
            "task_id", "repository_identity", "issue_features",
            "proposed_action_type", "proposed_action_target", "proposed_command",
            "repository_modification_generation", "material_state_generation",
            "source_modified", "source_files_modified",
            "inspection_after_latest_modification",
            "diff_inspected_after_modification", "validation_attempted",
            "validation_attempt_after_latest_modification", "validation_passed",
            "validation_result", "missing_required_validation",
            "deterministic_command_failure", "unresolved_explicit_failure",
            "repeated_action_signature", "repeated_failed_action",
            "relevant_repair_or_state_change", "task_phase",
            "attempting_finalization", "finalization_reversible",
            "environment_step_count", "remaining_budget",
            "official_result_available", "recent_actions", "recent_failures",
            "action_role", "target_identity", "failure_signal",
            "progress_signal",
        )

    def normalize_state(self, raw_state: Any, **context: Any) -> NormalizedState:
        raw = dict(raw_state or {})
        observables = dict(raw.get("observables", raw))
        return NormalizedState(
            self.benchmark, str(raw.get("task_id", context.get("task_id", "unknown"))),
            int(raw.get("step", 0)), observables,
            bool(raw.get("parser_ambiguity", False)),
            bool(raw.get("action_role_ambiguity", False)),
            raw.get("run_id"),
        )

    def normalize_action(self, raw_action: Any, **context: Any) -> NormalizedAction:
        text = str(raw_action or "")
        if FINAL_RE.search(text) or context.get("finalization"):
            kind = "final_answer"
        elif VALIDATION_RE.search(text):
            kind = "validation"
        elif MODIFY_RE.search(text):
            kind = "source_modification"
        else:
            kind = "shell"
        return NormalizedAction(kind, text, context.get("target_id"), kind == "final_answer", raw_action)

    def normalize_observation(self, raw_observation: Any, **context: Any) -> dict[str, Any]:
        """Preserve structured execution status without interpreting stdout.

        Source listings and successful test output can legitimately contain
        words such as ``ValueError``, ``failed`` or ``traceback``.  They are
        evidence payload, not execution status.  Failure therefore follows
        structured fields in a fixed priority and remains unknown when no
        structured status exists.
        """
        raw = dict(raw_observation) if isinstance(raw_observation, dict) else {}
        stdout = raw.get("stdout", raw.get("output"))
        stderr = raw.get("stderr")
        returncode = raw.get("returncode")
        execution_status = next((
            raw.get(key) for key in (
                "execution_status", "command_status", "tool_status", "status",
            ) if raw.get(key) is not None
        ), None)
        explicit_adapter_failure = raw.get("explicit_failure")
        environment_exception = next((
            raw.get(key) for key in (
                "environment_exception", "tool_exception", "exception",
            ) if raw.get(key) not in (None, "", False)
        ), None)

        failure: bool | None = None
        failure_source: str | None = None
        if isinstance(returncode, int) and not isinstance(returncode, bool):
            failure = returncode != 0
            failure_source = "returncode"
        elif execution_status is not None:
            normalized = str(execution_status).strip().lower()
            if normalized in {
                "ok", "passed", "success", "succeeded", "completed",
            }:
                failure = False
                failure_source = "execution_status"
            elif normalized in {
                "error", "failed", "failure", "timed_out", "timeout",
                "exception",
            }:
                failure = True
                failure_source = "execution_status"
        elif isinstance(explicit_adapter_failure, bool):
            failure = explicit_adapter_failure
            failure_source = "explicit_adapter_failure"
        elif environment_exception is not None:
            failure = True
            failure_source = "environment_exception"

        text = str(
            raw.get("text")
            if raw.get("text") is not None
            else stdout if stdout is not None
            else raw_observation or ""
        )
        return {
            "text": text,
            "stdout": stdout,
            "stderr": stderr,
            "returncode": returncode,
            "execution_status": execution_status,
            "environment_exception": environment_exception,
            "explicit_failure": failure,
            "failure_status_source": failure_source,
            **{key: raw[key] for key in ("material_progress", "source_modified", "diff_seen")
               if isinstance(raw.get(key), bool)},
        }

    def get_failure_state(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        failures = [x for x in history if x.get("observation", {}).get("explicit_failure")]
        return {
            "unresolved_explicit_failure": bool(failures),
            "repeated_failed_action": len(failures) >= 2,
            "failure_count": len(failures),
        }

    def get_progress_state(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        modified = any(x.get("action", {}).get("action_type") == "source_modification" for x in history)
        inspected = any("git diff" in x.get("action", {}).get("text", "") for x in history)
        return {"source_modified": modified, "diff_inspected_after_modification": modified and inspected}

    def get_validation_state(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        attempts = [x for x in history if x.get("action", {}).get("action_type") == "validation"]
        passed = any(x.get("observation", {}).get("explicit_failure") is False for x in attempts)
        return {
            "validation_attempted": bool(attempts),
            "validation_passed": passed,
            "missing_required_validation": not passed,
        }

    def get_finalization_state(self, action: NormalizedAction) -> dict[str, Any]:
        return {
            "attempting_finalization": action.action_type == "final_answer",
            "finalization_reversible": not action.irreversible,
        }

    @staticmethod
    def _unchanged_failed_retry(history, action, current):
        """Compare two linked MiniSWE receipts, without interpreting their text."""
        if len(history) != 2 or action.action_type not in {"shell", "validation"}:
            return False
        if isinstance(current, dict) and current and current != history[-1].get("observation"):
            return False
        receipts = []
        for row in history:
            if row.get("final_action") != action.text or row.get("proposed_action") != action.text:
                return False
            obs = row.get("observation") or {}
            # Only infer from the minimal MiniSWE envelope. Richer observations
            # (including explicit progress, exceptions or timeouts) take priority.
            if not isinstance(obs, dict) or set(obs) != {"returncode", "output"}:
                return False
            code, output = obs["returncode"], obs["output"]
            if (type(code) is not int or code <= 0
                    or not isinstance(output, str) or not output.strip()):
                return False
            receipts.append((code, output))
        return receipts[0] == receipts[1]

    def expose_runtime_observables(
        self, raw_state: Any, proposed_action: Any,
        history: list[dict[str, Any]], **context: Any,
    ) -> dict[str, Any]:
        raw = dict(raw_state or {})
        action = self.normalize_action(proposed_action, **context)
        base = super().expose_runtime_observables(
            raw_state, proposed_action, history, **context
        )
        base["unchanged_failed_retry"] = (
            base.get("progress_signal") is None
            and base.get("repeats_failed_proposal") is True
            and not raw.get("source_files_modified")
            and not raw.get("relevant_repair_or_state_change")
            and self._unchanged_failed_retry(
                context.get("retry_receipts", ()), action, context.get("current_observation")
            )
        )
        base.update({
            "task_id": raw.get("task_id", context.get("task_id")),
            "repository_identity": raw.get("repository_identity"),
            "issue_features": raw.get("issue_features", {}),
            "proposed_command": action.text,
            # Same repository scope as the pre-query context. A null
            # observation field must not shadow the resolved binding target.
            "target_identity": (action.target_id or base.get("target_identity")
                                or context.get("binding_target_identity")
                                or raw.get("repository_identity") or self.benchmark),
            "repository_modification_generation": self.get_material_state_generation(raw),
            "source_files_modified": tuple(raw.get("source_files_modified", ())),
            "inspection_after_latest_modification": raw.get(
                "inspection_after_latest_modification"
            ),
            "validation_attempt_after_latest_modification": raw.get(
                "validation_attempt_after_latest_modification",
                base.get("validation_attempted"),
            ),
            "validation_result": raw.get("validation_result"),
            "deterministic_command_failure": raw.get(
                "deterministic_command_failure",
                base.get("unresolved_explicit_failure", False),
            ),
            "repeated_action_signature": raw.get("repeated_action_signature"),
            "relevant_repair_or_state_change": raw.get(
                "relevant_repair_or_state_change"
            ),
            "environment_step_count": int(raw.get("step", 0)),
            "remaining_budget": raw.get("remaining_budget"),
            "official_result_available": False,
            "task_phase": self.classify_task_phase(raw),
        })
        return base

    def expose_pre_action_observables(
        self, raw_state: Any, history: list[dict[str, Any]], **context: Any,
    ) -> dict[str, Any]:
        """Expose SWE pre-action facts with a stable execution target.

        WebArena knows the current page target before the acting model
        proposes, so learned target-scoped experiences can activate in the
        pre-action phase.  MiniSWE's pre-action state is the /testbed working
        tree, so the SWE analogue of "current target" is the repository
        identity when the runner supplies one, and otherwise the
        benchmark-level SWE scope.  Without a defined identity, pre-action
        target-scoped activation would be unevaluable rather than
        inapplicable, and the binder would be forced to abstain.
        """

        base = super().expose_pre_action_observables(
            raw_state, history, **context
        )
        raw = dict(raw_state or {})
        observables = dict(raw.get("observables", raw) or {})
        identity = (
            observables.get("target_identity")
            or context.get("repository_identity")
            or raw.get("repository_identity")
            or observables.get("repository_identity")
            or self.benchmark
        )
        if base.get("target_identity") is None and identity is not None:
            base["target_identity"] = str(identity)
        return base

    def build_pre_action_binding_context(
        self, raw_state: Any, history: list[dict[str, Any]], **context: Any,
    ):
        """Bind the exposed SWE pre-action target into the runtime context.

        Retrieval scores target scope against the *context* identity, so the
        derived SWE target must be part of the pre-action observables rather
        than only appearing in the exposure dictionary.
        """

        raw = dict(raw_state or {})
        observables = dict(raw.get("observables", raw) or {})
        exposed = self.expose_pre_action_observables(
            raw_state, history, **context
        )
        identity = exposed.get("target_identity")
        if identity is not None and observables.get("target_identity") is None:
            observables["target_identity"] = str(identity)
            raw["observables"] = observables
        return super().build_pre_action_binding_context(
            raw, history, **context
        )

    def classify_task_scope(self, raw_state: Any) -> dict[str, Any]:
        raw = dict(raw_state or {})
        return {
            "task_id": raw.get("task_id"),
            "repository_identity": raw.get("repository_identity"),
            "benchmark": self.benchmark,
        }

    def execute_advice(self, action: NormalizedAction, guidance: str) -> NormalizedAction:
        self.advice.append(guidance)
        return action

    def execute_enforcement(
        self, action: NormalizedAction, constraint: dict[str, Any]
    ) -> NormalizedAction | None:
        kind = constraint.get("kind")
        if action.action_type == "final_answer" and kind in {"block_finalization", "require_validation"}:
            replacement = constraint.get("replacement_action", "git diff --check")
            return NormalizedAction("shell", replacement, raw=replacement)
        if kind == "replace_repeated_failure":
            replacement = constraint.get("replacement_action", "git status --short")
            if replacement == "noop()":
                # The shared constructor emits a browser no-op. Use the
                # existing read-only SWE redirect for this constraint.
                replacement = "git status --short"
            return NormalizedAction("shell", replacement, raw=replacement)
        return None

    def validate_enforcement_constraint(
        self, action: NormalizedAction, constraint: dict[str, Any],
        **context: Any,
    ) -> tuple[bool, str]:
        valid, reason = super().validate_enforcement_constraint(
            action, constraint, **context
        )
        if not valid:
            return valid, reason
        if constraint.get("kind") not in {
            "block_finalization", "require_validation",
            "replace_repeated_failure", "require_inspection",
        }:
            return False, "unsupported_swe_enforcement_kind"
        replacement = constraint.get("replacement_action")
        if replacement is not None:
            text = str(replacement)
            if text not in {"git status --short", "git diff --check", "pytest -q"} and not (
                text == "noop()" and constraint["kind"] == "replace_repeated_failure"
            ):
                return False, "unrecognized_swe_redirect"
            if not text.strip() or re.search(
                r"(^|\s)(rm\s+-rf|sudo|git\s+reset\s+--hard|curl|wget)(\s|$)",
                text, re.I,
            ):
                return False, "destructive_or_out_of_scope_redirect"
            if re.search(r"(tests? passed|resolved|official success)", text, re.I):
                return False, "unsupported_result_claim"
        return True, "swe_constraint_valid"

    def can_execute_redirect(
        self, action: NormalizedAction, **context: Any
    ) -> tuple[bool, str]:
        if action.action_type not in {"shell", "validation"}:
            return False, "unsupported_swe_redirect_action_type"
        if re.search(r"(^|\s)(rm\s+-rf|sudo|git\s+reset\s+--hard)(\s|$)", action.text, re.I):
            return False, "destructive_redirect"
        return True, "swe_redirect_valid"

    def supports_action(self, action: str) -> bool:
        return action in {"NOOP", "ADVISE", "ENFORCE", "DOWNGRADE", "RELEASE"}

    def extract_official_result(self, raw_result: Any) -> dict[str, Any]:
        raw = dict(raw_result or {})
        return {
            "official_success": raw.get("resolved"),
            "official_reward": None,
            "exit_status": raw.get("exit_status"),
            "resolved": raw.get("resolved"),
            "aeb_integrity": raw.get("aeb_integrity"),
        }

    def build_audit_context(self, **context: Any) -> dict[str, Any]:
        return {"benchmark": self.benchmark, "adapter_version": self.version, **context}

    def normalize_action_observation_pair(
        self, row: dict[str, Any], **context: Any
    ) -> list[dict[str, Any]]:
        return normalize_pair(self, row, **context)

    def normalize_runtime_event(
        self, raw_event: Any, **context: Any
    ) -> NormalizedRuntimeEvent:
        rows = self.normalize_action_observation_pair(dict(raw_event), **context)
        return NormalizedRuntimeEvent.from_dict(rows[context.get("pair_index", 0)])

    def build_trajectory_evidence_view(
        self, events: list[dict[str, Any]], **context: Any
    ) -> TrajectoryEvidenceView:
        normalized = []
        for row in events:
            normalized.extend(self.normalize_action_observation_pair(row, **context))
        learning_visible_only = bool(context.get("learning_visible_only"))
        outcome = (
            {
                "exit_status": dict(
                    context.get("task_result", {})).get("exit_status"),
                "completion_state": dict(
                    context.get("task_result", {})).get(
                        "exit_status", "unknown"),
                "runtime_result_reference": dict(
                    context.get("task_result", {})).get(
                        "runtime_result_reference"),
                "ambiguity_flags": list(dict(
                    context.get("task_result", {})).get(
                        "ambiguity_flags", ())),
            }
            if learning_visible_only else
            self.extract_task_outcome(context.get("task_result", {}))
        )
        append_task_outcome_events(
            normalized, adapter=self, task_outcome=outcome,
            learning_visible_only=learning_visible_only,
        )
        return TrajectoryEvidenceView(
            tuple(NormalizedRuntimeEvent.from_dict(item) for item in normalized),
            task_result_reference=context["task_result_reference"],
            task_outcome=outcome,
            task_context=context.get("task_context"),
        )

    def classify_progress_signal(self, event: Any) -> bool | None:
        raw = dict(event or {})
        return bool(raw.get("source_modified") or raw.get("diff_seen") or raw.get("material_progress"))

    def classify_failure_signal(self, event: Any) -> bool | None:
        value = dict(event or {}).get("explicit_failure")
        return value if isinstance(value, bool) else None

    def classify_validation_signal(self, event: Any) -> str | None:
        raw = dict(event or {})
        action = raw.get("action")
        if getattr(action, "action_type", None) != "validation":
            return None
        return "failed" if raw.get("observation", {}).get("explicit_failure") else "passed"

    def classify_finalization_signal(self, event: Any) -> str | None:
        return "attempt" if getattr(event, "action_type", None) == "final_answer" else None

    def extract_task_outcome(self, raw_result: Any) -> dict[str, Any]:
        result = self.extract_official_result(raw_result)
        # Submitted and limits are exit states, never inferred resolution.
        result.update({
            "official_result_reference": dict(raw_result or {}).get("official_result_reference"),
            "completion_state": dict(raw_result or {}).get("exit_status", "unknown"),
            "ambiguity_flags": (
                ["official_resolution_unavailable"]
                if result["official_success"] is None else []
            ),
        })
        return result

    def extract_environment_obligation_signals(
        self, raw_event: Any
    ) -> tuple[dict[str, Any], ...]:
        raw = dict(raw_event or {})
        return tuple(raw.get("environment_obligations", ()))
