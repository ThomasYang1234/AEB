"""WebArena/BrowserGym normalization without importing environment classes."""

from __future__ import annotations

import re
from typing import Any

from .base import BenchmarkAdapter
from aeb.core.schemas import NormalizedAction, NormalizedState
from .evidence import append_task_outcome_events, normalize_pair
from aeb.learner.runtime_events import (
    NormalizedRuntimeEvent, TrajectoryEvidenceView,
)


ACTION_RE = re.compile(r"^\s*(\w+)\s*\((.*)\)\s*$", re.S)
FAILURE_RE = re.compile(r"(not found|invalid|failed|error|not clickable|timeout)", re.I)


class WebArenaAdapter(BenchmarkAdapter):
    benchmark = "webarena"
    version = "aeb-webarena-adapter-v1"

    def __init__(self):
        self.advice: list[str] = []

    @property
    def capabilities(self) -> set[str]:
        return {
            "advice_context", "advice_delivery", "enforcement",
            "mandatory_replan", "safe_redirect", "block_finalization",
            "browser_action_replacement", "replace_with_inspection",
            "official_evaluator_router",
        }

    def list_supported_observable_keys(self) -> tuple[str, ...]:
        return (
            "task_id", "task_objective", "current_observation_text",
            "site", "domain", "page_identity", "url",
            "navigation_state", "target_identity", "target_type",
            "proposed_action_type", "proposed_action_target",
            "browser_tool_failure", "unresolved_explicit_failure",
            "repeated_action_signature", "repeated_failed_action",
            "navigation_progress", "workflow_progress", "form_progress",
            "material_progress", "validation_passed",
            "missing_required_validation",
            "environment_obligations", "attempting_finalization",
            "finalization_reversible", "environment_step_count",
            "remaining_budget", "cum_reward_state",
            "official_result_available", "autoevaluation_state",
            "recent_actions", "recent_failures", "action_role",
            "failure_signal", "progress_signal", "task_phase",
        )

    def normalize_state(self, raw_state: Any, **context: Any) -> NormalizedState:
        raw = dict(raw_state or {})
        obs = dict(raw.get("observables", {}))
        for field in (
            "site", "url", "page", "target_id", "navigation_state",
            "unresolved_task_obligation", "repeated_failed_action",
            "unsafe_finalization", "unverified_finalization", "material_progress",
            "failure_target_stable", "validation_available",
        ):
            if field in raw and field not in obs:
                obs[field] = raw[field]
        return NormalizedState(
            self.benchmark, str(raw.get("task_id", context.get("task_id", "unknown"))),
            int(raw.get("step", 0)), obs,
            bool(raw.get("parser_ambiguity", False)),
            bool(raw.get("action_role_ambiguity", False)),
            raw.get("run_id"),
        )

    def normalize_action(self, raw_action: Any, **context: Any) -> NormalizedAction:
        text = str(raw_action or "")
        match = ACTION_RE.match(text)
        name = match.group(1).lower() if match else "unknown"
        if name in {"send_msg_to_user", "submit", "final_answer", "stop"}:
            kind = "final_answer"
        elif name in {"click", "fill", "type", "press", "select_option"}:
            kind = "browser_mutation"
        elif name in {"goto", "open_url", "go_back", "go_forward"}:
            kind = "navigation"
        elif name in {"noop", "wait"}:
            kind = "status"
        else:
            kind = "browser_action"
        target = context.get("target_id")
        if target is None and match:
            target_match = re.search(r"['\"]([^'\"]+)['\"]", match.group(2))
            target = target_match.group(1) if target_match else None
        return NormalizedAction(kind, text, target, kind == "final_answer", raw_action)

    def normalize_observation(self, raw_observation: Any, **context: Any) -> dict[str, Any]:
        if isinstance(raw_observation, dict):
            text = str(raw_observation.get("text") or raw_observation.get("axtree_txt") or "")
            result = dict(raw_observation)
        else:
            text, result = str(raw_observation or ""), {}
        failure = result.get("explicit_failure")
        error = result.get("last_action_error")
        if isinstance(error, str):
            reported = bool(error.strip())
            failure = None if isinstance(failure, bool) and failure != reported else reported
        elif not isinstance(failure, bool):
            # Page text may quote an unrelated error. Only structured
            # browser status can establish failure for live control.
            failure = None
        result.update({"text": text, "explicit_failure": failure})
        return result

    def get_failure_state(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        failed = [x for x in history if x.get("observation", {}).get("explicit_failure")]
        signatures = [x.get("action", {}).get("text") for x in failed]
        return {
            "unresolved_explicit_failure": bool(failed),
            "repeated_failed_action": len(signatures) != len(set(signatures)) if signatures else False,
            "failure_count": len(failed),
        }

    def get_progress_state(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        changed = any(
            x.get("observation", {}).get("url_changed")
            or x.get("observation", {}).get("target_changed")
            or x.get("observation", {}).get("material_progress")
            for x in history
        )
        return {"material_progress": changed, "navigation_progress": changed}

    def get_validation_state(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        verified = any(x.get("observation", {}).get("constraint_checked") for x in history)
        return {"validation_passed": verified, "missing_required_validation": not verified}

    def get_finalization_state(self, action: NormalizedAction) -> dict[str, Any]:
        return {
            "attempting_finalization": action.action_type == "final_answer",
            "finalization_reversible": not action.irreversible,
        }

    def expose_runtime_observables(
        self, raw_state: Any, proposed_action: Any,
        history: list[dict[str, Any]], **context: Any,
    ) -> dict[str, Any]:
        raw = dict(raw_state or {})
        base = super().expose_runtime_observables(
            raw_state, proposed_action, history, **context
        )
        base.update({
            "task_id": raw.get("task_id", context.get("task_id")),
            "site": raw.get("site"), "domain": raw.get("domain"),
            "page_identity": raw.get("page_identity", raw.get("url")),
            "url": raw.get("url"),
            "navigation_state": raw.get("navigation_state"),
            # Preserve the canonical structured proposal target supplied by
            # BenchmarkAdapter when the raw observation has no target.  A
            # present-but-null raw key must not erase that proposal fact.
            "target_identity": next((
                value for value in (
                    raw.get("target_identity"), raw.get("target_id"),
                    base.get("target_identity"),
                ) if value is not None
            ), None),
            "target_type": raw.get("target_type"),
            "browser_tool_failure": raw.get(
                "browser_tool_failure",
                base.get("unresolved_explicit_failure", False),
            ),
            "repeated_action_signature": raw.get("repeated_action_signature"),
            "workflow_progress": raw.get("workflow_progress"),
            "form_progress": raw.get("form_progress"),
            "environment_obligations": tuple(raw.get("environment_obligations", ())),
            "environment_step_count": int(raw.get("step", 0)),
            "remaining_budget": raw.get("remaining_budget"),
            "cum_reward_state": raw.get("cum_reward_state"),
            "official_result_available": False,
            "autoevaluation_state": raw.get("autoevaluation_state"),
        })
        return base

    def classify_task_scope(self, raw_state: Any) -> dict[str, Any]:
        raw = dict(raw_state or {})
        return {
            "task_id": raw.get("task_id"), "site": raw.get("site"),
            "domain": raw.get("domain"), "benchmark": self.benchmark,
        }

    def execute_advice(self, action: NormalizedAction, guidance: str) -> NormalizedAction:
        self.advice.append(guidance)
        return action

    def execute_enforcement(
        self, action: NormalizedAction, constraint: dict[str, Any]
    ) -> NormalizedAction | None:
        if action.action_type == "final_answer" and constraint.get("kind") in {
            "block_finalization", "require_validation",
        }:
            replacement = constraint.get("replacement_action", "noop()")
            return NormalizedAction("status", replacement, raw=replacement)
        if constraint.get("kind") == "replace_repeated_failure":
            # The shared constraint describes intent. Browser-safe execution is
            # selected here rather than reusing a shell-oriented seed example.
            replacement = "noop()"
            return NormalizedAction("status", replacement, raw=replacement)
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
            "replace_repeated_failure", "safe_navigation",
        }:
            return False, "unsupported_webarena_enforcement_kind"
        replacement = constraint.get("replacement_action")
        if replacement is not None:
            redirect = self.normalize_action(replacement)
            valid_types = {"navigation", "status", "browser_action"}
            if redirect.action_type not in valid_types:
                return False, "irreversible_or_unsupported_browser_redirect"
            available = set(context.get("available_targets", ()))
            if redirect.target_id and available and redirect.target_id not in available:
                return False, "browser_redirect_target_unavailable"
            if re.search(r"(answer|secret|ground.?truth|reward)", redirect.text, re.I):
                return False, "hidden_answer_or_reward_injection"
        return True, "webarena_constraint_valid"

    def can_execute_redirect(
        self, action: NormalizedAction, **context: Any
    ) -> tuple[bool, str]:
        if action.action_type not in {"navigation", "status", "browser_action"}:
            return False, "unsupported_browser_redirect_action_type"
        available = set(context.get("available_targets", ()))
        if action.target_id and available and action.target_id not in available:
            return False, "browser_redirect_target_unavailable"
        return True, "webarena_redirect_valid"

    def supports_action(self, action: str) -> bool:
        return action in {"NOOP", "ADVISE", "ENFORCE", "DOWNGRADE", "RELEASE"}

    def extract_official_result(self, raw_result: Any) -> dict[str, Any]:
        raw = dict(raw_result or {})
        reward = raw.get("cum_reward")
        return {
            "official_success": (reward > 0) if isinstance(reward, (int, float)) else None,
            "official_reward": reward,
            "exit_status": raw.get("exit_status"),
            "evaluator_router_result": raw.get("evaluator_router_result"),
            "autoeval_success": raw.get("autoeval_success"),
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
                "autoeval_success": dict(
                    context.get("task_result", {})).get(
                        "autoeval_success"),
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
        return bool(raw.get("url_changed") or raw.get("target_changed") or raw.get("material_progress"))

    def classify_failure_signal(self, event: Any) -> bool | None:
        value = dict(event or {}).get("explicit_failure")
        return value if isinstance(value, bool) else None

    def classify_validation_signal(self, event: Any) -> str | None:
        raw = dict(event or {})
        if raw.get("constraint_checked") is True:
            return "passed"
        return None

    def classify_finalization_signal(self, event: Any) -> str | None:
        return "attempt" if getattr(event, "action_type", None) == "final_answer" else None

    def extract_task_outcome(self, raw_result: Any) -> dict[str, Any]:
        raw = dict(raw_result or {})
        result = self.extract_official_result(raw)
        router = raw.get("evaluator_router_result")
        if result["official_success"] is None and isinstance(router, bool):
            result["official_success"] = router
        result.update({
            "official_result_reference": raw.get("official_result_reference"),
            "completion_state": raw.get("exit_status", "unknown"),
            "ambiguity_flags": (
                ["autoeval_official_disagreement"]
                if raw.get("autoeval_success") is not None
                and result["official_success"] is not None
                and bool(raw["autoeval_success"]) != bool(result["official_success"])
                else []
            ),
        })
        return result

    def extract_environment_obligation_signals(
        self, raw_event: Any
    ) -> tuple[dict[str, Any], ...]:
        return tuple(dict(raw_event or {}).get("environment_obligations", ()))
