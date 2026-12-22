"""Deterministic pre-model context budgeting and chronological compaction."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


COMPACTION_VERSION = "aeb-context-compaction-v1"
MODIFICATION_RE = re.compile(
    r"apply_patch|sed\s+(?:-[^\s]*i|--in-place)|"
    r"(?:cat|echo).*(?:>|>>)|python.*(?:write|replace)|tee\s+",
    re.I,
)
CURRENT_STATE_RE = re.compile(r"\bgit\s+(?:status|diff)\b|\bpwd\b", re.I)


class ContextBudgetExceeded(RuntimeError):
    """Raised locally before provider invocation when compaction is insufficient."""


@dataclass(frozen=True)
class CompactionResult:
    messages: list[dict[str, Any]]
    estimated_tokens_before: int
    estimated_tokens_after: int
    messages_removed: int
    messages_summarized: int
    removed_message_types: tuple[str, ...]
    summarized_message_types: tuple[str, ...]
    preserved_h5_critical_event_ids: tuple[str, ...]
    active_h5_episode: bool
    compacted: bool
    compaction_version: str = COMPACTION_VERSION


def conservative_token_estimate(messages: Sequence[Mapping[str, Any]]) -> int:
    """Fallback estimate deliberately over-counts typical English/code text."""
    serialized = json.dumps(
        list(messages), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return (len(serialized.encode("utf-8")) + 2) // 3 + 12 * len(messages) + 64


class ModelInputContextGuard:
    def __init__(
        self,
        *,
        model_name: str,
        context_limit: int = 128_000,
        safe_input_budget: int = 120_000,
        log_path: str | Path | None = None,
        estimator: Callable[[Sequence[Mapping[str, Any]]], int] | None = None,
    ):
        if safe_input_budget <= 0 or context_limit <= safe_input_budget:
            raise ValueError("safe input budget must be positive and below context limit")
        self.model_name = model_name
        self.context_limit = context_limit
        self.safe_input_budget = safe_input_budget
        self.log_path = Path(log_path) if log_path else None
        self._estimator = estimator
        self.compaction_generation = 0

    def estimate(self, messages: Sequence[Mapping[str, Any]]) -> int:
        if self._estimator is not None:
            return int(self._estimator(messages))
        try:
            import tiktoken

            try:
                encoding = tiktoken.encoding_for_model(self.model_name)
            except KeyError:
                encoding = tiktoken.get_encoding("o200k_base")
            # Count the complete deterministic serialization plus conservative
            # per-message framing overhead.
            return sum(
                len(
                    encoding.encode(
                        json.dumps(
                            dict(message),
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    )
                )
                + 12
                for message in messages
            )
        except Exception:
            return conservative_token_estimate(messages)

    def _append(self, record: Mapping[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as handle:
            handle.write(json.dumps(dict(record), sort_keys=True) + "\n")

    @staticmethod
    def _summary(content: str, limit: int, label: str) -> str:
        if len(content) <= limit:
            return content
        edge = max(100, (limit - len(label) - 40) // 2)
        return (
            f"[{label}; original_chars={len(content)}]\n"
            + content[:edge]
            + "\n...[deterministically compacted]...\n"
            + content[-edge:]
        )

    def prepare(
        self,
        messages: list[dict[str, Any]],
        *,
        decision_id: str,
        h5_state: Mapping[str, Any] | None = None,
    ) -> CompactionResult:
        before = self.estimate(messages)
        critical_ids = tuple(
            str(value)
            for value in (h5_state or {}).get("critical_event_ids", [])
            if value is not None
        )
        active = bool((h5_state or {}).get("active_episode"))
        self._append(
            {
                "event_type": "context_budget_check",
                "decision_id": decision_id,
                "estimated_tokens_before": before,
                "safe_input_budget": self.safe_input_budget,
                "context_limit": self.context_limit,
                "compaction_required": before > self.safe_input_budget,
                "active_h5_episode": active,
                "preserved_h5_critical_event_ids": list(critical_ids),
                "compaction_version": COMPACTION_VERSION,
            }
        )
        if before <= self.safe_input_budget:
            return CompactionResult(
                messages=[dict(row) for row in messages],
                estimated_tokens_before=before,
                estimated_tokens_after=before,
                messages_removed=0,
                messages_summarized=0,
                removed_message_types=(),
                summarized_message_types=(),
                preserved_h5_critical_event_ids=critical_ids,
                active_h5_episode=active,
                compacted=False,
            )

        working = [dict(row) for row in messages]
        protected = {
            index for index, row in enumerate(working) if row.get("role") == "system"
        }
        first_user = next(
            (i for i, row in enumerate(working) if row.get("role") == "user"), None
        )
        if first_user is not None:
            protected.add(first_user)
        protected.update(range(max(0, len(working) - 2), len(working)))
        recent_special = [
            index
            for index, row in enumerate(working)
            if MODIFICATION_RE.search(str(row.get("content") or ""))
            or CURRENT_STATE_RE.search(str(row.get("content") or ""))
        ][-4:]
        protected.update(recent_special)

        summarized = 0
        summarized_types: list[str] = []
        if h5_state:
            summary = {
                "active_deterministic_failure_identity": h5_state.get(
                    "active_failure_identity"
                ),
                "affected_target_artifact": h5_state.get("affected_target_artifact"),
                "repair_precondition_state": h5_state.get("repair_precondition_state"),
                "open_h5_episode_state": h5_state.get("open_episode_state"),
                "recurrence_history": h5_state.get("recurrence_history"),
                "actual_control_provenance": h5_state.get(
                    "actual_control_provenance"
                ),
                "critical_event_ids": list(critical_ids),
            }
            insertion = (first_user + 1) if first_user is not None else len(protected)
            working.insert(
                insertion,
                {
                    "role": "system",
                    "content": "[AEB STRUCTURED H5 STATE v1]\n"
                    + json.dumps(summary, ensure_ascii=False, sort_keys=True),
                },
            )
            protected = {
                index + 1 if index >= insertion else index for index in protected
            }
            protected.add(insertion)
            summarized += 1
            summarized_types.append("structured_h5_state")

        # First remove older byte-identical observations, retaining the latest.
        last_observation: dict[str, int] = {}
        duplicates = set()
        for index in range(len(working) - 1, -1, -1):
            row = working[index]
            if row.get("role") != "user" or index in protected:
                continue
            content = str(row.get("content") or "")
            if content in last_observation:
                duplicates.add(index)
            else:
                last_observation[content] = index
        removed_types = [
            str(working[index].get("role") or "unknown")
            for index in sorted(duplicates)
        ]
        removed = len(duplicates)
        working = [row for index, row in enumerate(working) if index not in duplicates]

        # Recompute protection by semantic role/content after deletion.
        protected_ids = {
            id(row)
            for row in working
            if row.get("role") == "system"
            or row is working[0]
            or row in working[-2:]
        }
        if first_user is not None:
            first_remaining_user = next(
                (row for row in working if row.get("role") == "user"), None
            )
            if first_remaining_user:
                protected_ids.add(id(first_remaining_user))
        for row in working:
            text = str(row.get("content") or "")
            if row in working[-8:] and (
                MODIFICATION_RE.search(text) or CURRENT_STATE_RE.search(text)
            ):
                protected_ids.add(id(row))

        for row in working:
            if id(row) in protected_ids:
                continue
            content = str(row.get("content") or "")
            limit = 1_200 if row.get("role") == "user" else 700
            replacement = self._summary(content, limit, "old message summary")
            if replacement != content:
                row["content"] = replacement
                summarized += 1
                summarized_types.append(str(row.get("role") or "unknown"))

        # Remove oldest unprotected messages until below budget.
        while self.estimate(working) > self.safe_input_budget:
            removable = next(
                (index for index, row in enumerate(working) if id(row) not in protected_ids),
                None,
            )
            if removable is None:
                break
            removed_types.append(
                str(working[removable].get("role") or "unknown")
            )
            working.pop(removable)
            removed += 1
        after = self.estimate(working)
        record = {
            "event_type": "context_compaction",
            "decision_id": decision_id,
            "estimated_tokens_before": before,
            "estimated_tokens_after": after,
            "messages_removed": removed,
            "messages_summarized": summarized,
            "removed_message_types": dict(Counter(removed_types)),
            "summarized_message_types": dict(Counter(summarized_types)),
            "preserved_h5_critical_event_ids": list(critical_ids),
            "compaction_version": COMPACTION_VERSION,
            "active_h5_episode": active,
            "safe_input_budget": self.safe_input_budget,
            "context_limit": self.context_limit,
        }
        self.compaction_generation += 1
        record["context_compaction_generation"] = self.compaction_generation
        self._append(record)
        if after > self.safe_input_budget:
            self._append(
                {
                    **record,
                    "event_type": "local_context_budget_exceeded",
                    "provider_called": False,
                }
            )
            raise ContextBudgetExceeded(
                f"Estimated input {after} exceeds safe budget "
                f"{self.safe_input_budget} after deterministic compaction"
            )
        return CompactionResult(
            messages=working,
            estimated_tokens_before=before,
            estimated_tokens_after=after,
            messages_removed=removed,
            messages_summarized=summarized,
            removed_message_types=tuple(removed_types),
            summarized_message_types=tuple(summarized_types),
            preserved_h5_critical_event_ids=critical_ids,
            active_h5_episode=active,
            compacted=True,
        )

    def log_model_error(self, kind: str, error: BaseException) -> None:
        self._append(
            {
                "event_type": kind,
                "error_class": type(error).__name__,
                "message": str(error),
            }
        )
