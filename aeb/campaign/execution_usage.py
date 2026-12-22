"""Provider-returned execution usage capture for WebArena model calls."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from .provider_model_identity import (
    canonicalize_returned_model,
    configured_deepseek_base_url,
)


LEGACY_EXECUTION_USAGE_SCHEMA = "aeb.webarena_execution_usage.v1"
EXECUTION_USAGE_SCHEMA = "aeb.webarena_execution_usage.v2"
USAGE_ACCOUNTING_VERSION = "aeb.webarena_usage_accounting.v2"


def canonical_execution_identity(
    provider: object, requested_model: object, returned_model: object,
) -> tuple[str | None, str | None]:
    """Return (routing-validated returned identity, raw provider metadata)."""

    raw = str(returned_model) if returned_model is not None else None
    canonical = canonicalize_returned_model(
        provider=provider,
        requested_model=requested_model,
        returned_model=raw,
        base_url=configured_deepseek_base_url(),
    )
    return (canonical if canonical is not None else raw), raw


def execution_usage_schema() -> dict[str, Any]:
    nullable = {
        "task_id", "stream_index", "returned_model", "input_tokens",
        "output_tokens", "total_tokens", "usage_unavailable_reason",
        "error_type", "error_message", "audit_artifact_path",
        "latency_seconds",
    }
    integer = {
        "stream_index", "execution_attempt_index", "retry_attempt_index",
        "input_tokens", "output_tokens", "total_tokens",
    }
    boolean = {"usage_returned_by_provider"}
    number = {"latency_seconds"}
    fields = (
        "schema_version", "call_id", "task_id", "stream_index",
        "requested_model", "returned_model", "provider", "call_status",
        "execution_attempt_index", "retry_attempt_index", "input_tokens",
        "output_tokens", "total_tokens", "latency_seconds",
        "usage_returned_by_provider", "usage_unavailable_reason",
        "error_type", "error_message", "audit_artifact_path",
    )
    properties = {}
    for field in fields:
        kind = (
            "integer" if field in integer else "boolean" if field in boolean
            else "number" if field in number else "string"
        )
        properties[field] = {
            "type": [kind, "null"] if field in nullable else kind
        }
    properties["schema_version"]["const"] = EXECUTION_USAGE_SCHEMA
    properties["call_status"]["enum"] = ["in_flight", "success", "failed"]
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "WebArenaExecutionUsageAttempt",
        "type": "object",
        "additionalProperties": False,
        "required": list(fields),
        "properties": properties,
    }


def _value(raw: Any, *names: str) -> Any:
    for name in names:
        if isinstance(raw, Mapping) and raw.get(name) is not None:
            return raw[name]
        value = getattr(raw, name, None)
        if value is not None:
            return value
    return None


def provider_usage(response: Any) -> tuple[int | None, int | None, int | None]:
    """Extract provider usage without estimating missing values."""

    usage = _value(response, "usage", "usage_metadata")
    if usage is None:
        return None, None, None
    input_tokens = _value(
        usage, "prompt_tokens", "input_tokens", "prompt_token_count"
    )
    output_tokens = _value(
        usage, "completion_tokens", "output_tokens", "candidates_token_count"
    )
    total_tokens = _value(usage, "total_tokens", "total_token_count")
    return tuple(
        int(value) if value is not None else None
        for value in (input_tokens, output_tokens, total_tokens)
    )


class ExecutionUsageRecorder:
    """Durably journal every physical provider attempt before transport.

    A completed call has a start row and a terminal row with the same call ID.
    Readers collapse that journal pair.  If the process is killed inside the
    transport, the start row remains authoritative evidence of one physical
    attempt with no returned usage.
    """

    def __init__(
        self,
        path: str | Path | None,
        *,
        task_id: str | None,
        stream_index: int | None,
        requested_model: str,
        provider: str,
    ):
        self.path = Path(path).resolve() if path else None
        self.task_id = task_id
        self.stream_index = stream_index
        self.requested_model = requested_model
        self.provider = provider
        self._sequence = 0
        self._lock = threading.RLock()

    def _append(self, row: Mapping[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(row), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _new_call_id(self) -> tuple[int, str]:
        with self._lock:
            self._sequence += 1
            sequence = self._sequence
        return sequence, (
            f"{self.task_id or 'task'}:{self.stream_index or 0}:"
            f"execution_attempt_{sequence:06d}"
        )

    def begin(
        self, *, started_at: float, retry_attempt_index: int,
    ) -> dict[str, Any]:
        """Fsync physical-attempt evidence immediately before provider I/O."""

        sequence, call_id = self._new_call_id()
        row = {
            "schema_version": EXECUTION_USAGE_SCHEMA,
            "call_id": call_id,
            "task_id": self.task_id,
            "stream_index": self.stream_index,
            "requested_model": self.requested_model,
            "returned_model": None,
            "provider": self.provider,
            "call_status": "in_flight",
            "execution_attempt_index": sequence,
            "retry_attempt_index": retry_attempt_index,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "latency_seconds": None,
            "usage_returned_by_provider": False,
            "usage_unavailable_reason": (
                "provider_attempt_interrupted_before_terminal_record"
            ),
            "error_type": None,
            "error_message": None,
            "audit_artifact_path": str(self.path) if self.path else None,
        }
        self._append(row)
        return {**row, "_started_at_monotonic": started_at}

    def finish(
        self, attempt: Mapping[str, Any], *, response: Any | None = None,
        error: BaseException | None = None,
    ) -> dict[str, Any]:
        """Append the terminal state for one previously journaled attempt."""

        if attempt.get("call_status") != "in_flight":
            raise ValueError("provider attempt token is not in flight")
        started_at = float(attempt.get("_started_at_monotonic", time.monotonic()))
        input_tokens, output_tokens, total_tokens = provider_usage(response)
        usage_returned = all(
            value is not None
            for value in (input_tokens, output_tokens, total_tokens)
        )
        returned_model = _value(response, "model", "model_version")
        unavailable_reason = None if usage_returned else (
            "provider_call_failed_without_usage" if error is not None
            else "provider_did_not_return_complete_usage"
        )
        row = {
            key: value for key, value in attempt.items()
            if not key.startswith("_")
        }
        canonical_returned, provider_returned = canonical_execution_identity(
            self.provider, self.requested_model, returned_model,
        )
        row.update({
            "returned_model": canonical_returned,
            "provider_returned_model": provider_returned,
            "call_status": "failed" if error is not None else "success",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "latency_seconds": max(0.0, time.monotonic() - started_at),
            "usage_returned_by_provider": usage_returned,
            "usage_unavailable_reason": unavailable_reason,
            "error_type": type(error).__name__ if error is not None else None,
            "error_message": str(error) if error is not None else None,
        })
        if self.path is None:
            return row
        # Replace the durable in-flight row atomically.  Thus normal JSONL
        # remains one row per physical attempt, while a process killed before
        # this point leaves the already-fsynced in-flight row harvestable.
        lines = self.path.read_text(encoding="utf-8").splitlines()
        replaced = False
        output: list[str] = []
        for line in lines:
            current = json.loads(line)
            if (
                not replaced
                and current.get("call_id") == row["call_id"]
                and current.get("call_status") == "in_flight"
            ):
                output.append(json.dumps(row, sort_keys=True))
                replaced = True
            else:
                output.append(line)
        if not replaced:
            raise RuntimeError("in-flight provider journal row disappeared")
        temporary = self.path.with_name(
            f".{self.path.name}.{uuid4().hex}.tmp"
        )
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write("\n".join(output) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)
        directory_fd = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return row

    def record(
        self,
        *,
        started_at: float,
        retry_attempt_index: int,
        response: Any | None = None,
        error: BaseException | None = None,
    ) -> dict[str, Any]:
        sequence, call_id = self._new_call_id()
        input_tokens, output_tokens, total_tokens = provider_usage(response)
        usage_returned = all(
            value is not None
            for value in (input_tokens, output_tokens, total_tokens)
        )
        returned_model = _value(response, "model", "model_version")
        status = "failed" if error is not None else "success"
        unavailable_reason = None
        if not usage_returned:
            unavailable_reason = (
                "provider_call_failed_without_usage"
                if error is not None
                else "provider_did_not_return_complete_usage"
            )
        canonical_returned, provider_returned = canonical_execution_identity(
            self.provider, self.requested_model, returned_model,
        )
        row = {
            "schema_version": EXECUTION_USAGE_SCHEMA,
            "call_id": call_id,
            "task_id": self.task_id,
            "stream_index": self.stream_index,
            "requested_model": self.requested_model,
            "returned_model": canonical_returned,
            "provider_returned_model": provider_returned,
            "provider": self.provider,
            "call_status": status,
            "execution_attempt_index": sequence,
            "retry_attempt_index": retry_attempt_index,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "latency_seconds": max(0.0, time.monotonic() - started_at),
            "usage_returned_by_provider": usage_returned,
            "usage_unavailable_reason": unavailable_reason,
            "error_type": type(error).__name__ if error is not None else None,
            "error_message": str(error) if error is not None else None,
            "audit_artifact_path": str(self.path) if self.path else None,
        }
        self._append(row)
        return row


def read_execution_usage(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    rows_by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("schema_version") not in {
                LEGACY_EXECUTION_USAGE_SCHEMA, EXECUTION_USAGE_SCHEMA,
            }:
                raise ValueError(f"invalid execution usage schema: {path}")
            call_id = str(row.get("call_id") or "")
            if not call_id:
                raise ValueError(
                    f"missing execution call ID: {path}:{line_number}"
                )
            prior = rows_by_id.get(call_id)
            if prior is None:
                order.append(call_id)
            elif not (
                prior.get("call_status") == "in_flight"
                and row.get("call_status") in {"success", "failed"}
            ):
                raise ValueError(
                    f"invalid duplicate execution call journal entry: "
                    f"{path}:{line_number}"
                )
            rows_by_id[call_id] = dict(row)
    return [rows_by_id[call_id] for call_id in order]


def summarize_execution_usage(
    rows: Sequence[Mapping[str, Any]],
    *,
    artifact_paths: Sequence[str | Path] = (),
) -> dict[str, Any]:
    records = [dict(row) for row in rows]
    successes = [row for row in records if row.get("call_status") == "success"]
    failures = [
        row for row in records
        if row.get("call_status") in {"failed", "in_flight"}
    ]
    returned = [
        row for row in records if row.get("usage_returned_by_provider") is True
    ]
    unavailable = [
        str(row.get("usage_unavailable_reason"))
        for row in records
        if row.get("usage_returned_by_provider") is not True
    ]
    usage_complete = bool(records) and not unavailable
    models = [
        str(row["returned_model"])
        for row in successes if row.get("returned_model")
    ]
    return {
        "schema_version": "aeb.webarena_execution_usage_summary.v1",
        "accounting_version": USAGE_ACCOUNTING_VERSION,
        "execution_attempts": len(records),
        "successful_execution_calls": len(successes),
        "failed_execution_calls": len(failures),
        "billable_execution_calls": len(returned),
        "execution_calls_with_returned_usage": len(returned),
        "execution_input_tokens": (
            sum(int(row["input_tokens"]) for row in returned)
            if returned else 0 if not records else None
        ),
        "execution_output_tokens": (
            sum(int(row["output_tokens"]) for row in returned)
            if returned else 0 if not records else None
        ),
        "execution_total_tokens": (
            sum(int(row["total_tokens"]) for row in returned)
            if returned else 0 if not records else None
        ),
        "usage_complete": usage_complete,
        "usage_unavailable_reason": (
            None if usage_complete
            else ";".join(sorted(set(unavailable)))
            if unavailable
            else "execution_usage_artifact_missing"
        ),
        "returned_model": models[-1] if models else None,
        "returned_models": sorted(set(models)),
        "provider": (
            str(records[-1].get("provider")) if records else None
        ),
        "audit_artifact_paths": [str(Path(path).resolve()) for path in artifact_paths],
    }


def aggregate_attempt_usage(
    attempt_roots: Sequence[str | Path],
) -> dict[str, Any]:
    """Read-only cumulative accounting over preserved attempt directories.

    Live JSONL is preferred over a normal summary so an interrupted child
    cannot hide usage merely by dying before summary creation.  A directory
    with neither artifact is a zero-call attempt with explicit unavailable
    provenance, never a source of null token poisoning.
    """

    attempts: list[dict[str, Any]] = []
    for raw_root in attempt_roots:
        root = Path(raw_root).resolve()
        live_paths = sorted(root.rglob("*.execution_usage.jsonl"))
        if live_paths:
            rows = read_execution_usage(live_paths)
            summary = summarize_execution_usage(
                rows, artifact_paths=live_paths
            )
            source = "live_execution_usage_journal"
        else:
            summary_paths = sorted(root.rglob("execution_usage_summary.json"))
            if summary_paths:
                summary = json.loads(summary_paths[0].read_text(encoding="utf-8"))
                source = "normal_execution_usage_summary"
            else:
                summary = summarize_execution_usage((), artifact_paths=())
                source = "verified_no_usage_artifact"
        attempts.append({
            "attempt_root": str(root), "source": source, "summary": summary
        })

    def total(field: str) -> int:
        return sum(
            int((attempt["summary"].get(field) or 0))
            for attempt in attempts
        )

    reasons = sorted({
        str(attempt["summary"].get("usage_unavailable_reason"))
        for attempt in attempts
        if attempt["summary"].get("usage_unavailable_reason")
        not in (None, "")
    })
    execution_attempts = total("execution_attempts")
    returned_usage = total("execution_calls_with_returned_usage")
    return {
        "schema_version": "aeb.webarena_cumulative_attempt_usage.v2",
        "accounting_version": USAGE_ACCOUNTING_VERSION,
        "attempt_count": len(attempts),
        "execution_calls": execution_attempts,
        "execution_attempts": execution_attempts,
        "successful_execution_calls": total("successful_execution_calls"),
        "failed_execution_calls": total("failed_execution_calls"),
        "billable_execution_calls": total("billable_execution_calls"),
        "execution_calls_with_returned_usage": returned_usage,
        "execution_input_tokens": total("execution_input_tokens"),
        "execution_output_tokens": total("execution_output_tokens"),
        "execution_total_tokens": total("execution_total_tokens"),
        "usage_unavailable_reason": ";".join(reasons) if reasons else None,
        "attempts": attempts,
    }


def write_usage_summary(path: str | Path, summary: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(dict(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
