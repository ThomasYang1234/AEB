"""Opt-in, observation-only WebArena stage breadcrumbs.

This module deliberately has no Playwright dependency.  Callers must pass only
values already obtained by the uninstrumented runtime; tracing must never read
the page merely to enrich a breadcrumb.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any


TRACE_ENV = "AEB_WEBARENA_OBS_STAGE_TRACE"
TRACE_TASK_ID_ENV = "AEB_WEBARENA_TASK_ID"
TRACE_PREFIX = "AEB_WEBARENA_OBS_STAGE "


@dataclass(frozen=True)
class ObservationStageToken:
    stage: str
    started_at: float
    task_id: str | None
    page_url: str | None


def observation_stage_trace_enabled() -> bool:
    return os.environ.get(TRACE_ENV) == "1"


def observation_trace_task_id(owner: Any = None) -> str | None:
    """Return a task ID without invoking browser or task methods."""

    configured = os.environ.get(TRACE_TASK_ID_ENV)
    if configured:
        return configured
    task = getattr(owner, "task", None) if owner is not None else None
    value = getattr(task, "task_id", None) if task is not None else None
    if isinstance(value, (str, int)):
        return str(value)
    return None


def _emit(payload: dict[str, Any]) -> None:
    sys.stderr.write(
        TRACE_PREFIX
        + json.dumps(payload, sort_keys=True, separators=(",", ":"))
        + "\n"
    )
    sys.stderr.flush()


def observation_stage_start(
    stage: str,
    *,
    task_id: str | None = None,
    page_url: str | None = None,
) -> ObservationStageToken | None:
    if not observation_stage_trace_enabled():
        return None
    now = time.monotonic()
    token = ObservationStageToken(stage, now, task_id, page_url)
    _emit({
        "elapsed_seconds": None,
        "event": "START",
        "monotonic_timestamp": now,
        "page_url": page_url,
        "pid": os.getpid(),
        "stage": stage,
        "task_id": task_id,
    })
    return token


def observation_stage_end(
    token: ObservationStageToken | None,
    *,
    page_url: str | None = None,
) -> None:
    if token is None:
        return
    now = time.monotonic()
    _emit({
        "elapsed_seconds": now - token.started_at,
        "event": "END",
        "monotonic_timestamp": now,
        "page_url": page_url if page_url is not None else token.page_url,
        "pid": os.getpid(),
        "stage": token.stage,
        "task_id": token.task_id,
    })


def observation_stage_error(
    token: ObservationStageToken | None,
    error: BaseException,
    *,
    page_url: str | None = None,
) -> None:
    if token is None:
        return
    now = time.monotonic()
    _emit({
        "elapsed_seconds": now - token.started_at,
        "event": "ERROR",
        "exception_message": str(error),
        "exception_type": type(error).__name__,
        "monotonic_timestamp": now,
        "page_url": page_url if page_url is not None else token.page_url,
        "pid": os.getpid(),
        "stage": token.stage,
        "task_id": token.task_id,
    })
