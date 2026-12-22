"""Compact WebArena trajectories consumed by the AEB learner."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class CompactWebArenaTrajectory:
    text: str
    think_count: int
    action_count: int
    final_user_answer: str | None


def _final_user_answer(action: str) -> str | None:
    """Return a literal send_msg_to_user payload without executing the action."""

    try:
        expression = ast.parse(action.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    if not isinstance(expression, ast.Call):
        return None
    function = expression.func
    if not isinstance(function, ast.Name) or function.id != "send_msg_to_user":
        return None
    if len(expression.args) != 1 or expression.keywords:
        return None
    try:
        value = ast.literal_eval(expression.args[0])
    except (ValueError, TypeError, SyntaxError):
        return None
    return value if isinstance(value, str) else None


def compact_step_from_agent_info(agent_info: Mapping[str, Any]) -> dict[str, str] | None:
    """Select only original ReasoningBank think/action fields from agent output."""

    from .trajectory_helpers import _extract_think_from_output as extract_think
    action = agent_info.get("action")
    if not isinstance(action, str) or not action.strip():
        return None
    think = extract_think(dict(agent_info))
    return {
        "think": str(think or ""),
        "action": action,
    }


def compact_trajectory_from_steps(
    steps: Sequence[Mapping[str, str]],
) -> CompactWebArenaTrajectory:
    """Format ordered compact steps with the original ReasoningBank helper."""

    from .trajectory_helpers import format_trajectory
    think_list = [str(step.get("think") or "") for step in steps]
    action_list = [str(step.get("action") or "") for step in steps]
    if not action_list or any(not action.strip() for action in action_list):
        raise ValueError("WebArena compact trajectory requires an action")
    text = format_trajectory(think_list, action_list)
    final_answer = next(
        (
            answer
            for action in reversed(action_list)
            if (answer := _final_user_answer(action)) is not None
        ),
        None,
    )
    if final_answer is not None:
        text += f"\n\n<final_answer>\n{final_answer}\n</final_answer>"
    return CompactWebArenaTrajectory(
        text=text,
        think_count=len(think_list),
        action_count=len(action_list),
        final_user_answer=final_answer,
    )
