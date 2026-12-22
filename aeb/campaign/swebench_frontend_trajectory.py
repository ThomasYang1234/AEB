"""MiniSWE think/action trajectory rendering for the AEB learner view.

WebArena's authoritative learner consumes a compact ReasoningBank trajectory:
one ``<think>/<action>`` pair per logical decision cycle plus an optional
``<final_answer>`` block.  MiniSWE produces the same two atoms per step
(a reasoning section and exactly one bash action), so the SWE port renders the
identical typed contract instead of inventing a new evidence format.

The renderer is deliberately lossless with respect to the learner contract:
the produced text parses back into exactly one pair per logical cycle through
``aeb.campaign.learner_episode_view._parse_compact_trajectory``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


TRAJECTORY_VERSION = "aeb.swebench_compact_trajectory.v1"
SUBMISSION_SENTINELS = (
    "MINI_SWE_AGENT_FINAL_OUTPUT",
    "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
)
_BASH_BLOCK_RE = re.compile(r"```(?:bash|sh)?\s*\n(.*?)\n```", re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think(?:ing)?>\s*(.*?)\s*</think(?:ing)?>", re.DOTALL)


@dataclass(frozen=True)
class CompactSWEStep:
    think: str
    action: str
    submitted: bool = False
    final_output: str | None = None


def extract_think(response_content: str) -> str:
    """Extract the reasoning section MiniSWE asks the acting model for."""

    text = str(response_content or "")
    tagged = _THINK_TAG_RE.search(text)
    if tagged:
        return tagged.group(1).strip()
    blocks = list(_BASH_BLOCK_RE.finditer(text))
    head = text[: blocks[0].start()] if blocks else text
    head = re.sub(r"^\s*(?:THOUGHT|Thought)\s*:?\s*", "", head.strip())
    return head.strip()


def extract_action(response_content: str) -> str | None:
    blocks = _BASH_BLOCK_RE.findall(str(response_content or ""))
    if len(blocks) != 1:
        return None
    return blocks[0].strip()


def compact_step_from_response(
    response_content: str, action: str | None = None,
) -> CompactSWEStep | None:
    """Select only the learner-visible cycle atoms from one MiniSWE response."""

    resolved = extract_action(response_content) if action is None else str(action)
    if not resolved or not resolved.strip():
        return None
    submitted = any(
        sentinel in resolved for sentinel in SUBMISSION_SENTINELS
    )
    return CompactSWEStep(
        think=extract_think(response_content),
        action=resolved.strip(),
        submitted=submitted,
    )


def compact_step_from_agent_info(
    agent_info: Mapping[str, Any],
) -> CompactSWEStep | None:
    """Hook adapter: MiniSWE hands the hook its response and final action."""

    info = dict(agent_info or {})
    return compact_step_from_response(
        str(info.get("response") or ""), info.get("action")
    )


def render_compact_trajectory(
    steps: Sequence[Mapping[str, Any] | CompactSWEStep],
    *,
    final_output: str | None = None,
) -> str:
    """Render the frozen learner think/action contract for one task."""

    blocks: list[str] = []
    resolved_final = final_output
    for step in steps:
        value = step if isinstance(step, CompactSWEStep) else CompactSWEStep(
            think=str(dict(step).get("think") or ""),
            action=str(dict(step).get("action") or ""),
            submitted=bool(dict(step).get("submitted")),
            final_output=dict(step).get("final_output"),
        )
        if not value.action.strip():
            raise ValueError("SWE compact trajectory requires an action")
        blocks.append(
            f"<think>\n{value.think}\n</think>\n"
            f"<action>\n{value.action}\n</action>"
        )
        if value.submitted and value.final_output and resolved_final is None:
            resolved_final = value.final_output
    if not blocks:
        raise ValueError("SWE compact trajectory requires at least one action")
    text = "\n\n".join(blocks)
    if resolved_final:
        text += f"\n\n<final_answer>\n{resolved_final}\n</final_answer>"
    return text


def parsed_pair_count(rendered: str) -> int:
    """Count learner-parseable pairs; used by offline contract tests."""

    from aeb.campaign.learner_episode_view import _parse_compact_trajectory

    return len(_parse_compact_trajectory(rendered)[0])
