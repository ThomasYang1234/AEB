# Copyright 2026 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
# Extracted trajectory helpers only. No provider imports or launch code.

def _extract_think_from_output(ai: dict) -> str:
    """Extract think text from agent info, falling back to chat_messages."""
    think = ai.get("think", "")
    if think:
        return think
    # Model may put reasoning outside <think> tags — extract text before <action>
    msgs = ai.get("chat_messages", [])
    if len(msgs) >= 3:
        output = str(msgs[2])
        action_idx = output.find("<action>")
        if action_idx > 0:
            raw = output[:action_idx].strip()
            raw = re.sub(r"</?think>", "", raw).strip()
            if raw:
                return raw
    return think


def format_trajectory(think_list: list[str], action_list: list[list[str]]) -> str:
    trajectory = []
    for t, a in zip(think_list, action_list):
        # acts = '\n'.join(a)
        acts = a
        trajectory.append(f"<think>\n{t}\n</think>\n<action>\n{acts}\n</action>")
    return '\n\n'.join(trajectory)

