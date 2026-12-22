"""Offline store inspection and teacher-forced replay. Never execute logged actions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .release import PROFILES, LiveMethodRuntimeHook, runtime
from .core.learned_experience import LearnedExperienceLifecycle


def replay(r, log):
    events = log["events"]
    rows = [e["payload"] for e in events if e["event_type"] == "OBSERVATION_LINKED"
            and "payload" in e]
    if not rows:
        raise ValueError("expected private original hook observations, not diagnostics")
    hook = LiveMethodRuntimeHook(r, task_id="offline", stream_position=1)
    obs = {}
    for i, row in enumerate(rows):
        cycle = hook.prepare_action_cycle(current_observation=obs)
        if cycle.advice_packet:
            hook.record_prompt_boundary(cycle, [("user", cycle.advice_packet.render())])
            hook.record_model_call_consumed(cycle, model_call_identity="offline_stub")
        proposal = row["proposed_action"]
        result = hook.process_proposed_action(
            proposal, current_observation=obs, decision_cycle_id=cycle.decision_cycle_id)
        trace = result.metadata["binding_trace"]
        trace["offline"] = True
        if result.final_action != row["final_action"]:
            trace["stop"] = "action_divergence"
            yield trace
            return
        obs = row["observation"]
        hook.after_environment_observation(proposed_action=proposal,
                                           final_action=row["final_action"], observation=obs)
        yield trace
    hook.finalize_task({})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("memory", type=Path)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--benchmark", choices=PROFILES, required=True)
    parser.add_argument("--hook", type=Path, help="private live_hook_integrity.json")
    parser.add_argument("--mode", choices=("full",), help=argparse.SUPPRESS)
    args = parser.parse_args()
    r = runtime(args.benchmark, "full", args.memory, snapshot=args.snapshot)
    s = r.store.current_snapshot()
    print(json.dumps(dict(snapshot=s.snapshot_id, snapshot_hash=s.sha256,
                          lifecycle=Counter(e.lifecycle_status.value for e in s.experiences),
                          active_at_numeric_floor=sum(
                              e.lifecycle_status is LearnedExperienceLifecycle.ACTIVE
                              and e.support_count >= 6 and e.confidence >= .8
                              and len(set(e.source_task_ids)) >= 2 for e in s.experiences))))
    if args.hook:
        for row in replay(r, json.loads(args.hook.read_bytes())):
            print(json.dumps(row))


if __name__ == "__main__":
    main()
