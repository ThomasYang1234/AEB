"""Public two-phase runtime. The caller owns the model and environment."""
from pathlib import Path
import json

from .binder.activation_schemas import ActivationConfig
from .binder.binding_schemas import DynamicPolicyConfig, InterventionBudgetConfig
from .binder.retrieval_schemas import RetrievalConfig
from .campaign.live_hooks import LiveMethodRuntimeHook
from .campaign.method_runtime import runtime_for, CampaignPhase

PROFILES = {"swebench": "aeb_v2_2_0_swe_full_aeb",
            "webarena": "aeb_v2_2_0_runtime_r2_final_webarena"}


def runtime(benchmark, mode, memory, *, snapshot=None, create=False, campaign="local"):
    """A specified snapshot is always frozen. New runs start from an empty store."""
    directory = Path(__file__).resolve().parents[1] / "configs" / PROFILES[benchmark]

    def read(name):
        return json.loads((directory / (name + ".json")).read_bytes())

    binder = read("binder")
    if mode != "full":
        raise ValueError("This package supports only Full AEB")
    r = runtime_for("aeb_dynamic_binding", memory,
                    retrieval_config=RetrievalConfig(**read("retrieval")),
                    activation_config=ActivationConfig(**read("activation")),
                    policy_config=DynamicPolicyConfig(**binder["policy"]),
                    intervention_budget_config=InterventionBudgetConfig(
                        **binder["intervention_budget"]))
    if snapshot is not None and create:
        raise ValueError("cannot create a frozen source")
    r.initialize_campaign(campaign, benchmark, CampaignPhase.FROZEN_EVALUATION
                          if snapshot is not None else CampaignPhase.EVOLVE)
    if snapshot is not None:
        r.load_frozen_memory(snapshot)
    elif create:
        r.initialize_empty_memory()
    else:
        r.load_evolving_memory()
        if r.store.current_snapshot().manifest.benchmark != benchmark:
            raise ValueError("benchmark mismatch")
    return r


def step(hook: LiveMethodRuntimeHook, observation, propose, execute, *, context=None):
    """propose(packet_text) returns a parsed action. execute(action) returns feedback."""
    hook.prepare_task()
    cycle = None
    packet = ""
    if hook.supports_pre_action_binding:
        cycle = hook.prepare_action_cycle(current_observation=observation, task_context=context)
        if cycle.advice_packet:
            packet = cycle.advice_packet.render()
            hook.record_prompt_boundary(cycle, [{"role": "user", "content": packet}])
    try:
        action = propose(packet)
        if cycle:
            hook.record_model_call_consumed(cycle, model_call_identity=cycle.decision_cycle_id)
        if not isinstance(action, str) or not action.strip():
            raise ValueError("expected one parsed action")
    except Exception:
        if cycle:
            hook.abort_action_cycle(cycle, reason="proposal_failed")
        raise
    action_context = dict(context or {})
    action_context.setdefault("agent_info", {"action": action})
    result = hook.process_proposed_action(action, current_observation=observation,
                                          task_context=action_context,
                                          decision_cycle_id=cycle.decision_cycle_id if cycle else None)
    feedback = execute(result.final_action)
    hook.after_environment_observation(proposed_action=action, final_action=result.final_action,
                                       observation=feedback)
    return feedback, result.metadata.get("binding_trace", {})


def learn_after_task(hook, task_result, directory):
    """Explicit live learner entry. May incur provider charges. Never used by replay."""
    from .campaign.live_learning import run_live_aeb_learning

    r = hook.runtime
    if r.read_only or r.phase is CampaignPhase.FROZEN_EVALUATION:
        raise RuntimeError("learning disabled for frozen memory")
    if not hook.finalized or r.current_task_id != hook.task_id:
        raise RuntimeError("finalize the same task before learning")
    if hook.learning_contract_defects() or hook.counters.post_task_learning_count:
        raise RuntimeError("incomplete or previously committed task")
    if r.store.current_snapshot().snapshot_id != r.task_input_snapshot:
        raise RuntimeError("input snapshot has changed")
    profile = Path(__file__).resolve().parents[1] / "configs" / PROFILES[r.benchmark]
    model = json.loads((profile / "deepseek_v4_flash_learning_model.json").read_bytes())
    config = json.loads((profile / "learner.json").read_bytes())
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    report = run_live_aeb_learning(
        task_id=hook.task_id, benchmark=r.benchmark, campaign_id=r.campaign_id,
        runtime=r, runtime_history=tuple(hook.history), task_result=task_result,
        trajectory=hook.compact_trajectory(), stream_position=hook.stream_position,
        binding_events=hook.binding_event_evidence(), binding_cycles=hook.binding_cycle_evidence(),
        learning_model_config=model, learner_config=config, model=model["requested_model"],
        output_path=directory / "aeb_semantic_learning.json")
    hook.mark_post_task_learning(committed=report["output_snapshot_id"] != r.task_input_snapshot)
    return report
