# Adaptive Experience Binding (AEB)

Implementation of *How Should Experience Act? Adaptive Experience Binding for Agent Self-Evolution* (ICLR 2027).

AEB learns from completed tasks and uses that experience to guide an agent during later tasks. Before the agent proposes an action, the Binder can add guidance to its prompt. After the proposal, the Binder checks whether an applicable experience justifies redirecting the action. The same Binder works with SWE-bench and WebArena.

This repository contains the full method, both environment adapters, and offline tests. The [implementation notes](CHANGES.md) describe changes since the paper, including a [MiniSWE retry heuristic](#miniswe-retry-evidence).

## Run locally

Use Python 3.11 or later from the repository root. The offline suite was exercised on Python 3.13.9. Use a short writable temporary path on Windows, or a Linux checkout, because immutable checkpoints contain nested transaction paths.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m examples.offline --benchmark swebench
python -m examples.offline --benchmark webarena
```

PowerShell users can invoke `.venv\Scripts\python.exe` directly. The demo creates a temporary **synthetic** store. Its executor records strings without running shell commands or opening a browser. The first proposal passes. On a failed action with explicitly observed lack of progress, an identical proposal can be redirected to `git status --short` or `noop()`. Later steps exercise downgrade and release. No API key, GPU, dataset, network or Docker service is needed for these offline paths.

## Five binding actions

At each decision, the Binder selects one of the five actions in Equation (9) for each applicable experience.

| Action | Effect |
|---|---|
| `NOOP` | Leave the current decision unchanged. |
| `ADVISE` | Add guidance to the current agent prompt. The agent chooses the action. |
| `ENFORCE` | Block or redirect a violating proposal when evidence and execution safeguards permit. |
| `DOWNGRADE` | Relax a previous strong intervention, typically to advice. |
| `RELEASE` | End the experience's influence for the rest of this task. |

The demo reports both the pre-action decision and the effect after a proposal. For example, an advice packet can precede enforcement in the same cycle. Freezing the store disables learning and preserves the same binding policy.

## Save and inspect a synthetic store

```sh
python -m examples.offline --save synthetic-store
python -m examples.offline --memory synthetic-store --snapshot M_000001
python -m aeb synthetic-store --benchmark swebench --snapshot M_000001
```

Use a new directory for `--save`. The demo never learns. Keep a store's metadata, versioned records, indexes and snapshots together. A snapshot directory alone contains references. Do not distribute private stores, credentials, logs or benchmark materials.

## Use an existing agent

`aeb/release.py` selects the original per-environment activation, retrieval, policy and intervention settings under `configs/`. Use `runtime("swebench", "full", path, create=True)` once for a **new** empty evolving store. Omit `create` to reopen your own working store. Pass `snapshot="M_000250"` to pin that version read-only even if the current head is later. Always work on a copy of research data.

```python
from aeb.release import LiveMethodRuntimeHook, runtime, step

def run_task(path, task_id, position, observation, propose, execute, finished):
    agent = runtime("swebench", "full", path, snapshot="M_000250")
    hook = LiveMethodRuntimeHook(agent, task_id=task_id, stream_position=position)
    while not finished(observation):
        observation, trace = step(hook, observation, propose, execute)
        print(trace)
    return hook.finalize_task({})
```

The example assumes the caller owns task ordering, termination and all model and execution limits. The callback `propose(packet)` must include the supplied text in the current ordinary agent prompt only, and return one parsed action. The convenience wrapper records the boundary at callback handoff. Use the underlying hook to verify the actual packaged prompt. The caller's `execute(action)` must dispatch that exact string once in the configured environment and return its structured observation. A failed proposal must start a new cycle. Never resend a blocked proposal directly.

For MiniSWE, use the existing parser for a single shell action and pass the invocation's integer `returncode`. For BrowserGym, pass a parsed browser action and the matching `last_action_error` string or boolean `explicit_failure`. Supply a boolean `material_progress` when known. A successful source edit can also establish progress through the original evidence mapping. Failure status alone does not establish absence of progress. Keep unobserved values unknown.

### MiniSWE retry evidence

The SWE-bench adapter adds a retry heuristic beyond the paper. It applies only to the SWE `replace_repeated_failure` constraint with the standard progress and failure predicates. The paper's five binding actions are unchanged.

When MiniSWE supplies only `returncode` and `output`, the adapter compares the last two completed commands in this task. Both proposals must have run unchanged and returned the same positive integer code and exactly the same nonblank output. If the next shell or validation proposal repeats that command verbatim, the Binder can infer no **visible retry progress** for this requirement. The trigger, violation, evidence, applicability, safety and budget checks still apply. An explicit progress signal takes precedence. This inference never changes the recorded observation, store, pre-action advice or WebArena policy.

Look for `swe_unchanged_failed_retry` in the reasons for each retrieved experience. This code records the inference. Check the linked observation to confirm dispatch. Identical errors can hide filesystem changes. Output that changes between attempts, missing output or extra receipt fields suppress this fallback. In a frozen replay, a new redirect ends the comparison before historical feedback can be attached.

### Control flow

1. The agent opens the previous task's snapshot. Retrieval filters lifecycle, benchmark and scope, then ranks structured features. No separate model selects binding modes.
2. Before the acting model runs, the Binder evaluates conditions and can supply an advice packet, downgrade or release. After the proposal it reassesses action features within the same cycle. Full enforcement requires at least six supports, two distinct supporting tasks, applicability confidence of at least 0.8, allowed strength, a clear violation, sufficient budget and a usable constraint. For `replace_repeated_failure`, the proposal must repeat the last failed executed action. Missing facts cannot justify a block.
3. Arbitration resolves simultaneous decisions. The executor validates the redirect and returns the action to dispatch. The caller links the environment outcome. Finalization clears control state and preserves completed evidence for post-task processing.
4. In evolving mode only, the learner can ground Evidence Capsules, review proposed experiences, match them to existing records and commit updates. Guidance, scope, evidence, reliability and lifecycle evolve. Templates, predicate language, matching thresholds and control policy are predefined. Real runs start from an empty store or their own committed snapshot.

### Optional connected execution

Provision BrowserGym, AgentLab, configured WebArena sites and the official evaluator, or mini-SWE-agent, sandboxed SWE-bench Verified repositories and its official harness. Integrate the hooks at the agent prompt, proposal, dispatch and observation boundaries. This distribution excludes private campaign controllers, model credentials, benchmark instances, modified third-party agent trees and scoring services.

Live learning also requires `openai`, `tiktoken` and the provider configuration. The included historical DeepSeek profiles read `DEEPSEEK_API_KEY` and optionally `DEEPSEEK_BASE_URL` from the environment. The paper reports discontinuation of V4-Flash in Appendix A.9. Provider availability and aliased model identity have not been verified. No automatic substitution is made. Do not use this profile as a V4.1 or GPT-4o reproduction.

For a connected run with the matching execution model, call `aeb.release.learn_after_task(hook, finalized_result, new_private_directory)` after `hook.finalize_task(...)` and before starting the next task. It can incur charges and saves private learner evidence. Supply the original task context and agent response through the hook. Never pass official scoring results to the learner. The evolving store advances through its transaction interface. Frozen mode refuses learning before any provider call or write. The demo and replay do not invoke this helper.

## Diagnose a run

```sh
python -m aeb COPY_OF_MEMORY --benchmark swebench --snapshot M_000250 --hook PRIVATE_ORIGINAL.live_hook_integrity.json
```

Offline replay reads a trusted original hook file, simulates prompt receipts and holds proposals fixed. It stops at the first changed dispatch before attaching an unrelated historical outcome. A new content-free diagnostic file cannot reconstruct a trajectory.

| Trace field | Interpretation |
|---|---|
| `eligible`, `retrieved`, `activated` | Lifecycle pool, returned candidates and active decision subset |
| `candidates` | Pseudonymous version reference, support, independent tasks, confidence, ceiling, condition results, missing features and reason codes |
| `pre`, `transitions` | Advice and lifecycle events that can be invisible in the final action |
| `selected`, `effective`, `fallback` | Arbitration plan, executor outcome and any validation failure |
| `redirect_ready`, `redirect_observation_linked` | A proposed redirect and its matching reported outcome. A callback receipt cannot prove task success |
| `selected_not_applied` | Check the fallback. The proposal was not counted as blocked |

Use `LiveMethodRuntimeHook(..., output_path=...)` for compact diagnostics. Private learning artifacts and in-memory history contain task content. Keep them outside publication directories. Record execution usage separately from post-task learning. Advice in the agent prompt belongs to execution. Missing token or time measurements must remain unavailable.

## Validation and scope

Offline tests cover both adapters, all five binding actions, action dispatch, frozen snapshots and task boundaries. The examples use synthetic observations. Replay holds the agent's proposals fixed and cannot measure the outcome of a changed action. We have not reproduced the paper's benchmark scores with this code.

See [implementation notes](CHANGES.md) for the differences from the experimental code and [third-party notices](THIRD_PARTY.md) for upstream sources and external dependencies.
