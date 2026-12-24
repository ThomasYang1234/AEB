# Adaptive Experience Binding (AEB)

Implementation of [*How Should Experience Act? Adaptive Experience Binding for Agent Self-Evolution*](https://arxiv.org/abs/2612.33228) (ICLR 2027).

AEB learns from completed tasks and uses that experience to guide an agent during later tasks. Before the agent proposes an action, the Binder can add guidance to its prompt. After the proposal, the Binder checks whether an applicable experience justifies redirecting the action. The same Binder works with SWE-bench and WebArena.

The [Python package](aeb/) implements Full AEB. The two [environment profiles](configs/) share a Binder. The [MiniSWE retry heuristic](#miniswe-retry-evidence) describes an implementation change since the paper.

## A DeepSeek Harness plugin based on this research

If you’re interested in our work, you can try our [DeepSeek Harness plugin](https://github.com/ThomasYang1234/dsh-plugin-aeb) built on this research, designed to improve the everyday experience of managing agent memory.

## Quick start

Run from the repository root with Python 3.11 or newer. Use a short writable path on Windows because snapshots contain nested transaction files. The offline commands need no API key, model service, browser or Docker daemon.

**Bash (Linux, macOS or WSL)**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jsonschema==4.25.0
```

**PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install jsonschema==4.25.0
```

Create an empty store in a new directory and inspect its initial snapshot.

```sh
python -m aeb.store.cli init --root memory/swe --benchmark swebench
python -m aeb memory/swe --benchmark swebench --snapshot M_000000
python -m aeb.store.cli init --root memory/web --benchmark webarena
python -m aeb memory/web --benchmark webarena --snapshot M_000000
```

The inspection command reports snapshot `M_000000` with no active experiences. On later runs, skip initialization. Keep metadata, versioned records, indexes and snapshots together. A snapshot directory alone contains references.

For one offline decision, run the following Python snippet after initializing the SWE store. Its callbacks only record strings.

```python
from aeb.release import LiveMethodRuntimeHook, runtime, step

agent = runtime("swebench", "full", "memory/swe", snapshot="M_000000")
hook = LiveMethodRuntimeHook(agent, task_id="offline", stream_position=1)
sent = []

def record(action):
    sent.append(action)
    return {"returncode": 0, "output": "synthetic"}

_, trace = step(hook, {}, lambda packet: "git status --short", record)
hook.finalize_task({})
print(trace["effective"], sent)
```

Expect `NOOP` and one recorded proposal. An empty store cannot enforce a requirement.

## DeepSeek API key

Only connected runs need credentials. The included DeepSeek learning profile uses the OpenAI-compatible SDK with `DEEPSEEK_API_KEY`. No separate OpenAI key is required for that profile. The acting agent is configured separately.

1. Obtain a key from the [DeepSeek platform](https://platform.deepseek.com/api_keys). See the [provider setup guide](https://api-docs.deepseek.com/).
2. In the activated environment, run `python -m pip install openai tiktoken` for live learning.
3. Set the key in the terminal that will launch the host agent. These commands prompt privately and use the default endpoint, `https://api.deepseek.com`. Leave the optional `DEEPSEEK_BASE_URL` unset unless you trust the destination.

**Bash**

```bash
unset DEEPSEEK_BASE_URL
read -r -s -p 'DeepSeek API key: ' DEEPSEEK_API_KEY
printf '\n'
export DEEPSEEK_API_KEY
```

**PowerShell**

```powershell
Remove-Item Env:DEEPSEEK_BASE_URL -ErrorAction SilentlyContinue
$secureKey = Read-Host 'DeepSeek API key' -AsSecureString
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secureKey).Password
Remove-Variable secureKey
```

Check only whether a value is present. This does not show the key or contact the provider.

```sh
python -c "import os; print('configured' if os.getenv('DEEPSEEK_API_KEY', '').strip() else 'missing')"
```

Keep the key out of source files, JSON, logs and prompts. This package does not automatically load `.env`. Keep credentials on the host and exclude them from the task sandbox. To clear the variable after use, run `unset DEEPSEEK_API_KEY` in Bash or `Remove-Item Env:DEEPSEEK_API_KEY` in PowerShell.

**Model availability.** The profiles target the historical `deepseek-v4-flash` model. Appendix A.9 reports its discontinuation. A configured key alone cannot restore access. The code does not automatically switch models. Live calls can incur charges.

## Five binding actions

At each decision, the Binder selects one of the five actions in Equation (9) for each applicable experience.

| Action | Effect |
|---|---|
| `NOOP` | Leave the current decision unchanged. |
| `ADVISE` | Add guidance to the current agent prompt. The agent chooses the action. |
| `ENFORCE` | Block or redirect a violating proposal when evidence and execution safeguards permit. |
| `DOWNGRADE` | Relax a previous strong intervention, typically to advice. |
| `RELEASE` | End the experience's influence for the rest of this task. |

An advice packet can precede enforcement in the same cycle. Freezing the store disables learning and keeps the same binding policy.

## Use an existing agent

The integration below assumes you have an existing snapshot and an agent that supplies the callbacks. Replace `M_000250` with an actual snapshot ID from your store.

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

For a connected run with the matching execution model, call `aeb.release.learn_after_task(hook, finalized_result, new_private_directory)` after `hook.finalize_task(...)` and before starting the next task. It can incur charges and saves private learner evidence. Supply the original task context and agent response through the hook. Never pass official scoring results to the learner. The evolving store advances through its transaction interface. Frozen mode refuses learning before any provider call or write. The offline commands and replay do not invoke this helper.

## Diagnose a run

For replay, supply your own trusted store, matching snapshot ID and original private hook log.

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

The offline checks above verify startup, snapshot loading and one synthetic decision. They do not run a benchmark. No benchmark score has been reproduced with this version.

## Licensing and third-party code

See the repository [LICENSE](LICENSE). This project builds on [ReasoningBank](https://github.com/google-research/reasoning-bank). The WebArena [trajectory helpers](aeb/campaign/trajectory_helpers.py) were adapted from `WebArena/induce_memory.py` and retain the Google LLC copyright and Apache 2.0 notice. The [upstream Apache 2.0 license](LICENSES/Apache-2.0.txt) is included separately. The benchmark environments, external agents, datasets and evaluation harnesses are distributed under their own terms.

## Citation

If you find this work useful, please kindly cite our paper:

```latex
@inproceedings{yang2027aeb,
  title = {How should experience act? Adaptive experience binding for agent self-evolution},
  author = {Boan Yang and Leming Shen and Yuanqing Zheng},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=ej4ne25ZzJ}
}
```
