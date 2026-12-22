# Environment profiles

[The runtime](../aeb/release.py) resolves these directory names relative to the repository root.

| Benchmark argument | Directory |
|---|---|
| `swebench` | [aeb_swe_full_aeb](aeb_swe_full_aeb/) |
| `webarena` | [aeb_final_webarena](aeb_final_webarena/) |

`runtime()` reads the activation, retrieval and Binder settings. The Binder reads its intervention limits from `binder.json`. The external agent owns its execution budget. `learn_after_task()` loads the learner settings and learning model profile.

The model files name environment variables. Keep credentials out of JSON. See [DeepSeek API key](../README.md#deepseek-api-key) for setup and the historical model limitation.
