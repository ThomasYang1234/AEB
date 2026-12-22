# AEB package

Start with [release.py](release.py) for the public interface. See the [quick start](../README.md#quick-start) for an offline run.

| Module | Responsibility |
|---|---|
| [adapters](adapters/) | Normalize SWE-bench and WebArena observations and validate redirects. |
| [binder](binder/) | Retrieve experiences, assess applicability, choose a binding action and manage task-local state. |
| [core](core/) | Define the experience schema and manage versioned snapshots. |
| [campaign](campaign/) | Link agent proposals to dispatched actions and observations, and coordinate task boundaries. |
| [learner](learner/) and [calibration](calibration/) | Ground evidence and propose updates after the task. |
| [semantic](semantic/) | Validate structured model requests and responses. |

Pass environment credentials to the host process using [the setup instructions](../README.md#deepseek-api-key). Keep them out of agent prompts, observations, task history and environment sandboxes.
