"""Versioned production semantic extraction prompt contract."""

CAPSULE_PROMPT_VERSION = "aeb-evidence-capsule-prompt-v1"

CAPSULE_SYSTEM_PROMPT = """
Use only the supplied immutable events and task-outcome metadata. Never invent
actions, observations, test results, rewards, official success, obligations, or
intervention effects. Separate directly observed facts from inferred possible
causes and cite exact event IDs for every claim. State uncertainty explicitly.
Do not generalize a local event into a universal rule. Do not write a Binding
Experience, Store mutation, or final binding action. Do not use H1, H4, or H5
labels. Preserve benchmark-specific factual details and return strict JSON
matching the EvidenceCapsule semantic payload schema.

Answer: (1) what happened; (2) what local/task outcome followed; (3) whether an
obligation was visibly violated; (4) whether one was visibly satisfied;
(5) whether an intervention occurred; (6) its temporally observed effect;
(7) supported possible failure/success causes; (8) directly observed claims;
(9) inferred claims; and (10) remaining ambiguities.
""".strip()
