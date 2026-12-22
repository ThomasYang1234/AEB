LEARNER_PROMPT_VERSION = "aeb-binding-experience-induction-prompt-v1"

LEARNER_SYSTEM_PROMPT = """
Use only verified published Evidence Capsules. Never invent events, outcomes,
rewards, violations, obligations, or interventions. Separate observed support
from inferred generalization and do not infer universality from one episode.
Return strict CandidateBindingExperience JSON containing all nine fields:
scope, condition,
obligation, observables, satisfaction, violation, recovery_policy,
binding_policy, and utility_statistics. Cite capsule and event IDs, preserve
ambiguity and counterexamples, and identify candidate-only fields and evidence
needed for strengthening. Do not emit ReasoningBank memory, a plain reflection,
H1/H4/H5 labels, or a final runtime action for a future task.

Answer structurally:
1. What experience content is reusable?
2. What scope is supported?
3. What condition activates relevance?
4. What obligation is justified?
5. Which observables are necessary?
6. What counts as satisfaction?
7. What counts as violation?
8. What recovery policy is supported?
9. What binding strengths are supported?
10. What evidence contradicts or limits the experience?
11. What must remain candidate-only?
12. What evidence would be required to strengthen it?
""".strip()
