"""Deterministic learning-time sparse retrieval and structured matching."""

from __future__ import annotations

from typing import Any, Iterable

from aeb.core.evolving_store import StoreReadView
from aeb.core.learned_experience import BindingExperienceRecord
from aeb.core.schemas import canonical_json
from .learner_schemas import (
    MATCH_SCHEMA, CandidateBindingExperience, ExperienceMatchResult, MatchType,
)


def _tokens(value: Any) -> set[str]:
    return {
        token.strip(".,:;()[]{}\"'").lower()
        for token in canonical_json(value).split()
        if len(token.strip(".,:;()[]{}\"'")) > 2
    }


def _overlap(a: Any, b: Any) -> float:
    left, right = _tokens(a), _tokens(b)
    return len(left & right) / len(left | right) if left | right else 0.0


class ExperienceMatcher:
    version = "aeb-experience-matcher-v1"

    def retrieve(
        self, candidate: CandidateBindingExperience, view: StoreReadView,
        *, limit: int = 20,
    ) -> tuple[BindingExperienceRecord, ...]:
        exact = [
            item for item in view.experiences
            if item.semantic_identity_key == candidate.semantic_identity_key
        ]
        sparse = view.query_candidate_pool(
            benchmark=candidate.scope["benchmark_scope"][0],
            trigger_features=tuple(
                candidate.observables.get("state_features", ())
                + candidate.observables.get("action_features", ())
                + candidate.observables.get("observation_features", ())
            ),
            limit=limit,
        )
        relation_ids = {
            related_id
            for item in exact + list(sparse)
            for relation_targets in view.get_relations(item.experience_id).values()
            if isinstance(relation_targets, tuple)
            for related_id in relation_targets
        }
        expanded = list(exact) + list(sparse) + [
            item for item in view.experiences if item.experience_id in relation_ids
        ]
        return tuple({
            item.experience_id: item for item in expanded
        }[key] for key in sorted({item.experience_id for item in expanded}))

    def match(
        self, candidate: CandidateBindingExperience,
        existing: BindingExperienceRecord,
    ) -> ExperienceMatchResult:
        scope = _overlap(candidate.scope, {
            "benchmark_scope": existing.benchmark_scope,
            "target_scope": existing.target_scope,
        })
        condition = _overlap(candidate.condition, existing.trigger_conditions)
        obligation = _overlap(candidate.obligation, existing.obligation)
        observables = _overlap(candidate.observables, {
            "state": existing.state_features, "action": existing.action_features,
            "observation": existing.observation_features,
        })
        policy = _overlap(candidate.binding_policy, {
            "actions": [x.value for x in existing.supported_binding_actions],
            "preferred": existing.preferred_initial_action.value,
        })
        exact = candidate.semantic_identity_key == existing.semantic_identity_key
        contradiction = bool(
            candidate.violation.get("contradicts_experience")
            or existing.experience_id in candidate.negative_example_ids
        )
        if exact and contradiction:
            kind = MatchType.CONTRADICTS_EXISTING
        elif exact:
            kind = MatchType.EXACT_SAME_CONCEPT
        elif contradiction and obligation >= 0.35:
            kind = MatchType.CONFLICTING
        elif obligation >= 0.65 and scope >= 0.65:
            kind = MatchType.SUPPORTS_EXISTING
        elif obligation >= 0.65 and scope < 0.45:
            candidate_targets = set(
                candidate.scope.get("target_scope", {}).get("identities", ())
            )
            existing_targets = set(existing.target_scope.get("identities", ()))
            kind = (
                MatchType.CANDIDATE_GENERALIZES_EXISTING
                if candidate_targets > existing_targets else
                MatchType.CANDIDATE_SPECIALIZES_EXISTING
            )
        elif obligation >= 0.35:
            kind = MatchType.RELATED_BUT_DISTINCT
        elif max(scope, condition, observables) >= 0.5:
            kind = MatchType.AMBIGUOUS
        else:
            kind = MatchType.NO_MATCH
        similarity = (
            scope + condition + 2 * obligation + observables + policy
        ) / 6
        return ExperienceMatchResult(
            schema_version=MATCH_SCHEMA, candidate_id=candidate.candidate_id,
            existing_experience_id=existing.experience_id,
            existing_version=existing.experience_version, match_type=kind,
            semantic_similarity=similarity, scope_overlap=scope,
            condition_overlap=condition, obligation_overlap=obligation,
            observable_compatibility=observables,
            binding_policy_compatibility=policy,
            contradiction_detected=contradiction,
            relation_candidates=tuple(sorted(set(
                existing.generalizes + existing.specializes + existing.conflicts_with
            ))),
            matched_evidence=candidate.supporting_capsule_ids,
            mismatch_reasons=tuple(
                name for name, score in (
                    ("scope", scope), ("condition", condition),
                    ("obligation", obligation), ("observables", observables),
                ) if score < 0.35
            ),
            confidence=max(0.0, min(1.0, similarity)),
        )

    def match_all(
        self, candidate: CandidateBindingExperience, view: StoreReadView
    ) -> tuple[ExperienceMatchResult, ...]:
        return tuple(
            self.match(candidate, item)
            for item in self.retrieve(candidate, view)
        )
