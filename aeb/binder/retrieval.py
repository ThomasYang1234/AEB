"""Decision-time retrieval from exact M_(t-1), with task-local caching."""

from __future__ import annotations

from typing import Any

from aeb.core.evolving_store import StoreReadView
from aeb.core.learned_experience import LearnedExperienceLifecycle
from aeb.core.schemas import BindingAction, stable_hash
from .retrieval_schemas import (
    RetrievalAuditRecord, RetrievalConfig, RetrievalResult,
)
from .runtime_context import BindingRuntimeContext


_STRENGTH = {
    BindingAction.NOOP: 0, BindingAction.RELEASE: 0,
    BindingAction.ADVISE: 1, BindingAction.DOWNGRADE: 2,
    BindingAction.ENFORCE: 3,
}


def _ceiling(record, config):
    if record.lifecycle_status is LearnedExperienceLifecycle.WEAKENED:
        return config.weakened_maximum_binding_strength
    return max(record.supported_binding_actions, key=lambda x: _STRENGTH[x]).value


def _target_score(record, context):
    identities = set(record.target_scope.get("identities", ()))
    if not identities or "generic" in identities:
        return 0.7
    return 1.0 if context.target_identity in identities else 0.0


class RetrievalEngine:
    def __init__(self):
        self._cache: dict[str, tuple[RetrievalResult, ...]] = {}
        self._last_key: str | None = None

    @staticmethod
    def cache_key(context: BindingRuntimeContext) -> str:
        return stable_hash({
            "snapshot": context.store_snapshot_id,
            "benchmark": context.benchmark,
            "available": sorted(k for k, v in context.feature_map().items() if v is not None),
            "task_scope": context.task_scope,
            "state_generation": context.material_state_generation,
            "target": context.target_identity,
            "phase": context.task_phase,
            "action_type": context.proposed_action_type,
            "history": stable_hash({
                "actions": context.recent_action_event_ids,
                "observations": context.recent_observation_event_ids,
                "failures": context.recent_failures,
                "progress": context.recent_progress,
            }),
        })

    def retrieve(
        self, view: StoreReadView, context: BindingRuntimeContext,
        config: RetrievalConfig | None = None,
    ) -> tuple[tuple[RetrievalResult, ...], RetrievalAuditRecord]:
        config = config or RetrievalConfig()
        if context.store_snapshot_id != view.snapshot_id:
            raise ValueError("retrieval context must reference exact Store snapshot")
        key = self.cache_key(context)
        hit = key in self._cache
        invalidation = None
        if hit:
            results = self._cache[key]
        else:
            if self._last_key is not None:
                invalidation = "relevant_context_changed"
            results = self._compute(view, context, config)
            self._cache[key] = results
        self._last_key = key
        eligible_count = sum(
            x.lifecycle_status is LearnedExperienceLifecycle.ACTIVE
            or (
                config.include_weakened
                and x.lifecycle_status is LearnedExperienceLifecycle.WEAKENED
            )
            for x in view.experiences
        )
        audit = RetrievalAuditRecord.build(
            decision_id=context.decision_id, snapshot_id=view.snapshot_id,
            context_hash=context.context_hash, cache_key=key, cache_hit=hit,
            cache_invalidation_reason=invalidation,
            eligible_count=eligible_count, returned_count=len(results),
            result_ids=tuple(x.experience_id for x in results),
            retrieval_version=config.version,
        )
        return results, audit

    def _compute(self, view, context, config):
        eligible = [
            item for item in view.experiences
            if item.lifecycle_status is LearnedExperienceLifecycle.ACTIVE
            or (
                config.include_weakened
                and item.lifecycle_status is LearnedExperienceLifecycle.WEAKENED
            )
        ]
        values = context.feature_map()
        rows = []
        for item in eligible:
            if context.benchmark not in item.benchmark_scope:
                continue
            target = _target_score(item, context)
            if target == 0:
                continue
            features = tuple(sorted(set(
                item.state_features + item.action_features
                + item.observation_features
            )))
            matched = tuple(x for x in features if x in values and values[x] is not None)
            unmatched = tuple(x for x in features if x not in matched)
            observable = len(matched) / len(features) if features else 1.0
            trigger = len(matched) / len(features) if features else 0.5
            phase = 1.0 if (
                not item.trigger_conditions.get("task_phase")
                or item.trigger_conditions.get("task_phase") == context.task_phase
            ) else 0.0
            utility = max(0.0, min(1.0, item.confidence))
            risk = 1.0 - min(1.0, item.control_cost / 3)
            factors = {
                "scope_relevance": 1.0, "target_relevance": target,
                "trigger_feature_relevance": trigger,
                "observable_availability": observable,
                "task_phase_relevance": phase,
                "semantic_identity_relevance": 0.5,
                "confidence": item.confidence,
                "utility_reliability": utility,
                "recency_and_usage": min(1.0, item.successful_use_count / 5),
                "control_risk_compatibility": risk,
            }
            score = sum(factors.values()) / len(factors)
            rows.append((score, item.experience_id, item, factors, matched, unmatched))
        rows.sort(key=lambda x: (-x[0], x[1]))
        return tuple(
            RetrievalResult(
                experience_id=item.experience_id,
                experience_version=item.experience_version,
                snapshot_id=view.snapshot_id, retrieval_rank=rank,
                factor_scores={**factors, "total": score},
                matched_features=matched, unmatched_features=unmatched,
                lifecycle=item.lifecycle_status.value,
                confidence=item.confidence,
                permitted_maximum_binding_strength=_ceiling(item, config),
                provenance={
                    "source_task_ids": list(item.source_task_ids),
                    "source_episode_ids": list(item.source_episode_ids),
                    "content_hash": item.content_hash,
                },
                retrieval_reason="eligible_exact_snapshot_scope_and_target_match",
            )
            for rank, (score, _, item, factors, matched, unmatched)
            in enumerate(rows[:config.maximum_retrieved_experiences], 1)
        )


def retrieve_for_decision(
    store_read_view: StoreReadView,
    binding_runtime_context: BindingRuntimeContext,
    retrieval_config: RetrievalConfig | None = None,
):
    return RetrievalEngine().retrieve(
        store_read_view, binding_runtime_context, retrieval_config
    )
