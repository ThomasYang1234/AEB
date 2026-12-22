"""Generic Evidence Capsule -> Binding Experience mutation learner."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from aeb.core.evolving_store import (
    EvolvingBindingExperienceStore, StoreReadView, StoreTransaction,
)
from aeb.core.learned_experience import (
    EVIDENCE_SCHEMA_VERSION, LEARNED_EXPERIENCE_PRODUCER_VERSION,
    LEARNED_EXPERIENCE_SCHEMA_VERSION, MUTATION_SCHEMA_VERSION,
    BindingExperienceRecord, ExperienceEvidenceRecord,
    ExperienceMutationProposal, LearnedExperienceLifecycle, MutationOperation,
    compute_binding_experience_content_hash, derive_experience_id,
)
from aeb.core.schemas import BindingAction, stable_hash
from .capsule_archive import EvidenceCapsuleArchive
from .claim_types import CLAIM_TYPE_CONTRACT_VERSION
from .evidence_capsule import CapsuleQualityStatus, EvidenceCapsule
from .experience_adjudication import AdjudicationResult, MutationAdjudicator
from .experience_induction import group_capsules, learnable_view
from .experience_matching import ExperienceMatcher
from .experience_revision import (
    CandidateActivationPolicy, revised_record,
)
from .learner_backend import DeterministicLearnerBackend, LearnerBackend
from .learner_schemas import (
    DECISION_SCHEMA, LEARNER_VERSION, TASK_RESULT_SCHEMA,
    CandidateBindingExperience, LearnerAction, LearnerDecision,
    LearnerTaskResult, MatchType, record_id,
)
from .learning_audit import RetainedEvidencePool, learning_audit_hash


class BindingExperienceLearner:
    def __init__(
        self, *, backend: LearnerBackend | None = None,
        activation_policy: CandidateActivationPolicy | None = None,
        matcher: ExperienceMatcher | None = None,
        adjudicator: MutationAdjudicator | None = None,
        retained_pool: RetainedEvidencePool | None = None,
    ):
        self.backend = backend or DeterministicLearnerBackend()
        self.activation_policy = activation_policy or CandidateActivationPolicy()
        self.matcher = matcher or ExperienceMatcher()
        self.adjudicator = adjudicator or MutationAdjudicator()
        self.retained_pool = retained_pool

    def induce_candidates(
        self, capsules: Iterable[EvidenceCapsule], view: StoreReadView
    ) -> tuple[CandidateBindingExperience, ...]:
        learnable = tuple(
            learnable_view(item, expected_snapshot=view.snapshot_id)
            for item in capsules
        )
        return tuple(self.backend.induce(group) for group in group_capsules(learnable))

    def match_existing_experiences(
        self, candidates: Iterable[CandidateBindingExperience],
        view: StoreReadView,
    ) -> dict[str, tuple[Any, ...]]:
        return {
            item.candidate_id: self.matcher.match_all(item, view)
            for item in candidates
        }

    def generate_mutations(self, **learn_from_task_arguments: Any) -> tuple[
        ExperienceMutationProposal, ...
    ]:
        """Generate independently reviewable proposals without committing them."""
        result = self.learn_from_task(**learn_from_task_arguments)
        return tuple(
            ExperienceMutationProposal.from_dict(item)
            for item in result.mutation_proposals
        )

    def consume_binding_outcomes(
        self, *, attributions: Iterable[Any],
        windows_by_id: dict[str, Any], view: StoreReadView,
    ) -> tuple[tuple[Any, ...], tuple[ExperienceMutationProposal, ...]]:
        """Create post-task outcome records and proposals; never commit directly."""
        from aeb.calibration.calibrator import (
            build_calibration_decision, propose_calibration_mutation,
            to_binding_outcome_record,
        )
        outcomes, proposals = [], []
        for attribution in attributions:
            window = windows_by_id[attribution.outcome_window_id]
            record = view.get_experience(
                attribution.experience_id, attribution.experience_version
            )
            if record is None:
                raise ValueError("calibration experience version does not resolve")
            outcome = to_binding_outcome_record(
                attribution, window,
                applicability_confidence=min(
                    1.0, max(0.0, record.confidence)
                ),
            )
            decision = build_calibration_decision(attribution)
            proposal = propose_calibration_mutation(
                decision, attribution, record, outcome
            )
            outcomes.append(outcome)
            if proposal is not None:
                proposals.append(proposal)
        return tuple(outcomes), tuple(proposals)

    def adjudicate_mutations(
        self, proposals: Iterable[ExperienceMutationProposal], *,
        store: EvolvingBindingExperienceStore, view: StoreReadView,
        capsules: Iterable[EvidenceCapsule],
    ) -> tuple[AdjudicationResult, ...]:
        learnable = {
            item.capsule_id: learnable_view(
                item, expected_snapshot=view.snapshot_id
            )
            for item in capsules
        }
        return tuple(
            self.adjudicator.adjudicate(
                proposal, store=store, view=view, capsules=learnable
            )
            for proposal in proposals
        )

    def learn_from_task(
        self, *, task_id: str, capsule_manifest_id: str,
        archive: EvidenceCapsuleArchive, store: EvolvingBindingExperienceStore,
        input_snapshot_id: str, transaction: StoreTransaction | None = None,
    ) -> LearnerTaskResult:
        view = store.open_snapshot(input_snapshot_id)
        if view.snapshot_id != store.current_snapshot().snapshot_id:
            raise ValueError("learner requires exact immutable current input snapshot")
        integrity = archive.verify_archive_integrity()
        if not integrity["valid"]:
            raise ValueError("capsule archive integrity failure")
        capsules = archive.list_task_capsules(task_id)
        rejected: dict[str, str] = {}
        learnable = []
        originals: dict[str, EvidenceCapsule] = {}
        for capsule in capsules:
            try:
                item = learnable_view(capsule, expected_snapshot=view.snapshot_id)
                learnable.append(item)
                originals[item.capsule_id] = capsule
            except ValueError as exc:
                rejected[capsule.capsule_id] = str(exc)
        groups = group_capsules(learnable)
        candidates = []
        decisions = []
        proposals = []
        evidence_records = []
        adjudications: list[AdjudicationResult] = []
        retained = []
        considered: set[str] = set()
        by_capsule = {item.capsule_id: item for item in learnable}
        for group in groups:
            group_views = tuple(
                by_capsule[item["capsule_id"]] for item in group["views"]
            )
            reliable = any(
                item.violations or item.satisfied_obligations
                or item.failure_or_success_causes or item.intervention_effects
                for item in group_views
            )
            if not reliable:
                retained.extend(item.capsule_id for item in group_views)
                if self.retained_pool:
                    self.retained_pool.retain(
                        group_id=group["group_id"],
                        capsule_ids=tuple(item.capsule_id for item in group_views),
                        ambiguity_flags=tuple(
                            flag for item in group_views for flag in item.ambiguity_flags
                        ),
                        reason="no_reliable_reusable_pattern",
                        input_snapshot_id=view.snapshot_id,
                    )
                decisions.append(self._decision(
                    group_views, (), LearnerAction.RETAIN_EVIDENCE_ONLY,
                    "No reliable reusable pattern; evidence retained.", (), 1.0,
                    {"reliable_pattern": False},
                ))
                continue
            candidate = self.backend.induce(group)
            candidates.append(candidate)
            matches = self.matcher.match_all(candidate, view)
            considered.update(
                item.existing_experience_id for item in matches
                if item.existing_experience_id
            )
            best = next((
                item for item in matches if item.match_type in {
                    MatchType.EXACT_SAME_CONCEPT,
                    MatchType.SUPPORTS_EXISTING,
                    MatchType.CONTRADICTS_EXISTING,
                    MatchType.CANDIDATE_GENERALIZES_EXISTING,
                    MatchType.CANDIDATE_SPECIALIZES_EXISTING,
                    MatchType.CONFLICTING,
                }
            ), None)
            mutation_id = record_id("mutation", {
                "candidate": candidate.candidate_id,
                "snapshot": view.snapshot_id,
                "task": task_id,
            })
            if best and best.existing_experience_id:
                existing = view.get_experience(best.existing_experience_id)
                assert existing is not None
                proposal, action = self._update_proposal(
                    existing, candidate, group_views, task_id, view, mutation_id,
                    match_type=best.match_type,
                )
            else:
                assessment = self.activation_policy.assess(candidate, group_views)
                record = self._candidate_record(
                    candidate, originals, view, task_id, mutation_id,
                    active=assessment.activate,
                )
                proposal = self._proposal(
                    MutationOperation.CREATE, (), record, candidate,
                    task_id, view, mutation_id, {},
                )
                action = (
                    LearnerAction.ACTIVATE_CANDIDATE
                    if assessment.activate else LearnerAction.CREATE_CANDIDATE
                )
            evidence_records.extend(
                self._evidence_records(candidate, originals, record_id_hint=(
                    proposal.proposed_record["experience_id"]
                    if proposal.proposed_record else
                    best.existing_experience_id
                ), polarity=(
                    "contradiction"
                    if proposal.operation is MutationOperation.ADD_CONTRADICTION
                    else "support"
                ))
            )
            adjudication = self.adjudicator.adjudicate(
                proposal, store=store, view=view, capsules=by_capsule
            )
            adjudications.append(adjudication)
            accepted_ids = (proposal.mutation_id,) if adjudication.accepted else ()
            if adjudication.accepted:
                proposals.append(proposal)
            else:
                retained.extend(candidate.supporting_capsule_ids)
            decisions.append(self._decision(
                group_views,
                (() if not best or not best.existing_experience_id
                 else (best.existing_experience_id,)),
                action if adjudication.accepted else LearnerAction.RETAIN_EVIDENCE_ONLY,
                (
                    "Mutation independently adjudicated."
                    if adjudication.accepted else
                    f"Proposal retained/rejected: {adjudication.outcome.value}"
                ),
                accepted_ids, candidate.proposed_confidence,
                {"adjudication": adjudication.outcome.value},
            ))
        if transaction is not None:
            self.stage_learning_result(
                transaction, evidence_records, proposals, adjudications
            )
        raw_audit = {
            "task_id": task_id, "snapshot": view.snapshot_id,
            "capsules": [item.capsule_id for item in capsules],
            "decisions": [item.to_dict() for item in decisions],
            "proposals": [item.to_dict() for item in proposals],
            "backend": self.backend.backend_id,
        }
        return LearnerTaskResult(
            schema_version=TASK_RESULT_SCHEMA, task_id=task_id,
            input_snapshot_id=view.snapshot_id,
            capsule_manifest_id=capsule_manifest_id,
            capsules_seen=tuple(item.capsule_id for item in capsules),
            capsules_rejected=rejected,
            candidate_experiences_induced=tuple(
                item.candidate_id for item in candidates
            ),
            existing_experiences_considered=tuple(sorted(considered)),
            learner_decisions=tuple(item.to_dict() for item in decisions),
            mutation_proposals=tuple(item.to_dict() for item in proposals),
            retained_unassigned_evidence=tuple(sorted(set(retained))),
            rejected_proposals={
                item.mutation_id: ";".join(item.reasons)
                for item in adjudications if not item.accepted
            },
            output_transaction_id=(
                transaction.transaction_id if transaction else None
            ),
            audit_hash=learning_audit_hash(raw_audit),
            status="STAGED" if transaction else "DRY_RUN",
        )

    def stage_learning_result(
        self, transaction: StoreTransaction,
        evidence: Iterable[ExperienceEvidenceRecord],
        proposals: Iterable[ExperienceMutationProposal],
        adjudications: Iterable[AdjudicationResult],
    ) -> None:
        accepted = {item.mutation_id for item in adjudications if item.accepted}
        needed = {
            evidence_id for proposal in proposals if proposal.mutation_id in accepted
            for evidence_id in proposal.evidence_record_ids
        }
        for item in {x.evidence_id: x for x in evidence}.values():
            if item.evidence_id in needed:
                transaction.stage_evidence(item)
        for proposal in proposals:
            if proposal.mutation_id not in accepted:
                raise ValueError("proposal cannot stage before ACCEPT adjudication")
            transaction.stage_mutation(proposal)

    def commit_learning_result(self, transaction: StoreTransaction):
        return transaction.commit()

    def _candidate_record(
        self, candidate: CandidateBindingExperience,
        originals: dict[str, EvidenceCapsule], view: StoreReadView,
        task_id: str, mutation_id: str, *, active: bool,
    ) -> BindingExperienceRecord:
        source = [originals[item] for item in candidate.supporting_capsule_ids]
        policy = candidate.binding_policy
        raw = {
            "experience_id": derive_experience_id(candidate.semantic_identity_key),
            "experience_version": 1,
            "schema_version": LEARNED_EXPERIENCE_SCHEMA_VERSION,
            "content_hash": "",
            "semantic_identity_key": candidate.semantic_identity_key,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "producer_version": LEARNED_EXPERIENCE_PRODUCER_VERSION,
            "parent_experience_ids": [],
            "source_task_ids": sorted({item.task_id for item in source}),
            "source_episode_ids": sorted({item.episode_id for item in source}),
            "source_trajectory_ids": sorted({item.trajectory_id for item in source}),
            "originating_snapshot_id": view.snapshot_id,
            "latest_update_task_id": task_id, "lineage_depth": 0,
            "mutation_history_ids": [mutation_id],
            "experience_statement": candidate.experience_statement,
            "rationale": candidate.rationale,
            "failure_or_success_pattern": {
                "induction_reason": candidate.induction_reason
            },
            "reusable_guidance": candidate.experience_statement,
            "obligation": candidate.obligation,
            "satisfaction_conditions": candidate.satisfaction,
            "violation_conditions": candidate.violation,
            "recovery_policy": candidate.recovery_policy,
            "trigger_conditions": candidate.condition,
            "state_features": list(candidate.observables["state_features"]),
            "action_features": list(candidate.observables["action_features"]),
            "observation_features": list(candidate.observables["observation_features"]),
            "target_scope": candidate.scope["target_scope"],
            "benchmark_scope": candidate.scope["benchmark_scope"],
            "positive_applicability_examples": [
                {"capsule_id": item} for item in candidate.supporting_capsule_ids
            ],
            "negative_applicability_examples": [],
            "ambiguity_conditions": list(candidate.ambiguity_conditions),
            "supported_binding_actions": policy["supported_binding_actions"],
            "preferred_initial_action": policy["preferred_initial_action"],
            "escalation_conditions": policy["escalation_conditions"],
            "downgrade_conditions": policy["downgrade_conditions"],
            "release_conditions": policy["release_conditions"],
            "enforcement_constraint": policy["enforcement_constraint"],
            "advice_template": policy["advice_template"],
            "control_cost": policy["control_cost"],
            "support_count": len(source), "contradiction_count": 0,
            "successful_use_count": 0, "failed_use_count": 0,
            "false_positive_count": 0, "advice_followed_count": 0,
            "advice_ignored_count": 0, "enforcement_helped_count": 0,
            "enforcement_blocked_count": 0, "downgrade_helped_count": 0,
            "release_correct_count": 0, "confidence": candidate.proposed_confidence,
            "applicability_precision_estimate": None,
            "binding_effect_estimate": None,
            "evidence_record_ids": [
                self._evidence_id(item) for item in candidate.supporting_capsule_ids
            ],
            "binding_outcome_record_ids": [],
            "duplicate_of": None, "generalizes": [], "specializes": [],
            "conflicts_with": [], "compatible_with": [], "supersedes": [],
            "lifecycle_status": (
                LearnedExperienceLifecycle.ACTIVE.value if active
                else LearnedExperienceLifecycle.CANDIDATE.value
            ),
            "retirement_reason": None, "retired_at": None,
            "retired_by_task_id": None,
        }
        raw["content_hash"] = compute_binding_experience_content_hash(raw)
        return BindingExperienceRecord.from_dict(raw)

    def _update_proposal(
        self, existing: BindingExperienceRecord,
        candidate: CandidateBindingExperience, views: tuple[Any, ...],
        task_id: str, store_view: StoreReadView, mutation_id: str,
        *, match_type: MatchType,
    ) -> tuple[ExperienceMutationProposal, LearnerAction]:
        effects = [effect for view in views for effect in view.intervention_effects]
        contradiction = any(view.violations and any(
            item.get("contradicts_experience") for item in view.violations
        ) for view in views)
        advice_ignored = any(
            item.get("binding_action") == "ADVISE"
            and item.get("failure_after_intervention") is True
            and item.get("advice_followed") is False
            for item in effects
        )
        advice_followed = any(
            item.get("binding_action") == "ADVISE"
            and item.get("advice_followed") is True
            for item in effects
        )
        blocked = any(
            item.get("binding_action") == "ENFORCE"
            and item.get("blocking_loop_detected") is True for item in effects
        )
        regression = any(
            item.get("false_positive_signal") is True
            or item.get("failure_after_intervention") is True for item in effects
        )
        helped = any(
            item.get("progress_after_intervention") is True
            and item.get("failure_after_intervention") is not True for item in effects
        )
        failed = any(
            item.get("failure_after_intervention") is True for item in effects
        )
        downgrade_helped = any(
            item.get("binding_action") == "DOWNGRADE"
            and (
                item.get("recovery_observed") is True
                or item.get("progress_after_intervention") is True
            )
            for item in effects
        )
        release_correct = any(
            item.get("binding_action") == "RELEASE"
            and item.get("obligation_satisfied") is True
            for item in effects
        )
        signals = {
            "support_count": 0 if contradiction else len(views),
            "contradiction_count": len(views) if contradiction else 0,
            "advice_ignored_count": int(advice_ignored),
            "advice_followed_count": int(advice_followed),
            "enforcement_blocked_count": int(blocked),
            "false_positive_count": int(regression),
            "successful_use_count": int(helped),
            "failed_use_count": int(failed),
            "enforcement_helped_count": int(helped and any(
                x.get("binding_action") == "ENFORCE" for x in effects
            )),
            "downgrade_helped_count": int(downgrade_helped),
            "release_correct_count": int(release_correct),
        }
        policy_update = (
            "enforcement_blocking_loop" if blocked else
            "regression" if regression else
            "advice_ignored_before_failure" if advice_ignored else None
        )
        retire = (
            contradiction
            and existing.contradiction_count + len(views) >= 2
            and all(x.capsule_quality == "GROUNDED" for x in views)
        )
        independent_grounded_tasks = set(existing.source_task_ids) | {
            item.task_id for item in views if item.capsule_quality == "GROUNDED"
        }
        activate = (
            existing.lifecycle_status is LearnedExperienceLifecycle.CANDIDATE
            and len(independent_grounded_tasks)
                >= self.activation_policy.min_independent_tasks
            and not contradiction and not regression and not blocked
        )
        relation_operation = (
            MutationOperation.GENERALIZE
            if match_type is MatchType.CANDIDATE_GENERALIZES_EXISTING else
            MutationOperation.SPECIALIZE
            if match_type is MatchType.CANDIDATE_SPECIALIZES_EXISTING else None
        )
        operation, action = (
            (MutationOperation.RETIRE, LearnerAction.RETIRE) if retire else
            (MutationOperation.WEAKEN, LearnerAction.WEAKEN)
            if blocked or regression else
            (MutationOperation.UPDATE_BINDING_SEMANTICS,
             LearnerAction.REVISE_BINDING_POLICY)
            if advice_ignored else
            (MutationOperation.ADD_CONTRADICTION,
             LearnerAction.ADD_CONTRADICTION)
            if contradiction or match_type in {
                MatchType.CONTRADICTS_EXISTING, MatchType.CONFLICTING
            } else
            (relation_operation, (
                LearnerAction.GENERALIZE
                if relation_operation is MutationOperation.GENERALIZE
                else LearnerAction.SPECIALIZE
            ))
            if relation_operation else
            (MutationOperation.ADD_SUPPORT, LearnerAction.ADD_SUPPORT)
        )
        record = revised_record(
            existing, task_id=task_id, mutation_id=mutation_id,
            signals=signals, policy_update=policy_update,
            negative_example=(
                {"capsule_ids": list(candidate.supporting_capsule_ids)}
                if regression or contradiction else None
            ),
            retire=retire, activate=activate,
            scope_update=(
                candidate.scope["target_scope"]
                if relation_operation else None
            ),
            relation_operation=(
                relation_operation.value if relation_operation else None
            ),
            evidence_record_ids=tuple(
                self._evidence_id(item)
                for item in candidate.supporting_capsule_ids
            ),
        )
        if activate and action is LearnerAction.ADD_SUPPORT:
            action = LearnerAction.ACTIVATE_CANDIDATE
        return self._proposal(
            operation, (existing.experience_id,), record, candidate,
            task_id, store_view, mutation_id,
            {existing.experience_id: existing.experience_version},
        ), action

    def _proposal(
        self, operation: MutationOperation, targets: tuple[str, ...],
        record: BindingExperienceRecord, candidate: CandidateBindingExperience,
        task_id: str, view: StoreReadView, mutation_id: str,
        expected: dict[str, int],
    ) -> ExperienceMutationProposal:
        return ExperienceMutationProposal(
            mutation_id=mutation_id, schema_version=MUTATION_SCHEMA_VERSION,
            operation=operation, target_experience_ids=targets,
            proposed_record=record.to_dict(),
            evidence_record_ids=tuple(
                self._evidence_id(item)
                for item in candidate.supporting_capsule_ids
            ),
            binding_outcome_record_ids=(),
            reason="Generic learner decision from verified published capsules.",
            proposer_version=LEARNED_EXPERIENCE_PRODUCER_VERSION,
            task_id=task_id, expected_parent_versions=expected,
            preconditions={
                "input_snapshot_id": view.snapshot_id,
                "capsule_ids": list(candidate.supporting_capsule_ids),
                "event_ids": list(candidate.supporting_event_ids),
                "candidate_confidence": candidate.proposed_confidence,
                "learner_version": LEARNER_VERSION,
                "backend_version": self.backend.backend_id,
                "claim_type_contract_version": CLAIM_TYPE_CONTRACT_VERSION,
            },
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def _evidence_records(
        self, candidate: CandidateBindingExperience,
        originals: dict[str, EvidenceCapsule], *, record_id_hint: str,
        polarity: str = "support",
    ) -> tuple[ExperienceEvidenceRecord, ...]:
        output = []
        for capsule_id in candidate.supporting_capsule_ids:
            capsule = originals[capsule_id]
            output.append(ExperienceEvidenceRecord(
                evidence_id=self._evidence_id(capsule_id),
                schema_version=EVIDENCE_SCHEMA_VERSION,
                experience_id=record_id_hint, task_id=capsule.task_id,
                trajectory_id=capsule.trajectory_id,
                episode_id=capsule.episode_id, benchmark=capsule.benchmark,
                evidence_type="published_evidence_capsule",
                support_or_contradiction=polarity,
                action_event_ids=(
                    capsule.action_event_ids or capsule.event_ids[:1]
                ),
                observation_event_ids=(
                    capsule.observation_event_ids or capsule.event_ids[-1:]
                ),
                task_outcome_reference=(
                    capsule.official_result_reference
                    or f"capsule:{capsule.capsule_id}:task_outcome"
                ),
                binding_decision_reference=None,
                binding_outcome_reference=None,
                grounding_hashes=tuple(capsule.payload_hashes.values()),
                confidence=capsule.extraction_confidence,
                ambiguity_flags=capsule.ambiguity_flags,
                created_at=capsule.created_at,
                producer_version=LEARNED_EXPERIENCE_PRODUCER_VERSION,
            ))
        return tuple(output)

    @staticmethod
    def _evidence_id(capsule_id: str) -> str:
        return record_id("evidence", {"capsule_id": capsule_id})

    @staticmethod
    def _decision(
        views: tuple[Any, ...], targets: tuple[str, ...],
        action: LearnerAction, rationale: str, mutations: tuple[str, ...],
        confidence: float, sufficiency: dict[str, Any],
    ) -> LearnerDecision:
        capsules = tuple(item.capsule_id for item in views)
        return LearnerDecision(
            schema_version=DECISION_SCHEMA,
            decision_id=record_id("learner_decision", {
                "capsules": capsules, "action": action.value, "targets": targets,
            }),
            capsule_ids=capsules, target_experience_ids=targets,
            selected_action=action, rationale=rationale,
            confidence=confidence, evidence_sufficiency=sufficiency,
            ambiguity_flags=tuple(
                flag for item in views for flag in item.ambiguity_flags
            ),
            proposed_mutation_ids=mutations,
            rejected_alternatives=(),
            adjudicator_version="aeb-mutation-adjudicator-v1",
        )
