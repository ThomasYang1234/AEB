"""Read-only provider for committed AEB Binding Experiences."""

from __future__ import annotations

from typing import Iterable

from .evolving_store import (
    EvolvingBindingExperienceStore,
    StoreReadView,
    StoreSnapshot,
    TaskStoreSession,
)
from .learned_experience import BindingExperienceRecord, LearnedExperienceLifecycle
from .schemas import BindingAction


class LearnedBindingExperienceProvider:
    """Provides exact committed records from one immutable StoreReadView."""

    provider_id = "aeb_learned_store_v2"

    def __init__(
        self,
        source: (
            EvolvingBindingExperienceStore | StoreReadView
            | StoreSnapshot | TaskStoreSession
        ),
        *,
        snapshot_id: str | None = None,
    ):
        if isinstance(source, StoreReadView):
            self.read_view = source
        elif isinstance(source, TaskStoreSession):
            self.read_view = StoreReadView(source.store, source.input_snapshot)
        elif isinstance(source, EvolvingBindingExperienceStore):
            self.read_view = source.open_snapshot(snapshot_id)
        elif isinstance(source, StoreSnapshot):
            raise TypeError(
                "a bare StoreSnapshot has no record loader; pass StoreReadView instead"
            )
        else:
            raise TypeError(
                "LearnedBindingExperienceProvider requires an AEB StoreReadView"
            )

    @property
    def snapshot_metadata(self) -> dict[str, str]:
        return {
            "snapshot_id": self.read_view.snapshot_id,
            "snapshot_hash": self.read_view.snapshot_hash,
            "store_schema_version": (
                self.read_view.snapshot.manifest.store_schema_version
            ),
        }

    def provide(
        self, *, include_retired: bool = False
    ) -> tuple[BindingExperienceRecord, ...]:
        return self.read_view.list_experiences(include_retired=include_retired)

    def query_candidates(
        self,
        *,
        benchmark: str | None = None,
        target_scope: str | None = None,
        trigger_features: Iterable[str] = (),
        supported_action: BindingAction | str | None = None,
        lifecycles: Iterable[LearnedExperienceLifecycle | str] = (
            LearnedExperienceLifecycle.CANDIDATE,
            LearnedExperienceLifecycle.ACTIVE,
            LearnedExperienceLifecycle.WEAKENED,
        ),
        limit: int | None = None,
    ) -> tuple[BindingExperienceRecord, ...]:
        return self.read_view.query_candidate_pool(
            benchmark=benchmark,
            target_scope=target_scope,
            trigger_features=trigger_features,
            supported_action=supported_action,
            lifecycles=lifecycles,
            limit=limit,
        )
