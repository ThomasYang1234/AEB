"""Read one committed snapshot without opening the recovery or writer paths."""
import json
import re
from .evolving_store import EvolvingBindingExperienceStore, StoreReadView, _manifest_hash
from .schemas import stable_hash


class FrozenStore:
    def __init__(self, root, snapshot_id=None, benchmark=None):
        source = EvolvingBindingExperienceStore(root)
        metadata = source._metadata()
        chosen = metadata["current_snapshot_id"] if snapshot_id is None else snapshot_id
        if not re.fullmatch(r"M_[0-9]{6}", chosen):
            raise ValueError("invalid snapshot id")
        snapshot = source.load_snapshot(chosen)
        manifest = snapshot.manifest
        if (not manifest.clean_commit or manifest.snapshot_id != chosen
                or _manifest_hash(manifest.to_dict()) != snapshot.sha256
                or (benchmark and manifest.benchmark != benchmark)):
            raise ValueError("snapshot identity, benchmark or commit mismatch")
        refs = json.loads((snapshot.path / "record_refs.json").read_bytes())
        if refs["experiences"] != manifest.experience_versions:
            raise ValueError("snapshot version mismatch")
        for item in snapshot.experiences:
            key = f"{item.experience_id}@{item.experience_version}"
            if refs["record_hashes"]["experiences"][key] != stable_hash(item.to_dict()):
                raise ValueError("experience digest mismatch")
        self._snapshot = snapshot
        self._source = source

    def current_snapshot(self):
        return self._snapshot

    def open_snapshot(self, snapshot_id=None):
        if snapshot_id is not None and snapshot_id != self._snapshot.snapshot_id:
            raise ValueError("cannot switch frozen snapshots")
        return StoreReadView(self._source, self._snapshot)

    def begin_task(self, *args, **kwargs):
        raise RuntimeError("frozen store is read-only")

    begin_post_task_transaction = begin_task
