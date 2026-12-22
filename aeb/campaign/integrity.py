"""Campaign path isolation and immutable-file integrity helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from aeb.core.schemas import stable_hash


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_hash(root: str | Path) -> str:
    root = Path(root)
    rows = []
    if root.exists():
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            rows.append({
                "path": str(path.relative_to(root)),
                "sha256": file_sha256(path),
            })
    return stable_hash(rows)
