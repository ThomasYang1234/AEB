"""Offline inspection CLI for the corrected AEB evolving store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from aeb.core.evolving_store import EvolvingBindingExperienceStore


def _emit(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--root", required=True)
    init.add_argument("--benchmark", default="unspecified")
    init.add_argument("--campaign-id", default="unassigned_campaign")
    init.add_argument("--run-id", default="unassigned_run")
    init.add_argument("--config-hash", default="unconfigured")
    init.add_argument("--code-hash", default="unrecorded")
    for name in ("inspect", "verify", "recover"):
        command = commands.add_parser(name)
        command.add_argument("--root", required=True)
        if name == "inspect":
            command.add_argument("--snapshot")
    diff = commands.add_parser("diff")
    diff.add_argument("--root", required=True)
    diff.add_argument("--left", required=True)
    diff.add_argument("--right", required=True)
    lineage = commands.add_parser("lineage")
    lineage.add_argument("--root", required=True)
    lineage.add_argument("--experience-id")
    lineage.add_argument("--snapshot")
    return root


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "init":
        store = EvolvingBindingExperienceStore.initialize_empty(
            Path(args.root),
            benchmark=args.benchmark,
            campaign_id=args.campaign_id,
            run_id=args.run_id,
            config_hash=args.config_hash,
            code_hash=args.code_hash,
        )
        return store.get_snapshot_statistics()
    store = EvolvingBindingExperienceStore.open(args.root)
    if args.command == "inspect":
        view = store.open_snapshot(args.snapshot)
        return {
            **view.get_snapshot_statistics(),
            "manifest": view.snapshot.manifest.to_dict(),
            "interrupted_transactions": list(
                store.checkpoints.detect_incomplete_transactions()
            ),
        }
    if args.command == "verify":
        return store.verify_integrity()
    if args.command == "recover":
        snapshot = store.recover_latest_clean_snapshot()
        return {
            "latest_clean_snapshot_id": snapshot.snapshot_id,
            "snapshot_hash": snapshot.sha256,
            "metadata_modified": False,
        }
    if args.command == "diff":
        return store.diff_snapshots(args.left, args.right)
    if args.command == "lineage":
        if args.experience_id:
            return {
                "experience_id": args.experience_id,
                "lineage": list(
                    store.open_snapshot(args.snapshot).get_lineage(args.experience_id)
                ),
            }
        return {
            "snapshot_lineage": [item.to_dict() for item in store.list_snapshots()]
        }
    raise AssertionError(args.command)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except (ValueError, RuntimeError, FileExistsError) as exc:
        _emit({"ok": False, "error": str(exc)})
        return 2
    _emit({"ok": True, "result": result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
