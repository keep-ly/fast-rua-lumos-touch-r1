"""Crash-recoverable, per-episode persistence for the LeRobot v3 recorder.

LeRobot 0.4.1 writes parquet before encoding video.  A video failure can
therefore leave uncommitted rows on disk.  This module gives each episode its
own data/video files, snapshots the small metadata tree, and uses the timing
commit as the durable transaction marker.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any


TRANSACTION_DIRECTORY = ".save_transactions"


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _relative_files(root: Path, names: tuple[str, ...]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for name in names:
        directory = root / name
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if path.is_file():
                stat = path.stat()
                result[str(path.relative_to(root))] = {
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
    return result


def _copy_metadata(root: Path, backup: Path) -> list[str]:
    metadata = root / "meta"
    copied: list[str] = []
    if not metadata.is_dir():
        return copied
    for source in metadata.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(root)
        destination = backup / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append(str(relative))
    return sorted(copied)


def _remove_empty_parents(path: Path, stop: Path) -> None:
    parent = path.parent
    while parent != stop and parent.is_relative_to(stop):
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _rollback_from_manifest(transaction_dir: Path, mark_audit_finalized: bool) -> dict[str, Any]:
    manifest_path = transaction_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(manifest["dataset_root"])
    commit_path = Path(manifest["commit_path"])
    if commit_path.is_file():
        shutil.rmtree(transaction_dir)
        return {"status": "already_committed", "commit": str(commit_path)}

    existing = manifest["existing_payload_files"]
    current = _relative_files(root, ("data", "videos"))
    changed = [
        relative for relative, before in existing.items()
        if relative not in current
        or current[relative]["size"] != before["size"]
        or current[relative]["mtime_ns"] != before["mtime_ns"]
    ]
    if changed:
        raise RuntimeError(
            "transaction isolation failed; pre-existing payload changed: "
            + ", ".join(changed[:5])
        )

    removed: list[str] = []
    for relative in sorted(set(current) - set(existing), reverse=True):
        path = root / relative
        path.unlink(missing_ok=True)
        _remove_empty_parents(path, root)
        removed.append(relative)

    previous_meta = set(manifest["metadata_files"])
    current_meta = _relative_files(root, ("meta",))
    for relative in set(current_meta) - previous_meta:
        path = root / relative
        path.unlink(missing_ok=True)
        _remove_empty_parents(path, root)
    for relative in previous_meta:
        source = transaction_dir / "backup" / relative
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    result = {
        "status": "rolled_back",
        "episode_index": manifest["episode_index"],
        "attempt_id": manifest["attempt_id"],
        "removed_payload_files": sorted(removed),
        "utc_ns": time.time_ns(),
    }
    _atomic_json(transaction_dir / "rollback.json", result)
    audit_directory = Path(manifest["audit_directory"])
    if audit_directory.is_dir():
        audit_report = audit_directory / (
            f"rollback_{manifest['episode_index']:06d}_{manifest['attempt_id']}.json"
        )
        if not audit_report.exists():
            _atomic_json(audit_report, result)
    if mark_audit_finalized:
        final_marker = audit_directory / "dataset_finalized.json"
        if audit_directory.is_dir() and not final_marker.exists():
            _atomic_json(final_marker, {
                "status": "save_transaction_recovered_on_resume",
                "episode_index": manifest["episode_index"],
                "monotonic_ns": time.monotonic_ns(),
            })
    shutil.rmtree(transaction_dir)
    return result


def recover_incomplete_transactions(root: Path) -> list[dict[str, Any]]:
    """Rollback transactions without a durable timing commit before resume."""
    directory = Path(root) / TRANSACTION_DIRECTORY
    if not directory.is_dir():
        return []
    recovered = []
    for transaction_dir in sorted(directory.iterdir()):
        if not (transaction_dir / "manifest.json").is_file():
            continue
        recovered.append(_rollback_from_manifest(transaction_dir, mark_audit_finalized=True))
    return recovered


class EpisodeSaveTransaction:
    def __init__(self, root: Path, episode_index: int, attempt_id: str,
                 audit_directory: Path, commit_path: Path):
        self.root = Path(root).resolve()
        self.commit_path = Path(commit_path).resolve()
        identity = f"episode-{episode_index:06d}-{attempt_id}"
        self.directory = self.root / TRANSACTION_DIRECTORY / identity
        self.directory.mkdir(parents=True, exist_ok=False)
        metadata_files = _copy_metadata(self.root, self.directory / "backup")
        self.manifest = {
            "schema_version": 1,
            "dataset_root": str(self.root),
            "episode_index": episode_index,
            "attempt_id": attempt_id,
            "audit_directory": str(Path(audit_directory).resolve()),
            "commit_path": str(self.commit_path),
            "metadata_files": metadata_files,
            "existing_payload_files": _relative_files(self.root, ("data", "videos")),
            "created_utc_ns": time.time_ns(),
        }
        _atomic_json(self.directory / "manifest.json", self.manifest)
        self._video_method = None
        self._video_method_was_instance = False

    def isolate_episode_files(self, dataset) -> None:
        close_writer = getattr(dataset, "_close_writer", None)
        if callable(close_writer):
            close_writer()
        dataset._writer_closed_for_reading = True

        self._video_method_was_instance = "_save_episode_video" in dataset.__dict__
        self._video_method = dataset._save_episode_video

        def isolated_video_save(*args, **kwargs):
            info = dataset.meta.info
            original_limit = info["video_files_size_in_mb"]
            # Episode 0 already starts a file.  Later episodes always cross this
            # threshold and therefore cannot modify an earlier video in place.
            info["video_files_size_in_mb"] = 1e-12
            try:
                return self._video_method(*args, **kwargs)
            finally:
                info["video_files_size_in_mb"] = original_limit

        dataset._save_episode_video = isolated_video_save

    def restore_runtime_hooks(self, dataset) -> None:
        if self._video_method is None:
            return
        if self._video_method_was_instance:
            dataset._save_episode_video = self._video_method
        else:
            dataset.__dict__.pop("_save_episode_video", None)
        self._video_method = None

    def close_writer(self, dataset) -> None:
        close_writer = getattr(dataset, "_close_writer", None)
        if callable(close_writer):
            close_writer()

    def verify_payload(self, expected_frames: int) -> dict[str, Any]:
        before = self.manifest["existing_payload_files"]
        after = _relative_files(self.root, ("data", "videos"))
        new_data = sorted(path for path in set(after) - set(before) if path.startswith("data/"))
        new_videos = sorted(path for path in set(after) - set(before) if path.startswith("videos/"))
        if len(new_data) != 1:
            raise RuntimeError(f"expected one isolated parquet file, found {new_data}")
        if not new_videos:
            raise RuntimeError("episode save produced no isolated video file")

        import pyarrow.parquet as pq
        rows = pq.ParquetFile(self.root / new_data[0]).metadata.num_rows
        if rows != expected_frames:
            raise RuntimeError(f"parquet row count {rows} != expected {expected_frames}")
        empty_videos = [path for path in new_videos if (self.root / path).stat().st_size == 0]
        if empty_videos:
            raise RuntimeError(f"empty video output: {empty_videos}")
        return {"data_files": new_data, "video_files": new_videos, "rows": rows}

    def commit(self, payload: dict[str, Any]) -> None:
        _atomic_json(self.commit_path, payload)
        shutil.rmtree(self.directory)

    def rollback(self) -> dict[str, Any]:
        return _rollback_from_manifest(self.directory, mark_audit_finalized=False)

