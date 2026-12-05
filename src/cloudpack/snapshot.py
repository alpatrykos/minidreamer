from __future__ import annotations

import io
import json
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence


def _run_command(command, *, check=True, timeout=60.0):
    return subprocess.run(command, check=check, text=True, capture_output=True, timeout=timeout)

DEFAULT_GIT_TIMEOUT_SECONDS = 60.0


SNAPSHOT_MANIFEST_NAME = ".minidreamer_remote_snapshot.json"


def git_output(repo_root: Path, args: Sequence[str], *, check: bool = True, run: Callable = _run_command) -> str:
    result = run(
        ["git", "-C", str(repo_root), *args],
        check=check,
        timeout=DEFAULT_GIT_TIMEOUT_SECONDS,
    )
    return result.stdout.strip()


def list_snapshot_files(repo_root: Path, *, run: Callable = _run_command) -> list[str]:
    result = run(
        ["git", "-C", str(repo_root), "ls-files", "--cached", "-z"],
        check=True,
        timeout=DEFAULT_GIT_TIMEOUT_SECONDS,
    )
    return [entry for entry in result.stdout.split("\x00") if entry and should_include_source_path(entry)]


def should_include_source_path(path: str) -> bool:
    if not path or "\x00" in path:
        return False
    path_obj = Path(path)
    if path_obj.is_absolute():
        return False
    parts = path_obj.parts
    if ".." in parts:
        return False
    excluded_dirs = {
        ".git",
        ".ssh",
        ".venv",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "artifacts",
        "checkpoints",
        "metrics",
        "logs",
    }
    lower_parts = tuple(part.lower() for part in parts)
    if any(part in excluded_dirs for part in lower_parts):
        return False
    lower_name = path_obj.name.lower()
    if lower_name == ".ds_store" or lower_name.endswith((".pyc", ".pyo")):
        return False
    if lower_name == ".env" or lower_name.startswith(".env."):
        return False
    if lower_name.endswith((".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx")):
        return False
    if lower_name.startswith(("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa")):
        return False
    if "credentials" in lower_name and lower_name.endswith(".json"):
        return False
    if lower_name in {"remote_runpod_job.json", ".netrc", ".pypirc", ".npmrc", "authorized_keys", "known_hosts"}:
        return False
    return True


def git_snapshot_metadata(repo_root: Path, *, run: Callable = _run_command) -> dict[str, Any]:
    try:
        commit = git_output(repo_root, ["rev-parse", "HEAD"], run=run)
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    try:
        status = git_output(repo_root, ["status", "--short", "--untracked-files=no"], run=run)
    except (subprocess.CalledProcessError, FileNotFoundError):
        status = ""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_status_short": status.splitlines() if status else [],
    }


def _normalize_tarinfo(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo:
    tarinfo.uid = 0
    tarinfo.gid = 0
    tarinfo.uname = ""
    tarinfo.gname = ""
    return tarinfo


def create_source_archive(
    repo_root: str | Path,
    archive_path: str | Path,
    *,
    run: Callable = _run_command,
    file_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    resolved_root = repo_root.resolve()
    archive_path = Path(archive_path)
    raw_files = list(file_paths) if file_paths is not None else list_snapshot_files(repo_root, run=run)

    for raw_path in raw_files:
        raw_obj = Path(raw_path)
        if raw_obj.is_absolute() or ".." in raw_obj.parts:
            raise ValueError(f"Refusing to archive unsafe source path outside repo root: {raw_path!r}")

    selected_files = [path for path in raw_files if should_include_source_path(path)]

    resolved_sources: list[tuple[str, Path]] = []
    for relative_path in selected_files:
        current = repo_root
        for part in Path(relative_path).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(
                    f"Refusing to archive symlink or symlink ancestor in source snapshot: {relative_path!r}"
                )
        source_path = repo_root / relative_path
        if source_path.exists():
            resolved_source = source_path.resolve()
            if not resolved_source.is_relative_to(resolved_root):
                raise ValueError(
                    f"Refusing to archive source path resolving outside repo root: {relative_path!r}"
                )
            resolved_relative = resolved_source.relative_to(resolved_root).as_posix()
            if not should_include_source_path(resolved_relative):
                continue
            if resolved_source.is_file():
                resolved_sources.append((relative_path, resolved_source))

    metadata = git_snapshot_metadata(repo_root, run=run)
    metadata["file_count"] = len(resolved_sources)
    metadata["snapshot_manifest"] = SNAPSHOT_MANIFEST_NAME

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        for relative_path, resolved_source in resolved_sources:
            tar.add(resolved_source, arcname=relative_path, recursive=False, filter=_normalize_tarinfo)
        manifest_bytes = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8")
        manifest_info = _normalize_tarinfo(tarfile.TarInfo(SNAPSHOT_MANIFEST_NAME))
        manifest_info.size = len(manifest_bytes)
        manifest_info.mtime = int(time.time())
        tar.addfile(manifest_info, io.BytesIO(manifest_bytes))
    return metadata
