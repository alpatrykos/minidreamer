"""Atomic private JSON manifests without ML dependencies."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

def _write_text_atomic(path: str | Path, content: str, *, mode: int | None = 0o600) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: str | Path, payload: dict[str, Any], *, mode: int | None = 0o600) -> None:
    content = json.dumps(payload, indent=2, sort_keys=True)
    _write_text_atomic(path, content, mode=mode)
