from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

ConfigDict = dict[str, Any]
MAX_EXTENDS_DEPTH = 10

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_ROOT = _REPO_ROOT / "configs"


def _resolve_allowed_root(resolved_path: Path, allowed_root: str | Path | None) -> Path:
    if allowed_root is not None:
        return Path(allowed_root).resolve()
    if resolved_path.is_relative_to(_CONFIGS_ROOT):
        return _CONFIGS_ROOT
    if resolved_path.is_relative_to(_REPO_ROOT):
        return _REPO_ROOT
    # External config directory (e.g., temporary test fixtures or user config dir):
    # allow sibling or one-level-up base configs unless that widens to /, home, or temp root.
    parent = resolved_path.parent
    grandparent = parent.parent
    forbidden_roots = {
        Path("/").resolve(),
        Path.home().resolve(),
        Path(tempfile.gettempdir()).resolve(),
    }
    if grandparent != parent and grandparent not in forbidden_roots:
        return grandparent
    return parent


def load_config(
    path: str | Path,
    *,
    allowed_root: str | Path | None = None,
    max_depth: int = MAX_EXTENDS_DEPTH,
) -> ConfigDict:
    resolved_path = Path(path).resolve()
    root = _resolve_allowed_root(resolved_path, allowed_root)
    if not resolved_path.is_relative_to(root):
        raise ValueError(f"Config path '{resolved_path}' resolves outside allowed root '{root}'.")
    return _load_config(resolved_path, seen=set(), allowed_root=root, depth=0, max_depth=max_depth)


def _load_config(
    path: Path,
    seen: set[Path],
    *,
    allowed_root: Path,
    depth: int,
    max_depth: int,
) -> ConfigDict:
    if depth > max_depth:
        raise ValueError(f"Config inheritance depth exceeds maximum allowed ({max_depth}) at {path}.")
    path = path.resolve()
    if not path.is_relative_to(allowed_root):
        raise ValueError(f"Config path '{path}' resolves outside allowed root '{allowed_root}'.")
    if path in seen:
        raise ValueError(f"Config inheritance cycle detected at {path}.")
    seen.add(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config at {path} must be a mapping.")

    extends = config.pop("extends", None)
    if extends is None:
        return config
    if isinstance(extends, str):
        inherited_paths = [extends]
    elif isinstance(extends, list) and all(isinstance(item, str) for item in extends):
        inherited_paths = extends
    else:
        raise ValueError("'extends' must be a string path or a list of string paths.")

    merged: ConfigDict = {}
    for inherited_path in inherited_paths:
        raw_inherited = Path(inherited_path)
        if raw_inherited.is_absolute():
            raise ValueError(f"Absolute 'extends' path is not allowed: {inherited_path!r}.")
        candidate = (path.parent / raw_inherited).resolve()
        if not candidate.is_relative_to(allowed_root):
            raise ValueError(
                f"Config 'extends' path {inherited_path!r} resolves outside allowed root '{allowed_root}'."
            )
        base_config = _load_config(
            candidate,
            seen=set(seen),
            allowed_root=allowed_root,
            depth=depth + 1,
            max_depth=max_depth,
        )
        merged = merge_dicts(merged, base_config)
    return merge_dicts(merged, config)


def merge_dicts(base: ConfigDict, overrides: ConfigDict) -> ConfigDict:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def save_config(config: ConfigDict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            yaml.safe_dump(config, handle, sort_keys=False)
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def ensure_run_dirs(base_dir: str | Path) -> dict[str, Path]:
    base = Path(base_dir)
    paths = {
        "base": base,
        "checkpoints": base / "checkpoints",
        "metrics": base / "metrics",
        "plots": base / "plots",
        "replay": base / "replay",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def deep_get(config: ConfigDict, *keys: str, default: Any = None) -> Any:
    current: Any = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current
