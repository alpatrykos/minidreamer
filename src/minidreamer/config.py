from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ConfigDict = dict[str, Any]


def load_config(path: str | Path) -> ConfigDict:
    path = Path(path)
    return _load_config(path, seen=set())


def _load_config(path: Path, seen: set[Path]) -> ConfigDict:
    path = path.resolve()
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
        base_config = _load_config(path.parent / inherited_path, seen=set(seen))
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
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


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
