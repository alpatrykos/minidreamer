from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from minidreamer.models.actor_critic import DreamerActorCritic
from minidreamer.models.world_model import WorldModel
from minidreamer.models.exploration import LatentDisagreementEnsemble


def sanitize_checkpoint_value(value: Any) -> Any:
    """Recursively convert values into weights_only-safe Python primitives and tensors."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if torch.is_tensor(value):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        sanitized_dict: dict[Any, Any] = {}
        for key, item in value.items():
            if not isinstance(key, (str, int, float, bool)) and key is not None:
                key = str(key)
            sanitized_dict[key] = sanitize_checkpoint_value(item)
        return sanitized_dict
    if isinstance(value, tuple):
        return tuple(sanitize_checkpoint_value(item) for item in value)
    if isinstance(value, list):
        return [sanitize_checkpoint_value(item) for item in value]
    raise TypeError(
        f"Unsupported type {type(value)!r} in checkpoint payload; "
        "only Python primitives, containers, NumPy arrays/scalars, Paths, and torch.Tensors are allowed."
    )


def load_checkpoint_payload(
    path: str | Path,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    """Load a checkpoint payload strictly with weights_only=True (no unsafe pickle fallback)."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict checkpoint payload in '{path}', got {type(payload)!r}.")
    return payload


def _save_payload_atomic(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def save_world_model_checkpoint(
    path: str | Path,
    model: WorldModel,
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    metadata: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "model_state": model.state_dict(),
        "config": sanitize_checkpoint_value(config),
        "metadata": sanitize_checkpoint_value(metadata or {}),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if rng_state is not None:
        payload["rng_state"] = sanitize_checkpoint_value(rng_state)
    _save_payload_atomic(path, payload)


def load_world_model_checkpoint(
    path: str | Path,
    action_dim: int,
    map_location: str | torch.device | None = None,
) -> tuple[WorldModel, dict[str, Any], dict[str, Any]]:
    payload = load_checkpoint_payload(path, map_location=map_location)
    config = payload["config"]
    model = WorldModel.from_config(config, action_dim=action_dim)
    model.load_state_dict(payload["model_state"])
    return model, config, payload.get("metadata", {})


def save_dreamer_checkpoint(
    path: str | Path,
    world_model: WorldModel,
    actor_critic: DreamerActorCritic,
    config: dict[str, Any],
    wm_optimizer: torch.optim.Optimizer | None = None,
    actor_optimizer: torch.optim.Optimizer | None = None,
    critic_optimizer: torch.optim.Optimizer | None = None,
    metadata: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
    explorer: LatentDisagreementEnsemble | None = None,
    explorer_optimizer: torch.optim.Optimizer | None = None,
    *,
    explorer_actor_critic: DreamerActorCritic | None = None,
    explorer_actor_optimizer: torch.optim.Optimizer | None = None,
    explorer_critic_optimizer: torch.optim.Optimizer | None = None,
    explorer_ac_updates_done: int | None = None,
) -> None:
    payload: dict[str, Any] = {
        "model_state": world_model.state_dict(),
        "actor_critic_state": actor_critic.state_dict(),
        "config": sanitize_checkpoint_value(config),
        "metadata": sanitize_checkpoint_value(metadata or {}),
    }
    for key, obj in (("explorer_actor_critic_state", explorer_actor_critic),
                     ("explorer_actor_optimizer_state", explorer_actor_optimizer),
                     ("explorer_critic_optimizer_state", explorer_critic_optimizer)):
        if obj is not None:
            payload[key] = sanitize_checkpoint_value(obj.state_dict())
    if explorer_ac_updates_done is not None:
        payload["metadata"]["explorer_ac_updates_done"] = int(explorer_ac_updates_done)
    if wm_optimizer is not None:
        payload["wm_optimizer_state"] = wm_optimizer.state_dict()
    if actor_optimizer is not None:
        payload["actor_optimizer_state"] = actor_optimizer.state_dict()
    if critic_optimizer is not None:
        payload["critic_optimizer_state"] = critic_optimizer.state_dict()
    if explorer is not None:
        payload["explorer_state"] = explorer.state_dict()
    if explorer_optimizer is not None:
        payload["explorer_optimizer_state"] = explorer_optimizer.state_dict()
    if rng_state is not None:
        payload["rng_state"] = sanitize_checkpoint_value(rng_state)
    _save_payload_atomic(path, payload)


def load_dreamer_checkpoint(
    path: str | Path,
    action_dim: int,
    map_location: str | torch.device | None = None,
) -> tuple[WorldModel, DreamerActorCritic, dict[str, Any], dict[str, Any]]:
    payload = load_checkpoint_payload(path, map_location=map_location)
    config = payload["config"]
    world_model = WorldModel.from_config(config, action_dim=action_dim)
    world_model.load_state_dict(payload["model_state"])
    actor_critic = DreamerActorCritic.from_config(config, action_dim=action_dim)
    actor_critic.load_state_dict(payload["actor_critic_state"])
    return world_model, actor_critic, config, payload.get("metadata", {})



def load_dreamer_explorer_from_payload(
    payload: dict[str, Any], config: dict[str, Any], action_dim: int,
    device: torch.device | str | None = None,
) -> LatentDisagreementEnsemble | None:
    """Build optional exploration state; old checkpoints start with a fresh ensemble."""
    if not (config.get("exploration") or {}).get("enabled", False):
        return None
    explorer = LatentDisagreementEnsemble.from_config(config, action_dim)
    if device is not None:
        explorer = explorer.to(device)
    if payload.get("explorer_state") is not None:
        explorer.load_state_dict(payload["explorer_state"])
    return explorer


def load_dreamer_explorer_actor_critic_from_payload(
    payload: dict[str, Any], world_model: WorldModel, *,
    device: torch.device | str | None = None,
) -> DreamerActorCritic | None:
    """Restore an optional second policy, or initialize it for a legacy checkpoint."""
    config = payload["config"]
    cfg = config.get("exploration") or {}
    for key in ("enabled", "decoupled_actor"):
        if not isinstance(cfg.get(key, False), bool):
            raise ValueError(f"{key} must be bool.")
    if not (cfg.get("enabled", False) and cfg.get("decoupled_actor", False)):
        return None
    ac = DreamerActorCritic.from_config(config, action_dim=world_model.action_dim)
    if device is not None:
        ac = ac.to(device)
    if payload.get("explorer_actor_critic_state") is not None:
        ac.load_state_dict(payload["explorer_actor_critic_state"])
    return ac
