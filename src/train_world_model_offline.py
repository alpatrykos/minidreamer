from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from minidreamer.config import load_config, save_config
from minidreamer.data.replay_buffer import ReplayBuffer
from minidreamer.diagnostics import (
    evaluate_checkpoint_diagnostics,
    evaluate_positive_episodes_calibration,
    evaluate_world_model_diagnostics,
)
from minidreamer.envs.make_env import make_env_from_config
from minidreamer.models.world_model import WorldModel
from minidreamer.serialization import (
    load_checkpoint_payload,
    sanitize_checkpoint_value,
    save_world_model_checkpoint,
)
from minidreamer.utils.common import get_device, seed_everything, write_json


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True))
        handle.write("\n")
        handle.flush()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if idx == len(lines) - 1:
                print(f"[resume] Warning: dropping truncated trailing JSONL line in '{path}'.", flush=True)
                break
            raise
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _filter_jsonl_rows_up_to(rows: list[dict[str, Any]], max_update: int) -> list[dict[str, Any]]:
    deduped: dict[int, dict[str, Any]] = {}
    for row in rows:
        raw_update = row.get("update")
        if raw_update is None:
            continue
        update = int(raw_update)
        if update <= max_update:
            deduped[update] = row
    return [deduped[update] for update in sorted(deduped)]


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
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
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True))
                handle.write("\n")
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _first_not_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value) and key != "step":
                state[key] = value.to(device)


def _serialize_numpy_legacy_rng_state(np_state: tuple[Any, ...]) -> dict[str, Any]:
    bit_gen, keys, pos, has_gauss, cached_gaussian = np_state
    return {
        "bit_generator": str(bit_gen),
        "keys": [int(x) for x in np.asarray(keys, dtype=np.uint32).tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _deserialize_numpy_legacy_rng_state(serialized: Any) -> tuple[str, np.ndarray, int, int, float]:
    if isinstance(serialized, dict):
        return (
            str(serialized["bit_generator"]),
            np.asarray(serialized["keys"], dtype=np.uint32),
            int(serialized["pos"]),
            int(serialized["has_gauss"]),
            float(serialized["cached_gaussian"]),
        )
    if isinstance(serialized, (tuple, list)) and len(serialized) == 5:
        bit_gen, keys, pos, has_gauss, cached_gaussian = serialized
        return (
            str(bit_gen),
            np.asarray(keys, dtype=np.uint32),
            int(pos),
            int(has_gauss),
            float(cached_gaussian),
        )
    raise ValueError(f"Unsupported serialized numpy RNG state format: {type(serialized)!r}")


def _capture_rng_state(rng: np.random.Generator) -> dict[str, Any]:
    py_version, py_internal, py_gauss = random.getstate()
    state: dict[str, Any] = {
        "python": (
            int(py_version),
            tuple(int(x) for x in py_internal),
            None if py_gauss is None else float(py_gauss),
        ),
        "numpy": _serialize_numpy_legacy_rng_state(np.random.get_state()),
        "numpy_generator": sanitize_checkpoint_value(rng.bit_generator.state),
        "torch": torch.get_rng_state().detach().cpu(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [s.detach().cpu() for s in torch.cuda.get_rng_state_all()]
    if torch.backends.mps.is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
        state["torch_mps"] = torch.mps.get_rng_state().detach().cpu()
    return state


def _restore_rng_state(rng_state: dict[str, Any] | None, rng: np.random.Generator) -> bool:
    if not isinstance(rng_state, dict):
        return False
    restored = False
    if rng_state.get("python") is not None:
        py_version, py_internal, py_gauss = rng_state["python"]
        random.setstate(
            (
                int(py_version),
                tuple(int(x) for x in py_internal),
                None if py_gauss is None else float(py_gauss),
            )
        )
        restored = True
    if rng_state.get("numpy") is not None:
        np.random.set_state(_deserialize_numpy_legacy_rng_state(rng_state["numpy"]))
        restored = True
    if rng_state.get("numpy_generator") is not None:
        rng.bit_generator.state = rng_state["numpy_generator"]
        restored = True
    if rng_state.get("torch") is not None:
        torch_state = rng_state["torch"]
        if torch.is_tensor(torch_state):
            torch_state = torch_state.detach().cpu().to(torch.uint8)
        torch.set_rng_state(torch_state)
        restored = True
    cuda_states = rng_state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available() and len(cuda_states) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(
            [s.detach().cpu().to(torch.uint8) if torch.is_tensor(s) else s for s in cuda_states]
        )
        restored = True
    mps_state = rng_state.get("torch_mps")
    if (
        mps_state is not None
        and torch.backends.mps.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "set_rng_state")
    ):
        if torch.is_tensor(mps_state):
            mps_state = mps_state.detach().cpu().to(torch.uint8)
        torch.mps.set_rng_state(mps_state)
        restored = True
    return restored


def _extract_checkpoint_update(payload: dict[str, Any], checkpoint_path: Path) -> int:
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    raw_update = _first_not_none(
        metadata.get("update"),
        metadata.get("updates_done"),
        metadata.get("updates_completed"),
        payload.get("update"),
        payload.get("updates_done"),
        payload.get("updates_completed"),
    )
    if raw_update is not None:
        parsed = int(raw_update)
        if parsed < 0:
            raise ValueError(f"Checkpoint '{checkpoint_path}' has negative update count: {parsed}.")
        return parsed
    match = re.search(r"checkpoint_update_(\d+)\.pt$", checkpoint_path.name)
    if match is None:
        match = re.search(r"update_(\d+)", checkpoint_path.name)
    if match is not None:
        return int(match.group(1))
    raise ValueError(
        f"Could not determine start update from checkpoint '{checkpoint_path}' "
        f"(checked metadata/top-level update, updates_done, updates_completed and filename)."
    )


def _extract_model_and_optimizer_states(
    payload: dict[str, Any],
    checkpoint_path: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if "model_state" in payload:
        model_state = payload["model_state"]
    elif "model_state_dict" in payload:
        model_state = payload["model_state_dict"]
    else:
        raise KeyError(
            f"Checkpoint '{checkpoint_path}' does not contain 'model_state' or 'model_state_dict'."
        )
    optimizer_state = _first_not_none(
        payload.get("optimizer_state"),
        payload.get("optimizer_state_dict"),
    )
    return model_state, optimizer_state


def _reconstruct_eval_tracking_from_history(
    eval_history: list[dict[str, Any]],
) -> tuple[float, int | None, int, float | None]:
    best_val_recon_mse = math.inf
    best_val_update: int | None = None
    consecutive_worse = 0
    prev_val_recon_mse: float | None = None
    for row in eval_history:
        val_diag = row.get("splits", {}).get("val") if isinstance(row.get("splits"), dict) else None
        raw_mse = val_diag.get("recon_mse") if isinstance(val_diag, dict) else None
        if raw_mse is None:
            continue
        val_mse = float(raw_mse)
        if not math.isfinite(val_mse):
            continue
        update = int(row["update"])
        if val_mse < best_val_recon_mse:
            best_val_recon_mse = val_mse
            best_val_update = update
        if prev_val_recon_mse is not None and val_mse > prev_val_recon_mse:
            consecutive_worse += 1
        else:
            consecutive_worse = 0
        prev_val_recon_mse = val_mse
    return best_val_recon_mse, best_val_update, consecutive_worse, prev_val_recon_mse


def _extract_prior_timing(
    ckpt_meta: dict[str, Any],
    payload: dict[str, Any],
    eval_history: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    start_update: int,
) -> tuple[float, float]:
    raw_train = _first_not_none(ckpt_meta.get("train_elapsed_sec"), payload.get("train_elapsed_sec"))
    raw_wall = _first_not_none(ckpt_meta.get("wall_elapsed_sec"), payload.get("wall_elapsed_sec"))

    matching_eval = next((row for row in reversed(eval_history) if int(row["update"]) == start_update), None)
    if raw_train is None and matching_eval is not None:
        raw_train = matching_eval.get("train_elapsed_sec")
    if raw_wall is None and matching_eval is not None:
        raw_wall = matching_eval.get("elapsed_sec")

    matching_train = next((row for row in reversed(train_rows) if int(row["update"]) == start_update), None)
    if raw_wall is None and matching_train is not None:
        raw_wall = matching_train.get("elapsed_sec")

    prior_train = float(raw_train) if raw_train is not None and math.isfinite(float(raw_train)) else 0.0
    prior_wall = float(raw_wall) if raw_wall is not None and math.isfinite(float(raw_wall)) else 0.0
    return max(0.0, prior_train), max(0.0, prior_wall)


def _maybe_reconcile_stale_best_checkpoint(
    best_ckpt_path: Path,
    out_path: Path,
    start_update: int,
    best_val_update: int | None,
    model: WorldModel,
    resolved_config: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    metadata: dict[str, Any],
    rng_state: dict[str, Any],
) -> None:
    if not best_ckpt_path.exists():
        return
    try:
        best_payload = load_checkpoint_payload(best_ckpt_path, map_location="cpu")
        best_ckpt_update = _extract_checkpoint_update(best_payload, best_ckpt_path)
    except Exception:
        best_ckpt_update = None
    if best_ckpt_update is None or best_ckpt_update <= start_update:
        return
    if best_val_update == start_update:
        save_world_model_checkpoint(
            best_ckpt_path,
            model,
            resolved_config,
            optimizer=optimizer,
            metadata=metadata,
            rng_state=rng_state,
        )
    elif best_val_update is not None:
        milestone_path = out_path / f"checkpoint_update_{best_val_update}.pt"
        if milestone_path.exists():
            shutil.copy2(milestone_path, best_ckpt_path)


def _find_existing_offline_artifacts(output_dir: Path) -> list[Path]:
    if not output_dir.exists():
        return []
    candidates = [
        output_dir / "train_metrics.jsonl",
        output_dir / "eval_diagnostics.jsonl",
        output_dir / "checkpoint_latest.pt",
        output_dir / "checkpoint_best_val.pt",
        output_dir / "run_summary.json",
    ]
    return [path for path in candidates if path.exists()]


def sample_positive_sequences(
    replay: ReplayBuffer,
    batch_size: int,
    rng: np.random.Generator,
    split: str = "train",
    positive_episode_ids: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Sample sequences containing a reward > 0 transition at a uniformly randomized window offset.

    For a chosen positive transition at index pos_t inside an episode of length L,
    start_idx is sampled uniformly from [max(0, pos_t - seq_len + 1), pos_t] so the
    positive transition lands at a uniformly randomized valid step offset inside the
    sequence window (preventing step-index memorization while preserving approach frames).
    """
    pos_ids = (
        positive_episode_ids
        if positive_episode_ids is not None
        else [ep_id for ep_id in replay.episode_ids(split) if bool(np.any(replay.episodes[ep_id].rewards > 0.0))]
    )
    if not pos_ids:
        raise ValueError(f"No positive-reward episodes available in split '{split}'.")

    chosen_ids = rng.choice(pos_ids, size=batch_size, replace=True)
    first_episode = replay.episodes[int(chosen_ids[0])]
    obs_shape = first_episode.obs.shape[1:]
    seq_len = replay.sequence_length

    batch = {
        "obs": np.zeros((batch_size, seq_len + 1, *obs_shape), dtype=np.float32),
        "actions": np.zeros((batch_size, seq_len), dtype=np.int64),
        "rewards": np.zeros((batch_size, seq_len), dtype=np.float32),
        "terminated": np.zeros((batch_size, seq_len), dtype=np.float32),
        "truncated": np.zeros((batch_size, seq_len), dtype=np.float32),
        "done": np.zeros((batch_size, seq_len), dtype=np.float32),
        "mask": np.zeros((batch_size, seq_len), dtype=np.float32),
        "episode_id": np.zeros((batch_size,), dtype=np.int64),
        "start_idx": np.zeros((batch_size,), dtype=np.int64),
    }

    for batch_idx, episode_id in enumerate(chosen_ids):
        episode = replay.episodes[int(episode_id)]
        pos_indices = np.where(episode.rewards > 0.0)[0]
        pos_t = int(rng.choice(pos_indices))
        min_start = max(0, pos_t - seq_len + 1)
        max_start = pos_t
        start_idx = int(rng.integers(min_start, max_start + 1))
        valid_steps = min(seq_len, episode.length - start_idx)

        batch["obs"][batch_idx, : valid_steps + 1] = episode.obs[start_idx : start_idx + valid_steps + 1]
        batch["actions"][batch_idx, :valid_steps] = episode.actions[start_idx : start_idx + valid_steps]
        batch["rewards"][batch_idx, :valid_steps] = episode.rewards[start_idx : start_idx + valid_steps]
        batch["terminated"][batch_idx, :valid_steps] = episode.terminated[start_idx : start_idx + valid_steps]
        batch["truncated"][batch_idx, :valid_steps] = episode.truncated[start_idx : start_idx + valid_steps]
        batch["done"][batch_idx, :valid_steps] = episode.done[start_idx : start_idx + valid_steps]
        batch["mask"][batch_idx, :valid_steps] = 1.0
        if valid_steps < seq_len:
            batch["obs"][batch_idx, valid_steps + 1 :] = batch["obs"][batch_idx, valid_steps : valid_steps + 1]
        batch["episode_id"][batch_idx] = int(episode_id)
        batch["start_idx"][batch_idx] = start_idx

    return batch


def sample_offline_batch(
    replay: ReplayBuffer,
    config: dict[str, Any],
    rng: np.random.Generator,
    positive_episode_ids: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Sample a training batch from the frozen train split with optional positive oversampling."""
    offline_cfg = config.get("offline", {})
    sampling_mode = offline_cfg.get("sampling", {}).get("mode", "uniform")
    if sampling_mode != "uniform":
        raise ValueError(f"Unsupported offline sampling mode: {sampling_mode!r}")

    pos_fraction = float(offline_cfg.get("positive_sequence_fraction", 0.0))
    if pos_fraction < 0.0 or pos_fraction > 1.0:
        raise ValueError(f"offline.positive_sequence_fraction must be in [0, 1], got {pos_fraction}.")
    if pos_fraction == 0.0:
        return replay.sample_sequences(split="train", rng=rng)

    batch_size = int(config.get("replay", {}).get("batch_size", replay.batch_size))
    num_pos = int(round(batch_size * pos_fraction))
    num_pos = max(0, min(batch_size, num_pos))
    num_uniform = batch_size - num_pos

    if num_pos == 0:
        return replay.sample_sequences(split="train", batch_size=batch_size, rng=rng)
    if num_uniform == 0:
        return sample_positive_sequences(
            replay,
            batch_size=num_pos,
            rng=rng,
            split="train",
            positive_episode_ids=positive_episode_ids,
        )

    uniform_batch = replay.sample_sequences(split="train", batch_size=num_uniform, rng=rng)
    pos_batch = sample_positive_sequences(
        replay,
        batch_size=num_pos,
        rng=rng,
        split="train",
        positive_episode_ids=positive_episode_ids,
    )
    perm = rng.permutation(batch_size)
    return {
        key: np.concatenate([uniform_batch[key], pos_batch[key]], axis=0)[perm]
        for key in uniform_batch
    }


def check_early_stopping(
    eval_history: list[dict[str, Any]],
    early_stop_cfg: dict[str, Any],
) -> tuple[bool, str | None]:
    """Evaluate offline early-stopping rules using validation metrics only."""
    if not early_stop_cfg.get("enabled", True) or not eval_history:
        return False, None

    min_updates = int(early_stop_cfg.get("min_updates", 5000))
    latest = eval_history[-1]
    current_update = int(latest["update"])
    if current_update < min_updates:
        return False, None

    consecutive_increases = int(early_stop_cfg.get("consecutive_increases", 2))
    if len(eval_history) >= consecutive_increases + 1:
        recent_mses = [
            row["splits"]["val"]["recon_mse"]
            for row in eval_history[-(consecutive_increases + 1) :]
        ]
        if all(value is not None for value in recent_mses):
            if all(recent_mses[idx + 1] > recent_mses[idx] for idx in range(consecutive_increases)):
                progression = " -> ".join(f"{value:.6f}" for value in recent_mses)
                return (
                    True,
                    f"val recon_mse increased for {consecutive_increases} consecutive eval checkpoints ({progression})",
                )

    reference_update = int(early_stop_cfg.get("reference_update", 3000))
    ref_row = next((row for row in eval_history if int(row["update"]) == reference_update), None)
    if ref_row is not None and current_update > reference_update:
        ref_recon = ref_row["splits"]["val"]["recon_mse"]
        curr_recon = latest["splits"]["val"]["recon_mse"]
        ref_green = ref_row["splits"]["val"]["green_goal"]["mean_decoded_green_excess"]
        curr_green = latest["splits"]["val"]["green_goal"]["mean_decoded_green_excess"]
        recon_rel_tol = float(early_stop_cfg.get("recon_rel_tol", 0.01))
        green_abs_tol = float(early_stop_cfg.get("green_abs_tol", 0.01))

        if (
            ref_recon is not None
            and curr_recon is not None
            and ref_green is not None
            and curr_green is not None
        ):
            recon_flat_or_worse = curr_recon >= ref_recon * (1.0 - recon_rel_tol)
            green_plateaued = curr_green <= ref_green + green_abs_tol
            if recon_flat_or_worse and green_plateaued:
                return (
                    True,
                    (
                        f"at update {current_update}, val recon_mse ({curr_recon:.6f}) is flat/worse than "
                        f"update {reference_update} ({ref_recon:.6f}) and val green_goal excess plateaued "
                        f"({ref_green:.4f} -> {curr_green:.4f})"
                    ),
                )

    return False, None


def _build_optimizer(model: WorldModel, config: dict[str, Any]) -> torch.optim.Optimizer:
    training_cfg = config["training"]
    optimizer_name = str(training_cfg.get("optimizer", "adam")).lower()
    lr = float(training_cfg["lr"])
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if optimizer_name == "adamw":
        weight_decay = float(training_cfg.get("weight_decay", 0.0))
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {optimizer_name!r}")


def _batch_to_device(batch_np: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    tensor_batch: dict[str, torch.Tensor] = {}
    for key, value in batch_np.items():
        tensor = torch.from_numpy(value)
        if key == "actions":
            tensor = tensor.long().to(device)
        elif key == "obs":
            tensor = tensor.float().to(device).permute(0, 1, 4, 2, 3).contiguous()
        else:
            tensor = (tensor.float() if tensor.dtype.is_floating_point else tensor).to(device)
        tensor_batch[key] = tensor
    return tensor_batch


def _resolve_action_dim(config: dict[str, Any], seed: int, action_dim: int | None = None) -> int:
    if action_dim is not None:
        return int(action_dim)
    env = make_env_from_config(config, seed=seed)
    resolved = int(env.action_space.n)
    env.close()
    return resolved


def run_offline_training(
    config: dict[str, Any],
    replay_dir: str | Path,
    output_dir: str | Path,
    max_updates: int | None = None,
    eval_every_updates: list[int] | None = None,
    log_every_updates: int | None = None,
    device_override: str | None = None,
    action_dim: int | None = None,
    allow_overwrite_existing_output: bool = False,
    run_final_diagnostics: bool = True,
    resume_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    replay_path = Path(replay_dir).resolve()
    out_path = Path(output_dir)
    if replay_path == out_path.resolve() or replay_path in out_path.resolve().parents:
        raise ValueError(f"Refusing to write outputs inside replay directory '{replay_path}'.")

    resume_path = Path(resume_checkpoint).resolve() if resume_checkpoint is not None else None
    if resume_path is not None and not resume_path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: '{resume_path}'.")

    if resume_path is None:
        existing = _find_existing_offline_artifacts(out_path)
        if existing and not allow_overwrite_existing_output:
            preview = ", ".join(str(path) for path in existing[:3])
            raise FileExistsError(
                f"Refusing to overwrite existing offline run directory '{out_path}'. "
                f"Found: {preview}. Pass --allow-overwrite-existing-output to overwrite."
            )

    seed = int(config.get("project", {}).get("seed", 0))
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    offline_cfg = config.get("offline", {})
    resolved_max_updates = int(max_updates if max_updates is not None else offline_cfg.get("max_updates", 10000))
    resolved_log_every = int(
        log_every_updates if log_every_updates is not None else offline_cfg.get("log_every_updates", 100)
    )
    raw_eval_schedule = (
        eval_every_updates
        if eval_every_updates is not None
        else offline_cfg.get("eval_every_updates", [1000, 2000, 3000, 5000, 7500, 10000])
    )
    eval_schedule = sorted({int(step) for step in raw_eval_schedule if 0 < int(step) <= resolved_max_updates})
    eval_splits = tuple(offline_cfg.get("eval_splits", ["val", "test"]))
    early_stop_cfg = offline_cfg.get("early_stopping", {"enabled": True})
    save_eval_checkpoints = bool(offline_cfg.get("save_eval_checkpoints", False))
    log_train_pos_cal = bool(offline_cfg.get("log_train_positive_calibration", False))

    device = get_device(device_override if device_override is not None else config.get("training", {}).get("device"))
    replay = ReplayBuffer.load(replay_path)
    replay_summary = replay.summary()
    train_positive_episode_ids = [
        ep_id for ep_id in replay.episode_ids("train") if bool(np.any(replay.episodes[ep_id].rewards > 0.0))
    ]

    train_metrics_path = out_path / "train_metrics.jsonl"
    eval_diagnostics_path = out_path / "eval_diagnostics.jsonl"
    latest_ckpt_path = out_path / "checkpoint_latest.pt"
    best_ckpt_path = out_path / "checkpoint_best_val.pt"

    start_update = 0
    eval_history: list[dict[str, Any]] = []
    existing_train_rows: list[dict[str, Any]] = []
    existing_eval_rows: list[dict[str, Any]] = []
    best_val_recon_mse = math.inf
    best_val_update: int | None = None
    consecutive_worse = 0
    prev_val_recon_mse: float | None = None
    prior_train_elapsed_sec = 0.0
    prior_wall_elapsed_sec = 0.0
    resume_payload: dict[str, Any] | None = None
    ckpt_meta: dict[str, Any] = {}

    if resume_path is not None:
        loaded_payload = load_checkpoint_payload(resume_path, map_location="cpu")
        resume_payload = loaded_payload
        ckpt_meta = resume_payload.get("metadata") if isinstance(resume_payload.get("metadata"), dict) else {}
        start_update = _extract_checkpoint_update(resume_payload, resume_path)

        existing_train_rows = _filter_jsonl_rows_up_to(_read_jsonl(train_metrics_path), start_update)
        existing_eval_rows = _filter_jsonl_rows_up_to(_read_jsonl(eval_diagnostics_path), start_update)

        history_source_eval_rows = existing_eval_rows
        if (
            not eval_diagnostics_path.exists()
            and resume_path.parent != out_path.resolve()
            and (resume_path.parent / "eval_diagnostics.jsonl").exists()
        ):
            history_source_eval_rows = _filter_jsonl_rows_up_to(
                _read_jsonl(resume_path.parent / "eval_diagnostics.jsonl"),
                start_update,
            )
        eval_history = list(history_source_eval_rows)
        hist_best_mse, hist_best_upd, hist_consec_worse, hist_last_mse = _reconstruct_eval_tracking_from_history(
            eval_history
        )

        ckpt_best_mse = _first_not_none(
            ckpt_meta.get("best_val_recon_mse"),
            resume_payload.get("best_val_recon_mse"),
        )
        if ckpt_best_mse is not None and math.isfinite(float(ckpt_best_mse)):
            best_val_recon_mse = float(ckpt_best_mse)
        else:
            best_val_recon_mse = hist_best_mse

        ckpt_best_upd = _first_not_none(
            ckpt_meta.get("best_val_update"),
            resume_payload.get("best_val_update"),
        )
        if ckpt_best_upd is not None:
            best_val_update = int(ckpt_best_upd)
        else:
            best_val_update = hist_best_upd

        ckpt_consec = _first_not_none(
            ckpt_meta.get("consecutive_worse"),
            resume_payload.get("consecutive_worse"),
        )
        if ckpt_consec is not None:
            consecutive_worse = int(ckpt_consec)
        else:
            consecutive_worse = hist_consec_worse

        ckpt_last_val_mse = _first_not_none(
            ckpt_meta.get("val_recon_mse"),
            resume_payload.get("val_recon_mse"),
        )
        if hist_last_mse is not None:
            prev_val_recon_mse = hist_last_mse
        elif ckpt_last_val_mse is not None and math.isfinite(float(ckpt_last_val_mse)):
            prev_val_recon_mse = float(ckpt_last_val_mse)

        if start_update >= resolved_max_updates:
            print(
                f"[resume] Checkpoint '{resume_path}' is already at update {start_update} >= "
                f"max_updates ({resolved_max_updates}); exiting cleanly without modifying metrics or checkpoints.",
                flush=True,
            )
            return {
                "device": str(device),
                "seed": seed,
                "replay_dir": str(replay_path),
                "replay_summary": replay_summary,
                "output_dir": str(out_path),
                "resumed_from": str(resume_path),
                "start_update": start_update,
                "updates_completed": start_update,
                "max_updates": resolved_max_updates,
                "eval_schedule": eval_schedule,
                "stopped_early": False,
                "early_stop_reason": None,
                "already_completed": True,
                "best_val_update": best_val_update,
                "best_val_recon_mse": best_val_recon_mse if math.isfinite(best_val_recon_mse) else None,
                "consecutive_worse": consecutive_worse,
                "checkpoints": {
                    "latest": str(latest_ckpt_path) if latest_ckpt_path.exists() else None,
                    "best_val": str(best_ckpt_path) if best_ckpt_path.exists() else None,
                },
                "final_diagnostics": {},
            }

    out_path.mkdir(parents=True, exist_ok=True)
    if resume_path is None:
        for path in (train_metrics_path, eval_diagnostics_path):
            if path.exists():
                path.unlink()

    resolved_action_dim = _resolve_action_dim(config, seed=seed, action_dim=action_dim)
    model = WorldModel.from_config(config, action_dim=resolved_action_dim).to(device)
    optimizer = _build_optimizer(model, config)
    grad_clip_norm = float(config["training"].get("grad_clip_norm", 100.0))

    resolved_config = dict(config)
    if resume_path is not None and resume_payload is not None:
        model_state, optimizer_state = _extract_model_and_optimizer_states(resume_payload, resume_path)
        model.load_state_dict(model_state)
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
            _optimizer_to_device(optimizer, device)

        saved_rng_state = _first_not_none(resume_payload.get("rng_state"), ckpt_meta.get("rng_state"))
        restored_rng = _restore_rng_state(saved_rng_state, rng)
        if not restored_rng:
            resume_seed = seed + start_update
            seed_everything(resume_seed)
            rng = np.random.default_rng(resume_seed)

        prior_train_elapsed_sec, prior_wall_elapsed_sec = _extract_prior_timing(
            ckpt_meta=ckpt_meta,
            payload=resume_payload,
            eval_history=eval_history,
            train_rows=existing_train_rows,
            start_update=start_update,
        )

        if train_metrics_path.exists():
            _write_jsonl_atomic(train_metrics_path, existing_train_rows)
        if eval_diagnostics_path.exists():
            _write_jsonl_atomic(eval_diagnostics_path, existing_eval_rows)

        restored_metadata = {
            "update": start_update,
            "best_val_update": best_val_update,
            "best_val_recon_mse": best_val_recon_mse if math.isfinite(best_val_recon_mse) else None,
            "consecutive_worse": consecutive_worse,
            "val_recon_mse": prev_val_recon_mse,
            "train_elapsed_sec": prior_train_elapsed_sec,
            "wall_elapsed_sec": prior_wall_elapsed_sec,
            "replay_dir": str(replay_path),
            "replay_summary": replay_summary,
            "device": str(device),
        }
        _maybe_reconcile_stale_best_checkpoint(
            best_ckpt_path=best_ckpt_path,
            out_path=out_path,
            start_update=start_update,
            best_val_update=best_val_update,
            model=model,
            resolved_config=resolved_config,
            optimizer=optimizer,
            metadata=restored_metadata,
            rng_state=_capture_rng_state(rng),
        )
        print(
            f"[resume] Loaded '{resume_path}' at update {start_update} -> continuing to {resolved_max_updates} "
            f"(optimizer_restored={optimizer_state is not None}, rng_restored={restored_rng}, "
            f"best_val_update={best_val_update}, "
            f"best_val_recon_mse={f'{best_val_recon_mse:.6f}' if math.isfinite(best_val_recon_mse) else 'None'}, "
            f"consecutive_worse={consecutive_worse})",
            flush=True,
        )

    save_config(resolved_config, out_path / "resolved_config.yaml")

    active_eval_schedule = {step for step in eval_schedule if step > start_update}

    wall_start = time.perf_counter()
    session_train_time_total = 0.0
    window_start = time.perf_counter()
    window_metrics: dict[str, list[float]] = {
        "loss": [],
        "recon_loss": [],
        "reward_loss": [],
        "done_loss": [],
        "kl_loss": [],
        "raw_kl": [],
        "grad_norm": [],
    }

    stopped_early = False
    early_stop_reason: str | None = None
    updates_completed = start_update
    last_saved_latest_update: int | None = None

    for update in range(start_update + 1, resolved_max_updates + 1):
        model.train()
        step_start = time.perf_counter()
        batch_np = sample_offline_batch(
            replay,
            resolved_config,
            rng,
            positive_episode_ids=train_positive_episode_ids,
        )
        batch = _batch_to_device(batch_np, device=device)
        losses = model.compute_losses(batch, resolved_config)
        total_loss = losses["loss"]
        if not bool(torch.isfinite(total_loss).item()):
            raise RuntimeError(f"Non-finite training loss encountered at update {update}: {total_loss.item()}.")

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_norm = float(clip_grad_norm_(model.parameters(), grad_clip_norm).detach().cpu())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm encountered at update {update}: {grad_norm}.")
        optimizer.step()
        session_train_time_total += time.perf_counter() - step_start
        updates_completed = update

        window_metrics["loss"].append(float(total_loss.detach().cpu()))
        window_metrics["recon_loss"].append(float(losses["recon_loss"].cpu()))
        window_metrics["reward_loss"].append(float(losses["reward_loss"].cpu()))
        window_metrics["done_loss"].append(float(losses["done_loss"].cpu()))
        window_metrics["kl_loss"].append(float(losses["kl_loss"].cpu()))
        window_metrics["raw_kl"].append(float(losses["raw_kl"].cpu()))
        window_metrics["grad_norm"].append(grad_norm)

        if update % resolved_log_every == 0 or update == resolved_max_updates:
            window_count = len(window_metrics["loss"])
            window_elapsed = max(1e-9, time.perf_counter() - window_start)
            total_train_time = prior_train_elapsed_sec + session_train_time_total
            session_updates = update - start_update
            cumulative_ups = (
                float(update / max(1e-9, total_train_time))
                if (start_update == 0 or prior_train_elapsed_sec > 0.0)
                else float(session_updates / max(1e-9, session_train_time_total))
            )
            train_row = {
                "update": update,
                "loss": float(np.mean(window_metrics["loss"])),
                "recon_loss": float(np.mean(window_metrics["recon_loss"])),
                "reward_loss": float(np.mean(window_metrics["reward_loss"])),
                "done_loss": float(np.mean(window_metrics["done_loss"])),
                "kl_loss": float(np.mean(window_metrics["kl_loss"])),
                "raw_kl": float(np.mean(window_metrics["raw_kl"])),
                "grad_norm_mean": float(np.mean(window_metrics["grad_norm"])),
                "grad_norm_max": float(np.max(window_metrics["grad_norm"])),
                "updates_per_sec": float(window_count / window_elapsed),
                "cumulative_train_updates_per_sec": cumulative_ups,
                "elapsed_sec": float(prior_wall_elapsed_sec + (time.perf_counter() - wall_start)),
            }
            _append_jsonl(train_metrics_path, train_row)
            print(
                f"[update {update:5d}/{resolved_max_updates}] "
                f"loss={train_row['loss']:.4f} recon={train_row['recon_loss']:.5f} "
                f"rew={train_row['reward_loss']:.5f} done={train_row['done_loss']:.4f} "
                f"kl={train_row['kl_loss']:.4f} raw_kl={train_row['raw_kl']:.4f} "
                f"gnorm={train_row['grad_norm_mean']:.2f}/{train_row['grad_norm_max']:.2f} "
                f"ups={train_row['updates_per_sec']:.2f}",
                flush=True,
            )
            for values in window_metrics.values():
                values.clear()
            window_start = time.perf_counter()

        if update in active_eval_schedule:
            eval_start = time.perf_counter()
            diag = evaluate_world_model_diagnostics(
                model=model,
                replay=replay,
                config=resolved_config,
                splits=eval_splits,
            )
            train_pos_cal = (
                evaluate_positive_episodes_calibration(model=model, replay=replay, split="train")
                if log_train_pos_cal
                else None
            )
            eval_elapsed = time.perf_counter() - eval_start
            val_diag = diag["splits"].get("val")
            val_recon_mse = val_diag["recon_mse"] if val_diag is not None else None
            is_best_val = False
            if val_recon_mse is not None and val_recon_mse < best_val_recon_mse:
                best_val_recon_mse = float(val_recon_mse)
                best_val_update = update
                is_best_val = True

            if val_recon_mse is not None and math.isfinite(float(val_recon_mse)):
                if prev_val_recon_mse is not None and float(val_recon_mse) > prev_val_recon_mse:
                    consecutive_worse += 1
                else:
                    consecutive_worse = 0
                prev_val_recon_mse = float(val_recon_mse)

            total_train_time = prior_train_elapsed_sec + session_train_time_total
            total_wall_time = prior_wall_elapsed_sec + (time.perf_counter() - wall_start)
            rng_state = _capture_rng_state(rng)
            metadata = {
                "update": update,
                "best_val_update": best_val_update,
                "best_val_recon_mse": best_val_recon_mse if math.isfinite(best_val_recon_mse) else None,
                "consecutive_worse": consecutive_worse,
                "val_recon_mse": val_recon_mse,
                "train_elapsed_sec": float(total_train_time),
                "wall_elapsed_sec": float(total_wall_time),
                "replay_dir": str(replay_path),
                "replay_summary": replay_summary,
                "device": str(device),
            }
            save_world_model_checkpoint(
                latest_ckpt_path,
                model,
                resolved_config,
                optimizer=optimizer,
                metadata=metadata,
                rng_state=rng_state,
            )
            last_saved_latest_update = update
            if is_best_val:
                save_world_model_checkpoint(
                    best_ckpt_path,
                    model,
                    resolved_config,
                    optimizer=optimizer,
                    metadata=metadata,
                    rng_state=rng_state,
                )
            if save_eval_checkpoints:
                save_world_model_checkpoint(
                    out_path / f"checkpoint_update_{update}.pt",
                    model,
                    resolved_config,
                    optimizer=optimizer,
                    metadata=metadata,
                    rng_state=rng_state,
                )

            eval_row = {
                "update": update,
                "elapsed_sec": float(total_wall_time),
                "train_elapsed_sec": float(total_train_time),
                "eval_elapsed_sec": float(eval_elapsed),
                "is_best_val": is_best_val,
                **diag,
            }
            if train_pos_cal is not None:
                eval_row["train_positive_calibration"] = train_pos_cal
            eval_history.append(eval_row)
            _append_jsonl(eval_diagnostics_path, eval_row)

            val_kl = val_diag["kl"] if val_diag is not None else {}
            val_green = val_diag["green_goal"]["mean_decoded_green_excess"] if val_diag is not None else None
            test_diag = diag["splits"].get("test")
            test_green = test_diag["green_goal"]["mean_decoded_green_excess"] if test_diag is not None else None
            test_pos_rew = test_diag["reward"]["positive"]["pred_mean"] if test_diag is not None else None
            test_term_rec = test_diag["done"]["terminated"]["recall_at_0_5"] if test_diag is not None else None
            oracle = diag["near_goal_oracle"]
            extra = ""
            if train_pos_cal is not None:
                tr_rew = train_pos_cal["reward"]["positive"]["pred_mean"]
                tr_rec = train_pos_cal["done"]["terminated"]["recall_at_0_5"]
                tr_grn = train_pos_cal["green_goal"]["mean_decoded_green_excess"]
                extra = (
                    f" | tr_pos_rew={tr_rew if tr_rew is not None else float('nan'):.3f}"
                    f" tr_term_rec={tr_rec if tr_rec is not None else float('nan'):.2f}"
                    f" tr_green={tr_grn if tr_grn is not None else float('nan'):.3f}"
                )
            print(
                f"[eval   {update:5d}] val_recon={val_recon_mse:.5f} "
                f"val_raw_kl={val_kl.get('raw_kl', float('nan')):.4f} "
                f"active_dims={val_kl.get('active_stoch_dims')} "
                f"val_green={val_green if val_green is not None else float('nan'):.4f} "
                f"test_green={test_green if test_green is not None else float('nan'):.4f} "
                f"test_pos_rew={test_pos_rew if test_pos_rew is not None else float('nan'):.3f} "
                f"test_term_rec={test_term_rec if test_term_rec is not None else float('nan'):.2f} "
                f"oracle={oracle['match_count']}/{oracle['total']} "
                f"best={is_best_val}{extra} ({eval_elapsed:.1f}s)",
                flush=True,
            )

            should_stop, reason = check_early_stopping(eval_history, early_stop_cfg)
            window_start = time.perf_counter()
            if should_stop:
                stopped_early = True
                early_stop_reason = reason
                print(f"[early-stop at update {update}] {reason}", flush=True)
                break

    total_train_time = prior_train_elapsed_sec + session_train_time_total
    total_wall_sec = prior_wall_elapsed_sec + (time.perf_counter() - wall_start)
    if last_saved_latest_update != updates_completed:
        save_world_model_checkpoint(
            latest_ckpt_path,
            model,
            resolved_config,
            optimizer=optimizer,
            metadata={
                "update": updates_completed,
                "best_val_update": best_val_update,
                "best_val_recon_mse": best_val_recon_mse if math.isfinite(best_val_recon_mse) else None,
                "consecutive_worse": consecutive_worse,
                "val_recon_mse": prev_val_recon_mse,
                "train_elapsed_sec": float(total_train_time),
                "wall_elapsed_sec": float(total_wall_sec),
                "replay_dir": str(replay_path),
                "replay_summary": replay_summary,
                "device": str(device),
            },
            rng_state=_capture_rng_state(rng),
        )

    final_diag_paths: dict[str, str] = {}
    if run_final_diagnostics:
        if latest_ckpt_path.exists():
            latest_report = evaluate_checkpoint_diagnostics(
                checkpoint_path=latest_ckpt_path,
                replay_dir=replay_path,
                config=resolved_config,
                splits=eval_splits,
                device=device,
                action_dim=resolved_action_dim,
                replay=replay,
            )
            latest_json = out_path / "final_diagnostics_latest.json"
            write_json(latest_json, latest_report)
            final_diag_paths["latest"] = str(latest_json)
        if best_ckpt_path.exists():
            best_report = evaluate_checkpoint_diagnostics(
                checkpoint_path=best_ckpt_path,
                replay_dir=replay_path,
                config=resolved_config,
                splits=eval_splits,
                device=device,
                action_dim=resolved_action_dim,
                replay=replay,
            )
            best_json = out_path / "final_diagnostics_best_val.json"
            write_json(best_json, best_report)
            final_diag_paths["best_val"] = str(best_json)

    total_wall_sec = prior_wall_elapsed_sec + (time.perf_counter() - wall_start)
    session_updates_completed = updates_completed - start_update
    train_updates_per_sec = (
        float(updates_completed / max(1e-9, total_train_time))
        if (start_update == 0 or prior_train_elapsed_sec > 0.0)
        else float(session_updates_completed / max(1e-9, session_train_time_total))
    )
    summary: dict[str, Any] = {
        "device": str(device),
        "seed": seed,
        "replay_dir": str(replay_path),
        "replay_summary": replay_summary,
        "output_dir": str(out_path),
        "updates_completed": updates_completed,
        "max_updates": resolved_max_updates,
        "eval_schedule": eval_schedule,
        "stopped_early": stopped_early,
        "early_stop_reason": early_stop_reason,
        "best_val_update": best_val_update,
        "best_val_recon_mse": best_val_recon_mse if math.isfinite(best_val_recon_mse) else None,
        "consecutive_worse": consecutive_worse,
        "train_elapsed_sec": float(total_train_time),
        "wall_elapsed_sec": float(total_wall_sec),
        "train_updates_per_sec": train_updates_per_sec,
        "checkpoints": {
            "latest": str(latest_ckpt_path),
            "best_val": str(best_ckpt_path) if best_ckpt_path.exists() else None,
        },
        "final_diagnostics": final_diag_paths,
    }
    if resume_path is not None:
        summary["resumed_from"] = str(resume_path)
        summary["start_update"] = start_update
    write_json(out_path / "run_summary.json", summary)
    return summary


def _parse_eval_updates(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return []
    return [int(item.strip()) for item in stripped.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline MiniDreamer world-model trainer on a frozen replay.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True, help="Read-only frozen replay directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument(
        "--eval-every-updates",
        type=str,
        default=None,
        help="Optional comma-separated eval update milestones, e.g. '1000,2000,3000,5000'.",
    )
    parser.add_argument("--log-every-updates", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume offline training from.",
    )
    parser.add_argument("--skip-final-diagnostics", action="store_true")
    parser.add_argument("--allow-overwrite-existing-output", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    summary = run_offline_training(
        config=config,
        replay_dir=args.replay_dir,
        output_dir=args.output_dir,
        max_updates=args.max_updates,
        eval_every_updates=_parse_eval_updates(args.eval_every_updates),
        log_every_updates=args.log_every_updates,
        device_override=args.device,
        allow_overwrite_existing_output=args.allow_overwrite_existing_output,
        run_final_diagnostics=not args.skip_final_diagnostics,
        resume_checkpoint=args.resume_checkpoint,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
