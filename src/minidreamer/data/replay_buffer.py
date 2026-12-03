from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch


def assign_split(
    episode_id: int,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    seed: int = 0,
) -> str:
    if not np.isclose(train_fraction + val_fraction + test_fraction, 1.0):
        raise ValueError("Replay split fractions must sum to 1.")
    digest = hashlib.sha256(f"{seed}:{episode_id}".encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / float(2**64)
    if fraction < train_fraction:
        return "train"
    if fraction < train_fraction + val_fraction:
        return "val"
    return "test"


@dataclass
class Episode:
    episode_id: int
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    done: np.ndarray
    split: str

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])

    @property
    def success(self) -> bool:
        return bool(np.any((self.terminated > 0.5) & (self.rewards > 0.0)))


class ReplayBuffer:
    def __init__(
        self,
        capacity_episodes: int,
        sequence_length: int,
        batch_size: int,
        train_fraction: float = 0.8,
        val_fraction: float = 0.1,
        test_fraction: float = 0.1,
        split_seed: int = 0,
    ) -> None:
        self.capacity_episodes = capacity_episodes
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.train_fraction = train_fraction
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.split_seed = split_seed

        self.episodes: dict[int, Episode] = {}
        self.episode_order: deque[int] = deque()
        self.next_episode_id = 0

    @classmethod
    def from_config(cls, config: dict) -> "ReplayBuffer":
        replay_cfg = config["replay"]
        project_seed = config.get("project", {}).get("seed", 0)
        return cls(
            capacity_episodes=replay_cfg["capacity_episodes"],
            sequence_length=replay_cfg["sequence_length"],
            batch_size=replay_cfg["batch_size"],
            train_fraction=replay_cfg.get("train_fraction", 0.8),
            val_fraction=replay_cfg.get("val_fraction", 0.1),
            test_fraction=replay_cfg.get("test_fraction", 0.1),
            split_seed=project_seed,
        )

    def __len__(self) -> int:
        return len(self.episodes)

    @property
    def env_steps(self) -> int:
        return sum(episode.length for episode in self.episodes.values())

    @property
    def success_episodes(self) -> int:
        return sum(1 for episode in self.episodes.values() if episode.success)

    def add_episode(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        done: np.ndarray,
        episode_id: int | None = None,
    ) -> int:
        if obs.ndim != 4:
            raise ValueError("Episodes must store observations as [T+1, H, W, C].")
        length = actions.shape[0]
        if obs.shape[0] != length + 1:
            raise ValueError("obs must have one more element than transition arrays.")
        for name, values in {
            "rewards": rewards,
            "terminated": terminated,
            "truncated": truncated,
            "done": done,
        }.items():
            if values.shape[0] != length:
                raise ValueError(f"{name} length must match actions length.")
        if episode_id is None:
            episode_id = self.next_episode_id
        split = assign_split(
            episode_id,
            self.train_fraction,
            self.val_fraction,
            self.test_fraction,
            self.split_seed,
        )
        episode = Episode(
            episode_id=episode_id,
            obs=obs.astype(np.float32),
            actions=actions.astype(np.int64),
            rewards=rewards.astype(np.float32),
            terminated=terminated.astype(np.float32),
            truncated=truncated.astype(np.float32),
            done=done.astype(np.float32),
            split=split,
        )
        self.episodes[episode_id] = episode
        self.episode_order.append(episode_id)
        self.next_episode_id = max(self.next_episode_id, episode_id + 1)
        while len(self.episode_order) > self.capacity_episodes:
            oldest = self.episode_order.popleft()
            self.episodes.pop(oldest, None)
        return episode_id

    def episode_ids(self, split: str | None = None) -> list[int]:
        if split is None:
            return list(self.episode_order)
        return [episode_id for episode_id in self.episode_order if self.episodes[episode_id].split == split]

    def iter_episodes(self, split: str | None = None) -> Iterator[Episode]:
        for episode_id in self.episode_ids(split):
            yield self.episodes[episode_id]

    def sample_sequences(
        self,
        split: str = "train",
        batch_size: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict[str, np.ndarray]:
        batch_size = batch_size or self.batch_size
        rng = rng or np.random.default_rng()
        episode_ids = self.episode_ids(split)
        if not episode_ids:
            raise ValueError(f"No episodes available for split '{split}'.")
        weights = np.asarray([max(1, self.episodes[episode_id].length) for episode_id in episode_ids], dtype=np.float64)
        weights /= weights.sum()
        chosen_ids = rng.choice(episode_ids, size=batch_size, replace=True, p=weights)
        first_episode = self.episodes[int(chosen_ids[0])]
        obs_shape = first_episode.obs.shape[1:]
        seq_len = self.sequence_length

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
            episode = self.episodes[int(episode_id)]
            start_idx = int(rng.integers(0, episode.length))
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

    @staticmethod
    def batch_to_torch(batch: dict[str, np.ndarray], device: torch.device | None = None) -> dict[str, torch.Tensor]:
        tensor_batch: dict[str, torch.Tensor] = {}
        for key, value in batch.items():
            tensor = torch.from_numpy(value)
            if key == "obs":
                tensor = tensor.permute(0, 1, 4, 2, 3)
            if key == "actions":
                tensor = tensor.long()
            else:
                tensor = tensor.float() if tensor.dtype.is_floating_point else tensor
            if device is not None:
                tensor = tensor.to(device)
            tensor_batch[key] = tensor
        return tensor_batch

    def summary(self) -> dict[str, int]:
        split_counts = {split: len(self.episode_ids(split)) for split in ("train", "val", "test")}
        return {
            "episodes": len(self.episodes),
            "env_steps": self.env_steps,
            "success_episodes": self.success_episodes,
            **{f"{split}_episodes": count for split, count in split_counts.items()},
        }

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        episode_dir = directory / "episodes"
        episode_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "capacity_episodes": self.capacity_episodes,
            "sequence_length": self.sequence_length,
            "batch_size": self.batch_size,
            "train_fraction": self.train_fraction,
            "val_fraction": self.val_fraction,
            "test_fraction": self.test_fraction,
            "split_seed": self.split_seed,
            "next_episode_id": self.next_episode_id,
            "episode_order": list(self.episode_order),
        }
        with (directory / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        for episode in self.episodes.values():
            np.savez_compressed(
                episode_dir / f"{episode.episode_id}.npz",
                obs=episode.obs,
                actions=episode.actions,
                rewards=episode.rewards,
                terminated=episode.terminated,
                truncated=episode.truncated,
                done=episode.done,
                split=np.asarray(episode.split),
            )

    @classmethod
    def load(cls, directory: str | Path) -> "ReplayBuffer":
        directory = Path(directory)
        with (directory / "metadata.json").open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        buffer = cls(
            capacity_episodes=metadata["capacity_episodes"],
            sequence_length=metadata["sequence_length"],
            batch_size=metadata["batch_size"],
            train_fraction=metadata["train_fraction"],
            val_fraction=metadata["val_fraction"],
            test_fraction=metadata["test_fraction"],
            split_seed=metadata["split_seed"],
        )
        raw_next_id = metadata["next_episode_id"]
        if isinstance(raw_next_id, bool) or not isinstance(raw_next_id, int) or raw_next_id < 0:
            raise ValueError(f"Invalid next_episode_id in replay metadata: {raw_next_id!r}")
        raw_order = metadata["episode_order"]
        if not isinstance(raw_order, list):
            raise ValueError(f"Invalid episode_order in replay metadata: expected list, got {type(raw_order).__name__}")
        validated_order: list[int] = []
        for raw_id in raw_order:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0:
                raise ValueError(
                    f"Invalid episode_id in replay metadata episode_order: {raw_id!r} (expected non-negative int)."
                )
            validated_order.append(raw_id)

        buffer.next_episode_id = raw_next_id
        buffer.episode_order = deque(validated_order)
        episode_dir = directory / "episodes"
        resolved_episode_dir = episode_dir.resolve()
        for episode_id in buffer.episode_order:
            episode_path = episode_dir / f"{episode_id}.npz"
            resolved_episode_path = episode_path.resolve()
            if not resolved_episode_path.is_relative_to(resolved_episode_dir):
                raise ValueError(
                    f"Replay episode path '{episode_path}' resolves outside '{resolved_episode_dir}'."
                )
            with np.load(resolved_episode_path, allow_pickle=False) as payload:
                buffer.episodes[episode_id] = Episode(
                    episode_id=episode_id,
                    obs=payload["obs"].astype(np.float32),
                    actions=payload["actions"].astype(np.int64),
                    rewards=payload["rewards"].astype(np.float32),
                    terminated=payload["terminated"].astype(np.float32),
                    truncated=payload["truncated"].astype(np.float32),
                    done=payload["done"].astype(np.float32),
                    split=str(payload["split"].item()),
                )
        return buffer

