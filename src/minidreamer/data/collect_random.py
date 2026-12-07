from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minidreamer.config import load_config
from minidreamer.data.replay_buffer import ReplayBuffer
from minidreamer.envs.make_env import action_subset, make_env_from_config
from minidreamer.utils.common import seed_everything, write_json


@dataclass
class CollectionStats:
    env_steps: int = 0
    episodes: int = 0
    success_episodes: int = 0
    terminated_episodes: int = 0
    truncated_episodes: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "env_steps": self.env_steps,
            "episodes": self.episodes,
            "success_episodes": self.success_episodes,
            "terminated_episodes": self.terminated_episodes,
            "truncated_episodes": self.truncated_episodes,
        }


def collect_episode(
    env,
    rng: np.random.Generator,
    allowed_actions: list[int] | None,
    episode_id: int,
) -> tuple[dict[str, np.ndarray], dict[str, float | bool | int]]:
    obs, _ = env.reset()
    observations = [obs]
    actions: list[int] = []
    rewards: list[float] = []
    terminated_flags: list[float] = []
    truncated_flags: list[float] = []
    done_flags: list[float] = []
    terminated = False
    truncated = False

    while not (terminated or truncated):
        if allowed_actions is None:
            action = int(env.action_space.sample())
        else:
            action = int(rng.choice(allowed_actions))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        actions.append(action)
        rewards.append(float(reward))
        terminated_flags.append(float(terminated))
        truncated_flags.append(float(truncated))
        done_flags.append(float(terminated or truncated))
        observations.append(next_obs)

    rewards_array = np.asarray(rewards, dtype=np.float32)
    terminated_array = np.asarray(terminated_flags, dtype=np.float32)
    transition = {
        "obs": np.asarray(observations, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
        "rewards": rewards_array,
        "terminated": terminated_array,
        "truncated": np.asarray(truncated_flags, dtype=np.float32),
        "done": np.asarray(done_flags, dtype=np.float32),
    }
    summary = {
        "episode_id": episode_id,
        "length": int(len(actions)),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "success": bool(terminated and np.any(rewards_array > 0.0)),
        "return": float(rewards_array.sum()),
    }
    return transition, summary


def collect_random_steps(
    env,
    replay: ReplayBuffer,
    num_steps: int,
    rng: np.random.Generator,
    restricted: bool = False,
    stop_on_successes: int | None = None,
) -> CollectionStats:
    stats = CollectionStats()
    allowed_actions = action_subset(env.action_space.n, ("left", "right", "forward")) if restricted else None
    while stats.env_steps < num_steps:
        episode_id = replay.next_episode_id
        episode, summary = collect_episode(env, rng, allowed_actions, episode_id)
        replay.add_episode(
            obs=episode["obs"],
            actions=episode["actions"],
            rewards=episode["rewards"],
            terminated=episode["terminated"],
            truncated=episode["truncated"],
            done=episode["done"],
            episode_id=episode_id,
        )
        stats.env_steps += int(summary["length"])
        stats.episodes += 1
        stats.success_episodes += int(bool(summary["success"]))
        stats.terminated_episodes += int(bool(summary["terminated"]))
        stats.truncated_episodes += int(bool(summary["truncated"]))
        if stop_on_successes is not None and replay.success_episodes >= stop_on_successes:
            break
    return stats


def collect_bootstrap_dataset(
    config: dict,
    output_dir: str | Path | None = None,
    seed: int | None = None,
) -> tuple[ReplayBuffer, dict[str, dict[str, int]]]:
    seed = config.get("project", {}).get("seed", 0) if seed is None else seed
    fallback = config["collection"].get("bootstrap_fallback_policy", "restricted_random_3_actions")
    if fallback not in ("restricted_random_3_actions", "random", "full_random", "none"):
        raise ValueError(f"Unsupported bootstrap_fallback_policy: {fallback!r}")
    seed_everything(seed)
    env = make_env_from_config(config, seed=seed)
    replay = ReplayBuffer.from_config(config)
    rng = np.random.default_rng(seed)
    collection_cfg = config["collection"]

    initial_stats = collect_random_steps(
        env=env,
        replay=replay,
        num_steps=collection_cfg["bootstrap_env_steps"],
        rng=rng,
        restricted=False,
    )
    fallback_stats = CollectionStats()
    if replay.success_episodes < collection_cfg["bootstrap_success_threshold"]:
        remaining_budget = max(
            0,
            collection_cfg["bootstrap_env_step_cap"] - replay.env_steps,
        )
        if remaining_budget > 0 and fallback != "none":
            fallback_stats = collect_random_steps(
                env=env,
                replay=replay,
                num_steps=remaining_budget,
                rng=rng,
                restricted=fallback == "restricted_random_3_actions",
                stop_on_successes=collection_cfg["bootstrap_success_threshold"],
            )

    env.close()
    if output_dir is not None:
        output_dir = Path(output_dir)
        replay.save(output_dir)
        write_json(output_dir / "collection_summary.json", {
            "full_random": initial_stats.to_dict(),
            "restricted_random_fallback": fallback_stats.to_dict(),
            "replay": replay.summary(),
        })
    return replay, {
        "full_random": initial_stats.to_dict(),
        "restricted_random_fallback": fallback_stats.to_dict(),
        "replay": replay.summary(),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect bootstrap MiniDreamer trajectories.")
    parser.add_argument("--config", type=Path, required=True, help="Path to the YAML config.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to store replay data.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    _, summary = collect_bootstrap_dataset(config, output_dir=args.output_dir, seed=args.seed)
    print(summary)


if __name__ == "__main__":
    main()
