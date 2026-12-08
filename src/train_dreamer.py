from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from minidreamer.config import ensure_run_dirs, load_config, merge_dicts, save_config
from minidreamer.data.collect_random import collect_bootstrap_dataset
from minidreamer.data.replay_buffer import ReplayBuffer
from minidreamer.envs.make_env import make_env_from_config
from minidreamer.models.actor_critic import DreamerActorCritic, extract_start_states
from minidreamer.models.world_model import WorldModel
from minidreamer.models.exploration import LatentDisagreementEnsemble
from minidreamer.serialization import (
    load_checkpoint_payload,
    load_dreamer_explorer_from_payload,
    load_dreamer_explorer_actor_critic_from_payload,
    load_world_model_checkpoint,
    save_dreamer_checkpoint,
)
from minidreamer.utils.common import get_device, seed_everything, write_json, write_jsonl


def parse_exploration_config(config: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(config.get("exploration") or {})
    for key in ("enabled", "decoupled_actor"):
        value = cfg.get(key, False)
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be bool.")
        cfg[key] = value
    cfg.setdefault("collection_mode", "handoff")
    if cfg["collection_mode"] not in ("handoff", "episode"):
        raise ValueError("collection_mode must be handoff or episode.")
    for key, default, minimum, integer in (
        ("explore_episode_prob", 0.4, 0, False),
        ("handoff_min_steps", 20, 1, True), ("handoff_max_steps", 50, 1, True),
        ("explorer_ac_update_every", 1, 1, True),
        ("warmup_updates", 500, 0, True), ("beta_intrinsic", 0.02, 0, False),
        ("lr", 0.0003, 0, False), ("grad_clip_norm", 100.0, 0, False),
    ):
        value = cfg.get(key, default)
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"{key} must be numeric.") from None
        if isinstance(value, bool) or not math.isfinite(number) or number < minimum or (integer and not number.is_integer()):
            raise ValueError(f"Invalid {key}.")
        cfg[key] = int(number) if integer else number
    if cfg["explore_episode_prob"] > 1 or cfg["handoff_max_steps"] < cfg["handoff_min_steps"]:
        raise ValueError("Invalid exploration probability or handoff bounds.")
    return cfg


COLLECTION_COUNTERS = ("task_only_episodes", "task_only_successes", "handoff_episodes",
                       "handoff_successes", "explorer_only_episodes", "explorer_only_successes",
                       "explorer_env_steps")


def _optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value) and key != "step":
                state[key] = value.to(device)


def _is_goal_visible_frame(
    obs_hwc: np.ndarray,
    excess_threshold: float = 0.25,
    min_pixels: int = 20,
) -> bool:
    if obs_hwc.ndim != 3 or obs_hwc.shape[-1] != 3:
        return False
    green_excess = obs_hwc[:, :, 1] - np.maximum(obs_hwc[:, :, 0], obs_hwc[:, :, 2])
    return int(np.sum(green_excess > excess_threshold)) >= min_pixels


def sample_positive_sequences(
    replay: ReplayBuffer,
    batch_size: int,
    rng: np.random.Generator,
    split: str | None = "train",
    positive_episode_ids: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Sample sequences containing a reward > 0 transition at a uniformly randomized window offset."""
    pos_ids = (
        positive_episode_ids
        if positive_episode_ids is not None
        else [ep_id for ep_id in replay.episode_ids(split) if bool(np.any(replay.episodes[ep_id].rewards > 0.0))]
    )
    if not pos_ids:
        raise ValueError(f"No positive-reward episodes available in split {split!r}.")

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


def sample_dreamer_batch(
    replay: ReplayBuffer,
    batch_size: int,
    rng: np.random.Generator,
    positive_sequence_fraction: float = 0.25,
    split: str = "train",
    positive_episode_ids: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Sample a training batch with randomized-offset positive oversampling once positive episodes exist."""
    if positive_sequence_fraction < 0.0 or positive_sequence_fraction > 1.0:
        raise ValueError(
            f"positive_sequence_fraction must be in [0, 1], got {positive_sequence_fraction}."
        )
    effective_split: str | None = split if replay.episode_ids(split) else None
    if effective_split is None and not replay.episode_ids(None):
        raise ValueError("Replay buffer contains no episodes.")

    if positive_sequence_fraction == 0.0:
        return replay.sample_sequences(split=effective_split, batch_size=batch_size, rng=rng)

    pos_ids = (
        positive_episode_ids
        if positive_episode_ids is not None
        else [ep_id for ep_id in replay.episode_ids(effective_split) if bool(np.any(replay.episodes[ep_id].rewards > 0.0))]
    )
    if not pos_ids:
        return replay.sample_sequences(split=effective_split, batch_size=batch_size, rng=rng)

    num_pos = max(0, min(batch_size, int(round(batch_size * positive_sequence_fraction))))
    num_uniform = batch_size - num_pos
    if num_pos == 0:
        return replay.sample_sequences(split=effective_split, batch_size=batch_size, rng=rng)
    if num_uniform == 0:
        return sample_positive_sequences(
            replay,
            batch_size=num_pos,
            rng=rng,
            split=effective_split,
            positive_episode_ids=pos_ids,
        )

    pos_batch = sample_positive_sequences(
        replay,
        batch_size=num_pos,
        rng=rng,
        split=effective_split,
        positive_episode_ids=pos_ids,
    )
    uni_batch = replay.sample_sequences(split=effective_split, batch_size=num_uniform, rng=rng)
    return {key: np.concatenate([uni_batch[key], pos_batch[key]], axis=0) for key in uni_batch}


def collect_actor_steps(
    env,
    replay: ReplayBuffer,
    world_model: WorldModel,
    actor_critic: DreamerActorCritic,
    num_steps: int,
    random_action_fraction: float,
    rng: np.random.Generator,
    *,
    exploration_config: dict[str, Any] | None = None,
    explorer_actor_critic: DreamerActorCritic | None = None,
    explorer_updates_done: int = 0,
    explorer_ac_updates_done: int = 0,
    schedule_rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    """Collect online environment transitions using the latent DiscreteActor policy."""
    cfg = parse_exploration_config({"exploration": exploration_config})
    decoupled = cfg["enabled"] and cfg["decoupled_actor"]
    active = (decoupled and explorer_actor_critic is not None
              and explorer_updates_done >= cfg["warmup_updates"] and explorer_ac_updates_done > 0)
    counters = dict.fromkeys(COLLECTION_COUNTERS, 0)
    if active and schedule_rng is None:
        raise ValueError("Active decoupled collection requires a dedicated schedule_rng.")
    if active:
        explorer_actor_critic.eval()
    collected_steps = 0
    episodes = 0
    success_episodes = 0
    returns: list[float] = []
    lengths: list[int] = []

    world_model.eval()
    actor_critic.eval()
    while collected_steps < num_steps:
        kind, handoff_step = "task_only", 0
        if active and schedule_rng.random() < cfg["explore_episode_prob"]:
            if cfg["collection_mode"] == "handoff":
                kind = "handoff"
                handoff_step = int(schedule_rng.integers(cfg["handoff_min_steps"], cfg["handoff_max_steps"] + 1))
            else:
                kind = "explorer_only"
        obs, _ = env.reset()
        observations = [obs]
        actions: list[int] = []
        rewards: list[float] = []
        terminated_flags: list[float] = []
        truncated_flags: list[float] = []
        done_flags: list[float] = []
        terminated = False
        truncated = False

        with torch.no_grad():
            state = world_model.posterior_step(world_model.initial_state(1), None, obs, sample=False)
            while not (terminated or truncated):
                use_explorer = kind == "explorer_only" or (kind == "handoff" and len(actions) < handoff_step)
                policy = explorer_actor_critic if use_explorer else actor_critic
                if random_action_fraction > 0.0 and rng.random() < random_action_fraction:
                    action = int(rng.integers(0, env.action_space.n))
                else:
                    action = int(policy.act(state, deterministic=False).item())
                # Count explorer-phase environment steps, including random-action overrides.
                counters["explorer_env_steps"] += int(use_explorer)
                obs, reward, terminated, truncated, _ = env.step(action)
                actions.append(action)
                rewards.append(float(reward))
                terminated_flags.append(float(terminated))
                truncated_flags.append(float(truncated))
                done_flags.append(float(terminated or truncated))
                observations.append(obs)
                collected_steps += 1
                if terminated or truncated:
                    break
                state = world_model.posterior_step(state, action, obs, sample=False)

        replay.add_episode(
            obs=np.asarray(observations, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.int64),
            rewards=np.asarray(rewards, dtype=np.float32),
            terminated=np.asarray(terminated_flags, dtype=np.float32),
            truncated=np.asarray(truncated_flags, dtype=np.float32),
            done=np.asarray(done_flags, dtype=np.float32),
        )
        ep_return = float(np.sum(rewards))
        counters[f"{kind}_episodes"] += 1
        counters[f"{kind}_successes"] += int(bool(terminated and ep_return > 0.0))
        episodes += 1
        success_episodes += int(bool(terminated and ep_return > 0.0))
        returns.append(ep_return)
        lengths.append(len(actions))

    return {
        **(counters if decoupled else {}),
        "env_steps": collected_steps,
        "episodes": episodes,
        "success_episodes": success_episodes,
        "success_rate": float(success_episodes / max(1, episodes)),
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "mean_episode_length": float(np.mean(lengths)) if lengths else 0.0,
    }


def evaluate_actor_critic(
    config: dict[str, Any],
    world_model: WorldModel,
    actor_critic: DreamerActorCritic,
    *,
    episodes: int | None = None,
    seed: int = 0,
    deterministic: bool = False,
    include_outcomes: bool = False,
) -> dict[str, Any]:
    """Evaluate the latent actor policy live in the environment on clean true-return episodes."""
    eval_cfg = config.get("evaluation", {})
    num_episodes = int(episodes if episodes is not None else eval_cfg.get("episodes", 20))
    env = make_env_from_config(config, seed=seed)
    action_dim = int(env.action_space.n)

    world_model.eval()
    actor_critic.eval()

    returns: list[float] = []
    lengths: list[int] = []
    successes: list[float] = []
    terminated_list: list[float] = []
    truncated_list: list[float] = []
    goal_visible_flags: list[bool] = []
    success_and_goal_visible = 0
    success_and_goal_never_visible = 0
    action_counts = np.zeros(action_dim, dtype=np.int64)
    entropies: list[float] = []
    total_episode_ms: list[float] = []
    inference_episode_ms: list[float] = []
    doorkey = "DoorKey" in (config.get("env") or {}).get("id", "")
    key_flags, door_flags, task_values = [], [], []

    with torch.no_grad():
        for episode_idx in range(num_episodes):
            obs, _ = env.reset(seed=seed + episode_idx)
            key_picked = door_opened = False
            ep_start = time.perf_counter()
            ep_infer_sec = 0.0

            goal_visible = _is_goal_visible_frame(obs)
            t0 = time.perf_counter()
            state = world_model.posterior_step(world_model.initial_state(1), None, obs, sample=False)
            ep_infer_sec += time.perf_counter() - t0

            total_return = 0.0
            length = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                t0 = time.perf_counter()
                feat = state.features()
                if doorkey:
                    task_values.append(float(actor_critic.critic(feat).mean().item()))
                dist = actor_critic.actor(feat)
                if deterministic:
                    action = int(torch.argmax(dist.probs, dim=-1).item())
                else:
                    action = int(dist.sample().item())
                entropies.append(float(dist.entropy().mean().item()))
                ep_infer_sec += time.perf_counter() - t0

                obs, reward, terminated, truncated, _ = env.step(action)
                if doorkey:
                    key_picked |= getattr(getattr(env.unwrapped, "carrying", None), "type", None) == "key"
                    door_opened |= any(getattr(obj, "type", None) == "door" and obj.is_open
                                       for obj in getattr(getattr(env.unwrapped, "grid", None), "grid", []))
                if not goal_visible and _is_goal_visible_frame(obs):
                    goal_visible = True
                action_counts[action] += 1
                total_return += float(reward)
                length += 1

                if not (terminated or truncated):
                    t0 = time.perf_counter()
                    state = world_model.posterior_step(state, action, obs, sample=False)
                    ep_infer_sec += time.perf_counter() - t0

            ep_elapsed_sec = time.perf_counter() - ep_start
            key_flags.append(key_picked)
            door_flags.append(door_opened)
            ep_success = bool(terminated and total_return > 0.0)
            returns.append(total_return)
            lengths.append(length)
            successes.append(float(ep_success))
            terminated_list.append(float(terminated))
            truncated_list.append(float(truncated))
            goal_visible_flags.append(goal_visible)
            if ep_success:
                if goal_visible:
                    success_and_goal_visible += 1
                else:
                    success_and_goal_never_visible += 1
            total_episode_ms.append(ep_elapsed_sec * 1000.0)
            inference_episode_ms.append(ep_infer_sec * 1000.0)

    env.close()

    total_actions = int(action_counts.sum())
    goal_visible_count = int(sum(goal_visible_flags))
    goal_never_visible_count = num_episodes - goal_visible_count
    returns_arr = np.asarray(returns, dtype=np.float32)
    lengths_arr = np.asarray(lengths, dtype=np.float32)
    successes_arr = np.asarray(successes, dtype=np.float32)
    total_steps = float(lengths_arr.sum())

    metrics: dict[str, Any] = {
        "episodes": num_episodes,
        "deterministic": bool(deterministic),
        "success_rate": float(successes_arr.mean()) if num_episodes > 0 else 0.0,
        "success_count": int(successes_arr.sum()),
        "mean_return": float(returns_arr.mean()) if num_episodes > 0 else 0.0,
        "median_return": float(np.median(returns_arr)) if num_episodes > 0 else 0.0,
        "mean_episode_length": float(lengths_arr.mean()) if num_episodes > 0 else 0.0,
        "terminated_rate": float(np.mean(terminated_list)) if num_episodes > 0 else 0.0,
        "truncated_rate": float(np.mean(truncated_list)) if num_episodes > 0 else 0.0,
        "goal_visible_episodes": goal_visible_count,
        "goal_visible_rate": float(goal_visible_count / max(1, num_episodes)),
        "success_given_goal_visible": (
            float(success_and_goal_visible / goal_visible_count) if goal_visible_count > 0 else None
        ),
        "goal_never_visible_episodes": goal_never_visible_count,
        "success_given_goal_never_visible": (
            float(success_and_goal_never_visible / goal_never_visible_count)
            if goal_never_visible_count > 0
            else None
        ),
        "mean_action_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "ms_per_episode": float(np.mean(total_episode_ms)) if total_episode_ms else 0.0,
        "inference_ms_per_episode": float(np.mean(inference_episode_ms)) if inference_episode_ms else 0.0,
        "ms_per_step": float(np.sum(total_episode_ms) / max(1.0, total_steps)),
        "inference_ms_per_step": float(np.sum(inference_episode_ms) / max(1.0, total_steps)),
    }
    if include_outcomes:
        metrics["outcomes"] = "".join(
            "W" if won else "S" if visible else "U"
            for won, visible in zip(successes, goal_visible_flags, strict=True)
        )
    for action_idx in range(action_dim):
        metrics[f"action_frequency_{action_idx}"] = (
            float(action_counts[action_idx] / total_actions) if total_actions > 0 else 0.0
        )
    if doorkey:
        metrics.update(key_picked_rate=float(np.mean(key_flags)),
                       door_opened_rate=float(np.mean(door_flags)),
                       task_critic_V=float(np.mean(task_values)) if task_values else 0.0)
    return metrics


def train_dreamer_updates(
    world_model: WorldModel,
    actor_critic: DreamerActorCritic,
    replay: ReplayBuffer,
    wm_optimizer: torch.optim.Optimizer | None,
    actor_optimizer: torch.optim.Optimizer | None,
    critic_optimizer: torch.optim.Optimizer | None,
    config: dict[str, Any],
    num_updates: int,
    device: torch.device,
    rng: np.random.Generator,
    *,
    train_world_model: bool = True,
    train_actor_critic: bool = True,
    start_update_index: int = 0,
    positive_episode_ids: list[int] | None = None,
    explorer: LatentDisagreementEnsemble | None = None,
    explorer_optimizer: torch.optim.Optimizer | None = None,
    explorer_updates_done: int = 0,
    explorer_actor_critic: DreamerActorCritic | None = None,
    explorer_actor_optimizer: torch.optim.Optimizer | None = None,
    explorer_critic_optimizer: torch.optim.Optimizer | None = None,
    explorer_ac_updates_done: int = 0,
    ac_updates_done: int = 0,
) -> list[dict[str, float | int]]:
    """Run world-model and/or imagined actor-critic gradient updates."""
    if num_updates <= 0:
        return []
    if train_world_model and wm_optimizer is None:
        raise ValueError("wm_optimizer is required when train_world_model=True.")
    if train_actor_critic and (actor_optimizer is None or critic_optimizer is None):
        raise ValueError("actor_optimizer and critic_optimizer are required when train_actor_critic=True.")

    exploration_cfg = parse_exploration_config(config)
    decoupled = exploration_cfg["enabled"] and exploration_cfg["decoupled_actor"]
    if decoupled and train_actor_critic and any(x is None for x in (
            explorer, explorer_actor_critic, explorer_actor_optimizer, explorer_critic_optimizer)):
        raise ValueError("Decoupled training requires explorer, both policies and their optimizers.")
    if train_world_model and explorer is not None and explorer_optimizer is None:
        raise ValueError("explorer_optimizer is required when training exploration.")
    training_cfg = config.get("training", {})
    ac_cfg = config.get("actor_critic", {})
    replay_cfg = config.get("replay", {})

    batch_size = int(replay_cfg.get("batch_size", replay.batch_size))
    pos_fraction = float(training_cfg.get("positive_sequence_fraction", 0.25))
    wm_grad_clip = float(training_cfg.get("grad_clip_norm", 100.0))
    actor_grad_clip = float(ac_cfg.get("actor_grad_clip_norm", 100.0))
    critic_grad_clip = float(ac_cfg.get("critic_grad_clip_norm", 100.0))
    imagine_batch_size = ac_cfg.get("imagine_batch_size")
    imagine_batch_size = int(imagine_batch_size) if imagine_batch_size is not None else None
    ac_updates_per_wm = max(1, int(ac_cfg.get("ac_updates_per_wm_update", 1))) if train_world_model else 1

    logs: list[dict[str, float | int]] = []
    for step_offset in range(num_updates):
        raw_batch = sample_dreamer_batch(
            replay,
            batch_size=batch_size,
            rng=rng,
            positive_sequence_fraction=pos_fraction,
            split="train",
            positive_episode_ids=positive_episode_ids,
        )
        batch = ReplayBuffer.batch_to_torch(raw_batch, device=device)

        log_row: dict[str, float | int] = {"update": int(start_update_index + step_offset + 1)}

        if train_world_model:
            world_model.train()
            outputs = world_model.observe_sequence(batch["obs"], batch["actions"], sample=True)
            wm_losses = world_model.compute_losses_from_outputs(outputs, batch, config)
            assert wm_optimizer is not None
            wm_optimizer.zero_grad(set_to_none=True)
            wm_losses["loss"].backward()
            clip_grad_norm_(world_model.parameters(), wm_grad_clip)
            wm_optimizer.step()
            log_row.update(
                {
                    "wm_loss": float(wm_losses["loss"].detach().cpu()),
                    **{"wm_" + k: float(wm_losses[k].detach().cpu()) for k in ("kl_raw", "kl_dyn", "kl_rep", "post_entropy")},
                    "reward_loss": float(wm_losses["reward_loss"].cpu()),
                    "done_loss": float(wm_losses["done_loss"].cpu()),
                    "kl_loss": float(wm_losses["kl_loss"].cpu()),
                    "recon_loss": float(wm_losses["recon_loss"].cpu()),
                }
            )
        else:
            world_model.eval()
            with torch.no_grad():
                outputs = world_model.observe_sequence(batch["obs"], batch["actions"], sample=True, decode=False)

        if train_world_model and explorer is not None:
            explorer.train()
            assert explorer_optimizer is not None and outputs.embeddings is not None
            features = torch.stack([state.features().detach() for state in outputs.states[:-1]], dim=1)
            exp_losses = explorer.compute_loss(
                features, batch["actions"], outputs.embeddings[:, 1:].detach(), batch["mask"]
            )
            explorer_optimizer.zero_grad(set_to_none=True)
            exp_losses["loss"].backward()
            clip_grad_norm_(explorer.parameters(), float(exploration_cfg.get("grad_clip_norm", 100.0)))
            explorer_optimizer.step()
            explorer_updates_done += 1
            log_row["explorer_updates_done"] = explorer_updates_done
            log_row["explorer_loss"] = float(exp_losses["loss"].detach().cpu())
            log_row["explorer_raw_disag"] = float(exp_losses["raw_disagreement"].cpu())

        if train_actor_critic:
            actor_critic.train()
            explorer_metric_totals: dict[str, float] = {}
            explorer_updates_this_row = 0
            assert actor_optimizer is not None and critic_optimizer is not None
            ac_metrics_accum: dict[str, float] = {
                "extrinsic_reward_mean": 0.0,
                "intrinsic_raw_mean": 0.0,
                "intrinsic_bonus_mean": 0.0,
                "intrinsic_nonzero_frac": 0.0,
                "actor_loss": 0.0,
                "actor_pg_loss": 0.0,
                "critic_loss": 0.0,
                "actor_entropy": 0.0,
                "imagined_reward_mean": 0.0,
                "imagined_return_mean": 0.0,
                "critic_value_mean": 0.0,
                "return_scale": 0.0,
                "alive_weight_mean": 0.0,
            }
            for _ in range(ac_updates_per_wm):
                start_states = extract_start_states(
                    outputs.states,
                    mask=batch["mask"],
                    max_states=imagine_batch_size,
                    rng=rng,
                )
                active_intrinsic_weight = (
                    float(exploration_cfg.get("beta_intrinsic", 0.02))
                    if explorer is not None and explorer_updates_done >= int(exploration_cfg.get("warmup_updates", 500))
                    else 0.0
                )
                ac_out = actor_critic.imagine_rollout(
                    world_model, start_states, explorer=None if decoupled else explorer,
                    intrinsic_weight=0.0 if decoupled else active_intrinsic_weight, extrinsic_weight=1.0
                )
                for metric, key in (
                    ("extrinsic_reward_mean", "extrinsic_rewards"),
                    ("intrinsic_raw_mean", "intrinsic_raw"),
                    ("intrinsic_bonus_mean", "intrinsic_bonus"),
                ):
                    ac_metrics_accum[metric] += float(ac_out[key].mean().cpu())
                ac_metrics_accum["intrinsic_nonzero_frac"] += float((ac_out["intrinsic_bonus"] > 0).float().mean().cpu())

                actor_optimizer.zero_grad(set_to_none=True)
                ac_out["actor_loss"].backward()
                clip_grad_norm_(actor_critic.actor.parameters(), actor_grad_clip)
                actor_optimizer.step()

                critic_optimizer.zero_grad(set_to_none=True)
                ac_out["critic_loss"].backward()
                clip_grad_norm_(actor_critic.critic.parameters(), critic_grad_clip)
                critic_optimizer.step()

                actor_critic.update_target()
                # Count completed task AC steps, not WM batches: cadence survives chunking and resume.
                ac_updates_done += 1
                if (decoupled and explorer_updates_done >= exploration_cfg["warmup_updates"]
                        and ac_updates_done % exploration_cfg["explorer_ac_update_every"] == 0):
                    explorer_actor_critic.train()
                    exp_out = explorer_actor_critic.imagine_rollout(
                        world_model, start_states.detach(), explorer=explorer,
                        intrinsic_weight=exploration_cfg["beta_intrinsic"], extrinsic_weight=0.0,
                        update_explorer_stats=True,
                    )
                    explorer_actor_optimizer.zero_grad(set_to_none=True)
                    exp_out["actor_loss"].backward()
                    clip_grad_norm_(explorer_actor_critic.actor.parameters(), actor_grad_clip)
                    explorer_actor_optimizer.step()
                    explorer_critic_optimizer.zero_grad(set_to_none=True)
                    exp_out["critic_loss"].backward()
                    clip_grad_norm_(explorer_actor_critic.critic.parameters(), critic_grad_clip)
                    explorer_critic_optimizer.step()
                    explorer_actor_critic.update_target()
                    explorer_ac_updates_done += 1
                    explorer_updates_this_row += 1
                    for metric, key in (("actor_loss", "actor_loss"), ("critic_loss", "critic_loss"),
                                        ("critic_value_mean", "critic_values"), ("actor_entropy", "entropy"),
                                        ("return_scale", "return_scale"),
                                        ("intrinsic_raw_mean", "intrinsic_raw"),
                                        ("intrinsic_bonus_mean", "intrinsic_bonus")):
                        name = "explorer_" + metric
                        explorer_metric_totals[name] = explorer_metric_totals.get(name, 0.0) + float(exp_out[key].detach().mean().cpu())
                    name = "explorer_intrinsic_nonzero_frac"
                    explorer_metric_totals[name] = explorer_metric_totals.get(name, 0.0) + float(
                        (exp_out["intrinsic_bonus"] > 0).float().mean().cpu())

                ac_metrics_accum["actor_loss"] += float(ac_out["actor_loss"].detach().cpu())
                ac_metrics_accum["actor_pg_loss"] += float(ac_out["actor_pg_loss"].cpu())
                ac_metrics_accum["critic_loss"] += float(ac_out["critic_loss"].detach().cpu())
                ac_metrics_accum["actor_entropy"] += float(ac_out["entropy"].cpu())
                ac_metrics_accum["imagined_reward_mean"] += float(ac_out["rewards"].mean().cpu())
                ac_metrics_accum["imagined_return_mean"] += float(ac_out["lambda_returns"].mean().cpu())
                ac_metrics_accum["critic_value_mean"] += float(ac_out["critic_values"].mean().cpu())
                ac_metrics_accum["return_scale"] += float(ac_out["return_scale"].cpu())
                ac_metrics_accum["alive_weight_mean"] += float(ac_out["alive_weights"].mean().cpu())

            # Explorer losses describe only actual explorer updates in this row;
            # omitted on skipped steps, rather than reporting a fictitious zero loss.
            if explorer_updates_this_row:
                log_row.update({key: value / explorer_updates_this_row
                                for key, value in explorer_metric_totals.items()})
            for key, total in ac_metrics_accum.items():
                log_row[key] = total / float(ac_updates_per_wm)

        if decoupled:
            log_row["ac_updates_done"] = ac_updates_done
            log_row["explorer_ac_updates_done"] = explorer_ac_updates_done
        for key, value in log_row.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training metric '{key}={value}' at update {log_row['update']}.")

        logs.append(log_row)

    return logs


def find_existing_dreamer_artifacts(base_dir: str | Path) -> list[Path]:
    base = Path(base_dir)
    if not base.exists():
        return []
    candidates = [
        base / "metrics" / "run_summary.json",
        base / "metrics" / "train_metrics.jsonl",
        base / "metrics" / "eval_metrics.jsonl",
        base / "checkpoints" / "dreamer_latest.pt",
        base / "replay" / "metadata.json",
    ]
    return [path for path in candidates if path.exists()]


def load_dreamer_training_state(
    checkpoint_path: str | Path,
    config: dict[str, Any],
    action_dim: int,
    device: torch.device,
    *,
    exploration_state: dict[str, Any] | None = None,
) -> tuple[
    dict[str, Any],
    WorldModel,
    DreamerActorCritic,
    torch.optim.Optimizer,
    torch.optim.Optimizer,
    torch.optim.Optimizer,
    dict[str, Any],
]:
    """Restore training; optionally populate exploration_state without changing tuple arity."""
    payload = load_checkpoint_payload(checkpoint_path, map_location=device)
    resolved_config = merge_dicts(payload["config"], config)
    world_model = WorldModel.from_config(resolved_config, action_dim=action_dim).to(device)
    world_model.load_state_dict(payload["model_state"])
    actor_critic = DreamerActorCritic.from_config(resolved_config, action_dim=action_dim).to(device)
    if "actor_critic_state" in payload:
        actor_critic.load_state_dict(payload["actor_critic_state"])

    ac_cfg = resolved_config.get("actor_critic", {})
    wm_optimizer = torch.optim.Adam(world_model.parameters(), lr=float(resolved_config["training"]["lr"]))
    actor_optimizer = torch.optim.Adam(
        actor_critic.actor.parameters(),
        lr=float(ac_cfg.get("actor_lr", 1e-4)),
    )
    critic_optimizer = torch.optim.Adam(
        actor_critic.critic.parameters(),
        lr=float(ac_cfg.get("critic_lr", 3e-4)),
    )

    if payload.get("wm_optimizer_state") is not None:
        wm_optimizer.load_state_dict(payload["wm_optimizer_state"])
        _optimizer_to_device(wm_optimizer, device)
    elif payload.get("optimizer_state") is not None:
        wm_optimizer.load_state_dict(payload["optimizer_state"])
        _optimizer_to_device(wm_optimizer, device)
    if payload.get("actor_optimizer_state") is not None:
        actor_optimizer.load_state_dict(payload["actor_optimizer_state"])
        _optimizer_to_device(actor_optimizer, device)
    if payload.get("critic_optimizer_state") is not None:
        critic_optimizer.load_state_dict(payload["critic_optimizer_state"])
        _optimizer_to_device(critic_optimizer, device)

    if exploration_state is not None:
        explorer, explorer_optimizer = _load_exploration_training_state(
            payload, resolved_config, action_dim, device
        )
        exploration_state.update(explorer=explorer, explorer_optimizer=explorer_optimizer)
        exploration_state.update(_load_explorer_ac_state(payload, resolved_config, world_model, device))

    return (
        resolved_config,
        world_model,
        actor_critic,
        wm_optimizer,
        actor_optimizer,
        critic_optimizer,
        payload.get("metadata", {}),
    )


def _load_exploration_training_state(
    payload: dict[str, Any], config: dict[str, Any], action_dim: int, device: torch.device,
) -> tuple[LatentDisagreementEnsemble | None, torch.optim.Optimizer | None]:
    explorer = load_dreamer_explorer_from_payload(payload, config, action_dim, device=device)
    if explorer is None:
        return None, None
    optimizer = torch.optim.Adam(explorer.parameters(), lr=float(config["exploration"].get("lr", 3e-4)))
    if payload.get("explorer_state") is not None and payload.get("explorer_optimizer_state") is not None:
        optimizer.load_state_dict(payload["explorer_optimizer_state"])
        _optimizer_to_device(optimizer, device)
    return explorer, optimizer


def _load_explorer_ac_state(
    payload: dict[str, Any], config: dict[str, Any], world_model: WorldModel,
    device: torch.device,
) -> dict[str, Any]:
    parse_exploration_config(config)
    ac = load_dreamer_explorer_actor_critic_from_payload({**payload, "config": config}, world_model, device=device)
    result = dict(explorer_actor_critic=ac, explorer_actor_optimizer=None,
                  explorer_critic_optimizer=None, explorer_ac_updates_done=0)
    if ac is not None:
        cfg = config.get("actor_critic", {})
        for name, module, default_lr in (("actor", ac.actor, 1e-4), ("critic", ac.critic, 3e-4)):
            opt = torch.optim.Adam(module.parameters(), lr=float(cfg.get(name + "_lr", default_lr)))
            key = "explorer_" + name + "_optimizer"
            if payload.get("explorer_actor_critic_state") is not None and payload.get(key + "_state") is not None:
                opt.load_state_dict(payload[key + "_state"])
                _optimizer_to_device(opt, device)
            result[key] = opt
        if payload.get("explorer_actor_critic_state") is not None:
            result["explorer_ac_updates_done"] = int(payload.get("metadata", {}).get("explorer_ac_updates_done", 0))
    return result


def _exploration_progress(explorer, row: dict[str, Any]) -> str:
    if explorer is None:
        return ""
    bonus = row.get("explorer_intrinsic_bonus_mean", row.get("intrinsic_bonus_mean", 0.0))
    value = (f"exp_v={float(row['explorer_critic_value_mean']):.4f} "
             if "explorer_critic_value_mean" in row else "")
    return (f"exp_loss={float(row.get('explorer_loss', 0.0)):.4f} "
            f"intr_bonus={float(bonus):.4f} {value}")


def run_offline_actor_critic_training(
    config: dict[str, Any],
    world_model_checkpoint: str | Path,
    replay_dir: str | Path,
    output_dir: str | Path,
    *,
    num_updates: int | None = None,
    eval_episodes: int | None = None,
    eval_every_updates: int | None = None,
    allow_overwrite_existing_output: bool = False,
) -> dict[str, Any]:
    """Train and evaluate DreamerActorCritic purely in imagination on a frozen world model."""
    seed = validate_seed(config.get("project", {}).get("seed", 0))
    seed_everything(seed)
    existing_artifacts = find_existing_dreamer_artifacts(output_dir)
    if existing_artifacts and not allow_overwrite_existing_output:
        preview = ", ".join(str(path) for path in existing_artifacts[:3])
        raise FileExistsError(
            f"Refusing to overwrite existing run directory '{output_dir}'. "
            f"Found existing artifacts: {preview}. "
            "Pass --allow-overwrite-existing-output to overwrite intentionally."
        )

    run_dirs = ensure_run_dirs(output_dir)
    device = get_device(config.get("training", {}).get("device"))

    env = make_env_from_config(config, seed=seed)
    action_dim = int(env.action_space.n)
    env.close()

    world_model, ckpt_config, ckpt_meta = load_world_model_checkpoint(
        world_model_checkpoint,
        action_dim=action_dim,
        map_location=device,
    )
    resolved_config = merge_dicts(ckpt_config, config)
    world_model = world_model.to(device)
    world_model.eval()
    for param in world_model.parameters():
        param.requires_grad_(False)

    replay = ReplayBuffer.load(replay_dir)
    pos_train_ids = [
        ep_id for ep_id in replay.episode_ids("train") if bool(np.any(replay.episodes[ep_id].rewards > 0.0))
    ]

    actor_critic = DreamerActorCritic.from_config(resolved_config, action_dim=action_dim).to(device)
    ac_cfg = resolved_config.get("actor_critic", {})
    actor_optimizer = torch.optim.Adam(
        actor_critic.actor.parameters(),
        lr=float(ac_cfg.get("actor_lr", 1e-4)),
    )
    critic_optimizer = torch.optim.Adam(
        actor_critic.critic.parameters(),
        lr=float(ac_cfg.get("critic_lr", 3e-4)),
    )

    save_config(resolved_config, run_dirs["base"] / "resolved_config.yaml")

    total_updates = int(num_updates if num_updates is not None else ac_cfg.get("offline_updates", 1000))
    n_eval_eps = int(
        eval_episodes
        if eval_episodes is not None
        else resolved_config.get("evaluation", {}).get("episodes", 50)
    )
    eval_interval = int(
        eval_every_updates
        if eval_every_updates is not None
        else ac_cfg.get("offline_eval_every_updates", total_updates)
    )
    eval_interval = max(1, eval_interval)

    rng = np.random.default_rng(seed)
    train_logs: list[dict[str, Any]] = []
    eval_logs: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    updates_done = 0
    while updates_done < total_updates:
        chunk = min(eval_interval, total_updates - updates_done)
        chunk_logs = train_dreamer_updates(
            world_model=world_model,
            actor_critic=actor_critic,
            replay=replay,
            wm_optimizer=None,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            config=resolved_config,
            num_updates=chunk,
            device=device,
            rng=rng,
            train_world_model=False,
            train_actor_critic=True,
            start_update_index=updates_done,
            positive_episode_ids=pos_train_ids,
        )
        train_logs.extend(chunk_logs)
        updates_done += len(chunk_logs)

        stoch_metrics = evaluate_actor_critic(
            resolved_config,
            world_model,
            actor_critic,
            episodes=n_eval_eps,
            seed=seed,
            deterministic=False,
        )
        greedy_metrics = evaluate_actor_critic(
            resolved_config,
            world_model,
            actor_critic,
            episodes=n_eval_eps,
            seed=seed,
            deterministic=True,
        )
        eval_row = {
            "update": updates_done,
            "elapsed_sec": float(time.perf_counter() - t_start),
            "stochastic": stoch_metrics,
            "greedy": greedy_metrics,
        }
        eval_logs.append(eval_row)

    wall_elapsed_sec = float(time.perf_counter() - t_start)
    save_dreamer_checkpoint(
        run_dirs["checkpoints"] / "dreamer_latest.pt",
        world_model=world_model,
        actor_critic=actor_critic,
        config=resolved_config,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        metadata={
            "mode": "offline_actor_critic",
            "updates_done": updates_done,
            "world_model_checkpoint": str(world_model_checkpoint),
            "world_model_metadata": ckpt_meta,
            "wall_elapsed_sec": wall_elapsed_sec,
        },
    )
    write_jsonl(run_dirs["metrics"] / "train_metrics.jsonl", train_logs)
    write_jsonl(run_dirs["metrics"] / "eval_metrics.jsonl", eval_logs)

    summary = {
        "mode": "offline_actor_critic",
        "device": str(device),
        "updates_done": updates_done,
        "wall_elapsed_sec": wall_elapsed_sec,
        "world_model_checkpoint": str(world_model_checkpoint),
        "replay": replay.summary(),
        "positive_train_episodes": len(pos_train_ids),
        "final_train": train_logs[-1] if train_logs else {},
        "final_eval": eval_logs[-1] if eval_logs else {},
    }
    if "seed" in config:
        summary["seed"] = seed
    write_json(run_dirs["metrics"] / "run_summary.json", summary)
    return summary


def run_online_dreamer_training(
    config: dict[str, Any],
    output_dir: str | Path,
    *,
    replay_dir: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
    eval_episodes: int | None = None,
    allow_overwrite_existing_output: bool = False,
) -> dict[str, Any]:
    """Run online MiniDreamer training (World Model + Latent Actor-Critic + Policy Collection)."""
    exploration_cfg = parse_exploration_config(config)
    seed = validate_seed(config.get("project", {}).get("seed", 0))
    seed_everything(seed)
    existing_artifacts = find_existing_dreamer_artifacts(output_dir)
    if existing_artifacts and resume_checkpoint is None and not allow_overwrite_existing_output:
        preview = ", ".join(str(path) for path in existing_artifacts[:3])
        raise FileExistsError(
            f"Refusing to overwrite existing run directory '{output_dir}'. "
            f"Found existing artifacts: {preview}. "
            "Choose a new --output-dir, resume with --resume-checkpoint, "
            "or pass --allow-overwrite-existing-output to overwrite intentionally."
        )

    run_dirs = ensure_run_dirs(output_dir)
    device = get_device(config.get("training", {}).get("device"))

    env = make_env_from_config(config, seed=seed)
    action_dim = int(env.action_space.n)
    env.close()

    if replay_dir is not None and Path(replay_dir).exists():
        replay = ReplayBuffer.load(replay_dir)
        collection_summary: dict[str, Any] = {"replay_loaded": replay.summary()}
    else:
        replay, collection_summary = collect_bootstrap_dataset(config, output_dir=run_dirs["replay"], seed=seed)

    resume_metadata: dict[str, Any] = {}
    exploration_state: dict[str, Any] = {}
    if resume_checkpoint is not None:
        (
            config,
            world_model,
            actor_critic,
            wm_optimizer,
            actor_optimizer,
            critic_optimizer,
            resume_metadata,
        ) = load_dreamer_training_state(
            exploration_state=exploration_state,
            checkpoint_path=resume_checkpoint,
            config=config,
            action_dim=action_dim,
            device=device,
        )
    else:
        world_model = WorldModel.from_config(config, action_dim=action_dim).to(device)
        actor_critic = DreamerActorCritic.from_config(config, action_dim=action_dim).to(device)
        ac_cfg = config.get("actor_critic", {})
        wm_optimizer = torch.optim.Adam(world_model.parameters(), lr=float(config["training"]["lr"]))
        actor_optimizer = torch.optim.Adam(
            actor_critic.actor.parameters(),
            lr=float(ac_cfg.get("actor_lr", 1e-4)),
        )
        critic_optimizer = torch.optim.Adam(
            actor_critic.critic.parameters(),
            lr=float(ac_cfg.get("critic_lr", 3e-4)),
        )

    if resume_checkpoint is not None:
        explorer = exploration_state["explorer"]
        explorer_optimizer = exploration_state["explorer_optimizer"]
    else:
        explorer, explorer_optimizer = _load_exploration_training_state({}, config, action_dim, device)
        exploration_state.update(_load_explorer_ac_state({}, config, world_model, device))
    exploration_cfg = parse_exploration_config(config)
    decoupled = exploration_cfg["enabled"] and exploration_cfg["decoupled_actor"]
    dual_state = {k: exploration_state[k] for k in (
        "explorer_actor_critic", "explorer_actor_optimizer", "explorer_critic_optimizer", "explorer_ac_updates_done")}
    collection_counts = {k: int(resume_metadata.get(k, 0)) for k in COLLECTION_COUNTERS}
    schedule_rng = np.random.default_rng(seed) if decoupled else None
    if decoupled and "collection_schedule_rng" in resume_metadata:
        schedule_rng.bit_generator.state = resume_metadata["collection_schedule_rng"]


    save_config(config, run_dirs["base"] / "resolved_config.yaml")

    collection_cfg = config["collection"]
    eval_cfg = config.get("evaluation", {})
    n_eval_eps = int(eval_episodes if eval_episodes is not None else eval_cfg.get("episodes", 20))
    final_eval_eps = int(
        eval_episodes if eval_episodes is not None else eval_cfg.get("final_episodes", n_eval_eps)
    )

    total_env_steps = int(
        collection_cfg.get(
            "total_env_steps",
            max(config.get("comparison", {}).get("env_steps", [replay.env_steps])),
        )
    )
    collect_steps_per_iter = max(1, int(collection_cfg.get("collect_steps_per_iteration", 500)))
    random_action_fraction = float(collection_cfg.get("random_action_fraction", 0.05))
    eval_every_env_steps = max(1, int(eval_cfg.get("eval_every_env_steps", collect_steps_per_iter)))
    save_replay_each_iter = bool(collection_cfg.get("save_replay_each_iteration", False))

    wm_updates_done = int(resume_metadata.get("wm_updates_done", 0))
    ac_updates_done = int(resume_metadata.get("ac_updates_done", 0))
    explorer_updates_done = int(resume_metadata.get("explorer_updates_done", 0)) if explorer is not None else 0

    train_logs: list[dict[str, Any]] = []
    eval_logs: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()
    joint_update_elapsed_sec = 0.0
    joint_updates_timed = 0
    best_eval_key: tuple[float, float] | None = None

    print(
        f"[dreamer] device={device} seed={seed} target_env_steps={total_env_steps} "
        f"bootstrap_env_steps={replay.env_steps} replay_episodes={len(replay)} "
        f"replay_successes={replay.success_episodes}",
        flush=True,
    )

    # Initial world-model warmup + initial actor-critic training on bootstrap replay
    if resume_checkpoint is None:
        initial_wm_warmup = int(collection_cfg.get("initial_wm_warmup_updates", 200))
        initial_joint_updates = int(collection_cfg.get("initial_joint_updates", 100))

        if initial_wm_warmup > 0:
            t_warm = time.perf_counter()
            warmup_logs = train_dreamer_updates(
                world_model=world_model,
                actor_critic=actor_critic,
                replay=replay,
                wm_optimizer=wm_optimizer,
                actor_optimizer=None,
                critic_optimizer=None,
                config=config,
                num_updates=initial_wm_warmup,
                device=device,
                rng=rng,
                train_world_model=True,
                train_actor_critic=False,
                start_update_index=wm_updates_done,
                explorer=explorer,
                explorer_optimizer=explorer_optimizer,
                explorer_updates_done=explorer_updates_done,
                ac_updates_done=ac_updates_done, **dual_state,
            )
            warm_dt = time.perf_counter() - t_warm
            for row in warmup_logs:
                row["env_steps"] = replay.env_steps
                row["phase"] = "wm_warmup"
            train_logs.extend(warmup_logs)
            if decoupled and warmup_logs:
                dual_state["explorer_ac_updates_done"] = warmup_logs[-1]["explorer_ac_updates_done"]
            wm_updates_done += len(warmup_logs)
            explorer_updates_done += len(warmup_logs) if explorer is not None else 0
            print(
                f"[dreamer] wm_warmup done: updates={len(warmup_logs)} ({len(warmup_logs) / max(1e-6, warm_dt):.2f} ups) "
                f"wm_loss={warmup_logs[-1]['wm_loss']:.4f} "
                f"{_exploration_progress(explorer, warmup_logs[-1])}"
                f"elapsed={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

        if initial_joint_updates > 0:
            t_init_joint = time.perf_counter()
            init_joint_logs = train_dreamer_updates(
                world_model=world_model,
                actor_critic=actor_critic,
                replay=replay,
                wm_optimizer=wm_optimizer,
                actor_optimizer=actor_optimizer,
                critic_optimizer=critic_optimizer,
                config=config,
                num_updates=initial_joint_updates,
                device=device,
                rng=rng,
                train_world_model=True,
                train_actor_critic=True,
                start_update_index=wm_updates_done,
                explorer=explorer,
                explorer_optimizer=explorer_optimizer,
                explorer_updates_done=explorer_updates_done,
                ac_updates_done=ac_updates_done, **dual_state,
            )
            init_joint_dt = time.perf_counter() - t_init_joint
            joint_update_elapsed_sec += init_joint_dt
            joint_updates_timed += len(init_joint_logs)
            for row in init_joint_logs:
                row["env_steps"] = replay.env_steps
                row["phase"] = "initial_joint"
            train_logs.extend(init_joint_logs)
            if decoupled and init_joint_logs:
                dual_state["explorer_ac_updates_done"] = init_joint_logs[-1]["explorer_ac_updates_done"]
            wm_updates_done += len(init_joint_logs)
            explorer_updates_done += len(init_joint_logs) if explorer is not None else 0
            ac_updates_done = init_joint_logs[-1]["ac_updates_done"] if decoupled and init_joint_logs else ac_updates_done + len(init_joint_logs)
            print(
                f"[dreamer] initial_joint done: updates={len(init_joint_logs)} "
                f"({len(init_joint_logs) / max(1e-6, init_joint_dt):.2f} ups) "
                f"wm_loss={init_joint_logs[-1]['wm_loss']:.4f} "
                f"actor_loss={init_joint_logs[-1]['actor_loss']:.4f} "
                f"critic_loss={init_joint_logs[-1]['critic_loss']:.4f} "
                f"{_exploration_progress(explorer, init_joint_logs[-1])}"
                f"elapsed={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

    def _run_eval_and_checkpoint(*, episodes: int, is_final: bool = False) -> dict[str, Any]:
        nonlocal best_eval_key
        stoch_metrics = evaluate_actor_critic(
            config,
            world_model,
            actor_critic,
            episodes=episodes,
            seed=seed,
            deterministic=False,
        )
        greedy_metrics = evaluate_actor_critic(
            config,
            world_model,
            actor_critic,
            episodes=episodes,
            seed=seed,
            deterministic=True,
        )
        joint_ups = float(joint_updates_timed / joint_update_elapsed_sec) if joint_update_elapsed_sec > 0.0 else 0.0
        eval_row = {
            "env_steps": replay.env_steps,
            "is_final": bool(is_final),
            "wm_updates_done": wm_updates_done,
            "ac_updates_done": ac_updates_done,
            "explorer_updates_done": explorer_updates_done,
            "replay_episodes": len(replay),
            "replay_success_episodes": replay.success_episodes,
            "joint_updates_per_sec": joint_ups,
            "elapsed_sec": float(time.perf_counter() - t_start),
            "stochastic": stoch_metrics,
            "greedy": greedy_metrics,
        }
        eval_logs.append(eval_row)
        ckpt_metadata = {
            **(collection_counts if decoupled else {}),
            **({"collection_schedule_rng": schedule_rng.bit_generator.state} if decoupled else {}),
            "mode": "online_dreamer",
            "env_steps": replay.env_steps,
            "is_final": bool(is_final),
            "wm_updates_done": wm_updates_done,
            "ac_updates_done": ac_updates_done,
            "explorer_updates_done": explorer_updates_done,
            "stochastic_success_rate": float(stoch_metrics["success_rate"]),
            "greedy_success_rate": float(greedy_metrics["success_rate"]),
        }
        save_dreamer_checkpoint(
            run_dirs["checkpoints"] / f"dreamer_env_steps_{replay.env_steps}.pt",
            world_model=world_model,
            actor_critic=actor_critic,
            config=config,
            wm_optimizer=wm_optimizer,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            explorer=explorer,
            explorer_optimizer=explorer_optimizer,
            metadata=ckpt_metadata, **(dual_state if decoupled else {}),
        )
        eval_score_key = (
            max(float(stoch_metrics["success_rate"]), float(greedy_metrics["success_rate"])),
            max(float(stoch_metrics["mean_return"]), float(greedy_metrics["mean_return"])),
        )
        if best_eval_key is None or eval_score_key >= best_eval_key:
            best_eval_key = eval_score_key
            save_dreamer_checkpoint(
                run_dirs["checkpoints"] / "dreamer_best.pt",
                world_model=world_model,
                actor_critic=actor_critic,
                config=config,
                wm_optimizer=wm_optimizer,
                actor_optimizer=actor_optimizer,
                critic_optimizer=critic_optimizer,
                explorer=explorer,
                explorer_optimizer=explorer_optimizer,
                metadata={**ckpt_metadata, "is_best": True}, **(dual_state if decoupled else {}),
            )
        write_jsonl(run_dirs["metrics"] / "eval_metrics.jsonl", eval_logs)

        def _fmt_rate(value: float | None) -> str:
            return "n/a" if value is None else f"{value * 100.0:.1f}%"

        tag = "FINAL_EVAL" if is_final else "EVAL"
        print(
            f"[dreamer][{tag}] env_steps={replay.env_steps}/{total_env_steps} eps={episodes} "
            f"stoch={stoch_metrics['success_count']}/{episodes} ({stoch_metrics['success_rate'] * 100.0:.1f}%, "
            f"ret={stoch_metrics['mean_return']:.3f}, gvis={_fmt_rate(stoch_metrics['success_given_goal_visible'])}) "
            f"greedy={greedy_metrics['success_count']}/{episodes} ({greedy_metrics['success_rate'] * 100.0:.1f}%, "
            f"ret={greedy_metrics['mean_return']:.3f}, gvis={_fmt_rate(greedy_metrics['success_given_goal_visible'])}) "
            f"replay_succ={replay.success_episodes}/{len(replay)} joint_ups={joint_ups:.2f} "
            f"elapsed={eval_row['elapsed_sec']:.1f}s",
            flush=True,
        )
        return eval_row

    # Initial post-bootstrap evaluation
    final_eval_done = replay.env_steps >= total_env_steps
    _run_eval_and_checkpoint(
        episodes=final_eval_eps if final_eval_done else n_eval_eps,
        is_final=final_eval_done,
    )
    next_eval_step = replay.env_steps + eval_every_env_steps

    env = make_env_from_config(config, seed=seed)
    updates_per_iter = int(collection_cfg.get("updates_per_iteration", 200))
    while replay.env_steps < total_env_steps:
        collect_steps = min(collect_steps_per_iter, total_env_steps - replay.env_steps)
        collect_stats = collect_actor_steps(
            env=env,
            replay=replay,
            world_model=world_model,
            actor_critic=actor_critic,
            num_steps=collect_steps,
            random_action_fraction=random_action_fraction,
            rng=rng,
            exploration_config=exploration_cfg,
            explorer_actor_critic=dual_state["explorer_actor_critic"],
            explorer_updates_done=explorer_updates_done,
            explorer_ac_updates_done=dual_state["explorer_ac_updates_done"],
            schedule_rng=schedule_rng,
        )
        if decoupled:
            for key in collection_counts:
                collection_counts[key] += collect_stats[key]

        t_joint = time.perf_counter()
        joint_logs = train_dreamer_updates(
            world_model=world_model,
            actor_critic=actor_critic,
            replay=replay,
            wm_optimizer=wm_optimizer,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            config=config,
            num_updates=updates_per_iter,
            device=device,
            rng=rng,
            train_world_model=True,
            train_actor_critic=True,
            start_update_index=wm_updates_done,
            explorer=explorer,
            explorer_optimizer=explorer_optimizer,
            explorer_updates_done=explorer_updates_done,
            ac_updates_done=ac_updates_done, **dual_state,
        )
        joint_dt = time.perf_counter() - t_joint
        joint_update_elapsed_sec += joint_dt
        joint_updates_timed += len(joint_logs)
        for row in joint_logs:
            row["env_steps"] = replay.env_steps
            row["phase"] = "online_joint"
            if decoupled:
                row.update(collection_counts)
            row["collect_success_rate"] = float(collect_stats["success_rate"])
        train_logs.extend(joint_logs)
        if decoupled and joint_logs:
            dual_state["explorer_ac_updates_done"] = joint_logs[-1]["explorer_ac_updates_done"]
        wm_updates_done += len(joint_logs)
        explorer_updates_done += len(joint_logs) if explorer is not None else 0
        ac_updates_done = joint_logs[-1]["ac_updates_done"] if decoupled and joint_logs else ac_updates_done + len(joint_logs)

        iter_ups = len(joint_logs) / max(1e-6, joint_dt)
        avg_ups = joint_updates_timed / max(1e-6, joint_update_elapsed_sec)
        last_log = joint_logs[-1] if joint_logs else {}
        print(
            f"[dreamer] env_steps={replay.env_steps}/{total_env_steps} "
            f"wm_upd={wm_updates_done} ac_upd={ac_updates_done} "
            f"replay_succ={replay.success_episodes}/{len(replay)} "
            f"collect_succ={collect_stats['success_episodes']}/{collect_stats['episodes']} "
            f"wm_loss={float(last_log.get('wm_loss', 0.0)):.4f} "
            f"actor_loss={float(last_log.get('actor_loss', 0.0)):.4f} "
            f"critic_loss={float(last_log.get('critic_loss', 0.0)):.4f} "
            f"{_exploration_progress(explorer, last_log)}"
            f"ups={iter_ups:.2f} (avg={avg_ups:.2f}) "
            f"elapsed={time.perf_counter() - t_start:.1f}s",
            flush=True,
        )

        if save_replay_each_iter:
            replay.save(run_dirs["replay"])

        is_final = replay.env_steps >= total_env_steps
        if replay.env_steps >= next_eval_step or is_final:
            _run_eval_and_checkpoint(
                episodes=final_eval_eps if is_final else n_eval_eps,
                is_final=is_final,
            )
            if is_final:
                final_eval_done = True
            while next_eval_step <= replay.env_steps:
                next_eval_step += eval_every_env_steps

    env.close()
    replay.save(run_dirs["replay"])

    wall_elapsed_sec = float(time.perf_counter() - t_start)
    joint_updates_per_sec = (
        float(joint_updates_timed / joint_update_elapsed_sec) if joint_update_elapsed_sec > 0.0 else 0.0
    )
    save_dreamer_checkpoint(
        run_dirs["checkpoints"] / "dreamer_latest.pt",
        world_model=world_model,
        actor_critic=actor_critic,
        config=config,
        wm_optimizer=wm_optimizer,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        explorer=explorer,
        explorer_optimizer=explorer_optimizer, **(dual_state if decoupled else {}),
        metadata={
            **(collection_counts if decoupled else {}),
            **({"collection_schedule_rng": schedule_rng.bit_generator.state} if decoupled else {}),
            "mode": "online_dreamer",
            "env_steps": replay.env_steps,
            "wm_updates_done": wm_updates_done,
            "ac_updates_done": ac_updates_done,
            "explorer_updates_done": explorer_updates_done,
            "wall_elapsed_sec": wall_elapsed_sec,
            "joint_updates_per_sec": joint_updates_per_sec,
        },
    )

    write_json(run_dirs["metrics"] / "collection_summary.json", collection_summary)
    write_jsonl(run_dirs["metrics"] / "train_metrics.jsonl", train_logs)
    write_jsonl(run_dirs["metrics"] / "eval_metrics.jsonl", eval_logs)

    summary = {
        "mode": "online_dreamer",
        "device": str(device),
        "env_steps": replay.env_steps,
        "wm_updates_done": wm_updates_done,
        "ac_updates_done": ac_updates_done,
        "explorer_updates_done": explorer_updates_done,
        "wall_elapsed_sec": wall_elapsed_sec,
        "joint_update_elapsed_sec": float(joint_update_elapsed_sec),
        "joint_updates_per_sec": joint_updates_per_sec,
        "replay": replay.summary(),
        "final_train": train_logs[-1] if train_logs else {},
        "final_eval": eval_logs[-1] if eval_logs else {},
    }
    if decoupled:
        summary.update(collection_counts)
        summary["explorer_ac_updates_done"] = dual_state["explorer_ac_updates_done"]
        for row in train_logs:
            for key, value in row.items():
                if key.startswith("explorer_") and key not in COLLECTION_COUNTERS:
                    summary[key] = value
    if "seed" in config:
        summary["seed"] = seed
    write_json(run_dirs["metrics"] / "run_summary.json", summary)
    return summary


MAX_SEED = 2**32 - 1


def validate_seed(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"Seed must be a non-negative integer <= {MAX_SEED}.")
    return seed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train MiniDreamer (World Model + Latent Actor-Critic).", allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints and metrics.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda, mps, cpu).")
    parser.add_argument("--seed", type=int, default=None, help="Override the training seed (non-negative).")
    parser.add_argument("--replay-dir", type=Path, default=None, help="Optional existing replay buffer directory.")
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Optional Dreamer checkpoint to resume online training from.",
    )
    parser.add_argument(
        "--offline-world-model-checkpoint",
        type=Path,
        default=None,
        help="If set, freeze this world model checkpoint and train only the Actor-Critic in imagination.",
    )
    parser.add_argument(
        "--offline-ac-updates",
        type=int,
        default=None,
        help="Number of offline Actor-Critic updates when --offline-world-model-checkpoint is set.",
    )
    parser.add_argument(
        "--offline-eval-every",
        type=int,
        default=None,
        help="Evaluation interval (updates) in offline Actor-Critic mode.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=None,
        help="Override number of evaluation episodes.",
    )
    parser.add_argument(
        "--allow-overwrite-existing-output",
        action="store_true",
        help="Allow overwriting an existing output directory when not resuming.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    threads = os.environ.get("MINIDREAMER_TORCH_NUM_THREADS", "")
    if threads:
        if not threads.isascii() or not threads.isdecimal() or int(threads) < 1:
            raise ValueError("MINIDREAMER_TORCH_NUM_THREADS must be a positive integer.")
        torch.set_num_threads(int(threads))
    if args.seed is not None:
        validate_seed(args.seed)
    config = load_config(args.config)
    if args.seed is not None:
        config = merge_dicts(config, {"seed": int(args.seed), "project": {"seed": int(args.seed)}})
    validate_seed(config.get("project", {}).get("seed", 0))
    if args.device is not None:
        config = merge_dicts(config, {"training": {"device": args.device}})

    if args.offline_world_model_checkpoint is not None:
        if args.replay_dir is None:
            raise ValueError("--replay-dir is required when using --offline-world-model-checkpoint.")
        summary = run_offline_actor_critic_training(
            config=config,
            world_model_checkpoint=args.offline_world_model_checkpoint,
            replay_dir=args.replay_dir,
            output_dir=args.output_dir,
            num_updates=args.offline_ac_updates,
            eval_episodes=args.eval_episodes,
            eval_every_updates=args.offline_eval_every,
            allow_overwrite_existing_output=args.allow_overwrite_existing_output,
        )
    else:
        summary = run_online_dreamer_training(
            config=config,
            output_dir=args.output_dir,
            replay_dir=args.replay_dir,
            resume_checkpoint=args.resume_checkpoint,
            eval_episodes=args.eval_episodes,
            allow_overwrite_existing_output=args.allow_overwrite_existing_output,
        )
    print(summary)


if __name__ == "__main__":
    main()
