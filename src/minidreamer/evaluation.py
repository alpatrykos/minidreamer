from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from minidreamer.data.replay_buffer import Episode, ReplayBuffer
from minidreamer.envs.make_env import make_env_from_config
from minidreamer.models.world_model import WorldModel


DREAMER_SPLITS = {"validation": (100, 299), "sealed": (1000, 1199)}


def evaluate_dreamer_checkpoint(
    checkpoint: str | Path,
    *,
    seed_start: int = 100,
    episodes: int = 200,
    mode: str = "both",
    env_id: str | None = None,
    device: str = "cpu",
    torch_seed: int = 0,
    include_outcomes: bool = False,
) -> dict[str, Any]:
    """Use the training evaluator's clean, deterministic-posterior protocol.

    Rates are fractions; no_op_rate counts pickup/drop/toggle/done actions.
    The environment's native time limit is retained (FourRooms: 100 steps).
    """
    from copy import deepcopy
    from minidreamer.models.actor_critic import DreamerActorCritic
    from minidreamer.serialization import load_checkpoint_payload
    from minidreamer.utils.common import get_device
    from minidreamer.envs.make_env import action_names_from_config
    from train_dreamer import evaluate_actor_critic

    if episodes < 1 or seed_start < 0 or seed_start + episodes > 2**31:
        raise ValueError("Invalid episode count or seed range")
    if mode not in ("greedy", "stoch", "both"):
        raise ValueError("Invalid evaluation mode")
    resolved_device = get_device(None if device == "auto" else device)
    payload = load_checkpoint_payload(checkpoint, map_location=resolved_device)
    config = deepcopy(payload["config"])
    if env_id is not None:
        config["env"]["id"] = env_id
    env = make_env_from_config(config, seed=seed_start)
    try:
        action_dim = int(env.action_space.n)
        max_steps = int(env.unwrapped.max_steps)
    finally:
        env.close()
    model = WorldModel.from_config(config, action_dim=action_dim).to(resolved_device)
    model.load_state_dict(payload["model_state"])
    actor = DreamerActorCritic.from_config(config, action_dim=action_dim).to(resolved_device)
    actor.load_state_dict(payload["actor_critic_state"])
    names = action_names_from_config(config["env"]) or ("left", "right", "forward", "pickup", "drop", "toggle", "done")
    results = {}
    for selected in (("greedy", "stoch") if mode == "both" else (mode,)):
        torch.manual_seed(torch_seed)
        raw = evaluate_actor_critic(config, model, actor, episodes=episodes,
                                    seed=seed_start, deterministic=selected == "greedy",
                                    include_outcomes=include_outcomes)
        results[selected] = {
            "win_rate": raw["success_count"] / episodes,
            "wins": raw["success_count"], "episodes": episodes,
            **{key: raw[key] for key in ("mean_return", "goal_visible_rate",
               "success_given_goal_visible", "mean_episode_length")},
            "no_op_rate": sum(raw[f"action_frequency_{i}"] for i, name in enumerate(names)
                              if name in ("pickup", "drop", "toggle", "done")),
        }
        for key in ("key_picked_rate", "door_opened_rate", "task_critic_V", "outcomes"):
            if key in raw:
                results[selected][key] = raw[key]
    return {"checkpoint": str(checkpoint), "metadata": payload.get("metadata", {}),
            "architecture": {"model": config["model"], "actor_critic": config["actor_critic"],
                             "action_dim": action_dim},
            "protocol": {"env_id": config["env"]["id"], "seed_start": seed_start,
                         "episodes": episodes, "torch_seed": torch_seed,
                         "device": str(resolved_device), "sample": False,
                         "random_action_fraction": 0.0, "max_steps": max_steps,
                         "policy": "task_actor_critic"}, "metrics": results}


def evaluate_random_policy(config: dict, episodes: int | None = None, seed: int | None = None) -> dict[str, float]:
    eval_cfg = config["evaluation"]
    episodes = episodes or eval_cfg["episodes"]
    seed = config.get("project", {}).get("seed", 0) if seed is None else seed
    env = make_env_from_config(config, seed=seed)
    rng = np.random.default_rng(seed)
    returns = []
    lengths = []
    successes = []
    for episode_idx in range(episodes):
        obs, _ = env.reset(seed=seed + episode_idx)
        total_return = 0.0
        terminated = False
        truncated = False
        length = 0
        while not (terminated or truncated):
            action = int(rng.integers(0, env.action_space.n))
            obs, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)
            length += 1
        returns.append(total_return)
        lengths.append(length)
        successes.append(float(terminated and total_return > 0.0))
    env.close()
    returns_array = np.asarray(returns, dtype=np.float32)
    lengths_array = np.asarray(lengths, dtype=np.float32)
    successes_array = np.asarray(successes, dtype=np.float32)
    return {
        "success_rate": float(successes_array.mean()),
        "mean_return": float(returns_array.mean()),
        "median_return": float(np.median(returns_array)),
        "mean_episode_length": float(lengths_array.mean()),
    }


def _episode_to_batch(episode: Episode, device: torch.device) -> dict[str, torch.Tensor]:
    batch = {
        "obs": torch.from_numpy(episode.obs[None]).permute(0, 1, 4, 2, 3).float().to(device),
        "actions": torch.from_numpy(episode.actions[None]).long().to(device),
        "rewards": torch.from_numpy(episode.rewards[None]).float().to(device),
        "terminated": torch.from_numpy(episode.terminated[None]).float().to(device),
        "truncated": torch.from_numpy(episode.truncated[None]).float().to(device),
        "done": torch.from_numpy(episode.done[None]).float().to(device),
        "mask": torch.ones((1, episode.length), dtype=torch.float32, device=device),
    }
    return batch


def _sequence_state(model: WorldModel, episode: Episode, start_idx: int) -> Any:
    state = model.posterior_step(model.initial_state(1), None, episode.obs[0], sample=False)
    for idx in range(start_idx):
        state = model.posterior_step(state, int(episode.actions[idx]), episode.obs[idx + 1], sample=False)
    return state


def _discounted_return(rewards: np.ndarray, done: np.ndarray, discount: float) -> float:
    total = 0.0
    alive = 1.0
    for step, reward in enumerate(rewards):
        total += (discount**step) * alive * float(reward)
        alive *= 1.0 - float(done[step])
    return total


def evaluate_world_model(
    config: dict,
    model: WorldModel,
    replay: ReplayBuffer,
    split: str = "val",
    max_episodes: int | None = None,
) -> dict[str, float]:
    device = model.device
    model.eval()
    metrics: dict[str, list[float]] = defaultdict(list)
    horizons = [1, 5, 10]
    discount = float(config["planner"]["discount"])
    episodes = replay.episode_ids(split)
    if max_episodes is not None:
        episodes = episodes[:max_episodes]

    with torch.no_grad():
        for episode_id in episodes:
            episode = replay.episodes[episode_id]
            batch = _episode_to_batch(episode, device)
            outputs = model.observe_sequence(batch["obs"], batch["actions"], sample=False)
            reward_mse = F.mse_loss(outputs.reward_pred, batch["rewards"], reduction="none").mean()
            done_bce = F.binary_cross_entropy_with_logits(outputs.done_logits, batch["done"], reduction="none").mean()
            if model.rssm.stoch_type == "categorical":
                kl = model.rssm.kl_categorical(
                    model.rssm.categorical_probs(outputs.post_logits),
                    model.rssm.categorical_probs(outputs.prior_logits),
                ).mean()
            else:
                kl = model.rssm.kl_divergence(
                    outputs.post_mean,
                    outputs.post_std,
                    outputs.prior_mean,
                    outputs.prior_std,
                ).mean()
            metrics["reward_mse"].append(float(reward_mse.cpu()))
            metrics["done_bce"].append(float(done_bce.cpu()))
            metrics["kl_loss"].append(float(kl.cpu()))
            if outputs.reconstructions is not None:
                recon_mse = F.mse_loss(outputs.reconstructions, batch["obs"][:, 1:], reduction="none").mean()
                metrics["reconstruction_mse"].append(float(recon_mse.cpu()))

            for horizon in horizons:
                if episode.length < horizon:
                    continue
                reward_errors = []
                done_correct = []
                imagined_returns = []
                real_returns = []
                for start_idx in range(episode.length - horizon + 1):
                    state = _sequence_state(model, episode, start_idx)
                    actions = torch.from_numpy(episode.actions[start_idx : start_idx + horizon]).long().to(device)
                    rollout = model.score_action_sequences(
                        state,
                        actions.unsqueeze(0),
                        discount=discount,
                        use_done_mask=True,
                    )
                    reward_pred = rollout["reward_pred"].squeeze(0).cpu().numpy()
                    done_prob = rollout["done_prob"].squeeze(0).cpu().numpy()
                    done_pred = (done_prob >= 0.5).astype(np.float32)
                    real_rewards = episode.rewards[start_idx : start_idx + horizon]
                    real_done = episode.done[start_idx : start_idx + horizon]
                    reward_errors.append(np.mean((reward_pred - real_rewards) ** 2))
                    done_correct.append(np.mean(done_pred == real_done))
                    imagined_returns.append(float(rollout["scores"].squeeze(0).cpu()))
                    real_returns.append(_discounted_return(real_rewards, real_done, discount))
                metrics[f"open_loop_reward_error_h{horizon}"].append(float(np.mean(reward_errors)))
                metrics[f"open_loop_done_accuracy_h{horizon}"].append(float(np.mean(done_correct)))
                if len(imagined_returns) > 1 and np.std(real_returns) > 0.0 and np.std(imagined_returns) > 0.0:
                    correlation = np.corrcoef(imagined_returns, real_returns)[0, 1]
                    metrics["imagined_return_vs_real_return_correlation"].append(float(correlation))

    return {name: float(np.mean(values)) for name, values in metrics.items() if values}

