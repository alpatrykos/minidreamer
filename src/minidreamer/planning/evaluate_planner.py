from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from minidreamer.envs.make_env import make_env_from_config
from minidreamer.planning.cem import DiscreteCEMPlanner


@dataclass
class PlannerEpisode:
    success: bool
    total_return: float
    length: int
    terminated: bool
    truncated: bool
    planner_entropy: float
    actions: list[int]
    plan_scores: list[float]
    predicted_first_rewards: list[float]
    predicted_first_done_probs: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


def _nanmean(values: list[float]) -> float:
    if not values:
        return float("nan")
    array = np.asarray(values, dtype=np.float32)
    valid = array[~np.isnan(array)]
    if valid.size == 0:
        return float("nan")
    return float(valid.mean())


def run_planner_episode(
    env,
    world_model,
    planner: DiscreteCEMPlanner,
    rng: np.random.Generator,
    seed: int | None = None,
    random_action_fraction: float = 0.0,
) -> PlannerEpisode:
    obs, _ = env.reset(seed=seed)
    world_model.eval()
    with torch.no_grad():
        state = world_model.posterior_step(world_model.initial_state(1), None, obs, sample=False)
        total_return = 0.0
        length = 0
        terminated = False
        truncated = False
        entropies: list[float] = []
        actions: list[int] = []
        plan_scores: list[float] = []
        predicted_first_rewards: list[float] = []
        predicted_first_done_probs: list[float] = []

        while not (terminated or truncated):
            if rng.random() < random_action_fraction:
                action = int(env.action_space.sample())
            else:
                plan = planner.plan(state)
                action = plan.action
                entropies.append(plan.entropy)
                plan_scores.append(plan.score)
                if plan.predicted_rewards:
                    predicted_first_rewards.append(float(plan.predicted_rewards[0]))
                if plan.predicted_done_probs:
                    predicted_first_done_probs.append(float(plan.predicted_done_probs[0]))
            actions.append(action)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)
            length += 1
            if not (terminated or truncated):
                state = world_model.posterior_step(state, action, obs, sample=False)

    return PlannerEpisode(
        success=bool(terminated and total_return > 0.0),
        total_return=total_return,
        length=length,
        terminated=bool(terminated),
        truncated=bool(truncated),
        planner_entropy=_nanmean(entropies),
        actions=actions,
        plan_scores=plan_scores,
        predicted_first_rewards=predicted_first_rewards,
        predicted_first_done_probs=predicted_first_done_probs,
    )


def summarize_planner_results(results: list[PlannerEpisode], action_dim: int) -> dict[str, float]:
    returns = np.asarray([result.total_return for result in results], dtype=np.float32)
    lengths = np.asarray([result.length for result in results], dtype=np.float32)
    successes = np.asarray([result.success for result in results], dtype=np.float32)
    terminated = np.asarray([result.terminated for result in results], dtype=np.float32)
    truncated = np.asarray([result.truncated for result in results], dtype=np.float32)
    entropies = [result.planner_entropy for result in results]
    plan_scores = [score for result in results for score in result.plan_scores]
    predicted_first_rewards = [value for result in results for value in result.predicted_first_rewards]
    predicted_first_done_probs = [value for result in results for value in result.predicted_first_done_probs]
    actions = [action for result in results for action in result.actions]

    metrics = {
        "success_rate": float(successes.mean()),
        "mean_return": float(returns.mean()),
        "median_return": float(np.median(returns)),
        "mean_episode_length": float(lengths.mean()),
        "terminated_rate": float(terminated.mean()),
        "truncated_rate": float(truncated.mean()),
        "planner_action_entropy": _nanmean(entropies),
        "planner_score_mean": _nanmean(plan_scores),
        "planner_score_std": float(np.asarray(plan_scores, dtype=np.float32).std()) if plan_scores else float("nan"),
        "predicted_first_reward_mean": _nanmean(predicted_first_rewards),
        "predicted_first_done_prob_mean": _nanmean(predicted_first_done_probs),
    }
    action_count = len(actions)
    for action_idx in range(action_dim):
        metrics[f"action_frequency_{action_idx}"] = (
            float(sum(1 for action in actions if action == action_idx) / action_count)
            if action_count
            else 0.0
        )
    return metrics


def evaluate_planner_with_diagnostics(
    config: dict,
    world_model,
    episodes: int | None = None,
    seed: int | None = None,
    random_action_fraction: float = 0.0,
) -> tuple[dict[str, float], list[PlannerEpisode]]:
    eval_cfg = config["evaluation"]
    episodes = episodes or eval_cfg["episodes"]
    seed = config.get("project", {}).get("seed", 0) if seed is None else seed
    env = make_env_from_config(config, seed=seed)
    action_dim = env.action_space.n
    planner = DiscreteCEMPlanner.from_config(world_model, action_dim, config)
    rng = np.random.default_rng(seed)
    results = [
        run_planner_episode(
            env,
            world_model,
            planner,
            rng,
            seed=seed + episode_idx,
            random_action_fraction=random_action_fraction,
        )
        for episode_idx in range(episodes)
    ]
    env.close()
    return summarize_planner_results(results, action_dim=action_dim), results


def evaluate_planner(
    config: dict,
    world_model,
    episodes: int | None = None,
    seed: int | None = None,
    random_action_fraction: float = 0.0,
) -> dict[str, float]:
    metrics, _ = evaluate_planner_with_diagnostics(
        config,
        world_model,
        episodes=episodes,
        seed=seed,
        random_action_fraction=random_action_fraction,
    )
    return metrics
