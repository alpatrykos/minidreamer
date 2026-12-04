from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from minidreamer.config import load_config
from minidreamer.data.replay_buffer import Episode, ReplayBuffer
from minidreamer.models.rssm import RSSMState, stochastic_dim
from minidreamer.models.world_model import WorldModel
from minidreamer.serialization import load_world_model_checkpoint
from minidreamer.utils.common import get_device, write_json


def _collate_episodes(
    episodes: list[Episode],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    batch_size = len(episodes)
    lengths = [episode.length for episode in episodes]
    max_len = max(lengths)
    obs_shape = episodes[0].obs.shape[1:]  # (H, W, C)
    obs_np = np.zeros((batch_size, max_len + 1, *obs_shape), dtype=np.float32)
    actions_np = np.zeros((batch_size, max_len), dtype=np.int64)
    for idx, episode in enumerate(episodes):
        ep_len = episode.length
        obs_np[idx, : ep_len + 1] = episode.obs
        actions_np[idx, :ep_len] = episode.actions
    obs = torch.from_numpy(obs_np).permute(0, 1, 4, 2, 3).float().to(device)
    actions = torch.from_numpy(actions_np).long().to(device)
    return obs, actions, lengths


def _slice_state_batch(state: RSSMState, start: int, end: int) -> RSSMState:
    return state[start:end]



def _discounted_returns_batch(
    rewards: np.ndarray,
    done: np.ndarray,
    discount: float,
) -> np.ndarray:
    """Compute discounted returns for windows of shape [N, H]."""
    num_windows, horizon = rewards.shape
    totals = np.zeros(num_windows, dtype=np.float64)
    alive = np.ones(num_windows, dtype=np.float64)
    for step in range(horizon):
        totals += (discount**step) * alive * rewards[:, step]
        alive *= 1.0 - done[:, step]
    return totals


def _safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or y.size < 2:
        return None
    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x_std <= 0.0 or y_std <= 0.0:
        return None
    corr = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(corr):
        return None
    return corr


def compute_active_stoch_dims(
    kl_per_dim: np.ndarray,
    threshold: float = 0.05,
    top_k: int = 5,
) -> dict[str, Any]:
    """Summarize per-dimension KL statistics from an [N, stoch_dim] array."""
    if kl_per_dim.ndim != 2:
        raise ValueError(f"Expected 2D kl_per_dim [N, stoch_dim], got shape {kl_per_dim.shape}.")
    if kl_per_dim.shape[0] == 0:
        return {
            "active_stoch_dims": 0,
            "threshold": float(threshold),
            "top5_per_dim_kl": [],
            "top5_dim_indices": [],
        }
    mean_per_dim = kl_per_dim.mean(axis=0)
    active_count = int(np.sum(mean_per_dim > threshold))
    k = min(top_k, mean_per_dim.shape[0])
    top_indices = np.argsort(-mean_per_dim, kind="stable")[:k]
    return {
        "active_stoch_dims": active_count,
        "threshold": float(threshold),
        "top5_per_dim_kl": [float(mean_per_dim[idx]) for idx in top_indices],
        "top5_dim_indices": [int(idx) for idx in top_indices],
    }


def compute_green_goal_excess(
    true_frames: np.ndarray,
    recon_frames: np.ndarray,
    excess_threshold: float = 0.25,
    min_pixels: int = 20,
) -> dict[str, Any]:
    """Compute decoder vs. true green excess (G - max(R, B)) on goal pixels.

    Expects frames of shape [N, 3, H, W] normalized to [0, 1].
    """
    if true_frames.shape != recon_frames.shape:
        raise ValueError(
            f"true_frames shape {true_frames.shape} must match recon_frames shape {recon_frames.shape}."
        )
    if true_frames.ndim != 4 or true_frames.shape[1] != 3:
        raise ValueError(f"Expected frames of shape [N, 3, H, W], got {true_frames.shape}.")

    true_excess = true_frames[:, 1] - np.maximum(true_frames[:, 0], true_frames[:, 2])
    recon_excess = recon_frames[:, 1] - np.maximum(recon_frames[:, 0], recon_frames[:, 2])
    goal_mask = true_excess > excess_threshold
    pixel_counts = goal_mask.sum(axis=(1, 2))
    qualifying = pixel_counts >= min_pixels

    goal_frame_count = int(np.sum(qualifying))
    total_frame_count = int(true_frames.shape[0])
    if goal_frame_count == 0:
        return {
            "goal_frame_count": 0,
            "total_frame_count": total_frame_count,
            "total_goal_pixels": 0,
            "mean_decoded_green_excess": None,
            "mean_true_green_excess": None,
            "frame_mean_decoded_green_excess": None,
            "frame_mean_true_green_excess": None,
            "decoded_to_true_ratio": None,
            "excess_threshold": float(excess_threshold),
            "min_pixels": int(min_pixels),
        }

    q_mask = goal_mask[qualifying]
    q_true = true_excess[qualifying]
    q_recon = recon_excess[qualifying]

    total_goal_pixels = int(q_mask.sum())
    mean_decoded = float(q_recon[q_mask].mean())
    mean_true = float(q_true[q_mask].mean())

    per_frame_counts = q_mask.sum(axis=(1, 2)).astype(np.float64)
    frame_mean_decoded = float(((q_recon * q_mask).sum(axis=(1, 2)) / per_frame_counts).mean())
    frame_mean_true = float(((q_true * q_mask).sum(axis=(1, 2)) / per_frame_counts).mean())

    return {
        "goal_frame_count": goal_frame_count,
        "total_frame_count": total_frame_count,
        "total_goal_pixels": total_goal_pixels,
        "mean_decoded_green_excess": mean_decoded,
        "mean_true_green_excess": mean_true,
        "frame_mean_decoded_green_excess": frame_mean_decoded,
        "frame_mean_true_green_excess": frame_mean_true,
        "decoded_to_true_ratio": float(mean_decoded / mean_true) if mean_true > 0.0 else None,
        "excess_threshold": float(excess_threshold),
        "min_pixels": int(min_pixels),
    }


def _summarize_reward_subset(pred: np.ndarray, true: np.ndarray) -> dict[str, Any]:
    count = int(true.size)
    if count == 0:
        return {
            "count": 0,
            "true_mean": None,
            "pred_mean": None,
            "pred_median": None,
            "pred_max": None,
            "mse": None,
        }
    return {
        "count": count,
        "true_mean": float(np.mean(true)),
        "pred_mean": float(np.mean(pred)),
        "pred_median": float(np.median(pred)),
        "pred_max": float(np.max(pred)),
        "mse": float(np.mean((pred - true) ** 2)),
    }


def compute_stratified_reward_calibration(
    reward_pred: np.ndarray,
    reward_true: np.ndarray,
) -> dict[str, Any]:
    pred = np.asarray(reward_pred, dtype=np.float64).reshape(-1)
    true = np.asarray(reward_true, dtype=np.float64).reshape(-1)
    if pred.shape != true.shape:
        raise ValueError(f"reward_pred shape {pred.shape} must match reward_true shape {true.shape}.")

    pos_mask = true > 0.0
    zero_mask = true == 0.0

    overall_mse = float(np.mean((pred - true) ** 2)) if true.size > 0 else None
    trivial_zero_mse = float(np.mean(true**2)) if true.size > 0 else None
    mse_ratio = (
        float(overall_mse / trivial_zero_mse)
        if overall_mse is not None and trivial_zero_mse is not None and trivial_zero_mse > 0.0
        else None
    )

    return {
        "num_transitions": int(true.size),
        "overall_mse": overall_mse,
        "trivial_zero_mse": trivial_zero_mse,
        "mse_vs_trivial_ratio": mse_ratio,
        "positive": _summarize_reward_subset(pred[pos_mask], true[pos_mask]),
        "zero": _summarize_reward_subset(pred[zero_mask], true[zero_mask]),
    }


def _summarize_done_subset(p_done: np.ndarray, threshold: float) -> dict[str, Any]:
    count = int(p_done.size)
    if count == 0:
        return {
            "count": 0,
            "mean_p_done": None,
            "recall_at_0_5": None,
        }
    return {
        "count": count,
        "mean_p_done": float(np.mean(p_done)),
        "recall_at_0_5": float(np.mean(p_done >= threshold)),
    }


def compute_stratified_done_calibration(
    done_logits: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    done: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    logits = np.asarray(done_logits, dtype=np.float64).reshape(-1)
    term_arr = np.asarray(terminated, dtype=np.float64).reshape(-1)
    trunc_arr = np.asarray(truncated, dtype=np.float64).reshape(-1)
    done_arr = np.asarray(done, dtype=np.float64).reshape(-1)
    if not (logits.shape == term_arr.shape == trunc_arr.shape == done_arr.shape):
        raise ValueError("All done calibration arrays must have matching lengths.")

    logits_tensor = torch.from_numpy(logits)
    done_tensor = torch.from_numpy(done_arr)
    p_done = torch.sigmoid(logits_tensor).numpy()
    done_bce = (
        float(F.binary_cross_entropy_with_logits(logits_tensor, done_tensor, reduction="mean").item())
        if logits.size > 0
        else None
    )
    accuracy = (
        float(np.mean((p_done >= threshold) == (done_arr > 0.5)))
        if logits.size > 0
        else None
    )

    term_mask = term_arr > 0.5
    trunc_mask = trunc_arr > 0.5
    not_done_mask = done_arr <= 0.5

    not_done_summary = _summarize_done_subset(p_done[not_done_mask], threshold)
    not_done_summary["false_positive_rate_at_0_5"] = not_done_summary["recall_at_0_5"]
    not_done_summary["specificity_at_0_5"] = (
        float(1.0 - not_done_summary["recall_at_0_5"])
        if not_done_summary["recall_at_0_5"] is not None
        else None
    )

    return {
        "num_transitions": int(logits.size),
        "done_bce": done_bce,
        "accuracy_at_0_5": accuracy,
        "terminated": _summarize_done_subset(p_done[term_mask], threshold),
        "truncated": _summarize_done_subset(p_done[trunc_mask], threshold),
        "done_false": not_done_summary,
    }


def evaluate_split_diagnostics(
    model: WorldModel,
    replay: ReplayBuffer,
    split: str,
    config: dict[str, Any] | None = None,
    discount: float | None = None,
    free_nats: float | None = None,
    active_kl_threshold: float = 0.05,
    green_excess_threshold: float = 0.25,
    green_min_pixels: int = 20,
    open_loop_horizons: Iterable[int] = (1, 5, 10),
    max_episodes: int | None = None,
    episode_batch_size: int = 16,
    open_loop_batch_size: int = 64,
) -> dict[str, Any]:
    device = model.device
    model.eval()
    if discount is None:
        discount = float((config or {}).get("planner", {}).get("discount", 0.99))
    if free_nats is None:
        free_nats = float((config or {}).get("training", {}).get("free_nats", 1.0))
    horizons = tuple(int(h) for h in open_loop_horizons)

    episode_ids = replay.episode_ids(split)
    if max_episodes is not None:
        episode_ids = episode_ids[:max_episodes]
    if not episode_ids:
        raise ValueError(f"No episodes available for split '{split}'.")

    # Sort episodes by descending length to minimize padding in batched evaluation.
    episodes_sorted = sorted(
        (replay.episodes[ep_id] for ep_id in episode_ids),
        key=lambda ep: ep.length,
        reverse=True,
    )

    total_steps = 0
    recon_sq_err_sum = 0.0
    recon_elem_count = 0

    kl_per_dim_sum = np.zeros(model.rssm.stoch_categories if model.rssm.stoch_type == "categorical" else model.rssm.stoch_dim, dtype=np.float64)
    kl_step_sum = 0.0
    kl_clamped_sum = 0.0
    kl_below_free_nats_count = 0

    goal_frame_count = 0
    total_goal_pixels = 0
    decoded_green_pixel_sum = 0.0
    true_green_pixel_sum = 0.0
    frame_decoded_green_means: list[float] = []
    frame_true_green_means: list[float] = []

    all_reward_pred: list[np.ndarray] = []
    all_reward_true: list[np.ndarray] = []
    all_done_logits: list[np.ndarray] = []
    all_terminated: list[np.ndarray] = []
    all_truncated: list[np.ndarray] = []
    all_done: list[np.ndarray] = []

    horizon_accum: dict[int, dict[str, Any]] = {
        h: {
            "num_windows": 0,
            "recon_sq_err_sum": 0.0,
            "persist_sq_err_sum": 0.0,
            "recon_elem_count": 0,
            "reward_sq_err_sum": 0.0,
            "reward_elem_count": 0,
            "done_correct_count": 0,
            "done_elem_count": 0,
            "imagined_returns": [],
            "real_returns": [],
        }
        for h in horizons
    }

    with torch.no_grad():
        for chunk_start in range(0, len(episodes_sorted), episode_batch_size):
            chunk = episodes_sorted[chunk_start : chunk_start + episode_batch_size]
            obs, actions, lengths = _collate_episodes(chunk, device)
            outputs = model.observe_sequence(obs, actions, sample=False)

            if model.rssm.stoch_type == "categorical":
                q = model.rssm.categorical_probs(outputs.post_logits)
                p = model.rssm.categorical_probs(outputs.prior_logits)
                tiny = torch.finfo(q.dtype).tiny
                kl_dim_batch = (q * (q.clamp_min(tiny).log() - p.clamp_min(tiny).log())).sum(-1).clamp_min(0)
            else:
                kl_dim_batch = model.rssm.kl_divergence_per_dim(
                    outputs.post_mean,
                    outputs.post_std,
                    outputs.prior_mean,
                    outputs.prior_std,
                )  # [B, T_max, stoch_dim]
            kl_step_batch = kl_dim_batch.sum(dim=-1)  # [B, T_max]

            # Stack states across time: [B, T_max+1, D] for fast vectorized window indexing
            deter_all = torch.stack([state.deter for state in outputs.states], dim=1)
            stoch_all = torch.stack([state.stoch for state in outputs.states], dim=1)
            mean_all = torch.stack([state.mean if state.mean is not None else state.logits for state in outputs.states], dim=1)
            std_all = torch.stack([state.std if state.std is not None else state.logits for state in outputs.states], dim=1)

            for b_idx, (episode, steps) in enumerate(zip(chunk, lengths)):
                total_steps += steps
                kl_dim = kl_dim_batch[b_idx, :steps]
                kl_step = kl_step_batch[b_idx, :steps]
                kl_per_dim_sum += kl_dim.sum(dim=0).cpu().numpy().astype(np.float64)
                kl_step_sum += float(kl_step.sum().item())
                kl_clamped_sum += float(torch.clamp(kl_step, min=free_nats).sum().item())
                kl_below_free_nats_count += int((kl_step < free_nats).sum().item())

                if outputs.reconstructions is not None:
                    target_obs = obs[b_idx, 1 : steps + 1]
                    recon_obs = outputs.reconstructions[b_idx, :steps]
                    recon_sq_err_sum += float(F.mse_loss(recon_obs, target_obs, reduction="sum").item())
                    recon_elem_count += int(target_obs.numel())

                    if target_obs.shape[1] == 3:
                        true_excess = target_obs[:, 1] - torch.maximum(target_obs[:, 0], target_obs[:, 2])
                        recon_excess = recon_obs[:, 1] - torch.maximum(recon_obs[:, 0], recon_obs[:, 2])
                        goal_mask = true_excess > green_excess_threshold
                        px_counts = goal_mask.sum(dim=(1, 2))
                        qualifying = px_counts >= green_min_pixels
                        if bool(qualifying.any()):
                            q_mask = goal_mask[qualifying]
                            q_true = true_excess[qualifying]
                            q_recon = recon_excess[qualifying]
                            q_mask_f = q_mask.float()
                            q_counts = q_mask_f.sum(dim=(1, 2))
                            goal_frame_count += int(qualifying.sum().item())
                            total_goal_pixels += int(q_mask.sum().item())
                            decoded_green_pixel_sum += float(q_recon[q_mask].sum().item())
                            true_green_pixel_sum += float(q_true[q_mask].sum().item())
                            frame_decoded = ((q_recon * q_mask_f).sum(dim=(1, 2)) / q_counts).cpu().numpy()
                            frame_true = ((q_true * q_mask_f).sum(dim=(1, 2)) / q_counts).cpu().numpy()
                            frame_decoded_green_means.extend(frame_decoded.tolist())
                            frame_true_green_means.extend(frame_true.tolist())

                all_reward_pred.append(outputs.reward_pred[b_idx, :steps].cpu().numpy())
                all_reward_true.append(episode.rewards)
                all_done_logits.append(outputs.done_logits[b_idx, :steps].cpu().numpy())
                all_terminated.append(episode.terminated)
                all_truncated.append(episode.truncated)
                all_done.append(episode.done)

            # Batched open-loop rollouts across the entire episode chunk
            for h in horizons:
                win_deter: list[torch.Tensor] = []
                win_stoch: list[torch.Tensor] = []
                win_mean: list[torch.Tensor] = []
                win_std: list[torch.Tensor] = []
                win_actions: list[torch.Tensor] = []
                win_targets: list[torch.Tensor] = []
                win_persists: list[torch.Tensor] = []
                win_rewards_np: list[np.ndarray] = []
                win_done_np: list[np.ndarray] = []

                for b_idx, (episode, steps) in enumerate(zip(chunk, lengths)):
                    if steps < h:
                        continue
                    num_windows = steps - h + 1
                    win_deter.append(deter_all[b_idx, :num_windows])
                    win_stoch.append(stoch_all[b_idx, :num_windows])
                    win_mean.append(mean_all[b_idx, :num_windows])
                    win_std.append(std_all[b_idx, :num_windows])
                    win_actions.append(actions[b_idx, :steps].unfold(0, h, 1).contiguous())
                    if model.decoder is not None:
                        win_targets.append(obs[b_idx, h : steps + 1])
                        win_persists.append(obs[b_idx, 0:num_windows])
                    win_rewards_np.append(np.lib.stride_tricks.sliding_window_view(episode.rewards, h))
                    win_done_np.append(np.lib.stride_tricks.sliding_window_view(episode.done, h))

                if not win_actions:
                    continue

                chunk_states = RSSMState(
                    deter=torch.cat(win_deter, dim=0),
                    stoch=torch.cat(win_stoch, dim=0),
                    mean=torch.cat(win_mean, dim=0) if model.rssm.stoch_type == "gaussian" else None,
                    logits=torch.cat(win_mean, dim=0) if model.rssm.stoch_type == "categorical" else None,
                    std=torch.cat(win_std, dim=0) if model.rssm.stoch_type == "gaussian" else None,
                )
                chunk_actions = torch.cat(win_actions, dim=0)
                chunk_targets = torch.cat(win_targets, dim=0) if win_targets else None
                chunk_persists = torch.cat(win_persists, dim=0) if win_persists else None
                chunk_rewards = np.concatenate(win_rewards_np, axis=0)
                chunk_done = np.concatenate(win_done_np, axis=0)

                total_win = chunk_actions.shape[0]
                acc = horizon_accum[h]
                acc["num_windows"] += total_win
                acc["real_returns"].append(_discounted_returns_batch(chunk_rewards, chunk_done, discount))

                for win_start in range(0, total_win, open_loop_batch_size):
                    win_end = min(total_win, win_start + open_loop_batch_size)
                    mb_states = _slice_state_batch(chunk_states, win_start, win_end)
                    mb_actions = chunk_actions[win_start:win_end]
                    rollout = model.score_action_sequences(
                        mb_states,
                        mb_actions,
                        discount=discount,
                        use_done_mask=True,
                    )
                    if model.decoder is not None and chunk_targets is not None and chunk_persists is not None:
                        final_features = rollout["states"][-1].features()
                        pred_frames = model.decoder(final_features)
                        target_frames = chunk_targets[win_start:win_end]
                        persist_frames = chunk_persists[win_start:win_end]
                        acc["recon_sq_err_sum"] += float(
                            F.mse_loss(pred_frames, target_frames, reduction="sum").item()
                        )
                        acc["persist_sq_err_sum"] += float(
                            F.mse_loss(persist_frames, target_frames, reduction="sum").item()
                        )
                        acc["recon_elem_count"] += int(target_frames.numel())

                    mb_rewards_true = chunk_rewards[win_start:win_end]
                    mb_done_true = chunk_done[win_start:win_end]
                    pred_rewards = rollout["reward_pred"].cpu().numpy()
                    pred_done = (rollout["done_prob"].cpu().numpy() >= 0.5).astype(np.float32)

                    acc["reward_sq_err_sum"] += float(np.sum((pred_rewards - mb_rewards_true) ** 2))
                    acc["reward_elem_count"] += int(mb_rewards_true.size)
                    acc["done_correct_count"] += int(np.sum(pred_done == mb_done_true))
                    acc["done_elem_count"] += int(mb_done_true.size)
                    acc["imagined_returns"].append(rollout["scores"].cpu().numpy().astype(np.float64))

    mean_kl_per_dim = kl_per_dim_sum / max(1, total_steps)
    active_count = int(np.sum(mean_kl_per_dim > active_kl_threshold))
    top_k = min(5, mean_kl_per_dim.shape[0])
    top_indices = np.argsort(-mean_kl_per_dim, kind="stable")[:top_k]

    reward_pred_all = np.concatenate(all_reward_pred)
    reward_true_all = np.concatenate(all_reward_true)
    done_logits_all = np.concatenate(all_done_logits)
    terminated_all = np.concatenate(all_terminated)
    truncated_all = np.concatenate(all_truncated)
    done_all = np.concatenate(all_done)

    reward_cal = compute_stratified_reward_calibration(reward_pred_all, reward_true_all)
    done_cal = compute_stratified_done_calibration(done_logits_all, terminated_all, truncated_all, done_all)

    open_loop_summary: dict[str, dict[str, Any]] = {}
    pooled_imagined_returns: list[np.ndarray] = []
    pooled_real_returns: list[np.ndarray] = []
    for h in horizons:
        acc = horizon_accum[h]
        if acc["num_windows"] == 0:
            open_loop_summary[f"h{h}"] = {
                "num_windows": 0,
                "recon_mse": None,
                "persistence_mse": None,
                "recon_vs_persistence_ratio": None,
                "reward_mse": None,
                "done_accuracy": None,
                "imagined_return_vs_real_return_correlation": None,
            }
            continue
        recon_mse_h = (
            float(acc["recon_sq_err_sum"] / acc["recon_elem_count"])
            if acc["recon_elem_count"] > 0
            else None
        )
        persist_mse_h = (
            float(acc["persist_sq_err_sum"] / acc["recon_elem_count"])
            if acc["recon_elem_count"] > 0
            else None
        )
        ratio_h = (
            float(recon_mse_h / persist_mse_h)
            if recon_mse_h is not None and persist_mse_h is not None and persist_mse_h > 0.0
            else None
        )
        img_ret = np.concatenate(acc["imagined_returns"])
        real_ret = np.concatenate(acc["real_returns"])
        pooled_imagined_returns.append(img_ret)
        pooled_real_returns.append(real_ret)
        open_loop_summary[f"h{h}"] = {
            "num_windows": int(acc["num_windows"]),
            "recon_mse": recon_mse_h,
            "persistence_mse": persist_mse_h,
            "recon_vs_persistence_ratio": ratio_h,
            "reward_mse": float(acc["reward_sq_err_sum"] / max(1, acc["reward_elem_count"])),
            "done_accuracy": float(acc["done_correct_count"] / max(1, acc["done_elem_count"])),
            "imagined_return_vs_real_return_correlation": _safe_pearson_corr(img_ret, real_ret),
        }

    if pooled_imagined_returns:
        overall_return_corr = _safe_pearson_corr(
            np.concatenate(pooled_imagined_returns),
            np.concatenate(pooled_real_returns),
        )
    else:
        overall_return_corr = None
    reward_cal["imagined_return_vs_real_return_correlation"] = overall_return_corr

    if goal_frame_count > 0 and total_goal_pixels > 0:
        mean_dec_green = float(decoded_green_pixel_sum / total_goal_pixels)
        mean_true_green = float(true_green_pixel_sum / total_goal_pixels)
        green_goal_summary = {
            "goal_frame_count": goal_frame_count,
            "total_frame_count": total_steps,
            "total_goal_pixels": total_goal_pixels,
            "mean_decoded_green_excess": mean_dec_green,
            "mean_true_green_excess": mean_true_green,
            "frame_mean_decoded_green_excess": float(np.mean(frame_decoded_green_means)),
            "frame_mean_true_green_excess": float(np.mean(frame_true_green_means)),
            "decoded_to_true_ratio": float(mean_dec_green / mean_true_green) if mean_true_green > 0.0 else None,
            "excess_threshold": float(green_excess_threshold),
            "min_pixels": int(green_min_pixels),
        }
    else:
        green_goal_summary = {
            "goal_frame_count": 0,
            "total_frame_count": total_steps,
            "total_goal_pixels": 0,
            "mean_decoded_green_excess": None,
            "mean_true_green_excess": None,
            "frame_mean_decoded_green_excess": None,
            "frame_mean_true_green_excess": None,
            "decoded_to_true_ratio": None,
            "excess_threshold": float(green_excess_threshold),
            "min_pixels": int(green_min_pixels),
        }

    return {
        "split": split,
        "num_episodes": len(episode_ids),
        "num_transitions": total_steps,
        "recon_mse": float(recon_sq_err_sum / recon_elem_count) if recon_elem_count > 0 else None,
        "kl": {
            "raw_kl": float(kl_step_sum / max(1, total_steps)),
            "clamped_kl": float(kl_clamped_sum / max(1, total_steps)),
            "free_nats": float(free_nats),
            "frac_below_free_nats": float(kl_below_free_nats_count / max(1, total_steps)),
            "active_stoch_dims": active_count,
            "active_threshold": float(active_kl_threshold),
            "top5_per_dim_kl": [float(mean_kl_per_dim[idx]) for idx in top_indices],
            "top5_dim_indices": [int(idx) for idx in top_indices],
        },
        "green_goal": green_goal_summary,
        "open_loop": open_loop_summary,
        "reward": reward_cal,
        "done": done_cal,
    }


def evaluate_near_goal_oracle(
    model: WorldModel,
    replay: ReplayBuffer,
    splits: Iterable[str] = ("val", "test"),
) -> dict[str, Any]:
    """Exhaustive 1-step imagined-reward action ranking at k=1 before the goal."""
    device = model.device
    model.eval()
    candidate_actions = torch.arange(model.action_dim, dtype=torch.long, device=device).unsqueeze(1)  # [A, 1]

    episode_results: list[dict[str, Any]] = []
    match_count = 0

    with torch.no_grad():
        for split in splits:
            for episode in replay.iter_episodes(split):
                if not episode.success:
                    continue
                pos_indices = np.where(episode.rewards > 0.0)[0]
                if pos_indices.size == 0:
                    continue
                goal_t = int(pos_indices[0])
                gt_action = int(episode.actions[goal_t])
                true_reward = float(episode.rewards[goal_t])

                if goal_t == 0:
                    state_before_goal = model.posterior_step(
                        model.initial_state(1),
                        None,
                        episode.obs[0],
                        sample=False,
                    )
                else:
                    obs_prefix = (
                        torch.from_numpy(episode.obs[: goal_t + 1][None])
                        .permute(0, 1, 4, 2, 3)
                        .float()
                        .to(device)
                    )
                    actions_prefix = torch.from_numpy(episode.actions[:goal_t][None]).long().to(device)
                    outputs = model.observe_sequence(obs_prefix, actions_prefix, sample=False)
                    state_before_goal = outputs.states[-1]

                rollout = model.imagine_rollout(state_before_goal, candidate_actions, sample=False)
                action_rewards = rollout["reward_pred"].squeeze(1).cpu().numpy()
                action_done_probs = torch.sigmoid(rollout["done_logits"].squeeze(1)).cpu().numpy()

                best_action = int(np.argmax(action_rewards))
                gt_reward_pred = float(action_rewards[gt_action])
                gt_rank = 1 + int(np.sum(action_rewards > gt_reward_pred))
                matched = bool(best_action == gt_action and gt_rank == 1)
                if matched:
                    match_count += 1

                episode_results.append(
                    {
                        "split": split,
                        "episode_id": int(episode.episode_id),
                        "episode_length": int(episode.length),
                        "goal_step_idx": goal_t,
                        "true_reward": true_reward,
                        "gt_action": gt_action,
                        "best_action": best_action,
                        "gt_rank": gt_rank,
                        "match": matched,
                        "gt_pred_reward": gt_reward_pred,
                        "best_pred_reward": float(action_rewards[best_action]),
                        "action_rewards": [float(val) for val in action_rewards],
                        "action_done_probs": [float(val) for val in action_done_probs],
                    }
                )

    total = len(episode_results)
    return {
        "match_count": match_count,
        "total": total,
        "match_rate": float(match_count / total) if total > 0 else None,
        "mean_gt_rank": float(np.mean([item["gt_rank"] for item in episode_results])) if total > 0 else None,
        "episodes": episode_results,
    }


def evaluate_positive_episodes_calibration(
    model: WorldModel,
    replay: ReplayBuffer,
    split: str = "train",
    green_excess_threshold: float = 0.25,
    green_min_pixels: int = 20,
    episode_batch_size: int = 16,
) -> dict[str, Any]:
    """Fast calibration check on all episodes with reward > 0 in a split (for train-vs-test gap)."""
    device = model.device
    model.eval()
    pos_episodes = [
        episode
        for episode in replay.iter_episodes(split)
        if bool(np.any(episode.rewards > 0.0))
    ]
    if not pos_episodes:
        return {
            "split": split,
            "num_episodes": 0,
            "num_transitions": 0,
            "recon_mse": None,
            "green_goal": {"goal_frame_count": 0, "mean_decoded_green_excess": None, "mean_true_green_excess": None},
            "reward": compute_stratified_reward_calibration(np.empty(0), np.empty(0)),
            "done": compute_stratified_done_calibration(np.empty(0), np.empty(0), np.empty(0), np.empty(0)),
            "near_goal_oracle": {"match_count": 0, "total": 0, "match_rate": None, "mean_gt_rank": None},
        }

    episodes_sorted = sorted(pos_episodes, key=lambda ep: ep.length, reverse=True)
    total_steps = 0
    recon_sq_err_sum = 0.0
    recon_elem_count = 0
    goal_frame_count = 0
    total_goal_pixels = 0
    decoded_green_pixel_sum = 0.0
    true_green_pixel_sum = 0.0

    all_reward_pred: list[np.ndarray] = []
    all_reward_true: list[np.ndarray] = []
    all_done_logits: list[np.ndarray] = []
    all_terminated: list[np.ndarray] = []
    all_truncated: list[np.ndarray] = []
    all_done: list[np.ndarray] = []

    with torch.no_grad():
        for chunk_start in range(0, len(episodes_sorted), episode_batch_size):
            chunk = episodes_sorted[chunk_start : chunk_start + episode_batch_size]
            obs, actions, lengths = _collate_episodes(chunk, device)
            outputs = model.observe_sequence(obs, actions, sample=False)
            for b_idx, (episode, steps) in enumerate(zip(chunk, lengths)):
                total_steps += steps
                if outputs.reconstructions is not None:
                    target_obs = obs[b_idx, 1 : steps + 1]
                    recon_obs = outputs.reconstructions[b_idx, :steps]
                    recon_sq_err_sum += float(F.mse_loss(recon_obs, target_obs, reduction="sum").item())
                    recon_elem_count += int(target_obs.numel())
                    if target_obs.shape[1] == 3:
                        true_excess = target_obs[:, 1] - torch.maximum(target_obs[:, 0], target_obs[:, 2])
                        recon_excess = recon_obs[:, 1] - torch.maximum(recon_obs[:, 0], recon_obs[:, 2])
                        goal_mask = true_excess > green_excess_threshold
                        qualifying = goal_mask.sum(dim=(1, 2)) >= green_min_pixels
                        if bool(qualifying.any()):
                            q_mask = goal_mask[qualifying]
                            goal_frame_count += int(qualifying.sum().item())
                            total_goal_pixels += int(q_mask.sum().item())
                            decoded_green_pixel_sum += float(recon_excess[qualifying][q_mask].sum().item())
                            true_green_pixel_sum += float(true_excess[qualifying][q_mask].sum().item())

                all_reward_pred.append(outputs.reward_pred[b_idx, :steps].cpu().numpy())
                all_reward_true.append(episode.rewards)
                all_done_logits.append(outputs.done_logits[b_idx, :steps].cpu().numpy())
                all_terminated.append(episode.terminated)
                all_truncated.append(episode.truncated)
                all_done.append(episode.done)

    oracle = evaluate_near_goal_oracle(model, replay, splits=(split,))
    return {
        "split": split,
        "num_episodes": len(pos_episodes),
        "num_transitions": total_steps,
        "recon_mse": float(recon_sq_err_sum / recon_elem_count) if recon_elem_count > 0 else None,
        "green_goal": {
            "goal_frame_count": goal_frame_count,
            "total_goal_pixels": total_goal_pixels,
            "mean_decoded_green_excess": (
                float(decoded_green_pixel_sum / total_goal_pixels) if total_goal_pixels > 0 else None
            ),
            "mean_true_green_excess": (
                float(true_green_pixel_sum / total_goal_pixels) if total_goal_pixels > 0 else None
            ),
        },
        "reward": compute_stratified_reward_calibration(
            np.concatenate(all_reward_pred),
            np.concatenate(all_reward_true),
        ),
        "done": compute_stratified_done_calibration(
            np.concatenate(all_done_logits),
            np.concatenate(all_terminated),
            np.concatenate(all_truncated),
            np.concatenate(all_done),
        ),
        "near_goal_oracle": {
            "match_count": oracle["match_count"],
            "total": oracle["total"],
            "match_rate": oracle["match_rate"],
            "mean_gt_rank": oracle["mean_gt_rank"],
        },
    }


def _paint_green_goal_gray(obs_hwc: np.ndarray, excess_threshold: float = 0.25) -> tuple[np.ndarray, int]:
    """Return a copy of HWC observations [..., H, W, 3] with green goal pixels painted gray (G := R)."""
    painted = obs_hwc.copy()
    green_excess = painted[..., 1] - np.maximum(painted[..., 0], painted[..., 2])
    mask = green_excess > excess_threshold
    pixels_painted = int(mask.sum())
    if pixels_painted > 0:
        painted[..., 1][mask] = painted[..., 0][mask]
    return painted, pixels_painted


def evaluate_green_goal_counterfactual(
    model: WorldModel,
    replay: ReplayBuffer,
    splits: Iterable[str] = ("val", "test"),
    excess_threshold: float = 0.25,
) -> dict[str, Any]:
    """Counterfactual k=1 probe: compare real green goal vs. green goal painted gray (G := R)."""
    device = model.device
    model.eval()
    candidate_actions = torch.arange(model.action_dim, dtype=torch.long, device=device).unsqueeze(1)

    episodes_out: list[dict[str, Any]] = []
    real_matches = 0
    gray_matches = 0

    with torch.no_grad():
        for split in splits:
            for episode in replay.iter_episodes(split):
                if not episode.success:
                    continue
                pos_indices = np.where(episode.rewards > 0.0)[0]
                if pos_indices.size == 0:
                    continue
                goal_t = int(pos_indices[0])
                gt_action = int(episode.actions[goal_t])
                true_reward = float(episode.rewards[goal_t])

                real_prefix = episode.obs[: goal_t + 1]
                gray_prefix, total_pixels_painted = _paint_green_goal_gray(
                    real_prefix, excess_threshold=excess_threshold
                )
                _, pixels_at_goal_t = _paint_green_goal_gray(
                    real_prefix[goal_t : goal_t + 1], excess_threshold=excess_threshold
                )

                def _eval_prefix(obs_seq: np.ndarray) -> dict[str, Any]:
                    if goal_t == 0:
                        state = model.posterior_step(model.initial_state(1), None, obs_seq[0], sample=False)
                    else:
                        obs_t = torch.from_numpy(obs_seq[None]).permute(0, 1, 4, 2, 3).float().to(device)
                        act_t = torch.from_numpy(episode.actions[:goal_t][None]).long().to(device)
                        out = model.observe_sequence(obs_t, act_t, sample=False)
                        state = out.states[-1]
                    rollout = model.imagine_rollout(state, candidate_actions, sample=False)
                    action_rewards = rollout["reward_pred"].squeeze(1).cpu().numpy()
                    action_done_probs = torch.sigmoid(rollout["done_logits"].squeeze(1)).cpu().numpy()
                    best_action = int(np.argmax(action_rewards))
                    gt_rew = float(action_rewards[gt_action])
                    gt_done = float(action_done_probs[gt_action])
                    gt_rank = 1 + int(np.sum(action_rewards > gt_rew))
                    matched = bool(best_action == gt_action and gt_rank == 1)
                    return {
                        "best_action": best_action,
                        "gt_pred_reward": gt_rew,
                        "gt_done_prob": gt_done,
                        "gt_rank": gt_rank,
                        "match": matched,
                        "best_pred_reward": float(action_rewards[best_action]),
                        "action_rewards": [float(v) for v in action_rewards],
                        "action_done_probs": [float(v) for v in action_done_probs],
                    }

                real_res = _eval_prefix(real_prefix)
                gray_res = _eval_prefix(gray_prefix)
                if real_res["match"]:
                    real_matches += 1
                if gray_res["match"]:
                    gray_matches += 1

                episodes_out.append(
                    {
                        "split": split,
                        "episode_id": int(episode.episode_id),
                        "episode_length": int(episode.length),
                        "goal_step_idx": goal_t,
                        "true_reward": true_reward,
                        "gt_action": gt_action,
                        "pixels_painted_at_goal_t": pixels_at_goal_t,
                        "total_pixels_painted_in_prefix": total_pixels_painted,
                        "real": real_res,
                        "painted_gray": gray_res,
                        "delta_gt_pred_reward": float(real_res["gt_pred_reward"] - gray_res["gt_pred_reward"]),
                        "delta_gt_done_prob": float(real_res["gt_done_prob"] - gray_res["gt_done_prob"]),
                    }
                )

    total = len(episodes_out)
    return {
        "total": total,
        "excess_threshold": float(excess_threshold),
        "real_match_count": real_matches,
        "gray_match_count": gray_matches,
        "real_mean_gt_reward": (
            float(np.mean([e["real"]["gt_pred_reward"] for e in episodes_out])) if total > 0 else None
        ),
        "gray_mean_gt_reward": (
            float(np.mean([e["painted_gray"]["gt_pred_reward"] for e in episodes_out])) if total > 0 else None
        ),
        "mean_reward_drop": (
            float(np.mean([e["delta_gt_pred_reward"] for e in episodes_out])) if total > 0 else None
        ),
        "real_mean_gt_done_prob": (
            float(np.mean([e["real"]["gt_done_prob"] for e in episodes_out])) if total > 0 else None
        ),
        "gray_mean_gt_done_prob": (
            float(np.mean([e["painted_gray"]["gt_done_prob"] for e in episodes_out])) if total > 0 else None
        ),
        "mean_done_prob_drop": (
            float(np.mean([e["delta_gt_done_prob"] for e in episodes_out])) if total > 0 else None
        ),
        "real_mean_gt_rank": (
            float(np.mean([e["real"]["gt_rank"] for e in episodes_out])) if total > 0 else None
        ),
        "gray_mean_gt_rank": (
            float(np.mean([e["painted_gray"]["gt_rank"] for e in episodes_out])) if total > 0 else None
        ),
        "episodes": episodes_out,
    }


def evaluate_world_model_diagnostics(
    model: WorldModel,
    replay: ReplayBuffer,
    config: dict[str, Any] | None = None,
    splits: Iterable[str] = ("val", "test"),
    open_loop_horizons: Iterable[int] = (1, 5, 10),
    max_episodes: int | None = None,
) -> dict[str, Any]:
    split_list = tuple(splits)
    split_results = {
        split: evaluate_split_diagnostics(
            model=model,
            replay=replay,
            split=split,
            config=config,
            open_loop_horizons=open_loop_horizons,
            max_episodes=max_episodes,
        )
        for split in split_list
    }
    oracle = evaluate_near_goal_oracle(model=model, replay=replay, splits=split_list)
    return {
        "splits": split_results,
        "near_goal_oracle": oracle,
    }


def infer_action_dim_from_checkpoint(checkpoint_path: str | Path) -> int:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_state = payload["model_state"]
    stoch_dim = stochastic_dim(payload["config"]["model"])
    input_weight = model_state["rssm.input_net.0.weight"]
    return int(input_weight.shape[1] - stoch_dim)


def evaluate_checkpoint_diagnostics(
    checkpoint_path: str | Path,
    replay_dir: str | Path,
    config: dict[str, Any] | None = None,
    splits: Iterable[str] = ("val", "test"),
    device: str | torch.device | None = None,
    action_dim: int | None = None,
    open_loop_horizons: Iterable[int] = (1, 5, 10),
    replay: ReplayBuffer | None = None,
) -> dict[str, Any]:
    resolved_device = device if isinstance(device, torch.device) else get_device(device)
    resolved_action_dim = action_dim if action_dim is not None else infer_action_dim_from_checkpoint(checkpoint_path)
    model, ckpt_config, metadata = load_world_model_checkpoint(
        checkpoint_path,
        action_dim=resolved_action_dim,
        map_location=resolved_device,
    )
    model.to(resolved_device)
    eval_config = config if config is not None else ckpt_config
    loaded_replay = replay if replay is not None else ReplayBuffer.load(replay_dir)
    diagnostics = evaluate_world_model_diagnostics(
        model=model,
        replay=loaded_replay,
        config=eval_config,
        splits=splits,
        open_loop_horizons=open_loop_horizons,
    )
    return {
        "checkpoint": str(checkpoint_path),
        "replay_dir": str(replay_dir),
        "device": str(resolved_device),
        "metadata": metadata,
        "replay_summary": loaded_replay.summary(),
        **diagnostics,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run comprehensive world-model diagnostics on a checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = load_config(args.config) if args.config is not None else None
    report = evaluate_checkpoint_diagnostics(
        checkpoint_path=args.checkpoint,
        replay_dir=args.replay_dir,
        config=config,
        splits=args.splits,
        device=args.device,
    )
    if args.output_json is not None:
        write_json(args.output_json, report)
    import json

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
