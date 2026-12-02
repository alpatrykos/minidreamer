from __future__ import annotations

import numpy as np
import pytest
import torch

from minidreamer.data.replay_buffer import Episode, ReplayBuffer
from minidreamer.diagnostics import (
    compute_active_stoch_dims,
    compute_green_goal_excess,
    compute_stratified_done_calibration,
    compute_stratified_reward_calibration,
    evaluate_green_goal_counterfactual,
    evaluate_positive_episodes_calibration,
    evaluate_world_model_diagnostics,
)
from minidreamer.models.world_model import WorldModel


def test_compute_active_stoch_dims():
    kl = np.zeros((10, 8), dtype=np.float64)
    kl[:, 0] = 0.01
    kl[:, 2] = 0.40
    kl[:, 5] = 0.10
    kl[:, 7] = 0.85

    result = compute_active_stoch_dims(kl, threshold=0.05, top_k=5)
    assert result["active_stoch_dims"] == 3
    assert result["top5_dim_indices"][:3] == [7, 2, 5]
    assert np.allclose(result["top5_per_dim_kl"][:4], [0.85, 0.40, 0.10, 0.01])


def test_compute_green_goal_excess():
    true_frames = np.zeros((3, 3, 16, 16), dtype=np.float32)
    recon_frames = np.zeros((3, 3, 16, 16), dtype=np.float32)

    # Frame 0: 25 green pixels (>= 20) with true excess 0.8 - 0.1 = 0.7, recon excess 0.5 - 0.1 = 0.4
    true_frames[0, 0, 2:7, 2:7] = 0.1
    true_frames[0, 1, 2:7, 2:7] = 0.8
    true_frames[0, 2, 2:7, 2:7] = 0.05
    recon_frames[0, 0, 2:7, 2:7] = 0.1
    recon_frames[0, 1, 2:7, 2:7] = 0.5
    recon_frames[0, 2, 2:7, 2:7] = 0.05

    # Frame 1: only 9 green pixels (< 20) -> must be excluded
    true_frames[1, 1, 0:3, 0:3] = 0.9
    recon_frames[1, 1, 0:3, 0:3] = 0.9

    # Frame 2: no green pixels
    result = compute_green_goal_excess(true_frames, recon_frames, excess_threshold=0.25, min_pixels=20)
    assert result["goal_frame_count"] == 1
    assert result["total_frame_count"] == 3
    assert result["total_goal_pixels"] == 25
    assert result["mean_true_green_excess"] == pytest.approx(0.7, abs=1e-6)
    assert result["mean_decoded_green_excess"] == pytest.approx(0.4, abs=1e-6)
    assert result["decoded_to_true_ratio"] == pytest.approx(0.4 / 0.7, abs=1e-5)


def test_compute_stratified_reward_calibration():
    true_r = np.array([0.0, 0.0, 0.5, 1.0], dtype=np.float64)
    pred_r = np.array([0.1, 0.0, 0.3, 0.9], dtype=np.float64)

    res = compute_stratified_reward_calibration(pred_r, true_r)
    assert res["num_transitions"] == 4
    assert res["positive"]["count"] == 2
    assert res["positive"]["pred_mean"] == pytest.approx(0.6)
    assert res["positive"]["pred_median"] == pytest.approx(0.6)
    assert res["positive"]["pred_max"] == pytest.approx(0.9)
    assert res["positive"]["mse"] == pytest.approx(np.mean([0.04, 0.01]))
    assert res["zero"]["count"] == 2
    assert res["zero"]["pred_mean"] == pytest.approx(0.05)
    assert res["zero"]["pred_max"] == pytest.approx(0.1)
    assert res["zero"]["mse"] == pytest.approx(0.005)
    assert res["trivial_zero_mse"] == pytest.approx(np.mean([0.0, 0.0, 0.25, 1.0]))
    assert res["overall_mse"] == pytest.approx(np.mean([0.01, 0.0, 0.04, 0.01]))


def test_compute_stratified_done_calibration():
    # logits: +2 => p > 0.88, -2 => p < 0.12
    logits = np.array([-2.0, -2.0, 2.0, -2.0, 2.0], dtype=np.float64)
    terminated = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    truncated = np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    done = np.array([0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)

    res = compute_stratified_done_calibration(logits, terminated, truncated, done)
    assert res["terminated"]["count"] == 1
    assert res["terminated"]["recall_at_0_5"] == pytest.approx(1.0)
    assert res["truncated"]["count"] == 2
    assert res["truncated"]["recall_at_0_5"] == pytest.approx(0.5)
    assert res["done_false"]["count"] == 2
    assert res["done_false"]["recall_at_0_5"] == pytest.approx(0.0)
    assert res["done_false"]["specificity_at_0_5"] == pytest.approx(1.0)


def _make_synthetic_replay() -> ReplayBuffer:
    replay = ReplayBuffer(capacity_episodes=10, sequence_length=6, batch_size=2, split_seed=0)
    rng = np.random.default_rng(123)
    for ep_id, (split, success) in enumerate(
        [("train", True), ("val", True), ("val", False), ("test", True), ("test", False)]
    ):
        length = 12
        obs = rng.uniform(0.0, 0.2, size=(length + 1, 64, 64, 3)).astype(np.float32)
        # Put a visible 6x6 green goal tile in the last 3 frames
        obs[-3:, 10:16, 10:16, 1] = 0.85
        obs[-3:, 10:16, 10:16, 0] = 0.05
        obs[-3:, 10:16, 10:16, 2] = 0.05
        actions = rng.integers(0, 7, size=(length,), dtype=np.int64)
        rewards = np.zeros(length, dtype=np.float32)
        terminated = np.zeros(length, dtype=np.float32)
        truncated = np.zeros(length, dtype=np.float32)
        done = np.zeros(length, dtype=np.float32)
        if success:
            actions[-1] = 2
            rewards[-1] = 0.75
            terminated[-1] = 1.0
            done[-1] = 1.0
        else:
            truncated[-1] = 1.0
            done[-1] = 1.0
        replay.episodes[ep_id] = Episode(
            episode_id=ep_id,
            obs=obs,
            actions=actions,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            done=done,
            split=split,
        )
        replay.episode_order.append(ep_id)
        replay.next_episode_id = ep_id + 1
    return replay


def test_evaluate_world_model_diagnostics_end_to_end():
    torch.manual_seed(0)
    replay = _make_synthetic_replay()
    model = WorldModel(
        action_dim=7,
        embedding_dim=32,
        deter_dim=32,
        stoch_dim=8,
        hidden_dim=32,
        use_decoder=True,
    )
    config = {"training": {"free_nats": 1.0}, "planner": {"discount": 0.99}}
    report = evaluate_world_model_diagnostics(model, replay, config=config, splits=("val", "test"))

    assert set(report["splits"].keys()) == {"val", "test"}
    for split in ("val", "test"):
        s = report["splits"][split]
        assert s["recon_mse"] is not None and s["recon_mse"] >= 0.0
        assert 0 <= s["kl"]["active_stoch_dims"] <= 8
        assert len(s["kl"]["top5_per_dim_kl"]) == 5
        assert s["green_goal"]["goal_frame_count"] > 0
        assert s["green_goal"]["mean_true_green_excess"] > 0.7
        for h_key in ("h1", "h5", "h10"):
            assert s["open_loop"][h_key]["recon_mse"] is not None
            assert s["open_loop"][h_key]["persistence_mse"] is not None
        assert s["reward"]["positive"]["count"] == 1
        assert s["done"]["terminated"]["count"] == 1
        assert s["done"]["truncated"]["count"] == 1

    oracle = report["near_goal_oracle"]
    assert oracle["total"] == 2
    assert 0 <= oracle["match_count"] <= 2
    assert len(oracle["episodes"]) == 2
    for ep_info in oracle["episodes"]:
        assert ep_info["gt_action"] == 2
        assert 1 <= ep_info["gt_rank"] <= 7
        assert len(ep_info["action_rewards"]) == 7

    pos_cal = evaluate_positive_episodes_calibration(model, replay, split="train")
    assert pos_cal["num_episodes"] == 1
    assert pos_cal["reward"]["positive"]["count"] == 1
    assert pos_cal["done"]["terminated"]["count"] == 1
    assert pos_cal["near_goal_oracle"]["total"] == 1

    cf = evaluate_green_goal_counterfactual(model, replay, splits=("val", "test"))
    assert cf["total"] == 2
    assert len(cf["episodes"]) == 2
    for ep_cf in cf["episodes"]:
        assert ep_cf["pixels_painted_at_goal_t"] == 36
        assert ep_cf["total_pixels_painted_in_prefix"] >= 36
        assert "gt_pred_reward" in ep_cf["real"]
        assert "gt_pred_reward" in ep_cf["painted_gray"]
