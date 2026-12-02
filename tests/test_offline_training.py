from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from minidreamer.config import load_config
from minidreamer.data.replay_buffer import Episode, ReplayBuffer

# Ensure scripts under src/ can be imported cleanly
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_world_model_offline import check_early_stopping, run_offline_training


def _hash_directory(directory: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digests[str(path.relative_to(directory))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def _save_tiny_frozen_replay(replay_dir: Path) -> ReplayBuffer:
    replay = ReplayBuffer(capacity_episodes=16, sequence_length=6, batch_size=2, split_seed=0)
    rng = np.random.default_rng(7)
    specs = [
        ("train", True),
        ("train", False),
        ("val", True),
        ("val", False),
        ("test", True),
        ("test", False),
    ]
    for ep_id, (split, success) in enumerate(specs):
        length = 12
        obs = rng.uniform(0.0, 0.2, size=(length + 1, 64, 64, 3)).astype(np.float32)
        obs[-2:, 8:14, 8:14, 1] = 0.85
        actions = rng.integers(0, 7, size=(length,), dtype=np.int64)
        rewards = np.zeros(length, dtype=np.float32)
        terminated = np.zeros(length, dtype=np.float32)
        truncated = np.zeros(length, dtype=np.float32)
        done = np.zeros(length, dtype=np.float32)
        if success:
            actions[-1] = 2
            rewards[-1] = 0.8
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
    replay.save(replay_dir)
    return replay


def test_offline_exp1_config_matches_base_except_beta_recon():
    base = load_config("configs/fourrooms_world_model.yaml")
    exp1 = load_config("configs/experiments/offline_exp1_beta_recon_100.yaml")

    assert exp1["project"]["seed"] == base["project"]["seed"] == 0
    assert exp1["env"] == base["env"]
    assert exp1["replay"] == base["replay"]
    assert exp1["model"] == base["model"]
    assert exp1["planner"] == base["planner"]

    for key, base_val in base["training"].items():
        if key == "beta_recon":
            assert exp1["training"][key] == 100.0
        else:
            assert exp1["training"][key] == base_val

    assert exp1["training"]["free_nats"] == 1.0
    assert exp1["training"]["beta_kl"] == 1.0
    assert exp1["offline"]["max_updates"] == 10000
    assert exp1["offline"]["eval_every_updates"] == [1000, 2000, 3000, 5000, 7500, 10000]


def test_offline_exp1b_config_matches_exp1_except_beta_recon_and_schedule():
    exp1 = load_config("configs/experiments/offline_exp1_beta_recon_100.yaml")
    exp1b = load_config("configs/experiments/offline_exp1b_beta_recon_6144.yaml")

    assert exp1b["project"]["seed"] == exp1["project"]["seed"] == 0
    assert exp1b["env"] == exp1["env"]
    assert exp1b["replay"] == exp1["replay"]
    assert exp1b["model"] == exp1["model"]
    assert exp1b["planner"] == exp1["planner"]

    for key, val in exp1["training"].items():
        if key == "beta_recon":
            assert exp1b["training"][key] == 6144.0
        else:
            assert exp1b["training"][key] == val

    assert exp1b["offline"]["max_updates"] == 3000
    assert exp1b["offline"]["eval_every_updates"] == [500, 1000, 2000, 3000]


def test_offline_trainer_preserves_frozen_replay_and_writes_logs(tmp_path: Path):
    replay_dir = tmp_path / "frozen_replay"
    output_dir = tmp_path / "offline_out"
    _save_tiny_frozen_replay(replay_dir)
    before_hashes = _hash_directory(replay_dir)

    config = {
        "project": {"name": "test-offline", "seed": 0},
        "env": {"id": "MiniGrid-FourRooms-v0", "action_space": "full"},
        "replay": {"sequence_length": 6, "batch_size": 2},
        "model": {
            "embedding_dim": 32,
            "deter_dim": 32,
            "stoch_dim": 8,
            "hidden_dim": 32,
            "use_decoder": True,
            "min_std": 0.1,
        },
        "training": {
            "optimizer": "adam",
            "lr": 3e-4,
            "grad_clip_norm": 100.0,
            "beta_kl": 1.0,
            "free_nats": 1.0,
            "beta_recon": 100.0,
            "beta_reward": 1.0,
            "beta_done": 1.0,
        },
        "planner": {"discount": 0.99},
        "offline": {
            "max_updates": 4,
            "log_every_updates": 2,
            "eval_every_updates": [2, 4],
            "eval_splits": ["val", "test"],
            "early_stopping": {"enabled": False},
        },
    }

    summary = run_offline_training(
        config=config,
        replay_dir=replay_dir,
        output_dir=output_dir,
        device_override="cpu",
        action_dim=7,
    )

    assert _hash_directory(replay_dir) == before_hashes
    assert summary["updates_completed"] == 4
    assert summary["replay_summary"]["train_episodes"] == 2
    assert summary["replay_summary"]["val_episodes"] == 2
    assert summary["replay_summary"]["test_episodes"] == 2

    train_rows = [
        json.loads(line)
        for line in (output_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(train_rows) == 2
    for key in ("loss", "recon_loss", "reward_loss", "done_loss", "kl_loss", "raw_kl", "updates_per_sec"):
        assert key in train_rows[0]

    eval_rows = [
        json.loads(line)
        for line in (output_dir / "eval_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["update"] for row in eval_rows] == [2, 4]
    assert (output_dir / "checkpoint_latest.pt").exists()
    assert (output_dir / "checkpoint_best_val.pt").exists()
    assert (output_dir / "final_diagnostics_latest.json").exists()
    assert (output_dir / "final_diagnostics_best_val.json").exists()


def _fake_eval_row(update: int, val_recon: float, val_green: float) -> dict:
    return {
        "update": update,
        "splits": {
            "val": {
                "recon_mse": val_recon,
                "green_goal": {"mean_decoded_green_excess": val_green},
            }
        },
    }


def test_check_early_stopping_rules():
    cfg = {
        "enabled": True,
        "min_updates": 5000,
        "consecutive_increases": 2,
        "reference_update": 3000,
        "recon_rel_tol": 0.01,
        "green_abs_tol": 0.01,
    }

    # Before 5000 updates: never stops even if val_recon increases twice
    early_hist = [
        _fake_eval_row(1000, 0.010, 0.10),
        _fake_eval_row(2000, 0.011, 0.10),
        _fake_eval_row(3000, 0.012, 0.10),
    ]
    assert check_early_stopping(early_hist, cfg) == (False, None)

    # At 5000: val_recon flat vs 3000 AND green plateaued -> stops
    plateau_hist = [
        _fake_eval_row(1000, 0.010, 0.20),
        _fake_eval_row(2000, 0.006, 0.35),
        _fake_eval_row(3000, 0.005, 0.45),
        _fake_eval_row(5000, 0.00498, 0.455),
    ]
    stop, reason = check_early_stopping(plateau_hist, cfg)
    assert stop is True
    assert reason is not None and "plateaued" in reason

    # At 5000: val_recon flat vs 3000 BUT green still improving -> keep going
    improving_green_hist = [
        _fake_eval_row(1000, 0.010, 0.20),
        _fake_eval_row(2000, 0.006, 0.35),
        _fake_eval_row(3000, 0.005, 0.45),
        _fake_eval_row(5000, 0.00498, 0.52),
    ]
    assert check_early_stopping(improving_green_hist, cfg) == (False, None)

    # At 7500: 2 consecutive increases -> stops
    overfit_hist = [
        _fake_eval_row(1000, 0.010, 0.20),
        _fake_eval_row(2000, 0.006, 0.35),
        _fake_eval_row(3000, 0.004, 0.45),
        _fake_eval_row(5000, 0.0042, 0.50),
        _fake_eval_row(7500, 0.0045, 0.55),
    ]
    stop, reason = check_early_stopping(overfit_hist, cfg)
    assert stop is True
    assert reason is not None and "consecutive" in reason
