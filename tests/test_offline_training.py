from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from minidreamer.config import load_config
from minidreamer.data.replay_buffer import Episode, ReplayBuffer
from minidreamer.models.world_model import WorldModel

# Ensure scripts under src/ can be imported cleanly
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_world_model_offline import (
    build_arg_parser,
    check_early_stopping,
    run_offline_training,
    sample_offline_batch,
    sample_positive_sequences,
)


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


def test_offline_exp2_config_matches_exp1_except_exp2_overrides():
    exp1 = load_config("configs/experiments/offline_exp1_beta_recon_100.yaml")
    exp2 = load_config("configs/experiments/offline_exp2_chroma_pos_term.yaml")

    assert exp2["project"]["seed"] == exp1["project"]["seed"] == 0
    assert exp2["env"] == exp1["env"]
    assert exp2["replay"] == exp1["replay"]
    assert exp2["model"] == exp1["model"]
    assert exp2["planner"] == exp1["planner"]

    assert exp2["training"]["beta_recon"] == 100.0
    assert exp2["training"]["recon_chroma_weight"] == 50.0
    assert exp2["training"]["beta_reward"] == 50.0
    assert exp2["training"]["reward_pos_weight"] == 10.0
    assert exp2["training"]["done_target"] == "terminated"
    assert exp2["training"]["done_pos_weight"] == 20.0
    assert exp2["training"]["free_nats"] == 1.0
    assert exp2["training"]["beta_kl"] == 1.0
    assert exp2["training"]["lr"] == exp1["training"]["lr"]
    assert exp2["offline"]["positive_sequence_fraction"] == 0.25
    assert exp2["offline"]["max_updates"] == 3000
    assert exp2["offline"]["eval_every_updates"] == [500, 1000, 1500, 2000, 3000]
    assert exp2["offline"]["save_eval_checkpoints"] is True
    assert exp2["offline"]["log_train_positive_calibration"] is True


def test_offline_exp3_config_matches_exp2_except_exp3_overrides():
    exp2 = load_config("configs/experiments/offline_exp2_chroma_pos_term.yaml")
    exp3 = load_config("configs/experiments/offline_exp3_unbiased_7500.yaml")

    assert exp3["project"]["seed"] == exp2["project"]["seed"] == 0
    assert exp3["env"] == exp2["env"]
    assert exp3["replay"] == exp2["replay"]
    assert exp3["model"] == exp2["model"]
    assert exp3["planner"] == exp2["planner"]

    for key, val in exp2["training"].items():
        if key == "reward_pos_weight":
            assert exp3["training"][key] == 1.0
        else:
            assert exp3["training"][key] == val

    assert exp3["training"]["beta_recon"] == 100.0
    assert exp3["training"]["recon_chroma_weight"] == 50.0
    assert exp3["training"]["beta_reward"] == 50.0
    assert exp3["training"]["done_target"] == "terminated"
    assert exp3["training"]["done_pos_weight"] == 20.0
    assert exp3["offline"]["positive_sequence_fraction"] == 0.25
    assert exp3["offline"]["max_updates"] == 7500
    assert exp3["offline"]["eval_every_updates"] == [1500, 3000, 5000, 7500]
    assert exp3["offline"]["save_eval_checkpoints"] is True
    assert exp3["offline"]["log_train_positive_calibration"] is True
    assert exp3["offline"]["early_stopping"]["enabled"] is False


def test_chroma_weighted_recon_loss_behavior():
    torch.manual_seed(0)
    model = WorldModel(action_dim=7, embedding_dim=16, deter_dim=16, stoch_dim=4, hidden_dim=16, use_decoder=True)

    # Grayscale observations: chroma == 0 everywhere, so recon_chroma_weight=50 must equal weight=0
    gray_val = torch.full((2, 5, 1, 64, 64), 0.3)
    gray_obs = gray_val.repeat(1, 1, 3, 1, 1)
    actions = torch.zeros((2, 4), dtype=torch.long)
    base_batch = {
        "obs": gray_obs,
        "actions": actions,
        "rewards": torch.zeros((2, 4)),
        "terminated": torch.zeros((2, 4)),
        "done": torch.zeros((2, 4)),
        "mask": torch.ones((2, 4)),
    }
    cfg_zero = {"training": {"beta_recon": 100.0, "recon_chroma_weight": 0.0, "beta_kl": 1.0, "free_nats": 1.0}}
    cfg_chroma = {"training": {"beta_recon": 100.0, "recon_chroma_weight": 50.0, "beta_kl": 1.0, "free_nats": 1.0}}

    torch.manual_seed(42)
    l_gray_0 = model.compute_losses(base_batch, cfg_zero)["recon_loss"]
    torch.manual_seed(42)
    l_gray_50 = model.compute_losses(base_batch, cfg_chroma)["recon_loss"]
    assert float(l_gray_0) == pytest.approx(float(l_gray_50), rel=1e-6, abs=1e-7)

    # Add a saturated green patch: chroma > 0 so weighted recon_loss must strictly exceed unweighted recon_loss
    colored_obs = gray_obs.clone()
    colored_obs[:, :, 1, 10:20, 10:20] = 0.95
    colored_batch = {**base_batch, "obs": colored_obs}
    torch.manual_seed(42)
    l_col_0 = model.compute_losses(colored_batch, cfg_zero)["recon_loss"]
    torch.manual_seed(42)
    l_col_50 = model.compute_losses(colored_batch, cfg_chroma)["recon_loss"]
    assert float(l_col_50) > float(l_col_0) * 1.5


def test_done_target_terminated_and_class_weights():
    torch.manual_seed(0)
    model = WorldModel(action_dim=7, embedding_dim=16, deter_dim=16, stoch_dim=4, hidden_dim=16, use_decoder=False)
    obs = torch.zeros((2, 5, 3, 64, 64))
    actions = torch.zeros((2, 4), dtype=torch.long)
    rewards = torch.zeros((2, 4))
    rewards[0, 3] = 0.8
    terminated = torch.zeros((2, 4))
    terminated[0, 3] = 1.0
    truncated = torch.zeros((2, 4))
    truncated[1, 3] = 1.0

    batch_with_trunc = {
        "obs": obs,
        "actions": actions,
        "rewards": rewards,
        "terminated": terminated,
        "truncated": truncated,
        "done": torch.maximum(terminated, truncated),
        "mask": torch.ones((2, 4)),
    }
    batch_no_trunc = {
        **batch_with_trunc,
        "truncated": torch.zeros((2, 4)),
        "done": terminated.clone(),
    }

    cfg_term = {"training": {"done_target": "terminated", "done_pos_weight": 1.0, "reward_pos_weight": 1.0}}
    torch.manual_seed(7)
    l1 = model.compute_losses(batch_with_trunc, cfg_term)["done_loss"]
    torch.manual_seed(7)
    l2 = model.compute_losses(batch_no_trunc, cfg_term)["done_loss"]
    assert float(l1) == pytest.approx(float(l2), rel=1e-6, abs=1e-7)

    # Higher done_pos_weight and reward_pos_weight must increase their respective losses when positives are present
    cfg_weighted = {"training": {"done_target": "terminated", "done_pos_weight": 20.0, "reward_pos_weight": 10.0}}
    torch.manual_seed(7)
    base_losses = model.compute_losses(batch_with_trunc, cfg_term)
    torch.manual_seed(7)
    weighted_losses = model.compute_losses(batch_with_trunc, cfg_weighted)
    assert float(weighted_losses["done_loss"]) > float(base_losses["done_loss"])
    assert float(weighted_losses["reward_loss"]) > float(base_losses["reward_loss"])


def test_randomized_offset_positive_oversampling():
    replay = ReplayBuffer(capacity_episodes=16, sequence_length=16, batch_size=32, split_seed=0)
    rng = np.random.default_rng(11)
    for ep_id in range(6):
        length = 40
        obs = np.zeros((length + 1, 64, 64, 3), dtype=np.float32)
        actions = np.zeros(length, dtype=np.int64)
        rewards = np.zeros(length, dtype=np.float32)
        terminated = np.zeros(length, dtype=np.float32)
        truncated = np.zeros(length, dtype=np.float32)
        done = np.zeros(length, dtype=np.float32)
        if ep_id < 2:
            rewards[-1] = 0.7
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
            split="train",
        )
        replay.episode_order.append(ep_id)
        replay.next_episode_id = ep_id + 1

    pos_batch = sample_positive_sequences(replay, batch_size=64, rng=rng, split="train")
    offsets = []
    for idx in range(64):
        valid_pos = np.where((pos_batch["rewards"][idx] > 0.0) & (pos_batch["mask"][idx] > 0.5))[0]
        assert valid_pos.size == 1
        offsets.append(int(valid_pos[0]))
    # Must span many randomized offsets across [0, seq_len - 1], not fixed at last index
    assert len(set(offsets)) >= 8
    assert min(offsets) < 5 and max(offsets) > 10

    cfg = {"replay": {"batch_size": 32}, "offline": {"positive_sequence_fraction": 0.25}}
    mixed = sample_offline_batch(replay, cfg, rng)
    pos_seq_count = int(np.sum(np.any((mixed["rewards"] > 0.0) & (mixed["mask"] > 0.5), axis=1)))
    assert pos_seq_count >= 8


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


def _tiny_offline_config(
    *,
    max_updates: int = 4,
    log_every_updates: int = 1,
    eval_every_updates: list[int] | None = None,
    save_eval_checkpoints: bool = True,
) -> dict:
    return {
        "project": {"name": "test-offline-resume", "seed": 0},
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
            "max_updates": max_updates,
            "log_every_updates": log_every_updates,
            "eval_every_updates": eval_every_updates if eval_every_updates is not None else [2, 4],
            "eval_splits": ["val", "test"],
            "save_eval_checkpoints": save_eval_checkpoints,
            "early_stopping": {"enabled": False},
        },
    }


def _read_jsonl_file(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _adam_step_count(optimizer_state: dict) -> int:
    first_state = next(iter(optimizer_state["state"].values()))
    step = first_state["step"]
    return int(step.item()) if torch.is_tensor(step) else int(step)


def test_offline_resume_end_to_end_preserves_and_trims_logs(tmp_path: Path):
    replay_dir = tmp_path / "frozen_replay"
    output_dir = tmp_path / "offline_out"
    _save_tiny_frozen_replay(replay_dir)
    config = _tiny_offline_config(max_updates=4, log_every_updates=1, eval_every_updates=[2, 4])

    # CLI parser accepts --resume-checkpoint cleanly
    parser = build_arg_parser()
    parsed = parser.parse_args(
        [
            "--config",
            "configs/experiments/offline_exp2_chroma_pos_term.yaml",
            "--replay-dir",
            str(replay_dir),
            "--output-dir",
            str(output_dir),
            "--resume-checkpoint",
            str(output_dir / "checkpoint_update_2.pt"),
        ]
    )
    assert parsed.resume_checkpoint == output_dir / "checkpoint_update_2.pt"

    initial_summary = run_offline_training(
        config=config,
        replay_dir=replay_dir,
        output_dir=output_dir,
        device_override="cpu",
        action_dim=7,
    )
    assert initial_summary["updates_completed"] == 4

    ckpt_2_path = output_dir / "checkpoint_update_2.pt"
    assert ckpt_2_path.exists()
    ckpt_2 = torch.load(ckpt_2_path, map_location="cpu", weights_only=False)
    assert ckpt_2["metadata"]["update"] == 2
    assert "best_val_recon_mse" in ckpt_2["metadata"]
    assert "best_val_update" in ckpt_2["metadata"]
    assert "consecutive_worse" in ckpt_2["metadata"]
    assert "optimizer_state" in ckpt_2
    assert "rng_state" in ckpt_2
    assert _adam_step_count(ckpt_2["optimizer_state"]) == 2

    orig_train_rows = _read_jsonl_file(output_dir / "train_metrics.jsonl")
    orig_eval_rows = _read_jsonl_file(output_dir / "eval_diagnostics.jsonl")
    assert [row["update"] for row in orig_train_rows] == [1, 2, 3, 4]
    assert [row["update"] for row in orig_eval_rows] == [2, 4]

    # Inject stale rows > 2 (including an extra update 5 row) to verify trimming
    with (output_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"update": 5, "loss": 999.0}) + "\n")
    with (output_dir / "eval_diagnostics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_fake_eval_row(5, 0.00001, 0.99)) + "\n")

    resumed_summary = run_offline_training(
        config=config,
        replay_dir=replay_dir,
        output_dir=output_dir,
        device_override="cpu",
        action_dim=7,
        resume_checkpoint=ckpt_2_path,
    )
    assert resumed_summary["updates_completed"] == 4
    assert resumed_summary["max_updates"] == 4
    assert resumed_summary["start_update"] == 2
    assert resumed_summary["resumed_from"] == str(ckpt_2_path.resolve())

    resumed_train_rows = _read_jsonl_file(output_dir / "train_metrics.jsonl")
    resumed_eval_rows = _read_jsonl_file(output_dir / "eval_diagnostics.jsonl")

    # Cumulative updates 1..4 with zero duplicates and stale update 5 trimmed
    assert [row["update"] for row in resumed_train_rows] == [1, 2, 3, 4]
    assert [row["update"] for row in resumed_eval_rows] == [2, 4]

    # Rows <= 2 preserved verbatim
    assert resumed_train_rows[:2] == orig_train_rows[:2]
    assert resumed_eval_rows[0] == orig_eval_rows[0]

    # Restored RNG + optimizer state reproduces uninterrupted continuation for updates 3..4
    for idx in (2, 3):
        assert resumed_train_rows[idx]["loss"] == pytest.approx(orig_train_rows[idx]["loss"], rel=1e-5, abs=1e-6)
    assert resumed_eval_rows[1]["splits"]["val"]["recon_mse"] == pytest.approx(
        orig_eval_rows[1]["splits"]["val"]["recon_mse"],
        rel=1e-5,
        abs=1e-6,
    )

    # Best-val tracking carries over across resume and matches full eval history
    expected_best_row = min(resumed_eval_rows, key=lambda r: r["splits"]["val"]["recon_mse"])
    assert resumed_summary["best_val_update"] == expected_best_row["update"]
    assert resumed_summary["best_val_recon_mse"] == pytest.approx(
        expected_best_row["splits"]["val"]["recon_mse"],
        rel=1e-6,
    )

    # Optimizer state was restored (cumulative step == 4, not reset to 2)
    latest_ckpt = torch.load(output_dir / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
    assert latest_ckpt["metadata"]["update"] == 4
    assert _adam_step_count(latest_ckpt["optimizer_state"]) == 4
    assert "rng_state" in latest_ckpt
    assert "consecutive_worse" in latest_ckpt["metadata"]

    disk_summary = json.loads((output_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert disk_summary["updates_completed"] == 4
    assert disk_summary["max_updates"] == 4
    assert disk_summary["start_update"] == 2


def test_offline_resume_backward_compatible_minimal_and_exp3_schemas(tmp_path: Path):
    replay_dir = tmp_path / "frozen_replay"
    _save_tiny_frozen_replay(replay_dir)

    # 1) Minimal prior-schema checkpoint: only model_state_dict, optimizer_state_dict, update
    out_min = tmp_path / "resume_minimal"
    out_min.mkdir(parents=True, exist_ok=True)
    config = _tiny_offline_config(max_updates=4, log_every_updates=2, eval_every_updates=[2, 4])

    torch.manual_seed(0)
    model = WorldModel.from_config(config, action_dim=7)
    opt = torch.optim.Adam(model.parameters(), lr=float(config["training"]["lr"]))
    # Perform 2 dummy optimizer steps so Adam state has step == 2
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        dummy_loss = sum(param.square().mean() for param in model.parameters())
        dummy_loss.backward()
        opt.step()

    minimal_ckpt_path = out_min / "minimal_ckpt.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "update": 2,
        },
        minimal_ckpt_path,
    )

    # Existing eval_diagnostics.jsonl with best_val at update 1, worse at update 2, and a stale update 3
    existing_eval = [
        _fake_eval_row(1, 0.0001, 0.50),
        _fake_eval_row(2, 0.0200, 0.40),
        _fake_eval_row(3, 0.000001, 0.99),  # stale > start_update, must be trimmed & ignored!
    ]
    (out_min / "eval_diagnostics.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in existing_eval) + "\n",
        encoding="utf-8",
    )
    (out_min / "train_metrics.jsonl").write_text(
        "\n".join(
            json.dumps({"update": u, "loss": float(u)}, sort_keys=True) for u in (2, 3)
        )
        + "\n",
        encoding="utf-8",
    )

    summary_min = run_offline_training(
        config=config,
        replay_dir=replay_dir,
        output_dir=out_min,
        device_override="cpu",
        action_dim=7,
        run_final_diagnostics=False,
        resume_checkpoint=minimal_ckpt_path,
    )
    assert summary_min["start_update"] == 2
    assert summary_min["updates_completed"] == 4
    # Reconstructed best_val from eval_diagnostics.jsonl <= 2 (update 1 with 0.0001), ignoring trimmed update 3
    assert summary_min["best_val_update"] == 1
    assert summary_min["best_val_recon_mse"] == pytest.approx(0.0001, rel=1e-6)

    eval_rows_min = _read_jsonl_file(out_min / "eval_diagnostics.jsonl")
    train_rows_min = _read_jsonl_file(out_min / "train_metrics.jsonl")
    assert [row["update"] for row in eval_rows_min] == [1, 2, 4]
    assert [row["update"] for row in train_rows_min] == [2, 4]

    latest_min = torch.load(out_min / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
    assert latest_min["metadata"]["update"] == 4
    assert latest_min["metadata"]["best_val_update"] == 1
    assert latest_min["metadata"]["best_val_recon_mse"] == pytest.approx(0.0001, rel=1e-6)
    assert "consecutive_worse" in latest_min["metadata"]
    assert "rng_state" in latest_min
    assert _adam_step_count(latest_min["optimizer_state"]) == 4

    # 2) Exp 3 prior-schema checkpoint (model_state, optimizer_state, config, metadata without rng_state/consecutive_worse)
    out_exp3 = tmp_path / "resume_exp3_schema"
    out_exp3.mkdir(parents=True, exist_ok=True)
    exp3_ckpt_path = out_exp3 / "checkpoint_update_3000.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "config": config,
            "metadata": {
                "update": 3000,
                "best_val_update": 2000,
                "best_val_recon_mse": 0.00025,
                "val_recon_mse": 0.00030,
                "replay_dir": str(replay_dir),
                "device": "cpu",
            },
        },
        exp3_ckpt_path,
    )
    exp3_config = _tiny_offline_config(
        max_updates=3002,
        log_every_updates=2,
        eval_every_updates=[1000, 2000, 3000, 3002],
        save_eval_checkpoints=True,
    )
    summary_exp3 = run_offline_training(
        config=exp3_config,
        replay_dir=replay_dir,
        output_dir=out_exp3,
        device_override="cpu",
        action_dim=7,
        run_final_diagnostics=False,
        resume_checkpoint=exp3_ckpt_path,
    )
    assert summary_exp3["start_update"] == 3000
    assert summary_exp3["updates_completed"] == 3002
    assert summary_exp3["best_val_update"] == 2000
    assert summary_exp3["best_val_recon_mse"] == pytest.approx(0.00025, rel=1e-6)
    # Only eval milestone strictly > 3000 triggered
    eval_rows_exp3 = _read_jsonl_file(out_exp3 / "eval_diagnostics.jsonl")
    assert [row["update"] for row in eval_rows_exp3] == [3002]
    assert (out_exp3 / "checkpoint_update_3002.pt").exists()

    # 3) Filename fallback when update metadata is absent: checkpoint_update_2.pt
    out_fname = tmp_path / "resume_filename_fallback"
    out_fname.mkdir(parents=True, exist_ok=True)
    fname_ckpt_path = out_fname / "checkpoint_update_2.pt"
    torch.save({"model_state": model.state_dict()}, fname_ckpt_path)
    summary_fname = run_offline_training(
        config=_tiny_offline_config(max_updates=3, log_every_updates=1, eval_every_updates=[2, 3]),
        replay_dir=replay_dir,
        output_dir=out_fname,
        device_override="cpu",
        action_dim=7,
        run_final_diagnostics=False,
        resume_checkpoint=fname_ckpt_path,
    )
    assert summary_fname["start_update"] == 2
    assert summary_fname["updates_completed"] == 3
    assert [row["update"] for row in _read_jsonl_file(out_fname / "eval_diagnostics.jsonl")] == [3]


def test_offline_resume_noop_when_already_at_or_past_max_updates(tmp_path: Path):
    replay_dir = tmp_path / "frozen_replay"
    output_dir = tmp_path / "offline_noop"
    _save_tiny_frozen_replay(replay_dir)
    config = _tiny_offline_config(max_updates=4, log_every_updates=2, eval_every_updates=[2, 4])

    run_offline_training(
        config=config,
        replay_dir=replay_dir,
        output_dir=output_dir,
        device_override="cpu",
        action_dim=7,
        run_final_diagnostics=False,
    )
    ckpt_4_path = output_dir / "checkpoint_update_4.pt"
    assert ckpt_4_path.exists()
    before_hashes = _hash_directory(output_dir)

    # Exact match: start_update == max_updates
    summary_eq = run_offline_training(
        config=config,
        replay_dir=replay_dir,
        output_dir=output_dir,
        max_updates=4,
        device_override="cpu",
        action_dim=7,
        run_final_diagnostics=False,
        resume_checkpoint=ckpt_4_path,
    )
    assert summary_eq["already_completed"] is True
    assert summary_eq["start_update"] == 4
    assert summary_eq["updates_completed"] == 4
    assert _hash_directory(output_dir) == before_hashes

    # Past target: start_update > max_updates
    summary_gt = run_offline_training(
        config=config,
        replay_dir=replay_dir,
        output_dir=output_dir,
        max_updates=2,
        device_override="cpu",
        action_dim=7,
        run_final_diagnostics=False,
        resume_checkpoint=ckpt_4_path,
    )
    assert summary_gt["already_completed"] is True
    assert summary_gt["start_update"] == 4
    assert summary_gt["updates_completed"] == 4
    assert _hash_directory(output_dir) == before_hashes
