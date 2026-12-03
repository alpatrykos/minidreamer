from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

import train_dreamer
from minidreamer.config import load_config
from minidreamer.data.replay_buffer import ReplayBuffer
from minidreamer.models.actor_critic import (
    DiscreteActor,
    DreamerActorCritic,
    ValueCritic,
    compute_alive_weights,
    compute_lambda_returns,
    extract_start_states,
)
from minidreamer.models.world_model import WorldModel
from minidreamer.serialization import (
    load_dreamer_checkpoint,
    save_dreamer_checkpoint,
    save_world_model_checkpoint,
)


class _DummyExploit:
    def __reduce__(self):
        return (eval, ("1 + 1",))


def test_discrete_actor_unimix_bounds_entropy_and_act():
    torch.manual_seed(0)
    action_dim = 7
    unimix = 0.07
    actor = DiscreteActor(feature_dim=16, action_dim=action_dim, hidden_dim=32, num_layers=2, unimix=unimix)

    # Force extreme logits by scaling final layer weights
    with torch.no_grad():
        for param in actor.net[-1].parameters():
            param.mul_(1e4)

    feat = torch.randn(12, 16)
    dist = actor(feat)
    probs = dist.probs

    assert probs.shape == (12, action_dim)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(12), atol=1e-5)
    min_prob = unimix / action_dim
    max_prob = (1.0 - unimix) + min_prob
    assert float(probs.min().item()) >= min_prob - 1e-6
    assert float(probs.max().item()) <= max_prob + 1e-6

    entropy = dist.entropy()
    assert entropy.shape == (12,)
    assert torch.all(entropy > 0.0)

    greedy_actions = actor.act(feat, deterministic=True)
    assert greedy_actions.shape == (12,)
    assert torch.equal(greedy_actions, torch.argmax(probs, dim=-1))

    sampled_actions = actor.act(feat, deterministic=False)
    assert sampled_actions.shape == (12,)
    assert int(sampled_actions.min().item()) >= 0
    assert int(sampled_actions.max().item()) < action_dim


def test_value_critic_shapes():
    critic = ValueCritic(feature_dim=20, hidden_dim=32, num_layers=2)
    assert critic(torch.randn(20)).shape == ()
    assert critic(torch.randn(8, 20)).shape == (8,)
    assert critic(torch.randn(5, 8, 20)).shape == (5, 8)


def test_compute_lambda_returns_analytical_and_terminal_boundary():
    # Horizon H = 3, Batch B = 2
    # Trajectory 0: no terminal boundary (continues = [0.9, 0.9, 0.9])
    # Trajectory 1: terminal at step t=1 (continues = [0.9, 0.0, 0.9])
    rewards = torch.tensor(
        [
            [1.0, 0.5],
            [2.0, 4.0],
            [3.0, 10.0],
        ],
        dtype=torch.float32,
    )
    continues = torch.tensor(
        [
            [0.9, 0.9],
            [0.9, 0.0],
            [0.9, 0.9],
        ],
        dtype=torch.float32,
    )
    # values has length H+1 = 4: [V(s_0), V(s_1), V(s_2), V(s_3)]
    values = torch.tensor(
        [
            [0.1, 0.2],
            [0.5, 1.0],
            [1.5, 2.0],
            [2.5, 3.0],
        ],
        dtype=torch.float32,
    )
    lam = 0.8

    # Hand-computed Trajectory 0:
    # G_2 = r_2 + c_2 * V_3 = 3.0 + 0.9 * 2.5 = 5.25
    # G_1 = r_1 + c_1 * ((1 - lam) * V_2 + lam * G_2) = 2.0 + 0.9 * (0.2 * 1.5 + 0.8 * 5.25) = 2.0 + 0.9 * 4.5 = 6.05
    # G_0 = r_0 + c_0 * ((1 - lam) * V_1 + lam * G_1) = 1.0 + 0.9 * (0.2 * 0.5 + 0.8 * 6.05) = 1.0 + 0.9 * 4.94 = 5.446
    # Hand-computed Trajectory 1 (terminal at t=1 => c_1 = 0.0):
    # G_2 = r_2 + c_2 * V_3 = 10.0 + 0.9 * 3.0 = 12.7
    # G_1 = r_1 + c_1 * (...) = 4.0 + 0.0 = 4.0  (future reward 10.0 is strictly cut off!)
    # G_0 = r_0 + c_0 * ((1 - lam) * V_1 + lam * G_1) = 0.5 + 0.9 * (0.2 * 1.0 + 0.8 * 4.0) = 0.5 + 0.9 * 3.4 = 3.56
    expected = torch.tensor(
        [
            [5.446, 3.56],
            [6.05, 4.0],
            [5.25, 12.7],
        ],
        dtype=torch.float32,
    )

    out_h_plus_1 = compute_lambda_returns(rewards, values, continues, lambda_=lam)
    assert torch.allclose(out_h_plus_1, expected, atol=1e-5)

    # Also verify passing next_values of shape [H, B] directly gives identical result
    out_h = compute_lambda_returns(rewards, values[1:], continues, lambda_=lam)
    assert torch.allclose(out_h, expected, atol=1e-5)


def test_compute_alive_weights_analytical_and_detached():
    continues = torch.tensor(
        [
            [0.9, 0.9],
            [0.5, 0.0],
            [0.8, 0.9],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    weights = compute_alive_weights(continues)
    expected = torch.tensor(
        [
            [1.0, 1.0],
            [0.9, 0.9],
            [0.45, 0.0],
        ],
        dtype=torch.float32,
    )
    assert not weights.requires_grad
    assert torch.allclose(weights, expected, atol=1e-6)


def test_strict_world_model_stop_grad_during_actor_critic_update():
    torch.manual_seed(7)
    world_model = WorldModel(
        action_dim=7,
        embedding_dim=32,
        deter_dim=32,
        stoch_dim=8,
        hidden_dim=32,
        use_decoder=False,
    )
    # Ensure all world model params require grad and zero any grads
    for param in world_model.parameters():
        param.requires_grad_(True)
        param.grad = None
    wm_weights_before = {name: param.detach().clone() for name, param in world_model.named_parameters()}

    ac = DreamerActorCritic(
        feature_dim=40,
        action_dim=7,
        hidden_dim=32,
        num_layers=2,
        horizon=6,
    )
    actor_opt = torch.optim.Adam(ac.actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(ac.critic.parameters(), lr=1e-3)

    # Run world model WITH gradients enabled so start_states carry a live autograd graph
    obs = torch.rand(2, 5, 3, 64, 64)
    actions = torch.randint(0, 7, (2, 4))
    outputs = world_model.observe_sequence(obs, actions, sample=True)
    # Deliberately pass raw un-detached state[2] directly to imagine_rollout
    raw_start_state = outputs.states[2]
    assert raw_start_state.deter.requires_grad

    rollout = ac.imagine_rollout(world_model, raw_start_state, horizon=6)

    actor_opt.zero_grad(set_to_none=True)
    rollout["actor_loss"].backward()
    actor_opt.step()

    critic_opt.zero_grad(set_to_none=True)
    rollout["critic_loss"].backward()
    critic_opt.step()

    # Every world-model parameter MUST have grad is None and bitwise identical weights
    for name, param in world_model.named_parameters():
        assert param.grad is None, f"Gradient leaked into world_model.{name}!"
        assert torch.equal(param.detach(), wm_weights_before[name]), f"world_model.{name} changed!"

    # Actor and critic parameters MUST have received gradients
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in ac.actor.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in ac.critic.parameters())
    # Target critic must never require grad or accumulate grad
    for name, param in ac.target_critic.named_parameters():
        assert not param.requires_grad
        assert param.grad is None, f"Unexpected grad on target_critic.{name}"


def test_ema_target_critic_update_and_weights_only_checkpoint_roundtrip(tmp_path: Path):
    torch.manual_seed(11)
    config = {
        "model": {
            "embedding_dim": 32,
            "deter_dim": 32,
            "stoch_dim": 8,
            "hidden_dim": 32,
            "use_decoder": False,
        },
        "actor_critic": {
            "hidden_dim": 32,
            "num_layers": 2,
            "unimix": 0.01,
            "ema_decay": 0.9,
            "horizon": 5,
        },
        "training": {"lr": 3e-4},
    }
    wm = WorldModel.from_config(config, action_dim=7)
    ac = DreamerActorCritic.from_config(config, action_dim=7)

    # Verify exact EMA formula: target <- decay * target + (1 - decay) * critic
    target_before = [p.detach().clone() for p in ac.target_critic.parameters()]
    with torch.no_grad():
        for p in ac.critic.parameters():
            p.add_(1.0)
    ac.update_target(ema_decay=0.9)
    for before, after, online in zip(target_before, ac.target_critic.parameters(), ac.critic.parameters()):
        expected = 0.9 * before + 0.1 * online
        assert torch.allclose(after, expected, atol=1e-6)

    # Update return scale buffers so non-default buffer state is tested in round-trip
    ac.update_return_scale(torch.linspace(-2.0, 8.0, 100))
    scale_before = float(ac.current_return_scale().item())
    assert scale_before > 1.0

    ckpt_path = tmp_path / "dreamer_ckpt.pt"
    wm_opt = torch.optim.Adam(wm.parameters(), lr=3e-4)
    actor_opt = torch.optim.Adam(ac.actor.parameters(), lr=1e-4)
    critic_opt = torch.optim.Adam(ac.critic.parameters(), lr=3e-4)
    save_dreamer_checkpoint(
        ckpt_path,
        world_model=wm,
        actor_critic=ac,
        config=config,
        wm_optimizer=wm_opt,
        actor_optimizer=actor_opt,
        critic_optimizer=critic_opt,
        metadata={"update": np.int64(42), "tag": "test"},
    )

    # Strictly weights_only=True load
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert raw["metadata"]["update"] == 42

    wm_loaded, ac_loaded, cfg_loaded, meta_loaded = load_dreamer_checkpoint(ckpt_path, action_dim=7, map_location="cpu")
    assert meta_loaded["update"] == 42
    assert cfg_loaded["actor_critic"]["ema_decay"] == 0.9
    for (k1, v1), (k2, v2) in zip(ac.state_dict().items(), ac_loaded.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2)
    for (k1, v1), (k2, v2) in zip(wm.state_dict().items(), wm_loaded.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2)

    # Verify malicious pickle payload is rejected by load_dreamer_checkpoint
    malicious = tmp_path / "evil.pt"
    torch.save({"bad": _DummyExploit()}, malicious)
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        load_dreamer_checkpoint(malicious, action_dim=7, map_location="cpu")


def test_binary_reward_target_in_world_model():
    torch.manual_seed(3)
    wm = WorldModel(action_dim=3, embedding_dim=16, deter_dim=16, stoch_dim=4, hidden_dim=16, use_decoder=False)
    # Zero out reward head so reward_pred == 0 everywhere
    with torch.no_grad():
        for p in wm.reward_head.parameters():
            p.zero_()

    batch = {
        "obs": torch.zeros(1, 5, 3, 64, 64),
        "actions": torch.zeros(1, 4, dtype=torch.long),
        "rewards": torch.tensor([[0.0, 0.0, 0.25, 0.0]], dtype=torch.float32),
        "terminated": torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32),
        "done": torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32),
        "mask": torch.ones(1, 4, dtype=torch.float32),
    }
    base_cfg = {"training": {"beta_recon": 0.0, "binary_reward_target": False}}
    bin_cfg = {"training": {"beta_recon": 0.0, "binary_reward_target": True}}

    loss_raw = wm.compute_losses(batch, base_cfg)
    loss_bin = wm.compute_losses(batch, bin_cfg)

    # With reward_pred == 0: raw MSE = (0.25^2)/4 = 0.015625; binary MSE = (1.0^2)/4 = 0.25
    assert pytest.approx(float(loss_raw["reward_loss"].item()), rel=1e-5) == (0.25**2) / 4.0
    assert pytest.approx(float(loss_bin["reward_loss"].item()), rel=1e-5) == 1.0 / 4.0


def test_dreamer_configs_load_validly():
    for rel_path in ("configs/dreamer/fourrooms_dreamer.yaml", "configs/dreamer/empty_8x8_dreamer.yaml"):
        cfg = load_config(Path(__file__).resolve().parents[1] / rel_path)
        assert cfg["training"]["binary_reward_target"] is True
        assert cfg["training"]["beta_recon"] == 100.0
        assert cfg["training"]["recon_chroma_weight"] == 50.0
        assert cfg["training"]["done_target"] == "terminated"
        assert cfg["training"]["done_pos_weight"] == 20.0
        assert cfg["training"]["beta_reward"] == 50.0
        assert cfg["training"]["reward_pos_weight"] == 1.0
        assert cfg["actor_critic"]["horizon"] == 15


def test_train_dreamer_end_to_end_online_and_offline_smoke(tmp_path: Path):
    tiny_config = {
        "project": {"name": "smoke-dreamer", "seed": 0},
        "env": {
            "id": "MiniGrid-Empty-5x5-v0",
            "rgb_partial_obs": True,
            "image_only": True,
            "resize": [64, 64],
            "normalize_obs": True,
            "action_space": "full",
        },
        "replay": {
            "capacity_episodes": 50,
            "sequence_length": 4,
            "batch_size": 4,
            "train_fraction": 0.8,
            "val_fraction": 0.1,
            "test_fraction": 0.1,
        },
        "collection": {
            "bootstrap_env_steps": 40,
            "bootstrap_success_threshold": 0,
            "bootstrap_env_step_cap": 40,
            "total_env_steps": 60,
            "collect_steps_per_iteration": 20,
            "initial_wm_warmup_updates": 1,
            "initial_joint_updates": 1,
            "updates_per_iteration": 1,
            "random_action_fraction": 0.1,
        },
        "model": {
            "embedding_dim": 32,
            "deter_dim": 32,
            "stoch_dim": 8,
            "hidden_dim": 32,
            "use_decoder": True,
            "min_std": 0.1,
        },
        "training": {
            "lr": 3e-4,
            "grad_clip_norm": 100.0,
            "beta_kl": 1.0,
            "free_nats": 1.0,
            "beta_recon": 10.0,
            "recon_chroma_weight": 10.0,
            "beta_reward": 10.0,
            "reward_pos_weight": 1.0,
            "beta_done": 1.0,
            "done_target": "terminated",
            "done_pos_weight": 5.0,
            "binary_reward_target": True,
            "positive_sequence_fraction": 0.25,
            "device": "cpu",
        },
        "actor_critic": {
            "hidden_dim": 32,
            "num_layers": 2,
            "unimix": 0.01,
            "horizon": 4,
            "discount": 0.99,
            "lambda_": 0.95,
            "entropy_coef": 3e-3,
            "actor_lr": 1e-4,
            "critic_lr": 3e-4,
            "ema_decay": 0.98,
            "imagine_batch_size": 8,
        },
        "evaluation": {
            "episodes": 2,
            "final_episodes": 3,
            "eval_every_env_steps": 20,
        },
    }

    online_dir = tmp_path / "online_run"
    summary = train_dreamer.run_online_dreamer_training(tiny_config, output_dir=online_dir)
    assert summary["wm_updates_done"] >= 3
    assert summary["ac_updates_done"] >= 2
    assert summary["env_steps"] >= 60
    assert (online_dir / "checkpoints" / "dreamer_latest.pt").exists()
    assert (online_dir / "checkpoints" / "dreamer_best.pt").exists()
    assert (online_dir / "metrics" / "train_metrics.jsonl").exists()
    assert (online_dir / "metrics" / "eval_metrics.jsonl").exists()
    assert (online_dir / "metrics" / "run_summary.json").exists()
    assert "stochastic" in summary["final_eval"]
    assert "greedy" in summary["final_eval"]
    assert summary["final_eval"]["is_final"] is True
    assert summary["final_eval"]["stochastic"]["episodes"] == 3
    assert summary["final_eval"]["greedy"]["episodes"] == 3
    assert "goal_never_visible_episodes" in summary["final_eval"]["stochastic"]
    assert "success_given_goal_never_visible" in summary["final_eval"]["stochastic"]
    assert summary["joint_updates_per_sec"] > 0.0
    assert summary["final_eval"]["greedy"]["ms_per_episode"] > 0.0

    # Test offline actor-critic mode on the saved checkpoint & replay (verify replay dir untouched)
    offline_dir = tmp_path / "offline_ac_run"
    offline_summary = train_dreamer.run_offline_actor_critic_training(
        config=tiny_config,
        world_model_checkpoint=online_dir / "checkpoints" / "dreamer_latest.pt",
        replay_dir=online_dir / "replay",
        output_dir=offline_dir,
        num_updates=2,
        eval_episodes=2,
        eval_every_updates=2,
    )
    assert offline_summary["updates_done"] == 2
    assert (offline_dir / "checkpoints" / "dreamer_latest.pt").exists()
    assert (offline_dir / "metrics" / "run_summary.json").exists()

    # Verify resume from checkpoint works cleanly under weights_only=True
    resumed_cfg = dict(tiny_config)
    resumed_cfg["collection"] = dict(tiny_config["collection"], total_env_steps=int(summary["env_steps"]) + 20)
    resumed_dir = tmp_path / "online_resumed"
    resumed_summary = train_dreamer.run_online_dreamer_training(
        resumed_cfg,
        output_dir=resumed_dir,
        replay_dir=online_dir / "replay",
        resume_checkpoint=online_dir / "checkpoints" / "dreamer_latest.pt",
    )
    assert resumed_summary["wm_updates_done"] > summary["wm_updates_done"]
    assert resumed_summary["env_steps"] >= int(summary["env_steps"]) + 20
