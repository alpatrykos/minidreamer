import copy
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

import train_dreamer
from minidreamer.config import load_config
from minidreamer.data.replay_buffer import ReplayBuffer
from minidreamer.models.actor_critic import DreamerActorCritic, compute_lambda_returns
from minidreamer.models.exploration import LatentDisagreementEnsemble
from minidreamer.models.world_model import WorldModel
from minidreamer.remote import runpod
from minidreamer.serialization import (
    load_checkpoint_payload, load_dreamer_checkpoint,
    load_dreamer_explorer_from_payload, save_dreamer_checkpoint,
)


@pytest.fixture
def config():
    return {
        "project": {"seed": 0},
        "model": {"embedding_dim": 16, "deter_dim": 16, "stoch_dim": 4,
                  "hidden_dim": 16, "use_decoder": True},
        "training": {"lr": 0.0003, "device": "cpu"},
        "actor_critic": {"hidden_dim": 16, "horizon": 3, "imagine_batch_size": 8},
        "exploration": {"enabled": True, "hidden_dim": 16, "warmup_updates": 2},
        "replay": {"batch_size": 2, "sequence_length": 3},
        "collection": {"total_env_steps": 6, "collect_steps_per_iteration": 3,
                       "initial_wm_warmup_updates": 1, "initial_joint_updates": 0,
                       "updates_per_iteration": 1},
        "evaluation": {"episodes": 1, "final_episodes": 1},
    }


def models(config):
    return (WorldModel.from_config(config, 7), DreamerActorCritic.from_config(config, 7),
            LatentDisagreementEnsemble.from_config(config, 7))


@pytest.mark.parametrize("kwargs", [
    {"ensemble_size": 1}, {"feature_dim": 0}, {"action_dim": 0}, {"embedding_dim": 0},
    {"hidden_dim": 0}, {"num_layers": 0}, {"ema_decay": -0.1}, {"ema_decay": 1.1},
    {"std_min": 0}, {"clip_max": 0}, {"std_min": float("nan")},
])
def test_invalid_arguments(kwargs):
    args = dict(feature_dim=4, action_dim=3, embedding_dim=6)
    args.update(kwargs)
    with pytest.raises(ValueError):
        LatentDisagreementEnsemble(**args)


def test_shapes_semantics_and_learning():
    torch.manual_seed(4)
    exp = LatentDisagreementEnsemble(4, 3, 6, hidden_dim=16)
    feat, actions = torch.randn(2, 3, 4), torch.zeros(2, 3, dtype=torch.long)
    assert exp(feat, actions).shape == (5, 2, 3, 6)
    assert (exp.raw_disagreement(feat, actions) > 0).all()
    same = copy.deepcopy(exp)
    for head in same.heads:
        head.load_state_dict(same.heads[0].state_dict())
    assert torch.count_nonzero(same.raw_disagreement(feat, actions)) == 0
    seen = torch.ones(8, 4)
    act = torch.zeros(8, dtype=torch.long)
    unseen = torch.randn(8, 4) * 4
    before = exp.raw_disagreement(seen, act).mean()
    opt = torch.optim.Adam(exp.parameters(), lr=0.01)
    for _ in range(100):
        opt.zero_grad()
        exp.compute_loss(seen, act, torch.zeros(8, 6), torch.ones(8))["loss"].backward()
        opt.step()
    assert exp.raw_disagreement(seen, act).mean() < before * 0.01
    assert exp.raw_disagreement(seen, act).mean() < exp.raw_disagreement(unseen, act).mean()
    assert exp.raw_disagreement(seen, act).mean() < exp.raw_disagreement(seen, act + 1).mean()


def test_masked_loss():
    exp = LatentDisagreementEnsemble(4, 3, 6, hidden_dim=8)
    feat, act, target = torch.randn(2, 4), torch.zeros(2, dtype=torch.long), torch.randn(2, 6)
    mask = torch.tensor([1., 0.])
    expected = (exp(feat, act)[:, 0] - target[0]).square().mean()
    torch.testing.assert_close(exp.compute_loss(feat, act, target, mask)["loss"], expected)
    assert exp.compute_loss(feat, act, target, mask * 0)["loss"].item() == 0


def test_novelty_ema_and_frozen_stats(monkeypatch):
    exp = LatentDisagreementEnsemble(4, 3, 6, hidden_dim=8, ema_decay=0.5)
    raw = torch.tensor([1., 3.])
    monkeypatch.setattr(exp, "raw_disagreement", lambda *args: raw)
    feat, act = torch.zeros(2, 4), torch.zeros(2, dtype=torch.long)
    result = exp.intrinsic_reward(feat, act, update_stats=True)
    torch.testing.assert_close(result["normalized"], torch.tensor([0., 1.]))
    assert result["ema_mean"] == 2 and result["ema_std"] == 1
    before = {k: v.clone() for k, v in exp.named_buffers()}
    raw = torch.tensor([0., 2., 4., 100.])
    result = exp.intrinsic_reward(feat, act)
    torch.testing.assert_close(result["normalized"], torch.tensor([0., 0., 2., 3.]))
    for k, v in exp.named_buffers():
        assert torch.equal(before[k], v)
    raw = torch.tensor([3., 7.])
    exp.intrinsic_reward(feat, act, update_stats=True)
    assert exp.disag_ema_mean == 3.5 and exp.disag_ema_var == 4.75
    raw = torch.tensor([2.])
    exp.disag_ema_initialized.fill_(False)
    result = exp.intrinsic_reward(feat, act, update_stats=True)
    assert result["normalized"].item() == 0 and result["ema_std"] == exp.std_min


def test_bidirectional_stop_grad_and_returns(config):
    wm, ac, exp = models(config)
    before = {k: v.clone() for k, v in wm.state_dict().items()}
    actions = torch.randint(0, 7, (2, 3))
    out = wm.observe_sequence(torch.rand(2, 4, 3, 64, 64), actions)
    assert out.embeddings.shape == (2, 4, 16)
    opt = torch.optim.Adam(exp.parameters())
    exp.compute_loss(torch.stack([s.features() for s in out.states[:-1]], 1),
                     actions, out.embeddings[:, 1:], torch.ones(2, 3))["loss"].backward()
    opt.step()
    assert all(p.grad is None for p in wm.parameters())
    exp.zero_grad(set_to_none=True)
    rollout = ac.imagine_rollout(wm, out.states[0], explorer=exp, intrinsic_weight=0.02)
    (rollout["actor_loss"] + rollout["critic_loss"]).backward()
    assert all(p.grad is None for p in wm.parameters())
    assert all(p.grad is None for p in exp.parameters())
    assert any(p.grad is not None for p in ac.actor.parameters())
    assert any(p.grad is not None for p in ac.critic.parameters())
    for k, v in wm.state_dict().items():
        assert torch.equal(before[k], v)
    torch.testing.assert_close(rollout["rewards"], rollout["extrinsic_rewards"] + rollout["intrinsic_bonus"])
    torch.testing.assert_close(rollout["lambda_returns"], compute_lambda_returns(
        rollout["rewards"], rollout["target_values"], rollout["continues"], lambda_=ac.lambda_))
    assert rollout["intrinsic_bonus"].max() <= 0.06
    ac.eval()
    buffers = {k: v.clone() for k, v in exp.named_buffers()}
    ac.imagine_rollout(wm, out.states[0], explorer=exp, intrinsic_weight=0.02)
    assert all(torch.equal(buffers[k], v) for k, v in exp.named_buffers())
    ac.train()
    ac.imagine_rollout(wm, out.states[0], explorer=exp, intrinsic_weight=0.02,
                       update_explorer_stats=False)
    assert all(torch.equal(buffers[k], v) for k, v in exp.named_buffers())


def test_weighted_ema_and_zero_weights(monkeypatch):
    exp = LatentDisagreementEnsemble(4, 3, 6, hidden_dim=8, ema_decay=0.5)
    raw = torch.tensor([1., 3., 1e6])
    monkeypatch.setattr(exp, "raw_disagreement", lambda *args: raw)
    feat, act = torch.zeros(3, 4), torch.zeros(3, dtype=torch.long)
    before = {k: v.clone() for k, v in exp.named_buffers()}
    result = exp.intrinsic_reward(feat, act, update_stats=True, weights=torch.zeros(3))
    assert torch.equal(result["normalized"], torch.zeros(3))
    assert all(torch.equal(before[k], v) for k, v in exp.named_buffers())
    weights = torch.tensor([1., 3., -2.], dtype=torch.float64, requires_grad=True)
    exp.intrinsic_reward(feat, act, update_stats=True, weights=weights)
    assert exp.disag_ema_mean == 2.5 and exp.disag_ema_var == 0.75
    before = {k: v.clone() for k, v in exp.named_buffers()}
    raw[-1] = 1e9
    exp.intrinsic_reward(feat, act, update_stats=True, weights=weights)
    assert all(torch.equal(before[k], v) for k, v in exp.named_buffers())
    expected = exp.intrinsic_reward(feat, act)["normalized"]
    result = exp.intrinsic_reward(feat, act, update_stats=True, weights=torch.zeros(3))
    torch.testing.assert_close(result["normalized"], expected)
    assert all(torch.isfinite(v).all() for v in result.values())
    assert all(torch.equal(before[k], v) for k, v in exp.named_buffers())
    with pytest.raises(ValueError, match="same shape"):
        exp.intrinsic_reward(feat, act, weights=torch.ones(3, 1))


@pytest.mark.parametrize("field", ["ensemble_size", "hidden_dim", "num_layers",
                                  "ema_decay", "std_min", "clip_max"])
@pytest.mark.parametrize("value", [True, False])
def test_reject_bool_parameters(config, field, value):
    with pytest.raises(ValueError):
        LatentDisagreementEnsemble(4, 3, 6, **{field: value})
    config["exploration"][field] = value
    with pytest.raises(ValueError):
        LatentDisagreementEnsemble.from_config(config, 7)


def test_null_exploration_and_string_config(config):
    config["exploration"] = None
    assert len(LatentDisagreementEnsemble.from_config(config, 7).heads) == 5
    assert load_dreamer_explorer_from_payload({}, config, 7) is None
    assert train_dreamer._load_exploration_training_state({}, config, 7, torch.device("cpu")) == (None, None)
    config["exploration"] = {"ensemble_size": "3", "hidden_dim": "8", "num_layers": "1",
                             "ema_decay": "0.9", "std_min": "1e-4", "clip_max": "2.5"}
    exp = LatentDisagreementEnsemble.from_config(config, 7)
    assert len(exp.heads) == 3
    assert exp.std_min == 1e-4 and exp.ema_decay == 0.9 and exp.clip_max == 2.5


@pytest.mark.parametrize("weight", [-0.1, float("nan"), float("inf"), True, "0.02"])
def test_invalid_intrinsic_weight(config, weight):
    wm, ac, exp = models(config)
    with pytest.raises(ValueError, match="intrinsic_weight"):
        ac.imagine_rollout(wm, wm.initial_state(2), explorer=exp, intrinsic_weight=weight)


def test_rollout_passes_alive_weights(config, monkeypatch):
    wm, ac, exp = models(config)
    original = exp.intrinsic_reward
    captured = {}
    def reward(*args, **kwargs):
        captured["weights"] = kwargs["weights"]
        return original(*args, **kwargs)
    monkeypatch.setattr(exp, "intrinsic_reward", reward)
    result = ac.imagine_rollout(wm, wm.initial_state(2), explorer=exp, intrinsic_weight=0.02)
    torch.testing.assert_close(captured["weights"], result["alive_weights"])
    assert not captured["weights"].requires_grad


@pytest.mark.parametrize("enabled", [True, False])
def test_multiple_actor_updates_reuse_encoder_and_stop_grad(config, monkeypatch, enabled):
    config["actor_critic"]["ac_updates_per_wm_update"] = 2
    config["exploration"]["warmup_updates"] = 0
    wm, ac, exp = models(config)
    if not enabled:
        config["exploration"] = None
    replay = ReplayBuffer(capacity_episodes=5, sequence_length=3, batch_size=2)
    replay.add_episode(obs=np.zeros((4, 64, 64, 3), dtype=np.float32),
                       actions=np.zeros(3, dtype=np.int64), rewards=np.zeros(3),
                       done=np.array([0., 0., 1.]), terminated=np.array([0., 0., 1.]),
                       truncated=np.zeros(3))
    wm_opt = torch.optim.Adam(wm.parameters())
    exp_opt = torch.optim.Adam(exp.parameters())
    actor_opt = torch.optim.Adam(ac.actor.parameters())
    critic_opt = torch.optim.Adam(ac.critic.parameters())
    counts = {"encode": 0, "actor": 0, "explorer": 0}
    encode = wm.encode
    def counted_encode(*args, **kwargs):
        counts["encode"] += 1
        return encode(*args, **kwargs)
    monkeypatch.setattr(wm, "encode", counted_encode)
    wm_step, exp_step, actor_step = wm_opt.step, exp_opt.step, actor_opt.step
    def clear_wm(*args, **kwargs):
        result = wm_step(*args, **kwargs)
        wm_opt.zero_grad(set_to_none=True)
        return result
    def check_explorer(*args, **kwargs):
        assert all(p.grad is None for p in wm.parameters())
        assert any(p.grad is not None for p in exp.parameters())
        counts["explorer"] += 1
        result = exp_step(*args, **kwargs)
        exp_opt.zero_grad(set_to_none=True)
        return result
    def check_actor(*args, **kwargs):
        assert all(p.grad is None for p in wm.parameters())
        assert all(p.grad is None for p in exp.parameters())
        assert any(p.grad is not None for p in ac.actor.parameters())
        counts["actor"] += 1
        return actor_step(*args, **kwargs)
    monkeypatch.setattr(wm_opt, "step", clear_wm)
    monkeypatch.setattr(exp_opt, "step", check_explorer)
    monkeypatch.setattr(actor_opt, "step", check_actor)
    rows = train_dreamer.train_dreamer_updates(
        wm, ac, replay, wm_opt, actor_opt, critic_opt, config, 2, torch.device("cpu"),
        np.random.default_rng(42), explorer=exp if enabled else None,
        explorer_optimizer=exp_opt if enabled else None,
    )
    assert counts == {"encode": 2, "actor": 4, "explorer": 2 if enabled else 0}
    assert len(rows) == 2
    assert all(np.isfinite(v) for row in rows for v in row.values())


def test_disabled_rollout_parity(config):
    wm, ac, exp = models(config)
    state = wm.initial_state(3)
    torch.manual_seed(21)
    original = ac.imagine_rollout(wm, state, update_scale=False)
    torch.manual_seed(21)
    disabled = ac.imagine_rollout(wm, state, explorer=exp, intrinsic_weight=0, update_scale=False)
    for key in original:
        assert torch.equal(original[key], disabled[key])
    assert disabled["intrinsic_bonus"].count_nonzero() == 0
    assert not exp.disag_ema_initialized


def assert_nested_equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_nested_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_nested_equal(x, y)
    else:
        assert a == b


def test_safe_checkpoint_resume_and_legacy(config, tmp_path):
    wm, ac, exp = models(config)
    opt = torch.optim.Adam(exp.parameters())
    feat, act = torch.randn(3, 20), torch.zeros(3, dtype=torch.long)
    exp.compute_loss(feat, act, torch.randn(3, 16), torch.ones(3))["loss"].backward()
    opt.step()
    exp.intrinsic_reward(feat, act, update_stats=True)
    path = tmp_path / "new.pt"
    save_dreamer_checkpoint(path, wm, ac, config, explorer=exp, explorer_optimizer=opt,
                           metadata={"explorer_updates_done": 1})
    payload = torch.load(path, weights_only=True)
    restored = load_dreamer_explorer_from_payload(payload, config, 7)
    assert_nested_equal(exp.state_dict(), restored.state_dict())
    state = {}
    resumed = train_dreamer.load_dreamer_training_state(path, config, 7, torch.device("cpu"), exploration_state=state)
    assert len(resumed) == 7 and resumed[-1]["explorer_updates_done"] == 1
    assert_nested_equal(opt.state_dict(), state["explorer_optimizer"].state_dict())
    assert len(load_dreamer_checkpoint(path, 7)) == 4
    old = tmp_path / "old.pt"
    legacy = copy.deepcopy(config)
    legacy.pop("exploration")
    save_dreamer_checkpoint(old, wm, ac, legacy)
    payload = load_checkpoint_payload(old)
    assert len(load_dreamer_checkpoint(old, 7)) == 4
    assert load_dreamer_explorer_from_payload(payload, legacy, 7) is None
    assert not load_dreamer_explorer_from_payload(payload, config, 7).disag_ema_initialized
    state = {}
    train_dreamer.load_dreamer_training_state(old, config, 7, torch.device("cpu"), exploration_state=state)
    assert state["explorer_optimizer"].state_dict()["state"] == {}


def test_explorer_resume_moves_before_loading(config, monkeypatch):
    original_to = LatentDisagreementEnsemble.to
    original_load = LatentDisagreementEnsemble.load_state_dict
    events = []
    def move(self, device):
        events.append(("move", device))
        return original_to(self, device)
    def load(self, state):
        events.append(("load", next(self.parameters()).device))
        return original_load(self, state)
    state = LatentDisagreementEnsemble.from_config(config, 7).state_dict()
    monkeypatch.setattr(LatentDisagreementEnsemble, "to", move)
    monkeypatch.setattr(LatentDisagreementEnsemble, "load_state_dict", load)
    train_dreamer._load_exploration_training_state(
        {"explorer_state": state}, config, 7, torch.device("cpu"))
    assert events == [("move", torch.device("cpu")), ("load", torch.device("cpu"))]


def test_config_parity():
    baseline = load_config("configs/dreamer/fourrooms_dreamer.yaml")
    exp = load_config("configs/dreamer/fourrooms_dreamer_exp4_curiosity.yaml")
    assert exp.pop("exploration")["enabled"]
    exp["project"]["name"] = baseline["project"]["name"]
    assert exp == baseline


def test_online_smoke_warmup_and_resume(config, tmp_path, monkeypatch):
    class Env:
        action_space = Namespace(n=7)
        def reset(self, **kwargs):
            self.steps = 0
            return np.zeros((64, 64, 3), dtype=np.float32), {}
        def step(self, action):
            self.steps += 1
            return np.full((64, 64, 3), self.steps / 10, dtype=np.float32), 0., False, self.steps == 3, {}
        def close(self):
            pass
    monkeypatch.setattr(train_dreamer, "make_env_from_config", lambda *a, **k: Env())
    replay = ReplayBuffer(capacity_episodes=20, sequence_length=3, batch_size=2)
    replay.add_episode(obs=np.zeros((4, 64, 64, 3), dtype=np.float32), actions=np.zeros(3, dtype=np.int64),
                       rewards=np.zeros(3), done=np.array([0., 0., 1.]),
                       terminated=np.zeros(3), truncated=np.array([0., 0., 1.]))
    replay.save(tmp_path / "input")
    run = tmp_path / "run"
    summary = train_dreamer.run_online_dreamer_training(config, run, replay_dir=tmp_path / "input")
    assert summary["explorer_updates_done"] == 2
    rows = [json.loads(line) for line in (run / "metrics/train_metrics.jsonl").read_text().splitlines()]
    assert rows[0]["phase"] == "wm_warmup" and "explorer_loss" in rows[0]
    assert rows[1]["phase"] == "online_joint" and rows[1]["intrinsic_bonus_mean"] > 0
    assert all(np.isfinite(v) for row in rows for v in row.values() if isinstance(v, float))
    checkpoint = run / "checkpoints/dreamer_latest.pt"
    assert "explorer_state" in torch.load(checkpoint, weights_only=True)
    config["collection"]["total_env_steps"] = 9
    resumed = train_dreamer.run_online_dreamer_training(config, tmp_path / "resumed",
        replay_dir=run / "replay", resume_checkpoint=checkpoint)
    assert resumed["explorer_updates_done"] == 3
    # Same real training loop, gate still closed after the warmup and joint updates.
    config["exploration"]["warmup_updates"] = 100
    config["collection"]["total_env_steps"] = 6
    gated = train_dreamer.run_online_dreamer_training(config, tmp_path / "gated", replay_dir=tmp_path / "input")
    assert gated["final_train"]["intrinsic_bonus_mean"] == 0


def test_exp4_remote_dry_run_without_network(tmp_path, monkeypatch):
    import socket
    def forbidden(*args, **kwargs):
        raise AssertionError("Dry run attempted network access")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    summary = runpod.run_remote_training(Namespace(
        remote_config=Path("configs/remote/runpod_dreamer.yaml"),
        config=Path("configs/dreamer/fourrooms_dreamer_exp4_curiosity.yaml"),
        output_dir=tmp_path / "dry", run_name="exp4-dry", train_script=None,
        keep_pod=False, dry_run=True, api_key_env="RUNPOD_API_KEY", api_base=runpod.RUNPOD_API_BASE,
    ))
    assert summary["dry_run"] is True
    assert "fourrooms_dreamer_exp4_curiosity.yaml" in summary["remote_training_script"]
