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


@pytest.mark.parametrize("decoupled", [False, True])
def test_online_smoke_warmup_and_resume(config, tmp_path, monkeypatch, decoupled):
    config["exploration"]["decoupled_actor"] = decoupled
    if decoupled:
        config["exploration"].update(explore_episode_prob=1.0, handoff_min_steps=1, handoff_max_steps=2)
    evaluated = []
    original_eval = train_dreamer.evaluate_actor_critic
    original_save = train_dreamer.save_dreamer_checkpoint
    def evaluate(cfg, wm, policy, **kwargs):
        evaluated.append(policy)
        return original_eval(cfg, wm, policy, **kwargs)
    def save(*args, **kwargs):
        assert evaluated[-1] is kwargs["actor_critic"]
        assert evaluated[-1] is not kwargs.get("explorer_actor_critic")
        return original_save(*args, **kwargs)
    monkeypatch.setattr(train_dreamer, "evaluate_actor_critic", evaluate)
    monkeypatch.setattr(train_dreamer, "save_dreamer_checkpoint", save)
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
    assert rows[1]["phase"] == "online_joint"
    assert (rows[1]["intrinsic_bonus_mean"] == 0) if decoupled else (rows[1]["intrinsic_bonus_mean"] > 0)
    if decoupled:
        assert summary["explorer_ac_updates_done"] == 1
        assert summary["task_only_episodes"] == 1
        assert "explorer_actor_loss" in summary
        for key in ("intrinsic_raw_mean", "intrinsic_bonus_mean", "intrinsic_nonzero_frac"):
            assert rows[1][key] == 0.0
            assert rows[1]["explorer_" + key] > 0.0
            assert summary["explorer_" + key] == rows[1]["explorer_" + key]
        saved_summary = json.loads((run / "metrics/run_summary.json").read_text())
        assert saved_summary["explorer_intrinsic_bonus_mean"] == summary["explorer_intrinsic_bonus_mean"]
    assert all(np.isfinite(v) for row in rows for v in row.values() if isinstance(v, float))
    checkpoint = run / "checkpoints/dreamer_latest.pt"
    assert "explorer_state" in torch.load(checkpoint, weights_only=True)
    config["collection"]["total_env_steps"] = 9
    resumed = train_dreamer.run_online_dreamer_training(config, tmp_path / "resumed",
        replay_dir=run / "replay", resume_checkpoint=checkpoint)
    assert resumed["explorer_updates_done"] == 3
    if decoupled:
        assert resumed["explorer_ac_updates_done"] == 2
        assert resumed["handoff_episodes"] == 1
        assert sum(resumed[k] for k in ("task_only_episodes", "handoff_episodes", "explorer_only_episodes")) == 2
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


@pytest.mark.parametrize("weight", [-0.1, float("nan"), float("inf"), True, "0", None])
def test_invalid_extrinsic_weight(config, weight):
    wm, ac, _ = models(config)
    for method in (ac.imagine_rollout, ac.compute_actor_critic_losses):
        with pytest.raises(ValueError, match="extrinsic_weight"):
            method(wm, wm.initial_state(2), extrinsic_weight=weight)


def test_pure_intrinsic_reward(config):
    wm, ac, exp = models(config)
    with torch.no_grad():
        for p in wm.reward_head.parameters():
            p.fill_(1)
    out = ac.compute_actor_critic_losses(wm, wm.initial_state(3), explorer=exp,
                                        intrinsic_weight=0.02, extrinsic_weight=0)
    assert out["extrinsic_rewards"].abs().sum() > 0
    torch.testing.assert_close(out["rewards"], out["intrinsic_bonus"])
    torch.testing.assert_close(out["reward_mean"], out["rewards"].mean())
    (out["actor_loss"] + out["critic_loss"]).backward()
    assert all(p.grad is None for m in (wm, exp) for p in m.parameters())


@pytest.mark.parametrize("field,value", [
    ("decoupled_actor", 1), ("collection_mode", "invalid"),
    ("explore_episode_prob", -0.1), ("explore_episode_prob", 1.1),
    ("explore_episode_prob", float("nan")), ("handoff_max_steps", 19),
    ("handoff_min_steps", 0), ("handoff_min_steps", 1.5),
    ("explorer_ac_update_every", 0),
] + [(k, True) for k in ("explore_episode_prob", "handoff_min_steps", "handoff_max_steps",
                        "explorer_ac_update_every", "warmup_updates", "beta_intrinsic", "lr")])
def test_decoupled_config_invalid(config, field, value):
    config["exploration"][field] = value
    with pytest.raises(ValueError):
        train_dreamer.parse_exploration_config(config)


def test_decoupled_yaml_numeric_strings():
    import yaml
    cfg = yaml.safe_load("exploration:\n  lr: 1e-4\n  explore_episode_prob: 1e-4\n")
    parsed = train_dreamer.parse_exploration_config(cfg)
    assert parsed["lr"] == parsed["explore_episode_prob"] == 0.0001
    assert not train_dreamer.parse_exploration_config({"exploration": None})["decoupled_actor"]


def dual_setup(config):
    config["exploration"].update(decoupled_actor=True, explorer_ac_update_every=2)
    wm, task, exp = models(config)
    dual = train_dreamer._load_explorer_ac_state({}, config, wm, torch.device("cpu"))
    replay = ReplayBuffer(capacity_episodes=5, sequence_length=3, batch_size=2)
    replay.add_episode(obs=np.zeros((4, 64, 64, 3), dtype=np.float32),
                       actions=np.zeros(3, dtype=np.int64), rewards=np.zeros(3),
                       done=np.array([0., 0., 1.]), terminated=np.array([0., 0., 1.]),
                       truncated=np.zeros(3))
    opts = [torch.optim.Adam(m.parameters()) for m in (wm, task.actor, task.critic, exp)]
    return wm, task, exp, dual, replay, opts


@pytest.mark.parametrize("warmup,expected", [(0, 3), (2, 2), (100, 0)])
def test_dual_four_way_isolation_and_cadence(config, monkeypatch, warmup, expected):
    config["actor_critic"]["ac_updates_per_wm_update"] = 3
    config["exploration"]["warmup_updates"] = warmup
    wm, task, exp, dual, replay, opts = dual_setup(config)
    explore_ac = dual["explorer_actor_critic"]
    initial_target = {k: v.clone() for k, v in explore_ac.target_critic.state_dict().items()}
    update_target = explore_ac.update_target
    target_updates = []
    def checked_target():
        before = {k: v.clone() for k, v in explore_ac.target_critic.state_dict().items()}
        critic = {k: v.clone() for k, v in explore_ac.critic.state_dict().items()}
        update_target()
        for key, value in explore_ac.target_critic.state_dict().items():
            torch.testing.assert_close(value, before[key] * explore_ac.ema_decay + critic[key] * (1 - explore_ac.ema_decay))
        target_updates.append(True)
    monkeypatch.setattr(explore_ac, "update_target", checked_target)
    modules = [wm, task, exp, explore_ac]
    counts = dict(encode=0, task=0, explorer=0)
    encode = wm.encode
    def counted(*a, **k):
        counts["encode"] += 1
        return encode(*a, **k)
    monkeypatch.setattr(wm, "encode", counted)
    # Clear all gradients after each optimizer step; subsequent checks detect new leaks.
    for opt, owner in zip(opts + [dual["explorer_actor_optimizer"], dual["explorer_critic_optimizer"]],
                          [wm, task, task, exp, explore_ac, explore_ac]):
        original = opt.step
        def checked(*a, _owner=owner, _step=original, **k):
            assert any(p.grad is not None for p in _owner.parameters())
            for other in modules:
                if other is not _owner:
                    assert all(p.grad is None for p in other.parameters())
            result = _step(*a, **k)
            for m in modules:
                m.zero_grad(set_to_none=True)
            return result
        monkeypatch.setattr(opt, "step", checked)
    for policy, name in ((task, "task"), (explore_ac, "explorer")):
        original = policy.imagine_rollout
        def check_rollout(*a, _name=name, _call=original, **k):
            counts[_name] += 1
            assert k["extrinsic_weight"] == (1 if _name == "task" else 0)
            assert k["explorer"] is (None if _name == "task" else exp)
            assert k["intrinsic_weight"] == (0 if _name == "task" else 0.02)
            assert not a[1].features().requires_grad
            other = explore_ac if _name == "task" else task
            other_buffers = {key: value.clone() for key, value in other.named_buffers()}
            result = _call(*a, **k)
            for key, value in other.named_buffers():
                assert torch.equal(value, other_buffers[key])
            return result
        monkeypatch.setattr(policy, "imagine_rollout", check_rollout)
    rows = train_dreamer.train_dreamer_updates(wm, task, replay, *opts[:3], config, 2,
        torch.device("cpu"), np.random.default_rng(42), explorer=exp,
        explorer_optimizer=opts[3], **dual)
    assert counts == dict(encode=2, task=6, explorer=expected)
    assert rows[-1]["ac_updates_done"] == 6
    assert rows[-1]["explorer_ac_updates_done"] == expected
    assert len(target_updates) == expected
    assert bool(explore_ac.return_ema_initialized) == bool(expected)
    if expected:
        assert any(not torch.equal(v, initial_target[k]) for k, v in explore_ac.target_critic.state_dict().items())
        assert explore_ac.return_ema_low != 0 and explore_ac.return_ema_high != 1
        assert explore_ac.return_ema_low != task.return_ema_low
        assert explore_ac.return_ema_high != task.return_ema_high
    else:
        assert explore_ac.return_ema_low == 0 and explore_ac.return_ema_high == 1
    assert all(row["intrinsic_bonus_mean"] == 0 for row in rows)
    # Chunk boundary must continue the modulo counter, including an odd starting count.
    dual["explorer_ac_updates_done"] = expected
    config["actor_critic"]["ac_updates_per_wm_update"] = 1
    rows = train_dreamer.train_dreamer_updates(wm, task, replay, *opts[:3], config, 1,
        torch.device("cpu"), np.random.default_rng(42), explorer=exp,
        explorer_optimizer=opts[3], ac_updates_done=7, explorer_updates_done=2, **dual)
    assert rows[-1]["explorer_ac_updates_done"] == expected + int(warmup <= 3)


@pytest.mark.parametrize("mode,prob,warm,trained,actions,kind", [
    ("handoff", 1., 2, 1, [1, 1, 2, 2], "handoff"),
    ("episode", 1., 2, 1, [1, 1, 1, 1], "explorer_only"),
    ("handoff", 0., 2, 1, [2, 2, 2, 2], "task_only"),
    ("handoff", 1., 1, 1, [2, 2, 2, 2], "task_only"),
    ("handoff", 1., 2, 0, [2, 2, 2, 2], "task_only"),
])
def test_decoupled_collection_continuity(config, mode, prob, warm, trained, actions, kind):
    class WM:
        def eval(self): pass
        def initial_state(self, n):
            self.initial_calls = getattr(self, "initial_calls", 0) + 1
            return 0
        def posterior_step(self, state, action, obs, sample):
            assert state == int(obs[0, 0, 0])
            return state + 1
    class Policy:
        def __init__(self, action): self.action, self.states = action, []
        def eval(self): self.evaluating = True
        def act(self, state, deterministic):
            assert self.evaluating
            assert not deterministic
            self.states.append(state)
            return torch.tensor(self.action)
    class Env:
        action_space = Namespace(n=7)
        def reset(self):
            self.actions = []
            return np.zeros((2, 2, 3)), {}
        def step(self, action):
            self.actions.append(action)
            t = len(self.actions)
            return np.full((2, 2, 3), t), float(t == 4), t == 4, False, {}
    wm, env, task, exp = WM(), Env(), Policy(2), Policy(1)
    cfg = dict(enabled=True, decoupled_actor=True, collection_mode=mode, explore_episode_prob=prob,
               handoff_min_steps=2, handoff_max_steps=2, warmup_updates=2)
    replay = ReplayBuffer(capacity_episodes=5, sequence_length=3, batch_size=2)
    stats = train_dreamer.collect_actor_steps(env, replay, wm, task, 4,
        random_action_fraction=0.0, rng=np.random.default_rng(0),
        exploration_config=cfg, explorer_actor_critic=exp, explorer_updates_done=warm,
        explorer_ac_updates_done=trained, schedule_rng=np.random.default_rng(7))
    assert env.actions == actions and wm.initial_calls == 1
    assert sorted(task.states + exp.states) == [1, 2, 3, 4]
    assert stats[kind + "_episodes"] == stats[kind + "_successes"] == 1
    assert stats["explorer_env_steps"] == actions.count(1)
    if warm >= 2 and trained:
        assert exp.evaluating


@pytest.mark.parametrize("legacy", ["none", "single", "dual"])
def test_dual_checkpoint_roundtrip(config, tmp_path, legacy, monkeypatch):
    wm, task, exp, dual, replay, opts = dual_setup(config)
    ac = dual["explorer_actor_critic"]
    assert any(not torch.equal(a, b) for a, b in zip(task.actor.parameters(), ac.actor.parameters()))
    out = ac.imagine_rollout(wm, wm.initial_state(2))
    for name in ("actor", "critic"):
        out[name + "_loss"].backward()
        dual["explorer_" + name + "_optimizer"].step()
    dual["explorer_ac_updates_done"] = 17
    saved_config = copy.deepcopy(config)
    extra = {}
    if legacy == "none": saved_config.pop("exploration")
    else: extra.update(explorer=exp, explorer_optimizer=opts[3])
    if legacy == "single": saved_config["exploration"].pop("decoupled_actor")
    if legacy == "dual": extra.update(dual)
    path = tmp_path / "dual.pt"
    schedule_rng = np.random.default_rng(13)
    schedule_rng.random(3)
    schedule_rng.integers(2, 5)  # Exercise the cached uint32 as well as the generator state.
    save_dreamer_checkpoint(path, wm, task, saved_config,
        metadata={"collection_schedule_rng": schedule_rng.bit_generator.state}, **extra)
    payload = torch.load(path, weights_only=True)
    restored_rng = np.random.default_rng()
    restored_rng.bit_generator.state = payload["metadata"]["collection_schedule_rng"]
    for _ in range(10):
        assert restored_rng.random() == schedule_rng.random()
        assert restored_rng.integers(2, 5) == schedule_rng.integers(2, 5)
    state = {}
    result = train_dreamer.load_dreamer_training_state(path, config, 7, torch.device("cpu"), exploration_state=state)
    checkpoint = load_dreamer_checkpoint(path, 7)
    assert len(result) == 7 and len(checkpoint) == 4
    assert_nested_equal(task.state_dict(), checkpoint[1].state_dict())
    assert state["explorer_ac_updates_done"] == (17 if legacy == "dual" else 0)
    for key in ("explorer_actor_optimizer", "explorer_critic_optimizer"):
        if legacy == "dual": assert_nested_equal(dual[key].state_dict(), state[key].state_dict())
        else: assert state[key].state_dict()["state"] == {}
    if legacy == "dual": assert_nested_equal(ac.state_dict(), state["explorer_actor_critic"].state_dict())
    else: assert "explorer_actor_critic_state" not in payload


def test_exp4b_config_and_network_blocked_dry_run(tmp_path, monkeypatch):
    import socket
    base = load_config("configs/dreamer/fourrooms_dreamer.yaml")
    path = Path("configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml")
    cfg = load_config(path)
    exp = cfg.pop("exploration")
    assert len(exp) == 17
    old = load_config("configs/dreamer/fourrooms_dreamer_exp4_curiosity.yaml")["exploration"]
    assert all(exp[k] == v for k, v in old.items())
    cfg["project"]["name"] = base["project"]["name"]
    assert cfg == base
    def forbidden(*a, **k): raise AssertionError("Network attempted")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    summary = runpod.run_remote_training(Namespace(
        remote_config=Path("configs/remote/runpod_dreamer.yaml"), config=path,
        output_dir=tmp_path / "dry", run_name="exp4b-dry", train_script=None,
        keep_pod=False, dry_run=True, api_key_env="RUNPOD_API_KEY", api_base=runpod.RUNPOD_API_BASE))
    assert summary["dry_run"] and path.name in summary["remote_training_script"]


@pytest.mark.parametrize("decoupled,random_fraction", [(False, 0.4), (True, 0.05), (True, 1.0)])
def test_disabled_collection_exact_legacy_rng(config, decoupled, random_fraction):
    wm, task, _ = models(config)
    class Env:
        action_space = Namespace(n=7)
        def reset(self):
            self.steps = 0
            return np.zeros((64, 64, 3), dtype=np.float32), {}
        def step(self, action):
            self.steps += 1
            return np.full((64, 64, 3), self.steps / 10, dtype=np.float32), 0., False, self.steps == 5, {}
    # Independent reference for the original single-policy collector's action and RNG order.
    torch.manual_seed(19)
    rng = np.random.default_rng(0)
    env = Env()
    expected = []
    random_actions = 0
    wm.eval()
    task.eval()
    with torch.no_grad():
        obs, _ = env.reset()
        state = wm.posterior_step(wm.initial_state(1), None, obs, sample=False)
        for t in range(5):
            if rng.random() < random_fraction:
                random_actions += 1
                action = int(rng.integers(0, 7))
            else:
                action = int(task.act(state, deterministic=False).item())
            expected.append(action)
            obs, *_ = env.step(action)
            if t < 4:
                state = wm.posterior_step(state, action, obs, sample=False)
    expected_torch = torch.get_rng_state()
    expected_numpy = copy.deepcopy(rng.bit_generator.state)
    torch.manual_seed(19)
    assert random_actions > 0
    rng = np.random.default_rng(0)
    schedule = np.random.default_rng(8)
    before_schedule = copy.deepcopy(schedule.bit_generator.state)
    replay = ReplayBuffer(capacity_episodes=5, sequence_length=3, batch_size=2)
    stats = train_dreamer.collect_actor_steps(Env(), replay, wm, task, 5, random_fraction, rng,
        exploration_config=dict(enabled=True, decoupled_actor=decoupled, explore_episode_prob=0.0),
        explorer_actor_critic=task, explorer_updates_done=1000, explorer_ac_updates_done=100,
        schedule_rng=schedule)
    assert replay.episodes[0].actions.tolist() == expected
    assert torch.equal(torch.get_rng_state(), expected_torch)
    assert_nested_equal(rng.bit_generator.state, expected_numpy)
    if decoupled:
        assert stats["task_only_episodes"] == 1 and stats["explorer_env_steps"] == 0
    else:
        assert_nested_equal(schedule.bit_generator.state, before_schedule)
        assert not any(k in stats for k in train_dreamer.COLLECTION_COUNTERS)


@pytest.mark.parametrize("episode_length,random_fraction", [(6, 0.0), (1, 0.0), (6, 1.0)])
def test_handoff_inclusive_bounds_early_end_and_random_phase_steps(episode_length, random_fraction):
    class WM:
        def eval(self): pass
        def initial_state(self, n): return 0
        def posterior_step(self, state, action, obs, sample): return state + 1
    class Policy:
        def __init__(self, action):
            self.action, self.calls, self.training = action, 0, True
        def eval(self): self.training = False
        def act(self, state, deterministic):
            assert not self.training and not deterministic
            self.calls += 1
            return torch.tensor(self.action)
    class Env:
        action_space = Namespace(n=7)
        def reset(self):
            self.t = 0
            return np.zeros((2, 2, 3)), {}
        def step(self, action):
            self.t += 1
            done = self.t == episode_length
            return np.zeros((2, 2, 3)), float(done), done, False, {}
    cfg = dict(enabled=True, decoupled_actor=True, warmup_updates=0,
               explore_episode_prob=1.0, handoff_min_steps=2, handoff_max_steps=4)
    rng, reference = np.random.default_rng(21), np.random.default_rng(21)
    sampled = []
    task, explorer = Policy(2), Policy(1)
    replay = ReplayBuffer(capacity_episodes=40, sequence_length=3, batch_size=2)
    for episode in range(30):
        reference.random()
        handoff = int(reference.integers(2, 5))
        sampled.append(handoff)
        stats = train_dreamer.collect_actor_steps(Env(), replay, WM(), task, episode_length,
            random_fraction, np.random.default_rng(episode), exploration_config=cfg,
            explorer_actor_critic=explorer, explorer_updates_done=1, explorer_ac_updates_done=1,
            schedule_rng=rng)
        assert stats["explorer_env_steps"] == min(handoff, episode_length)
        assert stats["handoff_episodes"] == stats["handoff_successes"] == 1
        if random_fraction == 0:
            assert replay.episodes[episode].actions.tolist() == (
                [1] * min(handoff, episode_length) + [2] * max(0, episode_length - handoff))
        else:
            assert task.calls == explorer.calls == 0
        assert not explorer.training
    assert set(sampled) == {2, 3, 4}


@pytest.mark.parametrize("key", ["enabled", "decoupled_actor"])
@pytest.mark.parametrize("value", ["false", 1, 0, None])
def test_explorer_checkpoint_loader_rejects_non_bool(config, key, value):
    from minidreamer.serialization import load_dreamer_explorer_actor_critic_from_payload
    wm, _, _ = models(config)
    config["exploration"].update(enabled=False, decoupled_actor=False)
    config["exploration"][key] = value
    with pytest.raises(ValueError, match=key):
        load_dreamer_explorer_actor_critic_from_payload({"config": config}, wm)


def test_exploration_progress_reports_explorer_health():
    row = dict(explorer_loss=0.4, intrinsic_bonus_mean=0.0,
               explorer_intrinsic_bonus_mean=0.0123, explorer_critic_value_mean=0.2345)
    progress = train_dreamer._exploration_progress(object(), row)
    assert "intr_bonus=0.0123" in progress and "exp_v=0.2345" in progress
    assert "intr_bonus=0.0567" in train_dreamer._exploration_progress(object(), {"intrinsic_bonus_mean": 0.0567})
    assert train_dreamer._exploration_progress(None, row) == ""


def test_dual_moves_before_load(config, monkeypatch):
    from minidreamer.serialization import load_dreamer_explorer_actor_critic_from_payload
    config["exploration"]["decoupled_actor"] = True
    wm, ac, _ = models(config)
    events = []
    move, load = DreamerActorCritic.to, DreamerActorCritic.load_state_dict
    def moved(self, device):
        events.append("move")
        return move(self, device)
    def loaded(self, state):
        events.append("load")
        return load(self, state)
    monkeypatch.setattr(DreamerActorCritic, "to", moved)
    monkeypatch.setattr(DreamerActorCritic, "load_state_dict", loaded)
    load_dreamer_explorer_actor_critic_from_payload(
        dict(config=config, explorer_actor_critic_state=ac.state_dict()), wm, device="cpu")
    assert events == ["move", "load"]
