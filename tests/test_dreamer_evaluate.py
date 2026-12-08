import json
import re
import subprocess
from pathlib import Path

import pytest

from evaluate import main, build_arg_parser
from test_dream_inspector import _make_discrete_twohot_checkpoint, _make_gaussian_mse_checkpoint


@pytest.mark.parametrize("factory", [_make_discrete_twohot_checkpoint, _make_gaussian_mse_checkpoint])
@pytest.mark.parametrize("mode", ["greedy", "stoch", "both"])
def test_dreamer_modes_and_json(tmp_path, capsys, factory, mode):
    checkpoint = factory(tmp_path)
    output = tmp_path / "nested" / "metrics.json"
    args = ["dreamer", "--checkpoint", str(checkpoint), "--episodes", "2",
            "--mode", mode, "--json-out", str(output)]
    main(args)
    first = json.loads(output.read_text())
    printed = capsys.readouterr().out
    main(args)
    assert first == json.loads(output.read_text())
    assert first["protocol"]["sample"] is False
    assert first["protocol"]["random_action_fraction"] == 0
    assert first["architecture"]["action_dim"] == 7
    assert set(first["metrics"]) == ({"greedy", "stoch"} if mode == "both" else {mode})
    for selected, metrics in first["metrics"].items():
        assert f"{selected}:" in printed
        assert metrics["episodes"] == 2
        assert metrics["win_rate"] == metrics["wins"] / 2
        for key in ("goal_visible_rate", "no_op_rate", "win_rate"):
            assert 0 <= metrics[key] <= 1
        assert metrics["mean_episode_length"] > 0
    # Each mode resets its RNG even when invoked alongside the other mode.
    if mode == "both":
        main([*args, "--mode", "stoch"])
        assert first["metrics"]["stoch"] == json.loads(output.read_text())["metrics"]["stoch"]


@pytest.mark.parametrize("extra", [["--episodes", "0"], ["--episodes", "-1"],
    ["--seed-start", "-1"], ["--seed-start", str(2**31)], ["--mode", "invalid"],
    ["--device", "invalid"], ["--torch-seed", "-1"]])
def test_invalid_arguments(extra):
    with pytest.raises(SystemExit):
        main(["dreamer", "--checkpoint", "unused.pt", *extra])


def test_missing_checkpoint_and_existing_commands():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["dreamer"])
    for command in ("random", "planner", "world-model"):
        args = [command, "--config", "config.yaml"]
        if command != "random":
            args += ["--checkpoint", "weights.pt"]
        if command == "world-model":
            args += ["--replay-dir", "replay"]
        assert parser.parse_args(args).command == command


def test_published_demo_integrity(tmp_path):
    root = Path(__file__).resolve().parents[1]
    path = root / "docs/index.html"
    assert path.stat().st_size <= 3_000_000
    assert (root / "docs/.nojekyll").read_bytes() == b""
    html = path.read_text()
    assert not re.search(r'<(?:script|link)[^>]+(?:https?:)?//', html, re.I)
    data = json.loads(re.search(r'<script id="minidreamer-replay-data" type="application/json">(.*?)</script>', html, re.S)[1])
    if data.get("encoding") == "gzip-base64":
        import gzip
        import base64
        data = json.loads(gzip.decompress(base64.b64decode(data["payload"])))
    assert [ep["seed"] for ep in data["episodes"]] == [108, 100, 106, 109, 102, 104]
    win, other, miss = data["episodes"][:3]
    for ep, length in zip(data["episodes"][3:], (22, 28, 13)):
        assert ep["success"] and ep["length"] == length
        assert set(ep["persistent_rollouts"]) == {"green", "yellow"}
        assert len(ep["steps"][0]["normal"]["dream"]["sampled_branches"]) == 3
    assert win["success"] and other["success"]
    assert win["best_counterfactual_v_drop"]["delta_v_task"] < -0.3
    assert not miss["success"] and not miss["ever_goal_visible"]
    scripts = re.findall(r'<script>(.*?)</script>', html, re.S)
    assert scripts
    js = tmp_path / "demo.js"
    js.write_text("\n".join(scripts))
    subprocess.run(["node", "--check", str(js)], check=True)
def test_doorkey_config_bootstrap_and_two_updates(tmp_path):
    import copy
    import numpy as np
    import torch
    from minidreamer.config import load_config
    from minidreamer.envs.make_env import make_env_from_config
    from minidreamer.data.collect_random import collect_bootstrap_dataset
    from minidreamer.models.world_model import WorldModel
    from minidreamer.models.actor_critic import DreamerActorCritic
    from train_dreamer import train_dreamer_updates

    root = Path(__file__).resolve().parents[1]
    base = load_config(root / "configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml")
    config = load_config(root / "configs/dreamer/doorkey_6x6_exp5b2_zero_retune.yaml")
    expected = copy.deepcopy(base)
    expected["project"]["name"] = config["project"]["name"]
    expected["env"]["id"] = config["env"]["id"]
    expected["collection"]["bootstrap_fallback_policy"] = "random"
    assert config == expected
    env = make_env_from_config(config, seed=0)
    try:
        assert env.unwrapped.max_steps == 360 and env.action_space.n == 7
        env.reset(seed=0)
        for action in (3, 5):
            obs, *_ = env.step(action)
            assert obs.shape == (64, 64, 3)
    finally:
        env.close()
    # Tiny smoke changes only a local copy; the pre-registration stays untouched.
    config["model"].update(embedding_dim=16, deter_dim=16, hidden_dim=16, stoch_categories=4, stoch_classes=4)
    config["actor_critic"].update(hidden_dim=16, horizon=3, imagine_batch_size=4)
    config["replay"].update(batch_size=2, sequence_length=3)
    config["exploration"]["enabled"] = False
    config["collection"].update(bootstrap_env_steps=0, bootstrap_env_step_cap=1, bootstrap_success_threshold=100)
    replay, summary = collect_bootstrap_dataset(config)
    actions = np.concatenate([ep.actions for ep in replay.episodes.values()])
    assert 3 in actions and 5 in actions
    assert summary["restricted_random_fallback"]["env_steps"] > 0
    wm = WorldModel.from_config(config, 7)
    ac = DreamerActorCritic.from_config(config, 7)
    rows = train_dreamer_updates(wm, ac, replay, torch.optim.Adam(wm.parameters()),
        torch.optim.Adam(ac.actor.parameters()), torch.optim.Adam(ac.critic.parameters()),
        config, 2, torch.device("cpu"), np.random.default_rng(42))
    assert len(rows) == 2
    assert all(np.isfinite(v) for row in rows for v in row.values())


def test_doorkey_evaluation_progress(tmp_path):
    from minidreamer.evaluation import evaluate_dreamer_checkpoint
    result = evaluate_dreamer_checkpoint(_make_discrete_twohot_checkpoint(tmp_path),
        env_id="MiniGrid-DoorKey-6x6-v0", episodes=1, mode="greedy", device="cpu")
    assert result["protocol"]["max_steps"] == 360
    metrics = result["metrics"]["greedy"]
    for key in ("key_picked_rate", "door_opened_rate"):
        assert 0 <= metrics[key] <= 1
    assert isinstance(metrics["task_critic_V"], float)


@pytest.mark.parametrize("split,start", [("validation", 100), ("sealed", 1000)])
def test_named_splits_route_exact_episode_range(monkeypatch, tmp_path, split, start):
    def fake(checkpoint, *, seed_start, episodes, **options):
        assert (seed_start, episodes) == (start, 200)
        assert options["device"] == "cpu" and options["mode"] == "both" and options["torch_seed"] == 0
        return {"protocol": {"seed_start": seed_start}, "metrics": {}}
    monkeypatch.setattr("minidreamer.evaluation.evaluate_dreamer_checkpoint", fake)
    out = tmp_path / "out.json"
    main(["dreamer", "--checkpoint", "unused", "--split", split, "--json-out", str(out)])
    assert json.loads(out.read_text())["protocol"] == {"seed_start": start, "split": split}


@pytest.mark.parametrize("extra", [("--episodes", "199"), ("--seed-start", "1000")])
def test_named_splits_reject_partial_or_conflicting_ranges(extra):
    with pytest.raises(SystemExit):
        main(["dreamer", "--checkpoint", "unused", "--split", "sealed", *extra])

@pytest.mark.parametrize("threads, expected", [([], []), (["--threads", "1"], [1])])
def test_cpu_thread_setting_is_opt_in(monkeypatch, threads, expected):
    calls = []
    monkeypatch.setattr("torch.set_num_threads", calls.append)
    monkeypatch.setattr("minidreamer.evaluation.evaluate_dreamer_checkpoint",
                        lambda *args, **kwargs: {"protocol": {}, "metrics": {}})
    main(["dreamer", "--checkpoint", "unused", *threads])
    assert calls == expected
