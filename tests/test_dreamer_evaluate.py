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
    assert [ep["seed"] for ep in data["episodes"]] == [108, 100, 106]
    win, other, miss = data["episodes"]
    assert win["success"] and other["success"]
    assert win["best_counterfactual_v_drop"]["delta_v_task"] < -0.3
    assert not miss["success"] and not miss["ever_goal_visible"]
    scripts = re.findall(r'<script>(.*?)</script>', html, re.S)
    assert scripts
    js = tmp_path / "demo.js"
    js.write_text("\n".join(scripts))
    subprocess.run(["node", "--check", str(js)], check=True)
