import json

import pytest

from minidreamer.inspector import diagnose as battery
from test_dream_inspector import _make_gaussian_mse_checkpoint


def row(*, won=False, seen=False, steps=60, value=.5, reward=0):
    return {"solved": won, "steps": steps, "saw_goal": seen, "edited_decisions": steps,
            "values": [value] * steps + [99.0], "rewards": [0.0] * (steps-1) + [reward]}


@pytest.mark.parametrize("target, placebo, expected", [
    (90, 100, "PASS"), (98, 100, "WARN"), (99, 100, "FAIL"), (80, 80, "FAIL"),
])
def test_persistent_target_needs_drop_under_both_controls(target, placebo, expected):
    def cohort(wins):
        return [row(won=i < wins) for i in range(100)]
    p = battery.reliance_probe(cohort(100), {"green": (cohort(target), cohort(placebo))})
    assert p["verdict"] == expected
    assert p["targets"]["green"]["masked_win_rate"] == target / 100


def test_reliance_without_exposure_or_baseline_wins_is_inconclusive():
    no_exposure = dict(row(), edited_decisions=0)
    for normal, masked in ((row(won=True), no_exposure), (row(), row())):
        assert battery.reliance_probe([normal], {"green": ([masked], [row()])})["verdict"] == "WARN"


def test_blind_critic_window_excludes_terminal_and_requires_sustained_value():
    r = row()
    result = battery.blindness_probe([r], "keyless")
    assert result["verdict"] == "FAIL" and result["finding"] == "CRITIC_BLINDNESS"
    assert result["v_by_step"] == [.5] * 60
    r["values"][0:2] = [.4, .6]
    assert battery.blindness_probe([r], "keyless")["verdict"] == "WARN"
    assert battery.blindness_probe([row(value=.1)], "keyless")["verdict"] == "PASS"
    assert battery.blindness_probe([row(steps=59)], "masked_failures")["verdict"] == "WARN"
    p = battery.blindness_probe([row(won=True), row()], "masked_failures")
    assert p["eligible_failures"] == 1 and p["condition_win_rate"] == .5


@pytest.mark.parametrize("v, expected", [(0, "PASS"), (.10, "WARN"), (.25, "FAIL"),
                                          (-.01, "FAIL"), (1.01, "FAIL")])
def test_calibration_thresholds(v, expected):
    assert battery.calibration_probe([row(value=v)], discount=.9)["verdict"] == expected


def test_calibration_compares_matching_decision_states():
    p = battery.calibration_probe([row(steps=2, reward=1, value=.75)], discount=.5)
    assert p["mean_discounted_return_to_go"] == p["task_critic_V"] == .75
    assert p["mean_episode_return"] == 1 and p["decisions"] == 2


def test_bottleneck_counts_visibility_and_actual_zero_reward_steps():
    rows = [row(won=True, seen=True, steps=1, reward=.9), row(steps=2), row(seen=True, steps=3)]
    p = battery.bottleneck_probe(rows)
    assert (p["finding"], p["verdict"]) == ("MIXED", "FAIL")
    assert p["zero_reward_frame_share"] == 5/6
    assert p["win_rate"] == 1/3 and p["goal_visible_rate"] == 2/3 and p["success_given_goal_visible"] == .5
    assert battery.bottleneck_probe(rows[:-1])["finding"] == "EXPLORATION_LIMITED"
    assert battery.bottleneck_probe(rows[::2])["finding"] == "CONTROL_LIMITED"
    assert battery.bottleneck_probe([row()])["success_given_goal_visible"] is None
    assert battery.bottleneck_probe(rows[:1])["verdict"] == "PASS"


def test_synthetic_fourrooms_cli_and_json_are_repeatable(tmp_path, capsys):
    path = tmp_path / "report.json"
    args = ["--checkpoint", str(_make_gaussian_mse_checkpoint(tmp_path)), "--episodes", "2",
            "--seed-start", "108", "--max-steps", "4", "--json-out", str(path)]
    battery.main(args)
    first = path.read_text()
    battery.main(args)
    assert path.read_text() == first
    report = json.loads(first)
    assert report["probes"]["blind_critic"]["condition"] == "masked_failures"
    assert set(report["probes"]["target_pixel_reliance"]["targets"]) == {"green"}
    assert report["probes"]["value_calibration"]["decisions"] <= 8
    assert "What this diagnostic cannot detect" in capsys.readouterr().out


@pytest.mark.parametrize("option", [("--seed-start", "-1"), ("--episodes", "0"), ("--max-steps", "0")])
def test_bad_arguments_are_rejected_before_loading_weights(option):
    with pytest.raises(SystemExit):
        battery.main(["--checkpoint", "unused", *option])
