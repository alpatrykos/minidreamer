import hashlib
import json
from importlib.metadata import version
import subprocess
import sys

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


def test_reliance_distinguishes_paired_evidence_from_small_samples_and_placebo_collapse():
    wins, misses = [row(won=True)] * 10, [row()] * 10
    small = battery.reliance_probe(wins, {"green": (wins[1:] + misses[:1], wins)})
    target = small["targets"]["green"]
    assert target["verdict"] == "WARN" and target["comparisons"]["normal"]["losses"] == 1
    assert target["comparisons"]["normal"]["sign_test_upper_bound"] > .05
    collapse = battery.reliance_probe(wins, {"yellow": (misses, misses)})
    assert collapse["verdict"] == "WARN" and collapse["targets"]["yellow"]["finding"] == "PLACEBO_COLLAPSE"
    # Same ten-point drop as a clean 10/100 loss, but 40 opposite-direction pairs per side.
    masked = [row()] * 50 + [row(won=True)] * 40 + [row()] * 10
    normal = [row(won=True)] * 50 + [row()] * 50
    noisy = battery.reliance_probe(normal, {"green": (masked, normal)})["targets"]["green"]
    assert (noisy["comparisons"]["normal"]["losses"], noisy["comparisons"]["normal"]["gains"]) == (50, 40)
    assert noisy["verdict"] == "WARN"


def test_blind_critic_window_excludes_terminal_and_requires_sustained_value():
    r = row()
    result = battery.blindness_probe([r])
    assert result["verdict"] == "FAIL" and result["finding"] == "CRITIC_BLINDNESS"
    assert result["v_by_step"] == [.5] * 60
    r["values"][0:2] = [.4, .6]
    assert battery.blindness_probe([r])["verdict"] == "WARN"
    assert battery.blindness_probe([row(value=.1)])["verdict"] == "PASS"
    assert battery.blindness_probe([row(steps=59)], unmasked=[row()])["verdict"] == "WARN"
    p = battery.blindness_probe([row(won=True), row(value=.6)], unmasked=[row(value=.6)])
    assert (p["verdict"], p["finding"]) == ("WARN", "HIGH_VALUE_DURING_FAILED_SEARCH")
    assert p["masked_minus_unmasked_mean_v"] == 0 and p["unmasked_failures"]["eligible_failures"] == 1
    assert p["eligible_failures"] == 1 and p["condition_win_rate"] == .5


@pytest.mark.parametrize("value, verdict, finding", [
    (.49, "PASS", "NO_SUSTAINED_HIGH_VALUE"), (.5, "WARN", "INCONCLUSIVE"),
])
def test_masked_failure_value_without_ordinary_failures(value, verdict, finding):
    probe = battery.blindness_probe([row(value=value)], unmasked=[row(won=True)])
    assert (probe["verdict"], probe["finding"]) == (verdict, finding)
    assert probe["masked_minus_unmasked_mean_v"] is None


@pytest.mark.parametrize("v, expected", [(0, "PASS"), (.10, "WARN"), (.25, "FAIL"),
                                          (-.01, "FAIL"), (1.01, "FAIL")])
def test_calibration_thresholds(v, expected):
    assert battery.calibration_probe([row(value=v)], discount=.9)["verdict"] == expected


def test_calibration_compares_matching_decision_states():
    p = battery.calibration_probe([row(steps=2, reward=1, value=.75)], discount=.5)
    assert p["mean_episode_return_to_go"] == p["mean_episode_v"] == .75
    assert p["start_v"] == .75 and p["mean_discounted_episode_return"] == .5
    assert p["verdict"] == "FAIL"
    assert p["mean_episode_return"] == 1 and p["decisions"] == 2


def test_calibration_gives_a_short_win_and_a_long_timeout_equal_weight():
    win = row(won=True, steps=1, reward=1, value=1)
    for cap in (200, 640):
        failure = row(steps=cap, value=.5)
        failure["values"][0] = 0
        report = battery.calibration_probe([win, failure], discount=.99)
        assert report["start_v"] == report["mean_discounted_episode_return"] == .5
        assert report["absolute_start_gap"] == 0 and report["verdict"] == "PASS"
        assert report["mean_episode_return_to_go"] == .5
        assert report["mean_episode_v"] == pytest.approx((1 + .5 * (cap - 1) / cap) / 2)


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


def test_doorkey_cli_runs_keyless_and_both_colour_controls(tmp_path):
    checkpoint = _make_gaussian_mse_checkpoint(tmp_path, "MiniGrid-DoorKey-6x6-v0")
    dst = tmp_path / "doorkey.json"
    proc = subprocess.run([sys.executable, "-m", "minidreamer.inspector.diagnose", "--checkpoint",
                           str(checkpoint), "--episodes", "2", "--max-steps", "4", "--json-out", str(dst)],
                          check=True, capture_output=True, text=True)
    report = json.loads(dst.read_text())
    assert report["env_id"] == "MiniGrid-DoorKey-6x6-v0"
    assert report["schema_version"] == 2 and report["versions"]["torch"] == version("torch")
    assert report["versions"]["python"] == sys.version.split()[0]
    assert set(report["versions"]) == {"python", "minidreamer", "torch", "gymnasium", "minigrid", "numpy"}
    assert report["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert (report["requested_max_steps"], report["max_steps"], report["native_max_steps"]) == (4, 4, 360)
    blind = report["probes"]["blind_critic"]
    assert blind["condition"] == "keyless" and blind["condition_win_rate"] == 0
    assert blind["eligible_failures"] == 2 and len(blind["v_by_step"]) == 60
    targets = report["probes"]["target_pixel_reliance"]["targets"]
    assert set(targets) == {"green", "yellow"}
    for color, target in targets.items():
        assert color in proc.stdout
        assert set(target["comparisons"]) == {"normal", "placebo"}


def test_cli_reports_effective_fourrooms_cap_and_rejects_unsupported_env(tmp_path, capsys):
    dst = tmp_path / "fourrooms.json"
    battery.main(["--checkpoint", str(_make_gaussian_mse_checkpoint(tmp_path)),
                  "--episodes", "1", "--max-steps", "200", "--json-out", str(dst)])
    report = json.loads(dst.read_text())
    assert (report["requested_max_steps"], report["max_steps"], report["native_max_steps"]) == (200, 100, 100)
    checkpoint = _make_gaussian_mse_checkpoint(tmp_path, "MiniGrid-Empty-8x8-v0")
    with pytest.raises(SystemExit) as exc:
        battery.main(["--checkpoint", str(checkpoint)])
    assert exc.value.code == 2 and "Unsupported diagnostic environment MiniGrid-Empty-8x8-v0" in capsys.readouterr().err


def test_cli_preserves_rollout_errors(tmp_path, monkeypatch):
    def failed_rollout(*args, **kwargs):
        raise ValueError("Insufficient non-object pixels for matched placebo")

    monkeypatch.setattr(battery, "rollout", failed_rollout)
    with pytest.raises(ValueError, match="Insufficient non-object pixels"):
        battery.main(["--checkpoint", str(_make_gaussian_mse_checkpoint(tmp_path))])


@pytest.mark.parametrize("option", [("--seed-start", "-1"), ("--episodes", "0"), ("--max-steps", "0")])
def test_bad_arguments_are_rejected_before_loading_weights(option):
    with pytest.raises(SystemExit):
        battery.main(["--checkpoint", "unused", *option])
