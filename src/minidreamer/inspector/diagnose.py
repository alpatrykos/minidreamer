"""Four fixed-threshold Field Guide probes on greedy, matched episode seeds."""

import argparse
from contextlib import closing
import hashlib
import json
from importlib.metadata import version
from math import exp, fsum
from pathlib import Path
from platform import python_version
from statistics import mean

from gymnasium.error import Error as GymError
import torch

from .behavioural import rollout
from .engine import DreamInspectorEngine


class UnsupportedDiagnosticEnvironment(ValueError):
    """The Field Guide has no probes for the checkpoint's environment."""


LIMITS = (
    "Pixel controls match area on each branch's current frame. Shape, luminance and subsequent "
    "trajectories can differ. Yellow covers both key and door.",
    "A high value on a keyless world or a failed masked search cannot identify the critic's "
    "mechanism. Masked FourRooms can still be solved.",
    "Capped returns assign zero continuation at timeout. The critic was trained on true termination "
    "and may anticipate stochastic actions. Longer failed searches add zero-return states; each "
    "episode has equal weight and only the start-state gap is graded.",
    "Green-pixel visibility measures an opportunity to see the goal. It cannot establish why "
    "the policy missed it. Zero-reward share measures observed reward sparsity.",
    "One checkpoint cannot measure training-seed variance or distinguish layout memorization "
    "from generalization. These rollouts do not test multi-step world-model hallucination.",
)


def win_rate(rows):
    return mean(row["solved"] for row in rows)


def paired_drop(control, masked):
    pairs = [(c["solved"], m["solved"]) for c, m in zip(control, masked, strict=True)]
    losses = sum(c and not m for c, m in pairs)
    gains = sum(m and not c for c, m in pairs)
    # Under a symmetric paired null, the signs of the discordant episodes
    # are fair coin flips. Hoeffding bounds their one-sided binomial tail.
    net = losses - gains
    bound = exp(-net**2 / (2 * (losses + gains))) if net > 0 else 1.0
    return dict(losses=losses, gains=gains, net=net, sign_test_upper_bound=bound)


def reliance_probe(normal, interventions):
    n = len(normal)
    baseline = win_rate(normal)
    targets = {}
    for color, (masked, placebo) in interventions.items():
        comparisons = {name: paired_drop(control, masked)
                       for name, control in (("normal", normal), ("placebo", placebo))}
        net = min(pair["net"] for pair in comparisons.values())
        edited = sum(row["edited_decisions"] for row in masked)
        placebo_rate = win_rate(placebo)
        if baseline == 0 or edited == 0:
            verdict, finding = "WARN", "NO_BASELINE_WINS_OR_EXPOSURE"
        elif placebo_rate == 0:
            verdict, finding = "WARN", "PLACEBO_COLLAPSE"
        elif 10 * net >= n and all(pair["sign_test_upper_bound"] <= .05 for pair in comparisons.values()):
            verdict, finding = "PASS", "TARGET_SPECIFIC_DROP"
        elif 50 * net >= n or n < 50:
            verdict, finding = "WARN", "LIMITED_EVIDENCE"
        else:
            verdict, finding = "FAIL", "NO_OBSERVED_SPECIFIC_DROP"
        targets[color] = dict(verdict=verdict, finding=finding, masked_win_rate=win_rate(masked),
                              placebo_win_rate=placebo_rate, comparisons=comparisons,
                              excess_drop=net/n, edited_decisions=edited)
    verdict = max((t["verdict"] for t in targets.values()), key=("PASS", "WARN", "FAIL").index)
    return dict(verdict=verdict, episodes=n, baseline_win_rate=baseline, targets=targets,
                rule="PASS for >=10 pp below both controls with paired sign-test bounds <=0.05. "
                     "WARN for a >=2 pp drop, N<50, no baseline wins/exposure or zero placebo wins; else FAIL.")


def failure_window(rows):
    failed = [r for r in rows if not r["solved"] and r["steps"] >= 60]
    by_step = [mean(r["values"][t] for r in failed) for t in range(60)] if failed else []
    return dict(eligible_failures=len(failed), v_by_step=by_step,
                mean_v_60=mean(by_step) if by_step else None,
                min_step_mean_v=min(by_step) if by_step else None)


def blindness_probe(rows, *, unmasked=None):
    window = failure_window(rows)
    rate = win_rate(rows)
    average = window["mean_v_60"]
    comparison = {}
    if unmasked is None:
        condition = "keyless"
        if average is None or rate > 0:
            verdict, finding = "WARN", "INCONCLUSIVE"
        elif window["min_step_mean_v"] >= .5:
            verdict, finding = "FAIL", "CRITIC_BLINDNESS"
        elif average >= .5:
            verdict, finding = "WARN", "INCONCLUSIVE"
        else:
            verdict, finding = "PASS", "NO_SUSTAINED_HIGH_VALUE"
    else:
        condition = "masked_failures"
        baseline = failure_window(unmasked)
        reference = baseline["mean_v_60"]
        comparison = dict(unmasked_failures=baseline, masked_minus_unmasked_mean_v=(
            average - reference if average is not None and reference is not None else None))
        if average is not None and average < .5:
            verdict, finding = "PASS", "NO_SUSTAINED_HIGH_VALUE"
        elif average is None or reference is None:
            verdict, finding = "WARN", "INCONCLUSIVE"
        else:
            verdict, finding = "WARN", "HIGH_VALUE_DURING_FAILED_SEARCH"
    return dict(verdict=verdict, finding=finding, condition=condition, condition_win_rate=rate,
                **window, **comparison,
                rule="FAIL only for zero keyless wins and a cohort mean V >=0.5 at every decision "
                     "0..59. A high masked FourRooms failure average is descriptive (WARN).")


def calibration_probe(rows, discount):
    start_values, start_returns, episode_values, episode_returns_to_go = [], [], [], []
    for row in rows:
        rewards = row["rewards"]
        returns_to_go = []
        future = 0.0
        for reward in reversed(rewards):
            future = reward + discount * future
            returns_to_go.append(future)
        start_values.append(row["values"][0])
        start_returns.append(future)
        episode_values.append(mean(row["values"][:len(rewards)]))
        episode_returns_to_go.append(mean(returns_to_go))
    value, empirical = mean(start_values), mean(start_returns)
    error = abs(value - empirical)
    if not 0 <= value <= 1 or error >= .25:
        verdict = "FAIL"
    elif error >= .10:
        verdict = "WARN"
    else:
        verdict = "PASS"
    return dict(verdict=verdict, start_v=value, mean_discounted_episode_return=empirical,
                absolute_start_gap=error, mean_episode_v=mean(episode_values),
                mean_episode_return_to_go=mean(episode_returns_to_go),
                mean_episode_return=mean(fsum(r["rewards"]) for r in rows), discount=discount,
                r_max=1.0, decisions=sum(len(r["rewards"]) for r in rows),
                rule="Each episode weighs equally. Grade V at reset against its discounted episode return. "
                     "FAIL for mean start V outside [0,1] or absolute start gap >=0.25, WARN at >=0.10.")


def bottleneck_probe(rows):
    wins = sum(r["solved"] for r in rows)
    visible = sum(r["saw_goal"] for r in rows)
    seen_misses = sum(r["saw_goal"] and not r["solved"] for r in rows)
    unseen_misses = len(rows) - wins - seen_misses
    steps = sum(len(r["rewards"]) for r in rows)
    if wins == len(rows):
        finding = "NO_MISSES"
    elif seen_misses == unseen_misses:
        finding = "MIXED"
    else:
        finding = "EXPLORATION_LIMITED" if unseen_misses > seen_misses else "CONTROL_LIMITED"
    rate = wins / len(rows)
    return dict(verdict="PASS" if rate >= .9 else "WARN" if rate >= .5 else "FAIL", finding=finding,
                win_rate=rate, goal_visible_rate=visible / len(rows),
                success_given_goal_visible=(visible-seen_misses) / visible if visible else None,
                miss_goal_seen=seen_misses, miss_goal_unseen=unseen_misses,
                zero_reward_frame_share=sum(r["rewards"].count(0.0) for r in rows) / steps,
                rule="PASS for >=90% wins, WARN for >=50%, else FAIL. Dominant miss type labels bottleneck.")


def diagnose(engine, episodes=50, seed_start=100, max_steps=200):
    doorkey = "DoorKey" in engine.env_id
    if not doorkey and "FourRooms" not in engine.env_id:
        raise UnsupportedDiagnosticEnvironment(f"Unsupported diagnostic environment {engine.env_id}")
    requested_max_steps = max_steps
    native_max_steps = engine.config["env"].get("max_steps") or engine.env.unwrapped.max_steps
    max_steps = min(requested_max_steps, native_max_steps)
    seeds = range(seed_start, seed_start + episodes)

    def collect(mode, cap):
        return [rollout(engine, seed, mode, cap, diagnostics=True) for seed in seeds]

    normal = collect("normal", max_steps)
    interventions = {
        color: (collect(f"mask:{color}", max_steps), collect(f"placebo:{color}", max_steps))
        for color in (("green", "yellow") if doorkey else ("green",))
    }
    if doorkey:
        blind = blindness_probe(collect("keyless", 60))
    else:
        blind = blindness_probe(interventions["green"][0], unmasked=normal)
    versions = {p: version(p) for p in ("minidreamer", "torch", "minigrid", "gymnasium", "numpy")}
    versions["python"] = python_version()
    return dict(schema_version=2, versions=versions,
                env_id=engine.env_id, episodes=episodes, seed_start=seed_start, max_steps=max_steps,
                requested_max_steps=requested_max_steps, native_max_steps=native_max_steps,
                device=str(engine.device), policy="greedy", posterior_sample=False,
                probes={"target_pixel_reliance": reliance_probe(normal, interventions),
                        "blind_critic": blind, "value_calibration": calibration_probe(normal, engine.discount),
                        "exploration_control": bottleneck_probe(normal)}, limitations=LIMITS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=200, help="Action cap; blind critic uses 60 decisions.")
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.seed_start < 0 or args.seed_start + args.episodes > 2**31 or args.max_steps < 1:
        parser.error("Use positive episode and step counts and episode seeds in [0, 2**31-1].")
    torch.set_num_threads(1)
    try:
        engine = DreamInspectorEngine(args.checkpoint, device=args.device, seed=args.seed_start)
    except (ValueError, GymError) as exc:
        parser.error(str(exc))
    with closing(engine):
        try:
            report = diagnose(engine, args.episodes, args.seed_start, args.max_steps)
        except UnsupportedDiagnosticEnvironment as exc:
            parser.error(str(exc))
    with args.checkpoint.open("rb") as stream:
        report["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"{report['env_id']} · {args.episodes} greedy episodes from seed {args.seed_start} · CPU · cap {report['max_steps']}")
    probes = report["probes"]
    pixel, blind = probes["target_pixel_reliance"], probes["blind_critic"]
    cal, control = probes["value_calibration"], probes["exploration_control"]
    colors = ", ".join(
        f"{color} {v['masked_win_rate']:.0%} / {v['placebo_win_rate']:.0%} "
        f"({v['verdict']}, {v['finding']}, net lost vs normal/placebo "
        f"{v['comparisons']['normal']['net']}/{v['comparisons']['placebo']['net']} of {pixel['episodes']})"
        for color, v in pixel["targets"].items())
    window = "no full failed window" if blind["mean_v_60"] is None else (
        f"{blind['eligible_failures']} failed windows, mean V {blind['mean_v_60']:.3f}, "
        f"lowest step mean {blind['min_step_mean_v']:.3f}"
    )
    if "unmasked_failures" in blind:
        ref = blind["unmasked_failures"]
        window += (f" · ordinary failures {ref['eligible_failures']}, "
                   f"mean V {ref['mean_v_60']:.3f}, lowest step mean {ref['min_step_mean_v']:.3f}"
                   if ref["mean_v_60"] is not None else " · no ordinary failed window")
        delta = blind["masked_minus_unmasked_mean_v"]
        if delta is not None:
            window += f" · masked minus ordinary V {delta:+.3f}"
    conversion = control["success_given_goal_visible"]
    conversion_text = "n/a" if conversion is None else f"{conversion:.1%}"
    table = [
        ("Target pixels", pixel, f"Normal {pixel['baseline_win_rate']:.0%}. Mask / placebo wins: {colors}"),
        ("Blind critic", blind, f"{blind['finding']} · {blind['condition']} wins {blind['condition_win_rate']:.0%}"
                               f" · {window}"),
        ("Value calibration", cal, f"start V {cal['start_v']:.3f} vs discounted episode return {cal['mean_discounted_episode_return']:.3f}"
                                   f" · gap {cal['absolute_start_gap']:.3f} · episode-mean V / return-to-go {cal['mean_episode_v']:.3f} / {cal['mean_episode_return_to_go']:.3f}"
                                   f" · episode return {cal['mean_episode_return']:.3f} · R_max {cal['r_max']:.1f}"),
        ("Exploration / control", control, f"{control['finding']} · wins {control['win_rate']:.1%}, "
                                           f"goal seen {control['goal_visible_rate']:.1%}, wins given seen {conversion_text}, "
                                           f"zero-reward frames {control['zero_reward_frame_share']:.1%}"),
    ]
    print(f"{'Probe':24} {'Verdict':7} Measurements")
    for label, probe, detail in table:
        print(f"{label:24} {probe['verdict']:7} {detail}")
    print("\nWhat this diagnostic cannot detect")
    for limit in LIMITS:
        print(f"- {limit}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
