"""Four fixed-threshold Field Guide probes on greedy, matched episode seeds."""

import argparse
import hashlib
import json
from math import fsum
from pathlib import Path
from statistics import mean

import torch

from .behavioural import rollout
from .engine import DreamInspectorEngine

LIMITS = (
    "Pixel controls match area on each branch's current frame. Shape, luminance and subsequent "
    "trajectories can differ. Yellow covers both key and door.",
    "A high value on a keyless world or a failed masked search cannot identify the critic's "
    "mechanism. Masked FourRooms can still be solved.",
    "Calibration averages can hide state-specific errors. Capped returns omit rewards after "
    "the cap, and the critic may anticipate stochastic future actions.",
    "Green-pixel visibility measures an opportunity to see the goal. It cannot establish why "
    "the policy missed it. Zero-reward share measures observed reward sparsity.",
    "One checkpoint cannot measure training-seed variance or distinguish layout memorization "
    "from generalization. These rollouts do not test multi-step world-model hallucination.",
)


def win_rate(rows):
    return mean(row["solved"] for row in rows)


def reliance_probe(normal, interventions):
    baseline = win_rate(normal)
    targets = {}
    for color, (masked, placebo) in interventions.items():
        masked_rate, placebo_rate = win_rate(masked), win_rate(placebo)
        # Compare with BOTH controls: an unusually successful placebo alone
        # cannot establish that the mask impaired the baseline.
        excess = min(baseline, placebo_rate) - masked_rate
        edited = sum(row["edited_decisions"] for row in masked)
        if baseline == 0 or edited == 0:
            verdict = "WARN"
        elif excess >= .10 - 1e-12:
            verdict = "PASS"
        elif excess >= .02 - 1e-12:
            verdict = "WARN"
        else:
            verdict = "FAIL"
        targets[color] = dict(verdict=verdict, masked_win_rate=masked_rate, placebo_win_rate=placebo_rate,
                              excess_drop=excess, edited_decisions=edited)
    verdict = max((t["verdict"] for t in targets.values()), key=("PASS", "WARN", "FAIL").index)
    return dict(verdict=verdict, baseline_win_rate=baseline, targets=targets,
                rule="PASS for >=10 pp below both controls, WARN for >=2 pp or no wins/exposure, else FAIL.")


def blindness_probe(rows, condition):
    # Exclude terminal states. FourRooms uses failed masked episodes only;
    # every keyless DoorKey episode is eligible for the full 60-step window.
    failed = [r for r in rows if not r["solved"] and r["steps"] >= 60]
    by_step = [mean(r["values"][t] for r in failed) for t in range(60)] if failed else []
    rate = win_rate(rows)
    blind = bool(by_step and min(by_step) >= .5 and (condition == "masked_failures" or rate == 0))
    if blind:
        verdict, finding = "FAIL", "CRITIC_BLINDNESS"
    elif not by_step or mean(by_step) >= .5 or (condition == "keyless" and rate > 0):
        verdict, finding = "WARN", "INCONCLUSIVE"
    else:
        verdict, finding = "PASS", "NO_SUSTAINED_HIGH_VALUE"
    return dict(verdict=verdict, finding=finding, condition=condition, condition_win_rate=rate,
                eligible_failures=len(failed), v_by_step=by_step, mean_v_60=mean(by_step) if by_step else None,
                min_step_mean_v=min(by_step) if by_step else None,
                rule="FAIL when the failed cohort mean V stays >=0.5 at every decision 0..59. "
                     "WARN for a missing window, high window average alone, or a keyless win.")


def calibration_probe(rows, discount):
    # Compare values and discounted Monte Carlo returns at exactly the same
    # pre-action states, excluding the posterior after termination.
    value_sum = return_sum = 0.0
    decisions = 0
    for row in rows:
        rewards = row["rewards"]
        value_sum += fsum(row["values"][:len(rewards)])
        decisions += len(rewards)
        future = 0.0
        for reward in reversed(rewards):
            future = reward + discount * future
            return_sum += future
    value, empirical = value_sum / decisions, return_sum / decisions
    error = abs(value - empirical)
    if not 0 <= value <= 1 or error >= .25:
        verdict = "FAIL"
    elif error >= .10:
        verdict = "WARN"
    else:
        verdict = "PASS"
    return dict(verdict=verdict, task_critic_V=value, mean_discounted_return_to_go=empirical,
                mean_episode_return=mean(sum(r["rewards"]) for r in rows), discount=discount,
                absolute_gap=error, r_max=1.0, decisions=decisions,
                rule="FAIL for mean V outside [0,1] or absolute gap >=0.25, WARN for gap >=0.10.")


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
        raise ValueError(f"Unsupported diagnostic environment {engine.env_id}")
    seeds = range(seed_start, seed_start + episodes)

    def collect(mode, cap):
        return [rollout(engine, seed, mode, cap, diagnostics=True) for seed in seeds]

    normal = collect("normal", max_steps)
    interventions = {
        color: (collect(f"mask:{color}", max_steps), collect(f"placebo:{color}", max_steps))
        for color in (("green", "yellow") if doorkey else ("green",))
    }
    if doorkey:
        blind = blindness_probe(collect("keyless", 60), "keyless")
    else:
        masked = interventions["green"][0] if max_steps >= 60 else collect("mask:green", 60)
        blind = blindness_probe(masked, "masked_failures")
    return dict(env_id=engine.env_id, episodes=episodes, seed_start=seed_start, max_steps=max_steps,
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
    engine = DreamInspectorEngine(args.checkpoint, device=args.device, seed=args.seed_start)
    try:
        report = diagnose(engine, args.episodes, args.seed_start, args.max_steps)
    finally:
        engine.close()
    with args.checkpoint.open("rb") as stream:
        report["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"{report['env_id']} · {args.episodes} greedy episodes from seed {args.seed_start} · CPU")
    probes = report["probes"]
    pixel, blind = probes["target_pixel_reliance"], probes["blind_critic"]
    cal, control = probes["value_calibration"], probes["exploration_control"]
    colors = ", ".join(f"{color} {v['masked_win_rate']:.0%} / {v['placebo_win_rate']:.0%} ({v['verdict']})"
                       for color, v in pixel["targets"].items())
    window = "no full failed window" if blind["mean_v_60"] is None else (
        f"mean V {blind['mean_v_60']:.3f}, lowest step mean {blind['min_step_mean_v']:.3f}"
    )
    conversion = control["success_given_goal_visible"]
    conversion_text = "n/a" if conversion is None else f"{conversion:.1%}"
    table = [
        ("Target pixels", pixel, f"Normal {pixel['baseline_win_rate']:.0%}. Mask / placebo wins: {colors}"),
        ("Blind critic", blind, f"{blind['finding']} · {blind['condition']} wins {blind['condition_win_rate']:.0%}"
                               f" · {window} · {blind['eligible_failures']} failed windows"),
        ("Value calibration", cal, f"V {cal['task_critic_V']:.3f} vs discounted return {cal['mean_discounted_return_to_go']:.3f}"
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
