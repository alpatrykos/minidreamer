from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from minidreamer.config import load_config
from minidreamer.data.replay_buffer import ReplayBuffer
from minidreamer.evaluation import DREAMER_SPLITS, evaluate_random_policy, evaluate_world_model
from minidreamer.envs.make_env import make_env_from_config
from minidreamer.planning.evaluate_planner import evaluate_planner_with_diagnostics
from minidreamer.serialization import load_world_model_checkpoint
from minidreamer.utils.common import write_json


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate MiniDreamer components.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    dreamer = subparsers.add_parser("dreamer", help="Evaluate a standalone Dreamer task policy on held-out seeds.")
    dreamer.add_argument("--checkpoint", type=Path, required=True)
    seeds = dreamer.add_mutually_exclusive_group()
    seeds.add_argument("--split", choices=DREAMER_SPLITS, help="Replay all 200 seeds of a published split. Sealed scores are public; use fresh seeds for future selection.")
    seeds.add_argument("--seed-start", type=int, help="First seed for a custom range (default 100).")
    dreamer.add_argument("--episodes", type=int, default=200)
    dreamer.add_argument("--mode", choices=("greedy", "stoch", "both"), default="both")
    dreamer.add_argument("--env-id")
    dreamer.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    dreamer.add_argument("--threads", type=int, help="CPU Torch threads (default: keep the runtime setting).")
    dreamer.add_argument("--torch-seed", type=int, default=0)
    dreamer.add_argument("--json-out", type=Path)

    random_parser = subparsers.add_parser("random", help="Evaluate a random policy.")
    random_parser.add_argument("--config", type=Path, required=True)

    planner_parser = subparsers.add_parser("planner", help="Evaluate a trained planner.")
    planner_parser.add_argument("--config", type=Path, required=True)
    planner_parser.add_argument("--checkpoint", type=Path, required=True)
    planner_parser.add_argument(
        "--random-action-fraction",
        type=float,
        default=0.0,
        help="Optional evaluation-time action noise. Defaults to 0.0 for a clean planner evaluation.",
    )
    planner_parser.add_argument(
        "--diagnostics-output",
        type=Path,
        default=None,
        help="Optional JSON file for per-episode planner diagnostics.",
    )

    world_model_parser = subparsers.add_parser("world-model", help="Evaluate held-out world model metrics.")
    world_model_parser.add_argument("--config", type=Path, required=True)
    world_model_parser.add_argument("--checkpoint", type=Path, required=True)
    world_model_parser.add_argument("--replay-dir", type=Path, required=True)
    world_model_parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "dreamer":
        from minidreamer.evaluation import evaluate_dreamer_checkpoint
        if args.split:
            first, last = DREAMER_SPLITS[args.split]
            if args.episodes != last - first + 1:
                parser.error("--split requires the full 200 episodes; use --seed-start for a custom range")
            args.seed_start = first
        elif args.seed_start is None:
            args.seed_start = 100
        if (
            args.episodes < 1 or args.seed_start < 0
            or args.seed_start + args.episodes > 2**31
            or not 0 <= args.torch_seed < 2**63
        ):
            parser.error("episodes must be positive; episode seeds must fit [0, 2**31-1] and torch-seed [0, 2**63-1]")
        if args.threads is not None:
            if args.threads < 1 or args.device != "cpu":
                parser.error("--threads requires a positive count and --device cpu")
            import torch
            torch.set_num_threads(args.threads)
        payload = evaluate_dreamer_checkpoint(
            args.checkpoint, seed_start=args.seed_start, episodes=args.episodes,
            mode=args.mode, env_id=args.env_id, device=args.device, torch_seed=args.torch_seed,
        )
        if args.split:
            payload["protocol"]["split"] = args.split
        print(json.dumps(payload, indent=2, allow_nan=False))
        for mode, metrics in payload["metrics"].items():
            print(f"{mode}: {metrics['win_rate']:.1%} ({metrics['wins']}/{metrics['episodes']})")
        if args.json_out is not None:
            write_json(args.json_out, payload)
        return
    config = load_config(args.config)

    if args.command == "random":
        print(evaluate_random_policy(config))
        return

    env = make_env_from_config(config, seed=config.get("project", {}).get("seed", 0))
    action_dim = env.action_space.n
    env.close()
    model, _, metadata = load_world_model_checkpoint(args.checkpoint, action_dim=action_dim, map_location="cpu")

    if args.command == "planner":
        metrics, episodes = evaluate_planner_with_diagnostics(
            config,
            model,
            random_action_fraction=args.random_action_fraction,
        )
        payload = {"metadata": metadata, **metrics}
        if args.diagnostics_output is not None:
            write_json(args.diagnostics_output, {
                "checkpoint": str(args.checkpoint),
                "metadata": metadata,
                "metrics": metrics,
                "episodes": [episode.to_dict() for episode in episodes],
            })
        print(payload)
        return

    replay = ReplayBuffer.load(args.replay_dir)
    print({"metadata": metadata, **evaluate_world_model(config, model, replay, split=args.split)})


if __name__ == "__main__":
    main()
