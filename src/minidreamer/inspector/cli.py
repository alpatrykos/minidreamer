from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from minidreamer.inspector.engine import DreamInspectorEngine, MASK_TARGETS
from minidreamer.inspector.exporter import export_standalone_html
from minidreamer.inspector.server import DEFAULT_HOST, DEFAULT_PORT, run_inspector_server


def _parse_seeds(raw: str) -> list[int]:
    seeds: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid seed {token!r} in --seeds.") from None
        if value < 0 or value > 2**31 - 1:
            raise argparse.ArgumentTypeError(f"Seed {value} out of range [0, {2**31 - 1}].")
        seeds.append(value)
    if not seeds:
        raise argparse.ArgumentTypeError("--seeds must include at least one seed.")
    return seeds


def _parse_horizon(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid --horizon {raw!r}; expected an integer in [1, 30].") from None
    if value < 1 or value > 30:
        raise argparse.ArgumentTypeError(f"--horizon must be in [1, 30], got {value}.")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Interactive Dream Inspector for MiniDreamer world-model checkpoints. "
            "Run a local web server (default) or export a standalone zero-dependency HTML replay."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a MiniDreamer Dreamer checkpoint (.pt, loaded strictly with weights_only=True).",
    )
    parser.add_argument(
        "--env-id",
        type=str,
        default=None,
        help="Optional MiniGrid environment ID override (defaults to checkpoint config env.id).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device (default: cpu).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=100,
        help="Initial episode seed for live server mode (default: 100).",
    )
    parser.add_argument(
        "--horizon",
        type=_parse_horizon,
        default=15,
        help="Open-loop imagination horizon in [1, 30] (default: 15).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help=f"Host interface to bind in live server mode (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port to bind in live server mode (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--export-html",
        type=Path,
        default=None,
        help="If set, record episodes and export a standalone zero-dependency HTML file instead of starting a server.",
    )
    parser.add_argument(
        "--seeds",
        type=_parse_seeds,
        default=[100, 101, 102],
        help="Comma-separated episode seeds for --export-html mode (default: 100,101,102).",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="greedy",
        choices=("greedy", "stoch", "explorer"),
        help="Rollout policy for --export-html mode (default: greedy).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Maximum steps per episode for --export-html mode (default: 100).",
    )
    parser.add_argument(
        "--dream-stride",
        type=int,
        default=None,
        help="Optional dream recording stride on non-goal steps in --export-html mode (default: 8).",
    )
    parser.add_argument("--persistent-mask", action="append", choices=MASK_TARGETS[1:], default=[],
                        help="Embed an 80-step persistent rollout for this target (repeatable).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    engine = DreamInspectorEngine(
        checkpoint_path=args.checkpoint,
        env_id=args.env_id,
        device=args.device,
        seed=args.seed,
        horizon=args.horizon,
    )
    try:
        if args.export_html is not None:
            summary = export_standalone_html(
                engine,
                args.export_html,
                seeds=args.seeds,
                policy=args.policy,
                max_steps=args.max_steps,
                horizon=args.horizon,
                dream_stride=args.dream_stride,
                persistent_targets=args.persistent_mask,
            )
            print(json.dumps(summary, indent=2))
            return 0

        run_inspector_server(engine, host=args.host, port=args.port)
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
