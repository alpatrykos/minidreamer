"""Offline CPU evaluation: PYTHONPATH=src python scripts/eval_doorkey_counterfactuals.py --checkpoint ..."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import torch
from minidreamer.inspector.engine import DreamInspectorEngine
from minidreamer.inspector.behavioural import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, action="append", required=True)
    p.add_argument("--seed-start", type=int, default=100)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--workers", type=int, default=4, help="Independent local CPU processes (default 4)")
    p.add_argument("--output", type=Path, default=Path("results/doorkey_counterfactual_n200.json"))
    args = p.parse_args()
    if args.episodes < 1 or args.max_steps < 1 or args.workers < 1:
        p.error("episodes, max-steps and workers must be positive")
    torch.set_num_threads(1)
    start = time.monotonic()
    result = dict(metadata=dict(device="cpu", gpu_cost_usd=0, policy="greedy", posterior="deterministic",
        seed_start=args.seed_start, episodes=args.episodes, max_steps=args.max_steps,
        keyless_steps=60, sighting_consecutive_steps=2, native_baseline=True, cpu_workers=args.workers,
        placebo="Rounded mean colour-mask area on eligible normal frames; compact achromatic patch; same-area single-step controls",
        teleport="First lexicographic empty left-room cell at Manhattan distance >=2, excluding agent"), checkpoints={})
    for path in args.checkpoint:
        engine = DreamInspectorEngine(path, device="cpu")
        try:
            if "DoorKey" not in engine.env_id:
                p.error("DoorKey checkpoint required")
            result["checkpoints"][engine.env_id] = dict(checkpoint=Path(os.path.relpath(path.absolute(), Path(__file__).resolve().parents[1])).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                native_max_steps=engine.env.unwrapped.max_steps,
                **evaluate(engine, range(args.seed_start, args.seed_start+args.episodes), args.max_steps, args.workers))
        finally:
            engine.close()
        result["metadata"]["elapsed_seconds"] = time.monotonic()-start
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
