"""Replay the frozen headline checkpoints on validation and sealed seeds, on CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, stdev
import tomllib

import torch

from minidreamer.evaluation import DREAMER_SPLITS, evaluate_dreamer_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def evaluate(job):
    env_id, checkpoint, local = job
    torch.set_num_threads(1)
    result = dict(checkpoint)
    for split, (start, end) in DREAMER_SPLITS.items():
        replay = evaluate_dreamer_checkpoint(
            local, seed_start=start, episodes=end - start + 1, device="cpu",
            include_outcomes=split == "validation",
        )
        if replay["protocol"]["env_id"] != env_id:
            raise ValueError(f"Environment mismatch for {checkpoint['hf_path']}")
        result[split] = replay["metrics"]
        result["max_steps"] = replay["protocol"]["max_steps"]
        result["env_steps"] = int(replay["metadata"]["env_steps"])
    print(f"Finished {checkpoint['hf_path']}", flush=True)
    return result


def summarize(rows, split, mode):
    rates = [row[split][mode]["win_rate"] for row in rows]
    return {"n": len(rates), "mean": mean(rates), "sample_sd": stdev(rates) if len(rates) > 1 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True,
                        help="Directory containing the published artifacts/dreamer tree (symlinks allowed).")
    parser.add_argument("--output", type=Path, default=ROOT / "results/sealed_eval_summary.json")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent single-threaded CPU checkpoint jobs.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    bars = tomllib.loads((ROOT / "results/bars.toml").read_text())
    meta = bars.pop("meta")
    jobs = []
    environments = {}
    for key, spec in bars.items():
        environments[key] = {"env_id": spec["env_id"], "checkpoints": []}
        for checkpoint in spec["checkpoints"]:
            local = args.checkpoint_root / checkpoint["hf_path"]
            with local.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checkpoint["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {checkpoint['hf_path']}")
            jobs.append((key, (spec["env_id"], checkpoint, local)))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for (key, _), row in zip(jobs, pool.map(evaluate, [job for _, job in jobs]), strict=True):
            environments[key]["checkpoints"].append(row)
    for env in environments.values():
        env["summary"] = {
            split: {mode: summarize(env["checkpoints"], split, mode) for mode in ("greedy", "stoch")}
            for split in DREAMER_SPLITS
        }
    output = {"schema_version": 1, "prices_as_of": meta["prices_as_of"], "gpu_cost_usd": 0,
              "hf_repo": meta["hf_repo"], "hf_revision": meta["hf_revision"],
              "protocol": {"splits": DREAMER_SPLITS, "episodes_per_mode": 200, "torch_seed": 0,
                           "device": "cpu", "threads_per_checkpoint": 1, "posterior_sample": False,
                           "versions": {p: version(p) for p in ("torch", "minigrid", "gymnasium", "numpy")},
                           "rates": "fractions; sample_sd across training seeds, ddof=1",
                           "outcomes": "validation episode order: W win, S miss with green goal seen, U miss without"},
              "environments": environments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
