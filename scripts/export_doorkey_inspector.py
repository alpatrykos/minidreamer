"""Append local DoorKey evidence while retaining the existing FourRooms bundle."""
import argparse
import base64
import gzip
import hashlib
import json
import re
from pathlib import Path
import torch
from minidreamer.evaluation import evaluate_dreamer_checkpoint
from minidreamer.inspector.engine import DreamInspectorEngine
from minidreamer.inspector.exporter import build_outcome_grid, record_episode_for_export, compact_replay_images
from minidreamer.inspector.ui import render_inspector_html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--base", type=Path,
                        help="Existing standalone export containing the three curated FourRooms replays.")
    parser.add_argument("--summary", type=Path, default=Path("results/sealed_eval_summary.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/index.html"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    summary = json.loads(args.summary.read_text())
    references = json.loads((Path(__file__).resolve().parents[1] / "results/doorkey_counterfactual_n200.json").read_text())
    base = args.base or (args.output if args.output.exists() else Path("docs/index.html"))
    html = base.read_text()
    bundle = json.loads(re.search(r'<script id="minidreamer-replay-data" type="application/json">(.*?)</script>', html, re.S)[1])
    if bundle.get("encoding") == "gzip-base64":
        bundle = json.loads(gzip.decompress(base64.b64decode(bundle["payload"])))
    bundle["episodes"] = [ep for ep in bundle["episodes"] if "DoorKey" not in ep.get("name", "")]
    for folder, seeds in (("doorkey8x8_seed0", (109, 102)), ("doorkey6x6_seed1", (104,))):
        path = args.artifact_root / folder / "checkpoints/dreamer_latest.pt"
        env_id = "MiniGrid-DoorKey-8x8-v0" if folder == "doorkey8x8_seed0" else "MiniGrid-DoorKey-6x6-v0"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != references["checkpoints"][env_id]["sha256"]:
                raise ValueError(f"Unexpected checkpoint for {folder}")
        if folder == "doorkey8x8_seed0":
            first, last = summary["protocol"]["splits"]["validation"]
            pilot = evaluate_dreamer_checkpoint(path, seed_start=first, episodes=last-first+1,
                                                mode="greedy", include_outcomes=True)
            bundle["outcome_grid"] = build_outcome_grid(summary, pilot["metrics"]["greedy"]["outcomes"])
        engine = DreamInspectorEngine(path, device="cpu")
        try:
            engine.top_down_tile_size = 8
            for seed in seeds:
                ep = record_episode_for_export(engine, seed=seed, max_steps=80, horizon=15,
                    persistent_targets=("yellow", "green"))
                ep["name"] = engine.env_id + " · " + folder
                bundle["episodes"].append(ep)
                print(ep["name"], seed, ep["length"], ep["success"], flush=True)
        finally:
            engine.close()
    compact_replay_images(bundle)
    args.output.write_text(render_inspector_html(mode="replay", embedded_data=bundle))
    print("bytes", args.output.stat().st_size)


if __name__ == "__main__":
    main()
