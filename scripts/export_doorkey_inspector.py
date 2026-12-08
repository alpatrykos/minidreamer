"""Append local DoorKey evidence while retaining the existing FourRooms bundle."""
import argparse
import base64
import gzip
import json
import re
from pathlib import Path
import torch
from minidreamer.inspector.engine import DreamInspectorEngine
from minidreamer.inspector.exporter import record_episode_for_export, compact_replay_images
from minidreamer.inspector.ui import render_inspector_html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/index.html"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    html = args.output.read_text()
    bundle = json.loads(re.search(r'<script id="minidreamer-replay-data" type="application/json">(.*?)</script>', html, re.S)[1])
    if bundle.get("encoding") == "gzip-base64":
        bundle = json.loads(gzip.decompress(base64.b64decode(bundle["payload"])))
    bundle["episodes"] = [ep for ep in bundle["episodes"] if "DoorKey" not in ep.get("name", "")]
    for folder, seeds in (("doorkey8x8_seed0", (109, 102)), ("doorkey6x6_seed1", (104,))):
        engine = DreamInspectorEngine(args.artifact_root / folder / "checkpoints/dreamer_latest.pt", device="cpu")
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
