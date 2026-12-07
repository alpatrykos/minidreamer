"""Regenerate the curated Pages demo from the public Exp 5B-2 seed_0 checkpoint.

Usage: python scripts/export_dream_demo.py --checkpoint dreamer_best.pt
"""
import argparse
from pathlib import Path

from minidreamer.inspector.engine import DreamInspectorEngine
from minidreamer.inspector.exporter import record_episode_for_export
from minidreamer.inspector.ui import render_inspector_html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/index.html"))
    args = parser.parse_args()
    engine = DreamInspectorEngine(args.checkpoint, device="cpu", top_down_tile_size=8)
    try:
        episodes = []
        for seed, name in ((108, "Erase the goal"), (100, "Find the green"), (106, "Never in view")):
            episode = record_episode_for_export(engine, seed=seed, dream_stride=16)
            episode["name"] = f"Exp 5B-2 · {name}"
            episodes.append(episode)
        metadata = engine.metadata()
        metadata["checkpoint_name"] = "Exp 5B-2 / seed_0 / dreamer_best.pt"
        html = render_inspector_html(mode="replay", embedded_data={
            "version": 1, "metadata": metadata, "episodes": episodes,
        })
        if len(html.encode("utf-8")) > 3_000_000:
            raise ValueError("Demo exceeds the 3.0 MB budget")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(html, encoding="utf-8")
        args.output.with_name(".nojekyll").touch()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
