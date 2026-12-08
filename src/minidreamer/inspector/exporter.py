from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import base64
import io
from PIL import Image

from minidreamer.inspector.engine import DreamInspectorEngine, mask_observation
from minidreamer.inspector.ui import render_inspector_html


def compact_replay_images(value):
    """Keep observations intact; store decoded model imagery at 32px for hosting."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("frame_png", "recon_png") and child:
                image = Image.open(io.BytesIO(base64.b64decode(child)))
                if image.width > 32:
                    image = image.resize((32, 32), Image.Resampling.NEAREST)
                    buf = io.BytesIO()
                    image.save(buf, format="PNG", optimize=True)
                    value[key] = base64.b64encode(buf.getvalue()).decode()
            else:
                compact_replay_images(child)
    elif isinstance(value, list):
        for child in value:
            compact_replay_images(child)

def _compact_branch_for_export(branch: dict[str, Any]) -> dict[str, Any]:
    """Shrink JSON precision of dense probability matrices while preserving exact visual fidelity."""
    dream = branch.get("dream")
    if dream:
        for sampled in dream.get("sampled_branches", []):
            for step in sampled["steps"]:
                if step["h"] not in (1, 5, 10, dream["horizon"]):
                    step["frame_png"] = None
    lat = branch.get("latent")
    if isinstance(lat, dict) and lat.get("type") == "categorical" and "probs" in lat:
        lat["probs"] = [
            [0 if v < 0.005 else round(v, 2) for v in row]
            for row in lat["probs"]
        ]
    cdist = branch.get("critic_dist")
    if isinstance(cdist, dict) and cdist.get("type") == "twohot" and "probs" in cdist:
        cdist["probs"] = [0 if p < 0.0005 else round(p, 4) for p in cdist["probs"]]
    return branch


def record_episode_for_export(
    engine: DreamInspectorEngine,
    *,
    seed: int,
    policy: str = "greedy",
    max_steps: int = 100,
    horizon: int = 15,
    dream_stride: int | None = None,
    quantize_colors: int = 16,
    counterfactual_on_goal_visible: bool = True,
    persistent_targets: Iterable[str] = (),
    persistent_max_steps: int = 80,
) -> dict[str, Any]:
    """Roll out one episode on CPU and capture compact step snapshots + counterfactuals."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}.")
    action_spec = (
        "explorer"
        if policy == "explorer"
        else ("agent_stoch" if policy == "stoch" else "agent_greedy")
    )

    engine.reset(seed=int(seed), return_snapshot=False)
    raw_steps: list[dict[str, Any]] = []
    stride = int(dream_stride) if dream_stride is not None else 8
    stride = max(1, stride)

    def _capture_current(step_i: int, force_dream: bool = False) -> dict[str, Any]:
        goal_vis = engine.history[-1]["goal_visible"] if engine.history else False
        include_dream = force_dream or goal_vis or (step_i % stride == 0)
        erase_cf = bool(counterfactual_on_goal_visible and (goal_vis or step_i == 0))
        snap = engine.snapshot(
            erase_goal=erase_cf,
            policy=policy,
            horizon=horizon,
            include_dream=include_dream,
            include_bin_arrays=False,
            include_history=False,
            include_metadata=False,
            quantize_colors=quantize_colors,
        )
        _compact_branch_for_export(snap["normal"])
        if snap.get("counterfactual") is not None:
            _compact_branch_for_export(snap["counterfactual"]["branch"])
        # Legacy green field stays in place; additional targets live in a compact map.
        if "DoorKey" in engine.env_id and counterfactual_on_goal_visible:
            targets = {}
            for target in ("green", "yellow"):
                if mask_observation(engine.current_obs, target)[1]:
                    cf = snap.get("counterfactual") if target == "green" else None
                    if cf is None:
                        cf = engine.compute_counterfactual(mask_target=target, policy=policy,
                            horizon=horizon, include_dream=include_dream, include_bin_arrays=False,
                            quantize_colors=quantize_colors, normal_branch=snap["normal"])
                    _compact_branch_for_export(cf["branch"])
                    # The legacy field already stores green; do not duplicate its images.
                    if target != "green" or snap.get("counterfactual") is None:
                        targets[target] = cf
            if targets:
                snap["counterfactuals"] = targets
        return snap

    raw_steps.append(_capture_current(0, force_dream=True))
    while not engine.done and engine.step_idx < max_steps:
        engine.step(
            action_spec,
            policy=policy,
            erase_goal=False,
            horizon=horizon,
            return_snapshot=False,
        )
        raw_steps.append(_capture_current(engine.step_idx, force_dream=engine.done))

    # Guarantee at least one counterfactual snapshot (even on goal_never_visible episodes, record step 0)
    # and compute episode counterfactual summary stats.
    goal_visible_steps = [s for s in raw_steps if s["goal_visible"]]
    cf_steps = [s for s in raw_steps if s.get("counterfactual") is not None]
    best_cf_drop: dict[str, Any] | None = None
    for s in cf_steps:
        dv = float(s["counterfactual"]["delta"]["v_task"])
        if best_cf_drop is None or dv < best_cf_drop["delta_v_task"]:
            best_cf_drop = {
                "step": int(s["step"]),
                "normal_v_task": float(s["normal"]["v_task"]),
                "counterfactual_v_task": float(s["counterfactual"]["branch"]["v_task"]),
                "delta_v_task": dv,
                "pixels_painted": int(s["counterfactual"]["pixels_painted"]),
            }

    return {
        "seed": int(seed),
        "policy": policy,
        "length": int(engine.step_idx),
        "total_return": round(float(engine.cumulative_return), 5),
        "success": bool(engine.terminated and engine.cumulative_return > 0.0),
        "ever_goal_visible": bool(len(goal_visible_steps) > 0),
        "goal_visible_step_count": len(goal_visible_steps),
        "counterfactual_step_count": len(cf_steps),
        "best_counterfactual_v_drop": best_cf_drop,
        "steps": raw_steps,
        "metadata": engine.metadata(),
        "persistent_rollouts": {target: engine.rollout_persistent_mask(seed, target, persistent_max_steps)
                                for target in persistent_targets},
    }


def build_outcome_grid(summary, pilot_greedy):
    """Project native-limit validation outcomes into the static viewer."""
    first, last = summary["protocol"]["splits"]["validation"]
    groups = []
    for key, title in (("fourrooms", "FourRooms · Exp 5B-2"),
                       ("doorkey_8x8", "DoorKey-8×8 · amended"),
                       ("doorkey_6x6", "DoorKey-6×6 · supplementary")):
        env = summary["environments"][key]
        rows = [{"training_seed": c["training_seed"], "outcomes": c["validation"]["greedy"]["outcomes"]}
                for c in env["checkpoints"]]
        group = {"title": title, "env_id": env["env_id"], "rows": rows}
        if key == "fourrooms":
            # The Field Guide's 87% figure includes both policies.
            outcomes = "".join(c["validation"][mode]["outcomes"]
                               for c in env["checkpoints"] for mode in ("greedy", "stoch"))
            group["both_policy_misses"] = {"unseen": outcomes.count("U"),
                                           "total": outcomes.count("U") + outcomes.count("S")}
        groups.append(group)
    groups.append({"title": "DoorKey-8×8 · pilot only", "env_id": "MiniGrid-DoorKey-8x8-v0",
                   "rows": [{"training_seed": 0, "outcomes": pilot_greedy}]})
    for group in groups:
        for row in group["rows"]:
            outcomes = row["outcomes"]
            if len(outcomes) != last - first + 1 or set(outcomes) - set("WSU"):
                raise ValueError(f"Invalid validation outcomes for {group['title']}")
    return {"seed_start": first, "groups": groups}


def export_standalone_html(
    engine: DreamInspectorEngine,
    output_path: str | Path,
    *,
    seeds: Iterable[int] = (100, 101, 102),
    policy: str = "greedy",
    max_steps: int = 100,
    horizon: int = 15,
    dream_stride: int | None = None,
    quantize_colors: int = 16,
    persistent_targets: Iterable[str] = (),
    persistent_max_steps: int = 80,
) -> dict[str, Any]:
    """Export curated episodes into a single zero-dependency interactive HTML file."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed.")

    # Use crisp compact top-down tiles during export to keep bundle size small (< 3 MB).
    prev_tile_size = engine.top_down_tile_size
    engine.top_down_tile_size = min(prev_tile_size, 8)
    try:
        episodes: list[dict[str, Any]] = []
        for seed in seed_list:
            ep = record_episode_for_export(
                engine,
                seed=seed,
                policy=policy,
                max_steps=max_steps,
                horizon=horizon,
                dream_stride=dream_stride,
                quantize_colors=quantize_colors,
                persistent_targets=persistent_targets,
                persistent_max_steps=persistent_max_steps,
            )
            episodes.append(ep)

        bundle = {
            "version": 1,
            "metadata": engine.metadata(),
            "episodes": episodes,
        }
        compact_replay_images(bundle)
        html_text = render_inspector_html(mode="replay", embedded_data=bundle)
    finally:
        engine.top_down_tile_size = prev_tile_size

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")
    size_bytes = out_path.stat().st_size

    return {
        "output_path": str(out_path),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "episodes": [
            {
                "seed": ep["seed"],
                "length": ep["length"],
                "success": ep["success"],
                "total_return": ep["total_return"],
                "ever_goal_visible": ep["ever_goal_visible"],
                "goal_visible_step_count": ep["goal_visible_step_count"],
                "counterfactual_step_count": ep["counterfactual_step_count"],
                "best_counterfactual_v_drop": ep["best_counterfactual_v_drop"],
            }
            for ep in episodes
        ],
    }
