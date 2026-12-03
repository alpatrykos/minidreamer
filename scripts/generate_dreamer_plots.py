from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = ROOT / "plots"

DREAMER_METRICS_DIR = (
    ROOT
    / "artifacts"
    / "dreamer_fourrooms_runpod"
    / "dreamer-fourrooms-100k-20261203T115127Z"
    / "metrics"
)
BASELINE_EVAL_PATH = (
    ROOT / "artifacts" / "world_model" / "metrics" / "planner_eval_latest_clean.json"
)
PPO_SUMMARY_PATH = ROOT / "artifacts" / "ppo" / "metrics" / "run_summary.json"
DREAMS_PAYLOAD_PATH = ROOT / "artifacts" / "dream_viz" / "dreams_payload.json"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _decode_data_uri(uri: str) -> np.ndarray:
    b64 = uri.split(",", 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(b64))) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#cbd5e1",
        }
    )


def generate_learning_curve() -> Path:
    eval_rows = _load_jsonl(DREAMER_METRICS_DIR / "eval_metrics.jsonl")
    baseline_eval = _load_json(BASELINE_EVAL_PATH)
    ppo_summary = _load_json(PPO_SUMMARY_PATH)

    steps_k = [row["env_steps"] / 1000.0 for row in eval_rows]
    stoch_win = [row["stochastic"]["success_rate"] * 100.0 for row in eval_rows]
    greedy_win = [row["greedy"]["success_rate"] * 100.0 for row in eval_rows]
    gvis_stoch = [row["stochastic"]["goal_visible_rate"] * 100.0 for row in eval_rows]

    random_win = baseline_eval["random"]["success_rate"] * 100.0
    frozen_win = baseline_eval["planner_clean"]["success_rate"] * 100.0
    ppo_win = ppo_summary["success_rate"] * 100.0

    fig, ax = plt.subplots(figsize=(10.2, 5.4))

    # Goal-visible ceiling curve
    ax.plot(
        steps_k,
        gvis_stoch,
        color="#10b981",
        linestyle="-.",
        linewidth=1.8,
        marker="^",
        markersize=5.0,
        alpha=0.85,
        label="Goal-Visible Rate (Stochastic Eval)",
    )
    ax.fill_between(steps_k, stoch_win, gvis_stoch, color="#10b981", alpha=0.07)

    # MiniDreamer win rates
    ax.plot(
        steps_k,
        stoch_win,
        color="#2563eb",
        linewidth=2.3,
        marker="o",
        markersize=5.8,
        label="MiniDreamer Stochastic Win Rate",
    )
    ax.plot(
        steps_k,
        greedy_win,
        color="#ea580c",
        linewidth=2.1,
        marker="s",
        markersize=5.2,
        label="MiniDreamer Greedy Win Rate",
    )

    # Highlight 100-ep best checkpoint re-eval at 95.2k (35.0% greedy)
    ax.scatter(
        [95.228],
        [35.0],
        color="#b91c1c",
        marker="*",
        s=155,
        zorder=6,
        label="Best Checkpoint (95.2k, 100-ep Greedy: 35%)",
    )

    # Reference lines
    ax.axhline(
        ppo_win,
        color="#7c3aed",
        linestyle="--",
        linewidth=1.5,
        alpha=0.9,
        label="100k PPO & Exp 3 CEM (14%)",
    )
    ax.axhline(
        frozen_win,
        color="#64748b",
        linestyle="--",
        linewidth=1.3,
        alpha=0.9,
        label=f"Frozen WM CEM Baseline ({frozen_win:.0f}%)",
    )
    ax.axhline(
        random_win,
        color="#94a3b8",
        linestyle=":",
        linewidth=1.4,
        alpha=0.95,
        label=f"Random Policy ({random_win:.0f}%)",
    )

    # Annotations for peak & final
    ax.annotate(
        "Peak 50-ep: 40% greedy\n(35% on 100-ep clean)",
        xy=(95.228, 40.0),
        xytext=(71.5, 45.5),
        fontsize=8.8,
        color="#9a3412",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#9a3412", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fff7ed", "ec": "#fdba74", "lw": 0.9},
    )
    ax.annotate(
        "Final 100-ep:\n30% stoch / 28% greedy",
        xy=(100.085, 30.0),
        xytext=(78.5, 19.2),
        fontsize=8.8,
        color="#1d4ed8",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#eff6ff", "ec": "#93c5fd", "lw": 0.9},
    )

    ax.set_title("Online MiniDreamer on MiniGrid-FourRooms-v0 (Full-7 Actions, seed=0)")
    ax.set_xlabel("Environment Steps (thousands)")
    ax.set_ylabel("Rate (%)")
    ax.set_xlim(18, 104)
    ax.set_ylim(0, 84)
    ax.grid(True, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.4, ncol=2)

    fig.text(
        0.5,
        0.01,
        "17-point eval trajectory (50-ep scheduled evals from 20k to 95.2k; 100-ep final eval at 100.1k). "
        "Single seed (seed=0); multi-seed confirmation pending.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))

    out_path = PLOTS_DIR / "dreamer_fourrooms_learning_curve.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_method_comparison() -> Path:
    baseline_eval = _load_json(BASELINE_EVAL_PATH)
    ppo_summary = _load_json(PPO_SUMMARY_PATH)
    dreamer_summary = _load_json(DREAMER_METRICS_DIR / "run_summary.json")

    methods = [
        "Random\n(100 ep)",
        "Frozen WM\nCEM\n(100 ep)",
        "Exp 3 WM\nCEM\n(50 ep)",
        "PPO\n100k\n(100 ep)",
        "Dreamer\n100k Greedy\n(100 ep)",
        "Dreamer\n100k Stoch\n(100 ep)",
        "Dreamer\n95.2k Best*\n(100 ep)",
    ]
    win_rates = [
        baseline_eval["random"]["success_rate"] * 100.0,
        baseline_eval["planner_clean"]["success_rate"] * 100.0,
        14.0,  # Exp 3 @ 5k Full-7 CEM (gamma=0.85, 7/50, seeds 0..49)
        ppo_summary["success_rate"] * 100.0,
        dreamer_summary["final_eval"]["greedy"]["success_rate"] * 100.0,
        dreamer_summary["final_eval"]["stochastic"]["success_rate"] * 100.0,
        35.0,  # dreamer_best.pt @ 95.2k clean 100-ep greedy eval (35/100)
    ]
    mean_returns = [
        baseline_eval["random"]["mean_return"],
        baseline_eval["planner_clean"]["mean_return"],
        0.07988,  # Exp 3 @ 5k Full-7 CEM (50 ep)
        ppo_summary["mean_return"],
        dreamer_summary["final_eval"]["greedy"]["mean_return"],
        dreamer_summary["final_eval"]["stochastic"]["mean_return"],
        0.247,  # dreamer_best.pt @ 95.2k clean 100-ep greedy eval
    ]
    colors = [
        "#94a3b8",
        "#64748b",
        "#0ea5e9",
        "#7c3aed",
        "#ea580c",
        "#2563eb",
        "#15803d",
    ]

    x = np.arange(len(methods))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    bars1 = ax1.bar(x, win_rates, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax1.set_title("Success Rate (%)")
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=8.2)
    ax1.set_ylim(0, 42)
    ax1.grid(True, axis="y", alpha=0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, val in zip(bars1, win_rates):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.9,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0f172a",
        )

    bars2 = ax2.bar(x, mean_returns, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax2.set_title("Mean Episode Return")
    ax2.set_ylabel("Mean Return")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=8.2)
    ax2.set_ylim(0, 0.30)
    ax2.grid(True, axis="y", alpha=0.65)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars2, mean_returns):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.006,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold",
            color="#0f172a",
        )

    fig.suptitle(
        "MiniGrid-FourRooms-v0 (Full-7 Actions): Method Comparison (seed=0)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Clean evals (random_action_fraction=0.0) on seeds 0..99 (seeds 0..49 for Exp 3 CEM). "
        "*Dreamer 95.2k Best is greedy eval of peak checkpoint. Single seed (seed=0).",
        ha="center",
        fontsize=8.3,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))

    out_path = PLOTS_DIR / "dreamer_method_comparison.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_reconstruction_examples() -> Path:
    payload = _load_json(DREAMS_PAYLOAD_PATH)
    by_id = {int(ep["episode_id"]): ep for ep in payload["test_rollouts"]}
    episodes = [by_id[321], by_id[975]]

    row_labels = [
        "Real 64×64\nObservation",
        "Frozen Baseline\nRecon (Goal-Blind)",
        "Exp 3 Posterior\nReconstruction",
        "Exp 3 5-Step\nBlind Dream",
    ]

    fig = plt.figure(figsize=(13.6, 5.8))
    outer = fig.add_gridspec(1, 2, wspace=0.10, left=0.11, right=0.985, top=0.835, bottom=0.105)

    for panel_idx, ep in enumerate(episodes):
        inner = outer[panel_idx].subgridspec(4, 5, wspace=0.06, hspace=0.16)
        dream_steps = ep["open_loop_dream"]["steps"]
        post_by_t = {int(s["t"]): s for s in ep["posterior_steps"]}

        for col_idx, dstep in enumerate(dream_steps):
            t = int(dstep["t"])
            pstep = post_by_t[t]
            imgs = [
                _decode_data_uri(pstep["real_png"]),
                _decode_data_uri(pstep["baseline_recon_png"]),
                _decode_data_uri(pstep["exp3_recon_png"]),
                _decode_data_uri(dstep["exp3_dream_png"]),
            ]

            for row_idx, img in enumerate(imgs):
                ax = fig.add_subplot(inner[row_idx, col_idx])
                ax.imshow(img, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#94a3b8")
                    spine.set_linewidth(0.7)

                if row_idx == 0:
                    tag = "GOAL!" if dstep["true_reward"] > 0 else dstep["action_name"]
                    title_color = "#15803d" if dstep["true_reward"] > 0 else "#1e293b"
                    ax.set_title(
                        f"t={t} ({tag})",
                        fontsize=8.3,
                        fontweight="bold" if dstep["true_reward"] > 0 else "normal",
                        color=title_color,
                        pad=3,
                    )

                if panel_idx == 0 and col_idx == 0:
                    ax.set_ylabel(
                        row_labels[row_idx],
                        fontsize=8.8,
                        fontweight="bold",
                        color="#0f172a",
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=8,
                    )

                # Compact numeric telemetry on final (goal-entry) column
                if col_idx == 4:
                    if row_idx == 0:
                        txt = f"r={dstep['true_reward']:.3f}"
                        col_txt = "#15803d"
                    elif row_idx == 1:
                        txt = f"r={pstep['baseline_rew']:.3f}"
                        col_txt = "#64748b"
                    elif row_idx == 2:
                        txt = f"r={pstep['exp3_rew']:.2f}, d={pstep['exp3_done']:.2f}"
                        col_txt = "#1d4ed8"
                    else:
                        txt = f"r={dstep['exp3_dream_rew']:.2f}, d={dstep['exp3_dream_done']:.2f}"
                        col_txt = "#9a3412"
                    ax.set_xlabel(txt, fontsize=7.2, color=col_txt, labelpad=2)

        # Panel header above each episode block
        x_center = 0.315 if panel_idx == 0 else 0.775
        fig.text(
            x_center,
            0.885,
            f"Held-Out Test Ep #{ep['episode_id']}  (5-step dream from t={ep['open_loop_dream']['start_t']}, "
            f"true r={ep['true_goal_reward']:.3f})",
            ha="center",
            fontsize=10.2,
            fontweight="bold",
            color="#0f172a",
        )

    fig.suptitle(
        "World-Model Visual Grounding: Frozen Baseline vs. Exp 3 Reconstruction & 5-Step Open-Loop Dreams",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.014,
        "Frozen baseline paints the green goal gray (green excess ~0.001, r~0.001).\n"
        "Exp 3 posterior reconstructions recover the goal & r/done (d=1.00), while 5-step blind open-loop dreams retain the green cue but still drift on exact terminal entry.",
        ha="center",
        va="bottom",
        fontsize=8.1,
        color="#475569",
    )

    out_path = PLOTS_DIR / "reconstruction_examples.png"
    fig.savefig(out_path, dpi=145)
    plt.close(fig)
    return out_path


def main() -> None:
    _apply_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        generate_learning_curve(),
        generate_method_comparison(),
        generate_reconstruction_examples(),
    ]
    for path in generated:
        size_kb = path.stat().st_size / 1024.0
        print(f"Wrote {path.relative_to(ROOT)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
