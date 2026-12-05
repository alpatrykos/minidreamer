from __future__ import annotations

import argparse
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
EXP4_METRICS_DIR = (
    ROOT / "artifacts" / "dreamer_fourrooms_exp4_100k_runpod" / "metrics"
)
EXP4B_METRICS_DIR = (
    ROOT / "artifacts" / "dreamer_fourrooms_exp4b_100k_runpod" / "metrics"
)
BASELINE_EVAL_PATH = (
    ROOT / "artifacts" / "world_model" / "metrics" / "planner_eval_latest_clean.json"
)
PPO_SUMMARY_PATH = ROOT / "artifacts" / "ppo" / "metrics" / "run_summary.json"
DREAMS_PAYLOAD_PATH = ROOT / "artifacts" / "dream_viz" / "dreams_payload.json"

# Verified unseen held-out N=200 (seeds 100..299) evaluation metrics
# from the read-only CPU evaluation harness (weights_only=True, max_steps=100, Full-7).
HELDOUT_N200_WIN_RATES: dict[str, dict[str, list[float]]] = {
    "latest_greedy": {
        "baseline": [29.0, 42.5],        # seeds 0, 1 (seed 2 pending)
        "exp4b": [41.0, 57.5, 43.0],     # seeds 0, 1, 2
        "exp5b1": [79.0, 51.5, 59.5],    # seeds 0, 1, 2
        "exp5b2": [69.0, 71.5, 69.5],
    },
    "latest_stoch": {
        "baseline": [30.5, 43.5],        # seeds 0, 1
        "exp4b": [40.0, 61.5, 44.0],     # seeds 0, 1, 2
        "exp5b1": [79.0, 55.0, 64.5],    # seeds 0, 1, 2
        "exp5b2": [74.5, 76.0, 71.5],
    },
    "best_greedy": {
        "baseline": [36.5, 57.5],        # seeds 0, 1
        "exp4b": [45.0, 64.0, 45.5],     # seeds 0, 1, 2
        "exp5b1": [79.0, 59.0, 59.5],    # seeds 0, 1, 2
        "exp5b2": [69.0, 71.5, 69.5],
    },
    "best_stoch": {
        "baseline": [37.0, 48.0],        # seeds 0, 1
        "exp4b": [43.0, 56.5, 41.0],     # seeds 0, 1, 2
        "exp5b1": [79.0, 56.5, 64.5],    # seeds 0, 1, 2
        "exp5b2": [74.5, 76.0, 71.5],
    },
}

HELDOUT_N200_MEAN_RETURNS: dict[str, dict[str, list[float]]] = {
    "latest_greedy": {
        "baseline": [0.2218, 0.3205],
        "exp4b": [0.3154, 0.4207, 0.3161],
        "exp5b1": [0.5435, 0.4110, 0.4652],
        "exp5b2": [0.4848, 0.5099, 0.4885],
    },
    "best_greedy": {
        "baseline": [0.2634, 0.3864],
        "exp4b": [0.3338, 0.4433, 0.3415],
        "exp5b1": [0.5435, 0.4280, 0.4652],
        "exp5b2": [0.4848, 0.5099, 0.4885],
    },
    "latest_stoch": {
        "exp5b2": [0.4991, 0.5185, 0.4893],
    },
    "best_stoch": {
        "exp5b2": [0.4991, 0.5185, 0.4893],
    },
}

# Exact pooled N=600 (3 seeds x 200 unseen episodes) McNemar p-values: Exp 5B-1 vs Exp 4b.
EXP5B1_VS_EXP4B_MCNEMAR_P: dict[str, float] = {
    "latest_greedy": 1.05e-11,
    "latest_stoch": 5.13e-14,
    "best_greedy": 2.19e-10,
    "best_stoch": 8.57e-19,
}

# Verified unseen held-out N=200 (seeds 100..299) decomposition: (gvis %, exact succ|gvis %).
HELDOUT_N200_DECOMP_LATEST_GREEDY: dict[str, list[tuple[float, float]]] = {
    "exp4b": [
        (53.0, 82 / 106 * 100.0),
        (71.0, 115 / 142 * 100.0),
        (63.0, 86 / 126 * 100.0),
    ],
    "exp5b1": [
        (84.0, 158 / 168 * 100.0),
        (57.0, 103 / 114 * 100.0),
        (65.0, 119 / 130 * 100.0),
    ],
}
EXP5B1_SEED1_BEST_GREEDY_DECOMP: tuple[float, float] = (70.5, 118 / 141 * 100.0)  # 75.6k ckpt (59.0% win)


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
        "Baseline seed=0; see Exp 4b multi-seed held-out results in results.md.",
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
    # Frozen reference figures verified in results.md, Section 1B.
    baseline_eval = {"random": {"success_rate": 0.03, "mean_return": 0.021},
                     "planner_clean": {"success_rate": 0.04, "mean_return": 0.034}}
    ppo_summary = {"success_rate": 0.14, "mean_return": 0.134}
    exp4_summary = {"final_eval": {"greedy": {"success_rate": 0.0, "mean_return": 0.0}}}

    base_ho_wins = HELDOUT_N200_WIN_RATES["latest_greedy"]["baseline"]
    exp4b_latest_ho_wins = HELDOUT_N200_WIN_RATES["latest_greedy"]["exp4b"]
    exp4b_best_ho_wins = HELDOUT_N200_WIN_RATES["best_greedy"]["exp4b"]
    exp5b1_latest_ho_wins = HELDOUT_N200_WIN_RATES["latest_greedy"]["exp5b1"]
    exp5b1_best_ho_wins = HELDOUT_N200_WIN_RATES["best_greedy"]["exp5b1"]

    base_ho_rets = HELDOUT_N200_MEAN_RETURNS["latest_greedy"]["baseline"]
    exp4b_latest_ho_rets = HELDOUT_N200_MEAN_RETURNS["latest_greedy"]["exp4b"]
    exp4b_best_ho_rets = HELDOUT_N200_MEAN_RETURNS["best_greedy"]["exp4b"]
    exp5b1_latest_ho_rets = HELDOUT_N200_MEAN_RETURNS["latest_greedy"]["exp5b1"]
    exp5b1_best_ho_rets = HELDOUT_N200_MEAN_RETURNS["best_greedy"]["exp5b1"]

    methods = [
        "Random\n(1s, N=100)",
        "Frozen WM\nCEM\n(1s, N=100)",
        "Exp 3 WM\nCEM\n(1s, N=50)",
        "PPO\n100k\n(1s, N=100)",
        "Exp 4\nCoupled\n(1s, N=100)",
        "Dreamer Base\nLatest\n(2s, HO 200)",
        "Exp 4b\nLatest\n(3s, HO 200)",
        "Exp 4b\nBest Ckpt\n(3s, HO 200)",
        "Exp 5B-1\nCat. Latest\n(3s, HO 200)",
        "Exp 5B-1\nCat. Best\n(3s, HO 200)",
    ]
    win_rates = [
        baseline_eval["random"]["success_rate"] * 100.0,
        baseline_eval["planner_clean"]["success_rate"] * 100.0,
        14.0,  # Exp 3 @ 5k Full-7 CEM (gamma=0.85, 7/50, seeds 0..49)
        ppo_summary["success_rate"] * 100.0,
        exp4_summary["final_eval"]["greedy"]["success_rate"] * 100.0,
        float(np.mean(base_ho_wins)),
        float(np.mean(exp4b_latest_ho_wins)),
        float(np.mean(exp4b_best_ho_wins)),
        float(np.mean(exp5b1_latest_ho_wins)),
        float(np.mean(exp5b1_best_ho_wins)),
    ]
    win_stds = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        float(np.std(base_ho_wins, ddof=1)),
        float(np.std(exp4b_latest_ho_wins, ddof=1)),
        float(np.std(exp4b_best_ho_wins, ddof=1)),
        float(np.std(exp5b1_latest_ho_wins, ddof=1)),
        float(np.std(exp5b1_best_ho_wins, ddof=1)),
    ]
    mean_returns = [
        baseline_eval["random"]["mean_return"],
        baseline_eval["planner_clean"]["mean_return"],
        0.07988,  # Exp 3 @ 5k Full-7 CEM (50 ep)
        ppo_summary["mean_return"],
        exp4_summary["final_eval"]["greedy"]["mean_return"],
        float(np.mean(base_ho_rets)),
        float(np.mean(exp4b_latest_ho_rets)),
        float(np.mean(exp4b_best_ho_rets)),
        float(np.mean(exp5b1_latest_ho_rets)),
        float(np.mean(exp5b1_best_ho_rets)),
    ]
    ret_stds = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        float(np.std(base_ho_rets, ddof=1)),
        float(np.std(exp4b_latest_ho_rets, ddof=1)),
        float(np.std(exp4b_best_ho_rets, ddof=1)),
        float(np.std(exp5b1_latest_ho_rets, ddof=1)),
        float(np.std(exp5b1_best_ho_rets, ddof=1)),
    ]
    colors = [
        "#94a3b8",  # Random
        "#64748b",  # Frozen WM CEM
        "#0ea5e9",  # Exp 3 CEM
        "#7c3aed",  # PPO 100k
        "#dc2626",  # Exp 4 wireheaded
        "#ea580c",  # Dreamer Baseline (2s, HO 200)
        "#3b82f6",  # Exp 4b Latest (3s, HO 200)
        "#1d4ed8",  # Exp 4b Best (3s, HO 200)
        "#10b981",  # Exp 5B-1 Latest (3s, HO 200)
        "#047857",  # Exp 5B-1 Best (3s, HO 200)
    ]

    seed_dots_win: dict[int, list[tuple[int, float]]] = {
        5: list(enumerate(base_ho_wins)),
        6: list(enumerate(exp4b_latest_ho_wins)),
        7: list(enumerate(exp4b_best_ho_wins)),
        8: list(enumerate(exp5b1_latest_ho_wins)),
        9: list(enumerate(exp5b1_best_ho_wins)),
    }
    seed_dots_ret: dict[int, list[tuple[int, float]]] = {
        5: list(enumerate(base_ho_rets)),
        6: list(enumerate(exp4b_latest_ho_rets)),
        7: list(enumerate(exp4b_best_ho_rets)),
        8: list(enumerate(exp5b1_latest_ho_rets)),
        9: list(enumerate(exp5b1_best_ho_rets)),
    }
    # Exp 5B-2 final checkpoints are also the selected best in all three seeds.
    for mode, label, color in [
        ("latest_greedy", "Greedy", "#0891b2"),
        ("latest_stoch", "Stoch", "#0e7490"),
    ]:
        wins = HELDOUT_N200_WIN_RATES[mode]["exp5b2"]
        rets = HELDOUT_N200_MEAN_RETURNS[mode]["exp5b2"]
        idx = len(methods)
        methods.append(f"Exp 5B-2\n{label} Latest\n(3s, HO 200)")
        win_rates.append(float(np.mean(wins)))
        win_stds.append(float(np.std(wins, ddof=1)))
        mean_returns.append(float(np.mean(rets)))
        ret_stds.append(float(np.std(rets, ddof=1)))
        colors.append(color)
        seed_dots_win[idx] = list(enumerate(wins))
        seed_dots_ret[idx] = list(enumerate(rets))
    seed_styles = {
        0: ("o", "#0f172a", "Seed 0"),
        1: ("D", "#facc15", "Seed 1"),
        2: ("^", "#f43f5e", "Seed 2"),
    }
    seed_offsets = {
        2: [-0.14, 0.14],
        3: [-0.19, 0.0, 0.19],
    }

    x = np.arange(len(methods))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6.8))

    def _draw_panel(
        ax: plt.Axes,
        values: list[float],
        stds: list[float],
        seed_dots: dict[int, list[tuple[int, float]]],
        title: str,
        ylabel: str,
        ylim_top: float,
        fmt_fn,
        is_win_panel: bool,
    ) -> None:
        bars = ax.bar(
            x,
            values,
            color=colors,
            width=0.66,
            edgecolor="#1e293b",
            linewidth=0.65,
            zorder=2,
        )

        # Sample-std (ddof=1) error bars on multi-seed bars
        for idx, sd in enumerate(stds):
            if sd > 0.0:
                ax.errorbar(
                    [idx],
                    [values[idx]],
                    yerr=[sd],
                    fmt="none",
                    ecolor="#1e293b",
                    elinewidth=1.25,
                    capsize=3.5,
                    capthick=1.1,
                    alpha=0.85,
                    zorder=3,
                )

        # Vertical split divider between standard s0 evals and unseen held-out N=200
        ax.axvline(4.5, color="#94a3b8", linestyle="--", linewidth=1.1, zorder=1)
        ax.text(
            2.0,
            ylim_top * 0.955,
            "Standard Eval (seed=0, N=50 / 100)",
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#475569",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#f8fafc", "ec": "#cbd5e1", "lw": 0.7},
        )
        ax.text(
            8.0,
            ylim_top * 0.955,
            "Unseen Held-Out N=200 (seeds 100..299, ±1 SD)",
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.20", "fc": "#ecfdf5", "ec": "#6ee7b7", "lw": 0.75},
        )

        # Plot individual seed markers for multi-seed bars
        seen_labels: set[str] = set()
        for idx, pts in seed_dots.items():
            offsets = seed_offsets[len(pts)]
            for (seed_id, yval), dx in zip(pts, offsets):
                marker, mcolor, mlabel = seed_styles[seed_id]
                ax.scatter(
                    [idx + dx],
                    [yval],
                    marker=marker,
                    s=44,
                    color=mcolor,
                    edgecolor="#0f172a",
                    linewidth=0.85,
                    zorder=5,
                    label=mlabel if mlabel not in seen_labels else None,
                )
                seen_labels.add(mlabel)

        # Annotate bar values without colliding with overlaid seed dots or error bars
        for idx, (bar, val) in enumerate(zip(bars, values)):
            cx = bar.get_x() + bar.get_width() / 2.0
            if idx == 4:
                # Wireheaded 0% bar
                label_txt = "0%\n(wire-\nheaded)" if is_win_panel else "0.000\n(wire-\nheaded)"
                ax.text(
                    cx,
                    ylim_top * 0.02,
                    label_txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#b91c1c",
                    linespacing=1.05,
                )
            elif idx in seed_dots:
                # Place mean label cleanly inside the lower portion of the bar,
                # strictly below all error-bar lower caps and individual seed dots.
                label_y = 12.5 if is_win_panel else 0.095
                ax.text(
                    cx,
                    label_y,
                    f"mean\n{fmt_fn(val)}",
                    ha="center",
                    va="center",
                    fontsize=7.9,
                    fontweight="bold",
                    color="#ffffff",
                    linespacing=1.15,
                    zorder=4,
                )
            else:
                pad = ylim_top * 0.016
                ax.text(
                    cx,
                    val + pad,
                    fmt_fn(val),
                    ha="center",
                    va="bottom",
                    fontsize=8.4,
                    fontweight="bold",
                    color="#0f172a",
                )

        # Highlight Exp 5B-2 stability above the latest-policy bars.
        if is_win_panel:
            ax.annotate(
                "Exp 5B-2: 70.0% gr / 74.0% st\n10.7× tighter SD; 3/3 peak @100k",
                xy=(11, 77.0),
                xytext=(7.1, 82.0),
                fontsize=7.9,
                fontweight="bold",
                color="#065f46",
                arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.05},
                bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": "#34d399", "lw": 0.85},
                zorder=6,
            )

        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=7.2)
        ax.set_ylim(0, ylim_top)
        ax.grid(True, axis="y", alpha=0.65)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0.01, 0.86),
            fontsize=7.9,
            title="Per-Seed Points",
            title_fontsize=7.9,
        )

    _draw_panel(
        ax1,
        win_rates,
        win_stds,
        seed_dots_win,
        title="Success Rate (%)",
        ylabel="Win Rate (%)",
        ylim_top=98.0,
        fmt_fn=lambda v: f"{v:.1f}%" if v >= 35.0 else f"{v:.0f}%",
        is_win_panel=True,
    )
    _draw_panel(
        ax2,
        mean_returns,
        ret_stds,
        seed_dots_ret,
        title="Mean Episode Return",
        ylabel="Mean Return",
        ylim_top=0.68,
        fmt_fn=lambda v: f"{v:.3f}",
        is_win_panel=False,
    )

    fig.suptitle(
        "MiniGrid-FourRooms-v0 (Full-7 Actions): Full Progression to Exp 5B-2 (RMSNorm + SiLU + Two-Hot Critic)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Left of divider: clean seed=0 evals (N=100, seeds 0..99; N=50 for Exp 3 CEM). "
        "Right of divider: standalone task actor on unseen held-out N=200 (seeds 100..299; greedy except labeled stoch); bars show cross-seed mean ± 1 sample SD (ddof=1) with per-seed dots.\n"
        "Base: 2 seeds; Exp 4b / 5B-1 / 5B-2: 3 seeds (N=600 pooled). Exp 5B-2: 70.0% ± 1.3% greedy / 74.0% ± 2.3% stoch; 3/3 best == latest at 100k.",
        ha="center",
        va="bottom",
        fontsize=7.9,
        color="#475569",
        linespacing=1.3,
    )
    fig.tight_layout(rect=(0, 0.065, 1, 0.94))

    out_path = PLOTS_DIR / "dreamer_method_comparison.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _load_binned_train_metric(
    metrics_path: Path, key: str, min_update: int = 750, bin_size: int = 250
) -> tuple[list[float], list[float]]:
    rows = _load_jsonl(metrics_path)
    pts = [
        (float(r["env_steps"]) / 1000.0, float(r[key]))
        for r in rows
        if int(r.get("update", 0)) >= min_update and r.get(key) is not None
    ]
    if not pts:
        return [], []
    # Anchor exact starting point at first online eval (update=750, 20.0k)
    xs: list[float] = [pts[0][0]]
    ys: list[float] = [pts[0][1]]
    for i in range(1, len(pts), bin_size):
        chunk = pts[i : i + bin_size]
        if not chunk:
            continue
        xs.append(chunk[-1][0])
        ys.append(float(np.mean([v for _, v in chunk])))
    return xs, ys


def generate_exp4_vs_exp4b_diagnosis() -> Path:
    exp4_x, exp4_v = _load_binned_train_metric(
        EXP4_METRICS_DIR / "train_metrics.jsonl", "critic_value_mean", min_update=750, bin_size=250
    )
    exp4b_tx, exp4b_tv = _load_binned_train_metric(
        EXP4B_METRICS_DIR / "train_metrics.jsonl", "critic_value_mean", min_update=750, bin_size=250
    )
    exp4b_ex, exp4b_ev = _load_binned_train_metric(
        EXP4B_METRICS_DIR / "train_metrics.jsonl",
        "explorer_critic_value_mean",
        min_update=750,
        bin_size=125,
    )

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.4, 5.8))

    # --- Left Panel: Imagined Critic Value V Trajectory (20k -> 100k, seed=0) ---
    ax_l.axhspan(1.0, 3.45, color="#fee2e2", alpha=0.45, zorder=0)
    ax_l.axhline(
        1.0,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.6,
        zorder=2,
        label="Extrinsic Termination Ceiling (R_max = 1.0)",
    )

    ax_l.plot(
        exp4_x,
        exp4_v,
        color="#dc2626",
        linewidth=2.4,
        label="Exp 4 Coupled Critic V (wireheaded → 0% final)",
        zorder=4,
    )
    ax_l.plot(
        exp4b_ex,
        exp4b_ev,
        color="#7c3aed",
        linestyle="-.",
        linewidth=2.0,
        alpha=0.9,
        label="Exp 4b Explorer Critic V (quarantined: 2.26–2.71)",
        zorder=3,
    )
    ax_l.plot(
        exp4b_tx,
        exp4b_tv,
        color="#059669",
        linewidth=2.5,
        label="Exp 4b Task Critic V (pure extrinsic: 0.44 → 0.79)",
        zorder=5,
    )

    # Clear non-overlapping callouts
    ax_l.text(
        98.8,
        1.07,
        "Wireheading Zone (V > 1.0): goal termination destroys future intrinsic return",
        ha="right",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color="#991b1b",
    )
    ax_l.annotate(
        "Exp 4 V inflates to 2.20 (> 1.0)\n→ 0.0% wins, 0.0% succ|gvis",
        xy=(40.4, 2.20),
        xytext=(42.5, 1.48),
        fontsize=8.3,
        fontweight="bold",
        color="#991b1b",
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.15},
        bbox={"boxstyle": "round,pad=0.28", "fc": "#fef2f2", "ec": "#fca5a5", "lw": 0.9},
        zorder=6,
    )
    ax_l.annotate(
        "Exp 4b Task V strictly < 1.0\n(max 0.86, final 0.79) → zero wireheading",
        xy=(82.0, 0.78),
        xytext=(44.0, 0.25),
        fontsize=8.3,
        fontweight="bold",
        color="#065f46",
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.15},
        bbox={"boxstyle": "round,pad=0.28", "fc": "#ecfdf5", "ec": "#6ee7b7", "lw": 0.9},
        zorder=6,
    )

    ax_l.set_title("A. Imagined Critic Value V Trajectory (20k → 100k, seed=0)", pad=8)
    ax_l.set_xlabel("Environment Steps (thousands)")
    ax_l.set_ylabel("Imagined Critic Value Mean (V)")
    ax_l.set_xlim(18.5, 102.0)
    ax_l.set_ylim(0.0, 3.45)
    ax_l.grid(True, alpha=0.6)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.legend(loc="upper left", fontsize=7.9)

    # --- Right Panel: Multi-Seed Held-Out N=200 (Baseline n=2 vs Exp 4b n=3) ---
    groups = [
        ("latest_greedy", "Latest\nGreedy"),
        ("latest_stoch", "Latest\nStoch"),
        ("best_greedy", "Best\nGreedy"),
        ("best_stoch", "Best\nStoch"),
    ]
    base_means = [float(np.mean(HELDOUT_N200_WIN_RATES[k]["baseline"])) for k, _ in groups]
    exp4b_means = [float(np.mean(HELDOUT_N200_WIN_RATES[k]["exp4b"])) for k, _ in groups]

    gx = np.arange(len(groups))
    width = 0.35

    bars_b = ax_r.bar(
        gx - width / 2,
        base_means,
        width=width,
        color="#64748b",
        edgecolor="#1e293b",
        linewidth=0.6,
        label="Baseline Mean (2 seeds: 0, 1)",
        zorder=2,
    )
    bars_e = ax_r.bar(
        gx + width / 2,
        exp4b_means,
        width=width,
        color="#2563eb",
        edgecolor="#1e293b",
        linewidth=0.6,
        label="Exp 4b Mean (3 seeds: 0, 1, 2)",
        zorder=2,
    )

    seed_styles = {
        0: ("o", "#0f172a", "Seed 0"),
        1: ("D", "#facc15", "Seed 1"),
        2: ("^", "#f43f5e", "Seed 2"),
    }
    seen_seed_labels: set[str] = set()
    for i, (key, _) in enumerate(groups):
        b_vals = HELDOUT_N200_WIN_RATES[key]["baseline"]
        e_vals = HELDOUT_N200_WIN_RATES[key]["exp4b"]

        for s_idx, (val, dx) in enumerate(zip(b_vals, [-0.07, 0.07])):
            marker, mcolor, mlabel = seed_styles[s_idx]
            ax_r.scatter(
                [gx[i] - width / 2 + dx],
                [val],
                marker=marker,
                s=52,
                color=mcolor,
                edgecolor="#0f172a",
                linewidth=0.85,
                zorder=5,
                label=mlabel if mlabel not in seen_seed_labels else None,
            )
            seen_seed_labels.add(mlabel)

        for s_idx, (val, dx) in enumerate(zip(e_vals, [-0.09, 0.0, 0.09])):
            marker, mcolor, mlabel = seed_styles[s_idx]
            ax_r.scatter(
                [gx[i] + width / 2 + dx],
                [val],
                marker=marker,
                s=52,
                color=mcolor,
                edgecolor="#0f172a",
                linewidth=0.85,
                zorder=5,
                label=mlabel if mlabel not in seen_seed_labels else None,
            )
            seen_seed_labels.add(mlabel)

        # Bar mean labels cleanly inside lower-middle of bars (y=16, well below lowest dot 29.0%)
        ax_r.text(
            bars_b[i].get_x() + bars_b[i].get_width() / 2.0,
            16.0,
            f"mean\n{base_means[i]:.1f}%",
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#ffffff",
            linespacing=1.15,
            zorder=4,
        )
        ax_r.text(
            bars_e[i].get_x() + bars_e[i].get_width() / 2.0,
            16.0,
            f"mean\n{exp4b_means[i]:.1f}%",
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#ffffff",
            linespacing=1.15,
            zorder=4,
        )

        # Delta badge cleanly above the tallest scatter point in each group
        group_max = max(max(b_vals), max(e_vals))
        delta_pp = exp4b_means[i] - base_means[i]
        ax_r.text(
            gx[i],
            group_max + 3.2,
            f"+{delta_pp:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1d4ed8",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#eff6ff", "ec": "#93c5fd", "lw": 0.8},
            zorder=6,
        )

    # Explicit callout for peak seed (exp4b_seed1 = 64.0%)
    ax_r.annotate(
        "exp4b_seed1: 64.0%",
        xy=(2 + width / 2, 64.0),
        xytext=(2.58, 72.5),
        fontsize=8.0,
        fontweight="bold",
        color="#0f172a",
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "#fef9c3", "ec": "#eab308", "lw": 0.8},
        zorder=6,
    )

    ax_r.set_title("B. Multi-Seed Held-Out N=200 (seeds 100..299): Baseline vs. Exp 4b", pad=8)
    ax_r.set_ylabel("Held-Out Success Rate (%)")
    ax_r.set_xticks(gx)
    ax_r.set_xticklabels([lbl for _, lbl in groups], fontsize=9.2)
    ax_r.set_ylim(0, 84)
    ax_r.grid(True, axis="y", alpha=0.6)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.legend(loc="upper left", fontsize=7.9, ncol=2)

    fig.suptitle(
        "Exp 4 Wireheading Diagnosis & Exp 4b Decoupled Dual-Actor Multi-Seed Confirmation",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Left: 250-update binned imagined critic V from train_metrics.jsonl (seed=0). "
        "Right: standalone task_actor_critic on unseen held-out N=200 (seeds 100..299).\n"
        "Baseline has n=2 (seeds 0, 1; seed 2 pending) vs. Exp 4b n=3 (seeds 0, 1, 2); "
        "matched-seed deltas favor Exp 4b 2/2 on all 4 metrics.",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#475569",
        linespacing=1.3,
    )
    fig.tight_layout(rect=(0, 0.065, 1, 0.94))

    out_path = PLOTS_DIR / "dreamer_exp4_vs_exp4b_diagnosis.png"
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


def generate_exp5b1_discrete_rssm() -> Path:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.2, 6.3))

    # --- Left Panel: Exact 3-vs-3 Held-Out N=200 (N=600 Pooled) Exp 4b vs Exp 5B-1 ---
    groups = [
        ("latest_greedy", "Latest\nGreedy"),
        ("latest_stoch", "Latest\nStoch"),
        ("best_greedy", "Best\nGreedy"),
        ("best_stoch", "Best\nStoch"),
    ]
    exp4b_means = [float(np.mean(HELDOUT_N200_WIN_RATES[k]["exp4b"])) for k, _ in groups]
    exp4b_stds = [float(np.std(HELDOUT_N200_WIN_RATES[k]["exp4b"], ddof=1)) for k, _ in groups]
    exp5b1_means = [float(np.mean(HELDOUT_N200_WIN_RATES[k]["exp5b1"])) for k, _ in groups]
    exp5b1_stds = [float(np.std(HELDOUT_N200_WIN_RATES[k]["exp5b1"], ddof=1)) for k, _ in groups]

    gx = np.arange(len(groups))
    width = 0.36

    bars_4b = ax_l.bar(
        gx - width / 2,
        exp4b_means,
        width=width,
        color="#2563eb",
        edgecolor="#1e293b",
        linewidth=0.65,
        label="Exp 4b: Gaussian 32-d (3 seeds)",
        zorder=2,
    )
    bars_5b = ax_l.bar(
        gx + width / 2,
        exp5b1_means,
        width=width,
        color="#059669",
        edgecolor="#1e293b",
        linewidth=0.65,
        label="Exp 5B-1: Discrete 32×32 Cat. (3 seeds)",
        zorder=2,
    )

    # ±1 sample SD error bars
    ax_l.errorbar(
        gx - width / 2,
        exp4b_means,
        yerr=exp4b_stds,
        fmt="none",
        ecolor="#1e293b",
        elinewidth=1.2,
        capsize=3.2,
        capthick=1.05,
        alpha=0.82,
        zorder=3,
    )
    ax_l.errorbar(
        gx + width / 2,
        exp5b1_means,
        yerr=exp5b1_stds,
        fmt="none",
        ecolor="#1e293b",
        elinewidth=1.2,
        capsize=3.2,
        capthick=1.05,
        alpha=0.82,
        zorder=3,
    )

    seed_styles = {
        0: ("o", "#0f172a", "Seed 0"),
        1: ("D", "#facc15", "Seed 1"),
        2: ("^", "#f43f5e", "Seed 2"),
    }
    seen_labels: set[str] = set()
    for i, (key, _) in enumerate(groups):
        v4 = HELDOUT_N200_WIN_RATES[key]["exp4b"]
        v5 = HELDOUT_N200_WIN_RATES[key]["exp5b1"]

        for s_idx, (val, dx) in enumerate(zip(v4, [-0.10, 0.0, 0.10])):
            marker, mcolor, mlabel = seed_styles[s_idx]
            ax_l.scatter(
                [gx[i] - width / 2 + dx],
                [val],
                marker=marker,
                s=48,
                color=mcolor,
                edgecolor="#0f172a",
                linewidth=0.85,
                zorder=5,
                label=mlabel if mlabel not in seen_labels else None,
            )
            seen_labels.add(mlabel)

        for s_idx, (val, dx) in enumerate(zip(v5, [-0.10, 0.0, 0.10])):
            marker, mcolor, mlabel = seed_styles[s_idx]
            ax_l.scatter(
                [gx[i] + width / 2 + dx],
                [val],
                marker=marker,
                s=48,
                color=mcolor,
                edgecolor="#0f172a",
                linewidth=0.85,
                zorder=5,
                label=mlabel if mlabel not in seen_labels else None,
            )
            seen_labels.add(mlabel)

        # Bar mean labels inside lower portion of bars (strictly below all dots & error caps)
        ax_l.text(
            bars_4b[i].get_x() + bars_4b[i].get_width() / 2.0,
            16.5,
            f"mean\n{exp4b_means[i]:.1f}%",
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color="#ffffff",
            linespacing=1.15,
            zorder=4,
        )
        ax_l.text(
            bars_5b[i].get_x() + bars_5b[i].get_width() / 2.0,
            16.5,
            f"mean\n{exp5b1_means[i]:.1f}%",
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color="#ffffff",
            linespacing=1.15,
            zorder=4,
        )

        # Delta + exact pooled N=600 McNemar p-value badge above 79.0% dots
        delta_pp = exp5b1_means[i] - exp4b_means[i]
        pval = EXP5B1_VS_EXP4B_MCNEMAR_P[key]
        ax_l.text(
            gx[i],
            83.5,
            f"+{delta_pp:.1f} pp\np = {pval:.2e}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#065f46",
            linespacing=1.15,
            bbox={"boxstyle": "round,pad=0.25", "fc": "#ecfdf5", "ec": "#34d399", "lw": 0.85},
            zorder=6,
        )

    ax_l.set_title("A. Exact 3-vs-3 Held-Out N=200 (N=600 Pooled): Exp 4b vs. Exp 5B-1", pad=8)
    ax_l.set_ylabel("Held-Out Success Rate (%)")
    ax_l.set_xticks(gx)
    ax_l.set_xticklabels([lbl for _, lbl in groups], fontsize=9.2)
    ax_l.set_ylim(0, 110)
    ax_l.grid(True, axis="y", alpha=0.6)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.legend(loc="upper center", ncol=2, fontsize=7.9, columnspacing=1.2)

    # --- Right Panel: Mechanistic Decomposition (gvis vs. succ|gvis, iso-success contours) ---
    xg = np.linspace(48.0, 92.0, 200)
    yg = np.linspace(62.0, 102.0, 200)
    XX, YY = np.meshgrid(xg, yg)
    ZZ = (XX * YY) / 100.0
    contour_levels = [35, 45, 55, 65, 75, 85]
    cs = ax_r.contour(
        XX,
        YY,
        ZZ,
        levels=contour_levels,
        colors="#cbd5e1",
        linestyles="--",
        linewidths=0.9,
        zorder=1,
    )
    ax_r.clabel(
        cs,
        fmt=lambda v: f"{int(v)}% win",
        inline=True,
        fontsize=7.4,
        colors="#64748b",
        manual=[(53.5, 65.5), (60.0, 75.0), (74.5, 73.8), (82.5, 78.8), (87.0, 86.2), (88.5, 96.0)],
    )

    # Highlight near-ceiling conversion zone for Exp 5B-1
    ax_r.axhspan(90.0, 96.5, color="#d1fae5", alpha=0.55, zorder=0)
    ax_r.text(
        49.0,
        95.6,
        "Near-Ceiling Zone\n(92.0% gr / 93.5% st)",
        ha="left",
        va="top",
        fontsize=7.4,
        fontweight="bold",
        color="#065f46",
        linespacing=1.15,
        zorder=2,
    )

    pts_4b = HELDOUT_N200_DECOMP_LATEST_GREEDY["exp4b"]
    pts_5b = HELDOUT_N200_DECOMP_LATEST_GREEDY["exp5b1"]

    # Matched-seed transition arrows (Exp 4b -> Exp 5B-1, latest greedy)
    for s_idx, ((x4, y4), (x5, y5)) in enumerate(zip(pts_4b, pts_5b)):
        arrow_color = "#059669" if s_idx != 1 else "#d97706"
        ax_r.annotate(
            "",
            xy=(x5, y5),
            xytext=(x4, y4),
            arrowprops={
                "arrowstyle": "->,head_width=0.28,head_length=0.45",
                "color": arrow_color,
                "lw": 1.6,
                "alpha": 0.78,
                "shrinkA": 7,
                "shrinkB": 8,
            },
            zorder=3,
        )

    # Seed 1 best (75.6k) -> latest (100k) late-training gvis drift arrow
    s1b_x, s1b_y = EXP5B1_SEED1_BEST_GREEDY_DECOMP
    s1l_x, s1l_y = pts_5b[1]
    ax_r.scatter(
        [s1b_x],
        [s1b_y],
        marker="D",
        s=58,
        facecolors="#fef3c7",
        edgecolors="#b45309",
        linewidths=1.2,
        zorder=4,
        label="5B-1 s1 Best (75.6k: 59.0%)",
    )
    ax_r.annotate(
        "",
        xy=(s1l_x, s1l_y),
        xytext=(s1b_x, s1b_y),
        arrowprops={
            "arrowstyle": "->,head_width=0.25,head_length=0.4",
            "color": "#b45309",
            "lw": 1.35,
            "ls": ":",
            "shrinkA": 6,
            "shrinkB": 7,
        },
        zorder=4,
    )

    # Plot Exp 4b and Exp 5B-1 seed points
    for s_idx, (x4, y4) in enumerate(pts_4b):
        marker, _, _ = seed_styles[s_idx]
        ax_r.scatter(
            [x4],
            [y4],
            marker=marker,
            s=72,
            facecolors="#93c5fd",
            edgecolors="#1d4ed8",
            linewidths=1.35,
            zorder=5,
            label="Exp 4b Seeds (s0 ●, s1 ◆, s2 ▲)" if s_idx == 0 else None,
        )
    for s_idx, (x5, y5) in enumerate(pts_5b):
        marker, _, _ = seed_styles[s_idx]
        ax_r.scatter(
            [x5],
            [y5],
            marker=marker,
            s=86,
            facecolors="#059669",
            edgecolors="#0f172a",
            linewidths=1.1,
            zorder=6,
            label="Exp 5B-1 Seeds (s0 ●, s1 ◆, s2 ▲)" if s_idx == 0 else None,
        )

    # Group means as bold stars
    m4_x, m4_y = float(np.mean([p[0] for p in pts_4b])), float(np.mean([p[1] for p in pts_4b]))
    m5_x, m5_y = float(np.mean([p[0] for p in pts_5b])), float(np.mean([p[1] for p in pts_5b]))
    ax_r.scatter(
        [m4_x],
        [m4_y],
        marker="*",
        s=195,
        color="#1d4ed8",
        edgecolor="#ffffff",
        linewidth=0.8,
        zorder=7,
        label=f"Exp 4b Mean ({m4_x:.1f}%, {m4_y:.1f}%)",
    )
    ax_r.scatter(
        [m5_x],
        [m5_y],
        marker="*",
        s=215,
        color="#047857",
        edgecolor="#ffffff",
        linewidth=0.8,
        zorder=7,
        label=f"Exp 5B-1 Mean ({m5_x:.1f}%, {m5_y:.1f}%)",
    )

    # Clean non-overlapping text callouts on key seeds
    ax_r.annotate(
        "5B-1 s0: 79.0% win\n(84.0% gvis, 94.0% conv)",
        xy=(84.0, 94.0),
        xytext=(90.8, 98.8),
        ha="right",
        fontsize=7.7,
        fontweight="bold",
        color="#065f46",
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": "#34d399", "lw": 0.8},
        zorder=8,
    )
    ax_r.annotate(
        "5B-1 s1 late gvis drift\n(70.5% → 57.0% gvis;\nconv rose 83.7% → 90.4%)",
        xy=(57.0, 90.4),
        xytext=(49.0, 81.2),
        fontsize=7.5,
        fontweight="bold",
        color="#92400e",
        linespacing=1.15,
        arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "#fffbeb", "ec": "#f59e0b", "lw": 0.8},
        zorder=8,
    )
    ax_r.annotate(
        "5B-1 s2: 59.5%\n(+16.5 pp vs 4b)",
        xy=(65.0, 91.54),
        xytext=(65.5, 98.8),
        ha="center",
        fontsize=7.5,
        fontweight="bold",
        color="#065f46",
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 0.95},
        bbox={"boxstyle": "round,pad=0.20", "fc": "#ecfdf5", "ec": "#6ee7b7", "lw": 0.75},
        zorder=8,
    )
    ax_r.text(
        63.4,
        67.1,
        "4b s2",
        ha="left",
        va="top",
        fontsize=7.3,
        color="#1d4ed8",
        fontweight="bold",
    )
    ax_r.text(
        52.6,
        76.2,
        "4b s0",
        ha="center",
        va="top",
        fontsize=7.3,
        color="#1d4ed8",
        fontweight="bold",
    )
    ax_r.text(
        72.1,
        80.6,
        "4b s1",
        ha="left",
        va="center",
        fontsize=7.3,
        color="#1d4ed8",
        fontweight="bold",
    )

    # World-model & bottleneck diagnostic callout box in empty lower-right corner
    ax_r.text(
        91.0,
        63.2,
        "Discrete 32×32 RSSM Diagnostics:\n"
        "• Recon MSE: 0.00071 vs 0.00196 (2.76× lower)\n"
        "• Post. Entropy: 40.8–43.1 nats | KL: 1.16–1.30\n"
        "• ~85% of misses = goal_never_visible → Exp 5B-2",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="#0f172a",
        linespacing=1.28,
        bbox={"boxstyle": "round,pad=0.32", "fc": "#f8fafc", "ec": "#64748b", "lw": 0.85},
        zorder=8,
    )

    ax_r.set_title("B. Mechanistic Decomposition (Latest Greedy): Exploration vs. Conversion", pad=8)
    ax_r.set_xlabel("Goal-Visible Rate — Exploration Coverage (%)")
    ax_r.set_ylabel("Success | Goal Visible — Conversion (%)")
    ax_r.set_xlim(48.0, 92.0)
    ax_r.set_ylim(62.0, 103.5)
    ax_r.grid(True, alpha=0.45)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.legend(loc="lower left", fontsize=7.2, framealpha=0.95)

    fig.suptitle(
        "Exp 5B-1 (DreamerV2/V3 32×32 Discrete Categorical RSSM) vs. Exp 4b (Gaussian 32-d) — 3-Seed 100k Pack",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Left: standalone task_actor_critic on unseen held-out N=200 (seeds 100..299; N=600 pooled across training seeds 0, 1, 2); bars show mean ± 1 sample SD (ddof=1), exact two-sided McNemar p.\n"
        "Right: Success = gvis × (succ|gvis) (since succ|unseen = 0%). Discrete latents push all 3 seeds into the 90–94% conversion ceiling; remaining variance is gvis (explorer 61.5%–89.5%).",
        ha="center",
        va="bottom",
        fontsize=7.9,
        color="#475569",
        linespacing=1.3,
    )
    fig.tight_layout(rect=(0, 0.065, 1, 0.94))

    out_path = PLOTS_DIR / "dreamer_exp5b1_discrete_rssm.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_exp5b2_dreamerv3() -> Path:
    """Verified Stage 2 report and results.md; all rates use held-out N=200."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, (left, right) = plt.subplots(1, 2, figsize=(16.8, 6.8))
    methods = ["exp4b", "exp5b1", "exp5b2"]
    names = ["Exp 4b", "Exp 5B-1", "Exp 5B-2"]
    colors = ["#2563eb", "#10b981", "#0891b2"]
    for mode, offset, hatch in [
        ("latest_greedy", -0.19, ""), ("latest_stoch", 0.19, "//")
    ]:
        for i, method in enumerate(methods):
            values = HELDOUT_N200_WIN_RATES[mode][method]
            mean, sd = np.mean(values), np.std(values, ddof=1)
            left.bar(i + offset, mean, width=0.34, color=colors[i], hatch=hatch,
                     edgecolor="#1e293b", yerr=sd, capsize=4, zorder=2)
            for seed, (value, marker, color) in enumerate(zip(
                values, ["o", "D", "^"], ["#0f172a", "#facc15", "#f43f5e"]
            )):
                left.scatter(i + offset + (seed - 1) * 0.085, value,
                             marker=marker, color=color, edgecolor="#0f172a", s=42, zorder=4)
            left.text(i + offset, 19, f"{mean:.1f}%\n± {sd:.1f}%", ha="center",
                      color="white", fontsize=10, weight="bold",
                      bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="none", alpha=0.65))
    left.set(xticks=range(3), xticklabels=names, ylim=(0, 103),
             ylabel="Held-out success (%)", title="A. Latest policy: mean ± sample SD across 3 seeds")
    left.text(1, 88, "Greedy SD: ±14.15% → ±1.32% (10.7× tighter)\nExp 5B-2: 3/3 best == latest at 100k",
              ha="center", color="#065f46", weight="bold", fontsize=10)
    handles = [Patch(facecolor="white", edgecolor="#1e293b", label="Latest greedy"),
               Patch(facecolor="white", edgecolor="#1e293b", hatch="//", label="Latest stoch")]
    handles += [Line2D([], [], linestyle="", marker=m, color=c, markeredgecolor="#0f172a", label=f"s{i}")
                for i, (m, c) in enumerate(zip(["o", "D", "^"], ["#0f172a", "#facc15", "#f43f5e"]))]
    left.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.09), ncol=5, fontsize=9)

    # Means of per-seed conditional conversion rates (not ratio of mean rates).
    series = [
        ([62.333333, 68.666667, 73.333333], "#ea580c", "-", "o", "Task gvis · greedy"),
        ([63.666667, 70.666667, 77.833333], "#ea580c", "--", "s", "Task gvis · stoch"),
        ([75.5, 92.0, 95.5], "#047857", "-", "o", "succ | gvis · greedy"),
        ([75.5, 93.5, 95.1], "#047857", "--", "s", "succ | gvis · stoch"),
    ]
    for vals, color, style, marker, label in series:
        right.plot(range(3), vals, color=color, linestyle=style, marker=marker, label=label, lw=2)
    right.text(2.07, 97.3, "95.5% greedy", color="#047857", fontsize=9)
    right.text(2.07, 93.1, "95.1% stoch", color="#047857", fontsize=9)
    right.text(2.07, 77.8, "77.8% stoch", color="#9a3412", fontsize=9)
    right.text(2.07, 72.8, "73.3% greedy", color="#9a3412", fontsize=9)
    right.set(xticks=range(3), xticklabels=names, xlim=(-0.15, 2.8), ylim=(30, 103),
              ylabel="Held-out rate (%)", title="B. Task goal discovery and visible-goal conversion")
    right.text(0.03, 0.04,
               "Pixel recon MSE: 0.000515* (−27.5% vs 5B-1; 3.81× lower vs 4b)\n"
               "Task critic V: 0.683–0.704; observed max 0.827 < 1.0*\n"
               "~87% of remaining failures: goal_never_visible",
               transform=right.transAxes, fontsize=9, color="#334155",
               bbox=dict(boxstyle="round,pad=0.5", fc="#f8fafc", ec="#cbd5e1"))
    right.legend(loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2, fontsize=9)
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.65)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Exp 5B-2 · DreamerV3 Stabilization: RMSNorm + SiLU + Symlog Two-Hot 255-Bin Critic",
                 weight="bold", fontsize=14)
    fig.text(0.5, 0.015,
             "Unseen episodes 100..299: N=200 per training seed (s0, s1, s2), N=600 pooled; SD uses ddof=1. Right: per-seed means, latest checkpoints.\n"
             "*Recon MSE and critic maximum use complete s0/s1 logs; s2 metrics were not recovered. See results.md for diagnostic coverage and sync recovery.",
             ha="center", fontsize=8, color="#475569")
    fig.tight_layout(rect=(0, 0.085, 1, 0.95))
    out = PLOTS_DIR / "dreamer_exp5b2_dreamerv3.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate tracked Dreamer figures.")
    parser.add_argument("--summary-only", action="store_true",
                        help="Generate comparison and Exp 5B-2 figures without local artifacts.")
    args = parser.parse_args()
    _apply_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    generated = [generate_method_comparison(), generate_exp5b2_dreamerv3()]
    if not args.summary_only:
        generated += [
            generate_learning_curve(), generate_exp4_vs_exp4b_diagnosis(),
            generate_exp5b1_discrete_rssm(), generate_reconstruction_examples(),
        ]
    for path in generated:
        size_kb = path.stat().st_size / 1024.0
        print(f"Wrote {path.relative_to(ROOT)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
