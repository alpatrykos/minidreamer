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
    },
    "latest_stoch": {
        "baseline": [30.5, 43.5],        # seeds 0, 1
        "exp4b": [40.0, 61.5, 44.0],     # seeds 0, 1, 2
    },
    "best_greedy": {
        "baseline": [36.5, 57.5],        # seeds 0, 1
        "exp4b": [45.0, 64.0, 45.5],     # seeds 0, 1, 2
    },
    "best_stoch": {
        "baseline": [37.0, 48.0],        # seeds 0, 1
        "exp4b": [43.0, 56.5, 41.0],     # seeds 0, 1, 2
    },
}

HELDOUT_N200_MEAN_RETURNS: dict[str, dict[str, list[float]]] = {
    "latest_greedy": {
        "baseline": [0.2218, 0.3205],
        "exp4b": [0.3154, 0.4207, 0.3162],
    },
    "best_greedy": {
        "baseline": [0.2634, 0.3864],
        "exp4b": [0.3338, 0.4433, 0.3415],
    },
}

# Verified $0.00 unprivileged V_task-gated switching diagnostic on seed=0, held-out N=200
# (latest greedy, stepwise threshold V >= 0.7875 locked on dev seeds 0..99).
VGATE_SEED0_LATEST_GREEDY_WIN = 55.5     # 111/200 (McNemar p=0.0001 vs 41.0% standalone)
VGATE_SEED0_LATEST_GREEDY_RET = 0.3952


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
    baseline_eval = _load_json(BASELINE_EVAL_PATH)
    ppo_summary = _load_json(PPO_SUMMARY_PATH)
    exp4_summary = _load_json(EXP4_METRICS_DIR / "run_summary.json")

    base_ho_wins = HELDOUT_N200_WIN_RATES["latest_greedy"]["baseline"]
    exp4b_latest_ho_wins = HELDOUT_N200_WIN_RATES["latest_greedy"]["exp4b"]
    exp4b_best_ho_wins = HELDOUT_N200_WIN_RATES["best_greedy"]["exp4b"]

    base_ho_rets = HELDOUT_N200_MEAN_RETURNS["latest_greedy"]["baseline"]
    exp4b_latest_ho_rets = HELDOUT_N200_MEAN_RETURNS["latest_greedy"]["exp4b"]
    exp4b_best_ho_rets = HELDOUT_N200_MEAN_RETURNS["best_greedy"]["exp4b"]

    methods = [
        "Random\n(1s, N=100)",
        "Frozen WM\nCEM\n(1s, N=100)",
        "Exp 3 WM\nCEM\n(1s, N=50)",
        "PPO\n100k\n(1s, N=100)",
        "Exp 4\nCoupled\n(1s, N=100)",
        "Dreamer Base\nLatest\n(2s, HO 200)",
        "Exp 4b\nLatest\n(3s, HO 200)",
        "Exp 4b\nBest Ckpt\n(3s, HO 200)",
        "Exp 4b\nV_task-Gate*\n(s0, HO 200)",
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
        VGATE_SEED0_LATEST_GREEDY_WIN,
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
        VGATE_SEED0_LATEST_GREEDY_RET,
    ]
    colors = [
        "#94a3b8",  # Random
        "#64748b",  # Frozen WM CEM
        "#0ea5e9",  # Exp 3 CEM
        "#7c3aed",  # PPO 100k
        "#dc2626",  # Exp 4 wireheaded
        "#ea580c",  # Dreamer Baseline (2s, HO 200)
        "#2563eb",  # Exp 4b Latest (3s, HO 200)
        "#15803d",  # Exp 4b Best (3s, HO 200)
        "#0d9488",  # Exp 4b V_task-Gate* (s0 diag, HO 200)
    ]

    seed_dots_win: dict[int, list[tuple[int, float]]] = {
        5: list(enumerate(base_ho_wins)),
        6: list(enumerate(exp4b_latest_ho_wins)),
        7: list(enumerate(exp4b_best_ho_wins)),
    }
    seed_dots_ret: dict[int, list[tuple[int, float]]] = {
        5: list(enumerate(base_ho_rets)),
        6: list(enumerate(exp4b_latest_ho_rets)),
        7: list(enumerate(exp4b_best_ho_rets)),
    }
    seed_styles = {
        0: ("o", "#0f172a", "Seed 0"),
        1: ("D", "#facc15", "Seed 1"),
        2: ("^", "#f43f5e", "Seed 2"),
    }
    seed_offsets = {
        2: [-0.11, 0.11],
        3: [-0.15, 0.0, 0.15],
    }

    x = np.arange(len(methods))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.9))

    def _draw_panel(
        ax: plt.Axes,
        values: list[float],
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
            width=0.64,
            edgecolor="#1e293b",
            linewidth=0.6,
            zorder=2,
        )
        # Hatch the single-seed diagnostic bar so it stands out visually
        bars[8].set_hatch("///")
        bars[8].set_edgecolor("#134e4a")

        # Vertical split divider between standard s0 evals and unseen held-out N=200
        ax.axvline(4.5, color="#94a3b8", linestyle="--", linewidth=1.1, zorder=1)
        ax.text(
            2.0,
            ylim_top * 0.945,
            "Standard Eval (seed=0, N=50 / 100)",
            ha="center",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color="#475569",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#f8fafc", "ec": "#cbd5e1", "lw": 0.7},
        )
        ax.text(
            6.75,
            ylim_top * 0.945,
            "Unseen Held-Out N=200 (seeds 100..299, Greedy)",
            ha="center",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#eff6ff", "ec": "#93c5fd", "lw": 0.7},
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
                    s=46,
                    color=mcolor,
                    edgecolor="#0f172a",
                    linewidth=0.85,
                    zorder=5,
                    label=mlabel if mlabel not in seen_labels else None,
                )
                seen_labels.add(mlabel)

        # Annotate bar values without colliding with overlaid seed dots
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
                    fontsize=7.6,
                    fontweight="bold",
                    color="#b91c1c",
                    linespacing=1.05,
                )
            elif idx in seed_dots:
                # Place mean label cleanly inside the lower-middle of the bar,
                # well below the lowest per-seed dot (29.0% / 0.222) so bar mean
                # and individual seed markers are completely unambiguous.
                label_y = 13.5 if is_win_panel else 0.095
                ax.text(
                    cx,
                    label_y,
                    f"mean\n{fmt_fn(val)}",
                    ha="center",
                    va="center",
                    fontsize=8.1,
                    fontweight="bold",
                    color="#ffffff",
                    linespacing=1.15,
                    zorder=4,
                )
            else:
                pad = ylim_top * 0.018
                ax.text(
                    cx,
                    val + pad,
                    fmt_fn(val),
                    ha="center",
                    va="bottom",
                    fontsize=8.6,
                    fontweight="bold",
                    color="#0f172a",
                )

        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=7.6)
        ax.set_ylim(0, ylim_top)
        ax.grid(True, axis="y", alpha=0.65)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0.01, 0.85),
            fontsize=8.0,
            title="Per-Seed Points",
            title_fontsize=8.0,
        )

    _draw_panel(
        ax1,
        win_rates,
        seed_dots_win,
        title="Success Rate (%)",
        ylabel="Win Rate (%)",
        ylim_top=76.0,
        fmt_fn=lambda v: f"{v:.1f}%" if v >= 35.0 else f"{v:.0f}%",
        is_win_panel=True,
    )
    _draw_panel(
        ax2,
        mean_returns,
        seed_dots_ret,
        title="Mean Episode Return",
        ylabel="Mean Return",
        ylim_top=0.54,
        fmt_fn=lambda v: f"{v:.3f}",
        is_win_panel=False,
    )

    fig.suptitle(
        "MiniGrid-FourRooms-v0 (Full-7 Actions): Full Progression from Frozen Baseline to Exp 4b",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Left of divider: clean seed=0 evals (N=100, seeds 0..99; N=50 for Exp 3 CEM). "
        "Right of divider: unseen held-out N=200 (seeds 100..299, greedy); bars show cross-seed mean with per-seed dots (Base: seeds 0,1; Exp 4b: seeds 0,1,2).\n"
        "*Exp 4b V_task-Gate (55.5%, return 0.395) is a single-seed (seed=0) $0.00 diagnostic on dreamer_latest.pt (McNemar p=0.0001 vs 41.0% standalone; best.pt fragility noted in results.md).",
        ha="center",
        va="bottom",
        fontsize=8.0,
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


def main() -> None:
    _apply_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        generate_learning_curve(),
        generate_method_comparison(),
        generate_exp4_vs_exp4b_diagnosis(),
        generate_reconstruction_examples(),
    ]
    for path in generated:
        size_kb = path.stat().st_size / 1024.0
        print(f"Wrote {path.relative_to(ROOT)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
