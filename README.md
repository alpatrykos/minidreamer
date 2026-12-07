---
license: mit
tags:
- reinforcement-learning
- model-based-rl
- world-model
- dreamer
- minigrid
- fourrooms
- planning
---

# MiniDreamer

MiniDreamer is a compact Dreamer-style model-based reinforcement learning codebase for `MiniGrid-FourRooms-v0` (and `MiniGrid-Empty-8x8-v0`) from partial `64×64` egocentric RGB observations. It learns a recurrent latent world model using selected DreamerV2/V3 stabilization components (CNN encoder, **Discrete `32×32` Categorical RSSM** with straight-through one-hot + `1%` unimix + KL balancing or Gaussian RSSM, `RMSNorm + SiLU` MLPs, symlog two-hot 255-bin or scalar MSE critic, chroma-weighted decoder, scalar reward and terminated-only done heads) and supports both **latent Discrete Actor-Critic** trained in 15-step imagination (with optional decoupled Plan2Explore curiosity) and **discrete CEM planning** in latent space. It is not a full reimplementation of official DreamerV3—see the exact component breakdown in [docs/world_model_field_guide.md](docs/world_model_field_guide.md).

The repository contains:

- MiniGrid RGB environment wrappers (`full` 7-action and `restricted_3` navigation spaces) and bootstrap trajectory collection
- Episode-aware replay buffer with reproducible train/val/test splits and randomized-offset positive sequence oversampling
- CNN encoder, **DreamerV2/V3 Discrete `32×32` Categorical RSSM** (`stoch_type: categorical`, straight-through one-hot, `1%` unimix, `0.8` KL balancing) & Gaussian RSSM, reward/done heads, and chroma-weighted RGB decoder
- Latent `DiscreteActor` (unimix categorical) + EMA `ValueCritic` trained via imagined $\lambda$-returns (`src/train_dreamer.py`), including **Plan2Explore latent disagreement curiosity** and **decoupled dual-actor exploration** (`task_actor_critic` + `explorer_actor_critic` with unprivileged handoff)
- Discrete CEM planner with termination-aware return scoring and world-model diagnostic suite (`src/minidreamer/diagnostics.py`)
- Offline world-model trainer with resume support (`src/train_world_model_offline.py`) for controlled ablations on frozen replays
- Interactive **Dream Inspector** (`src/inspect_dream.py`, `src/minidreamer/inspector/`): live local web dashboard and standalone zero-dependency HTML replay exporter with 15-step dreams, 255-bin two-hot critic visualization, `32×32` latent heatmap, and real-time `G := R` "Erase Green Goal" counterfactuals
- Honest **World-Model Field Guide** ([docs/world_model_field_guide.md](docs/world_model_field_guide.md)) documenting the 5 failure modes, negative results, and exact MiniDreamer vs. official DreamerV3 comparison
- Hardened RunPod GPU remote launcher (`src/minidreamer/remote/runpod.py`) with **multi-seed / multi-job GPU packing** (`--seeds`, `--job`), plus PPO baseline (`src/minidreamer/baselines/train_ppo.py`)

## Headline Results (`MiniGrid-FourRooms-v0`, Full-7 Actions)

Full diagnosis, offline ablations (`Exp 1 → Exp 3`), offline Actor-Critic, `Empty-8x8` verification (`80.0%`), Exp 4 wireheading diagnosis, Exp 4b 3-seed confirmation, `$0.00` `V_task`-gating diagnostics (including 3-seed rejection), **Exp 5B-1 Discrete `32×32` Categorical RSSM 3-seed breakthrough**, **Exp 5B-2 (RMSNorm + SiLU + Two-Hot Critic) stabilization**, and 3× GPU-packed RunPod benchmarks are documented in [results.md](results.md). For an accessible, jargon-light walkthrough of how world models break (and an exact MiniDreamer vs. official DreamerV3 table), read the **[World-Model Field Guide](docs/world_model_field_guide.md)**.

| Method | Training Env Steps | Eval Split (`N`, Seeds) | Win Rate | Mean Return | Notes |
|:---|---:|:---|---:|---:|:---|
| Random Policy | `0` | `N=100` (`0..99`, `s0`) | `3.0%` | `0.021` | Full-7 clean eval |
| Frozen Baseline WM + CEM | `100,004` | `N=100` (`0..99`, `s0`) | `4.0%` | `0.034` | Goal-blind baseline |
| Exp 3 Offline WM + CEM (`discount=0.85`) | `100,004` *(frozen)* | `N=50` (`0..49`, `s0`) | `14.0%` | `0.080` | `11,850 ms/ep` (MPS) |
| PPO Baseline | `100,000` | `N=100` (`0..99`, `s0`) | `14.0%` | `0.134` | Model-free baseline |
| Exp 4 Coupled Plan2Explore (`latest`, Greedy/Stoch) | `100,052` | `N=100` (`0..99`, `s0`) | `0.0%` | `0.000` | Wireheaded (`V=1.88–2.20 > 1.0`) |
| Dreamer Baseline `100k` Latest (Greedy / Stoch) | `100k` | **Held-Out `N=200`** (`2 seeds: 0,1`)* | `35.8% ± 9.6%` / `37.0% ± 9.2%` | `0.271` / `0.269` | `~102–113 ms/ep` (CUDA) |
| Exp 4b Decoupled Gaussian `100k` Latest (Greedy / Stoch) | `100k` | **Held-Out `N=200`** (`3 seeds: 0,1,2`) | `47.2% ± 9.0%` / `48.5% ± 11.4%` | `0.351` / `0.342` | `+11.4` / `+11.5 pp` vs Base |
| Exp 4b Decoupled Gaussian Best Ckpt (Greedy / Stoch) | `80k–95k` | **Held-Out `N=200`** (`3 seeds: 0,1,2`) | `51.5% ± 10.8%` / `46.8% ± 8.4%` | `0.373` / `0.329` | `exp4b_seed1 = 64.0%` |
| **Exp 5B-1 Discrete `32×32` `100k` Latest (Greedy / Stoch)** | **`100k`** | **Held-Out `N=200` (`3 seeds: 0,1,2`)** | **`63.3% ± 14.1%` / `66.2% ± 12.1%`** | **`0.473` / `0.469`** | **`+16.2` / `+17.7 pp` vs 4b (`p ≤ 1.05e-11`)**; `seed 0 = 79.0%` |
| **Exp 5B-1 Discrete `32×32` Best Ckpt (Greedy / Stoch)** | **`76k–100k`** | **Held-Out `N=200` (`3 seeds: 0,1,2`)** | **`65.8% ± 11.4%` / `66.7% ± 11.4%`** | **`0.479` / `0.465`** | **`+14.3` / `+19.8 pp` vs 4b (`p ≤ 2.19e-10`)**; `92.0–93.5%` `succ\|gvis` |
| **Exp 5B-2 RMSNorm + SiLU + Two-Hot Latest = Best (Greedy / Stoch)** | **`100k`** | **Held-Out `N=200` (`3 seeds: 0,1,2`)** | **`70.0% ± 1.3%` / `74.0% ± 2.3%`** | **`0.494` / `0.502`** | **`95.5% / 95.1%` `succ\|gvis`; `3/3 best == latest`** |

*\*Multi-seed values report `mean ± sample std (ddof=1)` for standalone `task_actor_critic` on unseen held-out `seeds 100..299` (`N=600` pooled across 3 seeds for Exp 4b, Exp 5B-1 & Exp 5B-2; `baseline_seed2` pending).*

- **Exp 5B-2:** RMSNorm + SiLU + a symlog two-hot 255-bin critic reach **70.0% ± 1.3% greedy / 74.0% ± 2.3% stoch** (+6.67 / +7.83 pp vs 5B-1; exact paired p=0.00569 / 0.000678). Cross-seed greedy **SD is 10.7× tighter**, and all three best checkpoints occur at 100k. Goal conversion is **95.5%** greedy; ~87% of remaining failures never see the goal. All six pre-registered criteria pass, with seed-2 diagnostic coverage and sync recovery detailed in [results.md](results.md). These results cover three training seeds on FourRooms.
- **Prior progression:** Discrete RSSM (5B-1) improved held-out greedy success from 4b's 47.2% to 63.3%, but with ±14.1% cross-seed SD. Exp 5B-2 stabilizes this result while reducing pixel reconstruction MSE another 27.5%.
- **Why Decoupling Matters (Exp 4 → Exp 4b) & Rejected Test-Time Gating:** Coupling positive-only z-scored Plan2Explore bonuses into one Actor-Critic inflated critic value above `R_max = 1.0` (`V = 1.88–2.20`), causing termination-avoidance wireheading (`0.0%` wins). Decoupling into a pure-extrinsic `task_actor_critic` (`V < 1.0`) and a quarantined `explorer_actor_critic` with unprivileged `40%` `[20, 50]` handoff eliminated wireheading and lifted held-out `latest` performance by **`+11.4–11.5 pp`**. Zero-shot 3-seed self-normalized test-time gating was subsequently rejected as a general wrapper (`-6.3` to `-13.2 pp` on `best`, [results.md](results.md)).
- **3× GPU-Packed RunPod Economics:** Exp 5B-2 (14.79M params) ran at **3.131 ups**, costing **$2.05 total / $0.68 per run** over **137.9 min**. Packing 3 concurrent 100k runs onto one RTX 4090 SECURE pod completed Exp 4b in **`99.3 min`** for **`$1.47` (`$0.49/run`)** at `4.32 ups` and Exp 5B-1 (`15.51M` vs `6.12M` params) in **`109.9 min`** for **`$1.63` (`$0.54/run`)** at **`3.99 ups`** (`92.4%` throughput retention).

![MiniGrid-FourRooms-v0 Method Comparison](plots/dreamer_method_comparison.png)

![Exp 5B-2 Stabilization (RMSNorm + SiLU + Two-Hot Critic)](plots/dreamer_exp5b2_dreamerv3.png)

![Exp 5B-1 Discrete 32×32 Categorical RSSM Breakthrough](plots/dreamer_exp5b1_discrete_rssm.png)

![Exp 4 Wireheading Diagnosis and Exp 4b Multi-Seed Confirmation](plots/dreamer_exp4_vs_exp4b_diagnosis.png)

![World-Model Visual Grounding and 5-Step Open-Loop Dreams](plots/reconstruction_examples.png)

## Layout

```text
configs/     # Base, ablation, curriculum, offline experiment, dreamer, and remote YAML configs
docs/        # Design and spec clarification notes
notebooks/   # Exploratory notebooks
plots/       # Tracked figures for results.md and README.md
scripts/     # Shell wrappers and reproducible plot generation scripts
src/         # CLI entrypoints and minidreamer package (src/minidreamer/)
tests/       # Unit, integration, and security-hardening test suite
```

Core code lives under `src/minidreamer/`, with main CLI entrypoints at `src/inspect_dream.py`, `src/train_dreamer.py`, `src/train_world_model_offline.py`, `src/train_world_model.py`, and `src/evaluate.py`.

## Setup

Use Python 3.11 or 3.12. Project metadata is defined in [pyproject.toml](pyproject.toml).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Main Commands

### Interactive Dream Inspector & Field Guide

Inspect any MiniDreamer checkpoint interactively in a local browser (`127.0.0.1:8765`, zero external CDN dependencies) or export a standalone self-contained `.html` replay:

```bash
# Live local web server (arrow keys / WASD / Space / G for Erase-Goal counterfactual)
PYTHONPATH=src python3.11 src/inspect_dream.py \
  --checkpoint path/to/dreamer_best.pt \
  --seed 100 \
  --port 8765

# Export standalone zero-dependency HTML replay (no Python/PyTorch needed to view)
PYTHONPATH=src python3.11 src/inspect_dream.py \
  --checkpoint path/to/dreamer_best.pt \
  --export-html dream_inspector_demo.html \
  --seeds 100,101,102 \
  --max-steps 100
```

Read the companion field guide: **[How World Models Actually Break (and How We Fixed Ours): The MiniDreamer Field Guide](docs/world_model_field_guide.md)**.

### Online MiniDreamer (World Model + Latent Actor-Critic)

Run online MiniDreamer locally (e.g., on `MiniGrid-Empty-8x8-v0` or `MiniGrid-FourRooms-v0`):

```bash
PYTHONPATH=src python3.11 src/train_dreamer.py \
  --config configs/dreamer/empty_8x8_dreamer.yaml \
  --output-dir artifacts/dreamer_empty_8x8
```

```bash
# Exp 5B-2: RMSNorm + SiLU + Symlog Two-Hot 255-Bin Critic
PYTHONPATH=src python3.11 src/train_dreamer.py \
  --config configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml \
  --output-dir artifacts/dreamer_fourrooms_exp5b2 \
  --device cuda

# Exp 5B-1: Discrete 32×32 Categorical RSSM + Decoupled Plan2Explore
PYTHONPATH=src python3.11 src/train_dreamer.py \
  --config configs/dreamer/fourrooms_dreamer_exp5_discrete_rssm.yaml \
  --output-dir artifacts/dreamer_fourrooms_exp5b1 \
  --device cuda

# Exp 4b: Gaussian 32-d Decoupled Dual-Actor Plan2Explore
PYTHONPATH=src python3.11 src/train_dreamer.py \
  --config configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml \
  --output-dir artifacts/dreamer_fourrooms_exp4b \
  --device cuda

# Baseline online MiniDreamer on FourRooms
PYTHONPATH=src python3.11 src/train_dreamer.py \
  --config configs/dreamer/fourrooms_dreamer.yaml \
  --output-dir artifacts/dreamer_fourrooms \
  --device cuda
```

Train only the latent Actor-Critic offline in imagination on a frozen world-model checkpoint and replay:

```bash
PYTHONPATH=src python3.11 src/train_dreamer.py \
  --config configs/dreamer/fourrooms_dreamer.yaml \
  --offline-world-model-checkpoint path/to/world_model_checkpoint.pt \
  --replay-dir artifacts/world_model/replay \
  --output-dir artifacts/dreamer_offline_ac \
  --offline-ac-updates 1000 \
  --offline-eval-every 500
```

### RunPod GPU Execution (MiniDreamer & World Model)

The default engine is `cloudpack`. It plans a bounded RTX 4090 run, syncs artifacts, and verifies teardown. First Ctrl-C stops training and saves available state before teardown. `--keep-pod` holds the pod briefly for inspection but remains bounded by the boot-time TTL.

```bash
# Inspect the resource ladder, budget, pack and actual boot payload offline
./scripts/train_dreamer_runpod.sh --dry-run

# Launch single live RunPod GPU run (e.g., Exp 4b Decoupled)
RUNPOD_API_KEY=... PYTHONPATH=src python3.11 -m minidreamer.remote.runpod \
  --remote-config configs/remote/runpod_dreamer.yaml \
  --config configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml \
  --output-dir artifacts/dreamer_fourrooms_exp4b_runpod

# Pack 3 concurrent Exp 5B-1 (Discrete 32×32 RSSM) seeds onto one RTX 4090 pod
RUNPOD_API_KEY=... PYTHONPATH=src python3.11 -m minidreamer.remote.runpod \
  --remote-config configs/remote/runpod_dreamer.yaml \
  --config configs/dreamer/fourrooms_dreamer_exp5_discrete_rssm.yaml \
  --seeds 0,1,2 \
  --threads-per-job 4 \
  --output-dir artifacts/dreamer_fourrooms_exp5b1_3seed_runpod

# Or pack heterogeneous name:config:seed jobs onto one pod
RUNPOD_API_KEY=... PYTHONPATH=src python3.11 -m minidreamer.remote.runpod \
  --remote-config configs/remote/runpod_dreamer.yaml \
  --job exp4b_seed1:configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml:1 \
  --job exp4b_seed2:configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml:2 \
  --job baseline_seed1:configs/dreamer/fourrooms_dreamer.yaml:1 \
  --threads-per-job 4 \
  --output-dir artifacts/dreamer_fourrooms_3seed_pack_runpod
```

Launch the PlaNet/CEM world-model trainer on RunPod:

```bash
./scripts/train_world_model_runpod.sh --dry-run
RUNPOD_API_KEY=... ./scripts/train_world_model_runpod.sh
```

Both wrappers read [configs/remote/runpod_dreamer.yaml](configs/remote/runpod_dreamer.yaml) / [configs/remote/runpod_world_model.yaml](configs/remote/runpod_world_model.yaml), upload a tracked-file source snapshot (excluding `artifacts/`), run with `--device cuda`, download outputs via hardened `rsync`, and expect SSH keys at `~/.ssh/id_ed25519(.pub)` by default.

The default `--sync-policy essential` downloads telemetry and final checkpoints, plus the newest milestone for unfinished jobs; it prunes older milestones on the pod and excludes replay. Choose `--sync-policy minimal` for telemetry only or `--sync-policy full` to preserve and download all artifacts.

Use `--max-wall-minutes` and `--max-run-usd` to override the YAML budget limits. When the provider cannot report balance, supply `--assume-balance-usd` with your current account credit; live preflight refuses unknown or insufficient balance. For example, append `--max-wall-minutes 45 --max-run-usd 0.70 --assume-balance-usd 5` to a launch. Dry-run shows budget refusals without contacting RunPod.

The default ladder tries RTX 4090 with 50/80 GB container/volume disks, then 30/40 GB, on SECURE infrastructure below $0.95/hour. `--allow-cross-gpu-fallback` additionally enables RTX A5000 and A40; record the chosen GPU when comparing experiments. Remote YAML accepts `remote.python_bin` (or the existing `remote.python`) and `remote.pip_install_args` as a list or quoted argument string. The `stable-baselines3<2.9` cap avoids replacing the pod image’s preinstalled development PyTorch with a newer CUDA stack.

For one migration cycle, select the previous launcher with `--engine legacy` or `MINIDREAMER_REMOTE_ENGINE=legacy`; an explicit flag takes precedence over the environment variable.

Audit and clean up pods using the module entrypoint (these commands contact RunPod):

```bash
python -m cloudpack audit --provider runpod --prefix minidreamer --json
python -m cloudpack reap --prefix minidreamer --older-than 180 --yes
```

Audit exits zero when no active matching pods remain. Reap only removes matching pods recorded in the local ledger unless `--include-unledgered` is explicitly supplied. `python -m cloudpack plan --spec run-spec.json` previews a serialized cloudpack run specification offline.

### Offline World-Model Training & Resume (Frozen Replay)

Train or resume a world-model ablation strictly read-only on a frozen replay (e.g., `Exp 3` from [configs/experiments/offline_exp3_unbiased_7500.yaml](configs/experiments/offline_exp3_unbiased_7500.yaml)):

```bash
PYTHONPATH=src python3.11 src/train_world_model_offline.py \
  --config configs/experiments/offline_exp3_unbiased_7500.yaml \
  --replay-dir artifacts/world_model/replay \
  --output-dir artifacts/offline_exp3
```

Resume an interrupted offline run from a saved checkpoint (`weights_only=True`):

```bash
PYTHONPATH=src python3.11 src/train_world_model_offline.py \
  --config configs/experiments/offline_exp3_unbiased_7500.yaml \
  --replay-dir artifacts/world_model/replay \
  --output-dir artifacts/offline_exp3 \
  --resume-checkpoint artifacts/offline_exp3/checkpoint_latest.pt
```

### Legacy PlaNet/CEM Pipeline, Ablations, Curriculum & PPO Baseline

Bootstrap replay collection and online CEM world-model training:

```bash
./scripts/collect_random.sh
./scripts/train_world_model.sh
```

By default, `./scripts/train_world_model.sh` writes new experiments to `artifacts/world_model_experiment/`. Override with `MINIDREAMER_OUTPUT_DIR`:

```bash
MINIDREAMER_OUTPUT_DIR=artifacts/world_model_restricted_actions ./scripts/train_world_model.sh
```

Ablation matrix (`configs/ablations/`) and `Empty-8x8` curriculum diagnostics (`configs/curriculum/`):

```bash
./scripts/run_ablation_matrix.sh
./scripts/run_curriculum.sh
```

Resume an online world-model run, evaluate a CEM checkpoint, or run the PPO baseline:

```bash
PYTHONPATH=src python3.11 src/train_world_model.py \
  --config configs/fourrooms_world_model.yaml \
  --output-dir artifacts/world_model_experiment \
  --replay-dir artifacts/world_model_experiment/replay \
  --resume-checkpoint artifacts/world_model_experiment/checkpoints/world_model_latest.pt

./scripts/eval_planner.sh path/to/checkpoint.pt path/to/replay \
  --random-action-fraction 0.0 \
  --world-model-args --split test

./scripts/train_ppo.sh
```

### Tests & Plot Regeneration

```bash
.venv/bin/python -m pytest -v
.venv/bin/python scripts/generate_dreamer_plots.py --summary-only
# Omit --summary-only for historical figures requiring local artifacts.
```

## Notes

- Full experimental results and diagnostics live in [results.md](results.md).
- The original baseline run under `artifacts/world_model/` is intentionally frozen as the reference artifact.
- Trainers refuse to overwrite an existing output directory unless resuming with `--resume-checkpoint` or passing `--allow-overwrite-existing-output`.
- All checkpoints use `torch.load(..., weights_only=True)` with safe primitive serialization.
- Metrics, replay buffers, checkpoints, and remote manifests under `artifacts/` are intentionally gitignored.
