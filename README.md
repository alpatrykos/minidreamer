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

MiniDreamer is a compact Dreamer / PlaNet-style model-based reinforcement learning codebase for `MiniGrid-FourRooms-v0` (and `MiniGrid-Empty-8x8-v0`) from partial `64×64` egocentric RGB observations. It learns a recurrent latent world model (CNN encoder, Gaussian RSSM, chroma-weighted decoder, reward and terminated-only done heads) and supports both **latent Discrete Actor-Critic** trained in 15-step imagination and **discrete CEM planning** in latent space.

The repository contains:

- MiniGrid RGB environment wrappers (`full` 7-action and `restricted_3` navigation spaces) and bootstrap trajectory collection
- Episode-aware replay buffer with reproducible train/val/test splits and randomized-offset positive sequence oversampling
- CNN encoder, Gaussian RSSM, reward/done heads, and chroma-weighted RGB decoder
- Latent `DiscreteActor` (unimix categorical) + EMA `ValueCritic` trained via imagined $\lambda$-returns (`src/train_dreamer.py`), including **Plan2Explore latent disagreement curiosity** and **decoupled dual-actor exploration** (`task_actor_critic` + `explorer_actor_critic` with unprivileged handoff)
- Discrete CEM planner with termination-aware return scoring and world-model diagnostic suite (`src/minidreamer/diagnostics.py`)
- Offline world-model trainer with resume support (`src/train_world_model_offline.py`) for controlled ablations on frozen replays
- Hardened RunPod GPU remote launcher (`src/minidreamer/remote/runpod.py`) with **multi-seed / multi-job GPU packing** (`--seeds`, `--job`), plus PPO baseline (`src/minidreamer/baselines/train_ppo.py`)

## Headline Results (`MiniGrid-FourRooms-v0`, Full-7 Actions)

Full diagnosis, offline ablations (`Exp 1 → Exp 3`), offline Actor-Critic, `Empty-8x8` verification (`80.0%`), Exp 4 wireheading diagnosis, Exp 4b 3-seed confirmation, `$0.00` `V_task`-gating diagnostics (including 3-seed self-normalized rejection), and 3× GPU-packed RunPod benchmarks are documented in [results.md](results.md).

| Method | Training Env Steps | Eval Split (`N`, Seeds) | Win Rate | Mean Return | Notes |
|:---|---:|:---|---:|---:|:---|
| Random Policy | `0` | `N=100` (`0..99`, `s0`) | `3.0%` | `0.021` | Full-7 clean eval |
| Frozen Baseline WM + CEM | `100,004` | `N=100` (`0..99`, `s0`) | `4.0%` | `0.034` | Goal-blind baseline |
| Exp 3 Offline WM + CEM (`discount=0.85`) | `100,004` *(frozen)* | `N=50` (`0..49`, `s0`) | `14.0%` | `0.080` | `11,850 ms/ep` (MPS) |
| PPO Baseline | `100,000` | `N=100` (`0..99`, `s0`) | `14.0%` | `0.134` | Model-free baseline |
| Exp 4 Coupled Plan2Explore (`latest`, Greedy/Stoch) | `100,052` | `N=100` (`0..99`, `s0`) | `0.0%` | `0.000` | Wireheaded (`V=1.88–2.20 > 1.0`) |
| Dreamer Baseline `100k` Latest (Greedy / Stoch) | `100k` | **Held-Out `N=200`** (`2 seeds: 0,1`)* | `35.8% ± 9.6%` / `37.0% ± 9.2%` | `0.271` / `0.269` | `~102–113 ms/ep` (CUDA) |
| **Exp 4b Decoupled `100k` Latest (Greedy / Stoch)** | **`100k`** | **Held-Out `N=200` (`3 seeds: 0,1,2`)** | **`47.2% ± 9.0%` / `48.5% ± 11.4%`** | **`0.351` / `0.342`** | **`+11.4` / `+11.5 pp` vs Base** (`2/2` matched seeds) |
| **Exp 4b Decoupled Best Ckpt (Greedy)** | **`80k–95k`** | **Held-Out `N=200` (`3 seeds: 0,1,2`)** | **`51.5% ± 10.8%`** | **`0.373`** | **`+4.5 pp` vs Base** (`47.0%`); `exp4b_seed1 = 64.0%` |
| *Exp 4b `V_task`-Gated Latest (Greedy, Diagnostic)* | *`100k`* | *Held-Out `N=200` (`seed=0` only)* | *`55.5%` (`111/200`)* | *`0.395`* | *`+14.5 pp` vs `41.0%` (`p=0.0001`); **rejected across 3 seeds** (see below)* |

*\*Multi-seed values report `mean ± sample std (ddof=1)` on unseen held-out `seeds 100..299`; `baseline_seed2` is pending for an exact 3-vs-3 paired comparison.*

- **Why Decoupling Matters (Exp 4 → Exp 4b):** Coupling positive-only z-scored Plan2Explore bonuses into a single Actor-Critic inflated imagined critic value above `R_max = 1.0` (`V = 1.88–2.20`), causing termination-avoidance wireheading (`0.0%` wins despite `60–74%` goal visibility). Decoupling into a pure-extrinsic `task_actor_critic` (`V < 1.0` across all 3 seeds) and a quarantined `explorer_actor_critic` (`70.0% ± 3.6%` held-out `gvis`) with unprivileged 40% `[20, 50]` handoff lifted unbiased `latest` held-out win rates by **`+11.4–11.5 pp`** (`47.2%` greedy / `48.5%` stoch) and peaked at **`64.0%`** on `exp4b_seed1` (`best` greedy).
- **Test-Time Gating Rejected Across 3 Seeds:** Zero-shot 3-seed held-out follow-up (`N=600` pooled, locked on `seed=0` dev) rejected explorer-first self-normalized gating as a general wrapper — the best gate (`unlabeled_quantile`, `q*=0.50`) reached `50.8% ± 4.2%` on `latest` (`p=0.101`) but regressed to `45.2% ± 8.4%` on `best` (`-6.3 pp`, `p=0.0018`) by hurting strong `exp4b_seed1` (`-10.0` to `-11.5 pp`) via mid-approach flip-backs; only the standalone Exp 4b decoupled training gain holds across seeds ([results.md](results.md)).
- **3× GPU-Packed RunPod Economics:** Packing 3 concurrent 100k runs onto one RTX 4090 SECURE pod completed in **`99.3 min`** for **`$1.47` total (`$0.49 / run`**, `3.08×` cheaper than `$1.51` single-job) while retaining **`98%`** of single-job Exp 4b update throughput (`4.31–4.33 ups`).

![MiniGrid-FourRooms-v0 Method Comparison](plots/dreamer_method_comparison.png)

*(Note: the hatched `55.5%` `Exp 4b V_task-Gate*` bar is a `seed=0`-only `latest` diagnostic; 3-seed zero-shot self-normalized gating was rejected as a general wrapper — see [results.md](results.md).)*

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

Core code lives under `src/minidreamer/`, with main CLI entrypoints at `src/train_dreamer.py`, `src/train_world_model_offline.py`, `src/train_world_model.py`, and `src/evaluate.py`.

## Setup

Use Python 3.11 or 3.12. Project metadata is defined in [pyproject.toml](pyproject.toml).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Main Commands

### Online MiniDreamer (World Model + Latent Actor-Critic)

Run online MiniDreamer locally (e.g., on `MiniGrid-Empty-8x8-v0` or `MiniGrid-FourRooms-v0`):

```bash
PYTHONPATH=src python3.11 src/train_dreamer.py \
  --config configs/dreamer/empty_8x8_dreamer.yaml \
  --output-dir artifacts/dreamer_empty_8x8
```

```bash
# Baseline online MiniDreamer on FourRooms
PYTHONPATH=src python3.11 src/train_dreamer.py \
  --config configs/dreamer/fourrooms_dreamer.yaml \
  --output-dir artifacts/dreamer_fourrooms \
  --device cuda

# Exp 4b: Decoupled Dual-Actor Plan2Explore on FourRooms
PYTHONPATH=src python3.11 src/train_dreamer.py \
  --config configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml \
  --output-dir artifacts/dreamer_fourrooms_exp4b \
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

Launch online MiniDreamer on a RunPod RTX 4090 Pod (auto-terminates on completion or error unless `--keep-pod` is passed):

```bash
# Inspect payload and remote script without contacting RunPod
./scripts/train_dreamer_runpod.sh --dry-run

# Launch single live RunPod GPU run (e.g., Exp 4b Decoupled)
RUNPOD_API_KEY=... PYTHONPATH=src python3.11 -m minidreamer.remote.runpod \
  --remote-config configs/remote/runpod_dreamer.yaml \
  --config configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml \
  --output-dir artifacts/dreamer_fourrooms_exp4b_runpod

# Pack 3 concurrent seeded runs onto ONE RTX 4090 pod (~$0.49/run)
RUNPOD_API_KEY=... PYTHONPATH=src python3.11 -m minidreamer.remote.runpod \
  --remote-config configs/remote/runpod_dreamer.yaml \
  --config configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml \
  --seeds 0,1,2 \
  --threads-per-job 4 \
  --output-dir artifacts/dreamer_fourrooms_exp4b_3seed

# Or pack heterogeneous name:config:seed jobs onto ONE pod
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
.venv/bin/python scripts/generate_dreamer_plots.py
```

## Notes

- Full experimental results and diagnostics live in [results.md](results.md).
- The original baseline run under `artifacts/world_model/` is intentionally frozen as the reference artifact.
- Trainers refuse to overwrite an existing output directory unless resuming with `--resume-checkpoint` or passing `--allow-overwrite-existing-output`.
- All checkpoints use `torch.load(..., weights_only=True)` with safe primitive serialization.
- Metrics, replay buffers, checkpoints, and remote manifests under `artifacts/` are intentionally gitignored.
