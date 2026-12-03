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
- Latent `DiscreteActor` (unimix categorical) + EMA `ValueCritic` trained via imagined $\lambda$-returns (`src/train_dreamer.py`)
- Discrete CEM planner with termination-aware return scoring and world-model diagnostic suite (`src/minidreamer/diagnostics.py`)
- Offline world-model trainer with resume support (`src/train_world_model_offline.py`) for controlled ablations on frozen replays
- Hardened RunPod GPU remote launcher (`src/minidreamer/remote/runpod.py`) and PPO baseline (`src/minidreamer/baselines/train_ppo.py`)

## Headline Results (`MiniGrid-FourRooms-v0`, Full-7 Actions)

Full diagnosis, offline ablations (`Exp 1 → Exp 3`), offline Actor-Critic, `Empty-8x8` verification (`80.0%`), and `100k` online RunPod RTX 4090 metrics are documented in [results.md](results.md). *(All `FourRooms` runs below are currently single-seed `seed=0`; multi-seed confirmation is pending.)*

| Method | Training Env Steps | Eval Episodes | Win Rate | Mean Return | Latency (`ms/ep`) |
|:---|---:|---:|---:|---:|---:|
| Random Policy | `0` | `100` | `3.0%` | `0.021` | — |
| Frozen Baseline WM + CEM | `100,004` | `100` | `4.0%` | `0.034` | — |
| Exp 3 Offline WM + CEM (`discount=0.85`) | `100,004` *(frozen replay)* | `50` | `14.0%` | `0.080` | `11,850` *(MPS)* |
| PPO Baseline | `100,000` | `100` | `14.0%` | `0.134` | — |
| **Online MiniDreamer `100k` Latest (Stoch / Greedy)** | **`100,085`** | **`100`** | **`30.0%` / `28.0%`** | **`0.221` / `0.217`** | **`113.4` / `102.3`** *(CUDA)* |
| *Online MiniDreamer `95.2k` Best (Greedy)* | *`95,228`* | *`100`* | ***`35.0%`*** | ***`0.247`*** | *`~102`* |

Online MiniDreamer (`100k` on RTX 4090, `62.4 min`, `$0.93` GPU cost) more than doubles both `100k` PPO (`14%`) and Exp 3 CEM (`14%`), achieves `7.5×` the frozen world-model baseline (`4%`), and runs `20–27×` faster per episode than CEM on the same MPS hardware (`432–584 ms/ep` vs. `11,850 ms/ep`), and `~102–113 ms/ep` on RTX 4090 CUDA.

![Online MiniDreamer FourRooms Learning Curve](plots/dreamer_fourrooms_learning_curve.png)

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

Launch online MiniDreamer on a RunPod RTX 4090 Pod (auto-terminates on completion or error unless `--keep-pod` is passed):

```bash
# Inspect payload and remote script without contacting RunPod
./scripts/train_dreamer_runpod.sh --dry-run

# Launch live RunPod GPU run
RUNPOD_API_KEY=... ./scripts/train_dreamer_runpod.sh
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
