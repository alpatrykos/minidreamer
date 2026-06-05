---
license: mit
tags:
- reinforcement-learning
- model-based-rl
- world-model
- minigrid
- fourrooms
- planning
---

# MiniDreamer

MiniDreamer is a PlaNet-style world model project for `MiniGrid-FourRooms-v0`. It learns a recurrent latent dynamics model from partial RGB observations, predicts reward and episode termination, and uses discrete CEM planning in latent space.

The repository contains:

- MiniGrid RGB environment wrappers and bootstrap trajectory collection
- Episode-aware replay buffer with reproducible train/val/test splits
- CNN encoder, Gaussian RSSM, reward/done heads, optional decoder
- Discrete CEM planner with termination-aware return scoring
- PPO baseline entrypoint with a MiniGrid-compatible CNN feature extractor
- Evaluation code, configs, scripts, tests, and project documentation

A complete baseline training run has been executed. A summary is recorded in [results.md](/Users/patryktargosinski/minidreamer/results.md), while the frozen baseline artifacts remain gitignored under `artifacts/world_model/`.

## Layout

```text
configs/
docs/
notebooks/
scripts/
src/
tests/
```

Core code lives under `src/minidreamer/`, with CLI entrypoints at `src/train_world_model.py` and `src/evaluate.py`.

## Setup

Use Python 3.11 or 3.12. The project metadata is defined in [pyproject.toml](/Users/patryktargosinski/minidreamer/pyproject.toml).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Main Commands

Bootstrap replay collection:

```bash
./scripts/collect_random.sh
```

World-model pipeline:

```bash
./scripts/train_world_model.sh
```

By default, the script writes new experiments to `artifacts/world_model_experiment/`. To choose a different experiment directory without touching the frozen baseline, set `MINIDREAMER_OUTPUT_DIR`:

```bash
MINIDREAMER_OUTPUT_DIR=artifacts/world_model_restricted_actions ./scripts/train_world_model.sh
```

Run the world-model pipeline on a RunPod GPU Pod:

```bash
RUNPOD_API_KEY=... ./scripts/train_world_model_runpod.sh
```

The remote wrapper creates a RunPod Pod from
[configs/remote/runpod_world_model.yaml](/Users/patryktargosinski/minidreamer/configs/remote/runpod_world_model.yaml),
uploads a git-visible source snapshot, runs the existing world-model trainer
with `--device cuda`, downloads the remote run directory into
`artifacts/world_model_runpod/`, and terminates the Pod unless `--keep-pod` is
passed. The workflow expects SSH keys at `~/.ssh/id_ed25519(.pub)` by default.
Use a dry run to inspect the Pod payload and remote shell script without
contacting RunPod:

```bash
./scripts/train_world_model_runpod.sh --dry-run
```

Ablation matrix:

```bash
./scripts/run_ablation_matrix.sh
```

This runs the no-decoder, planner-horizon, latent-size, and restricted-action
configs in `configs/ablations/`, writing outputs under `artifacts/ablations/`
by default. Set `MINIDREAMER_ABLATION_ROOT` to choose another output root.
Extra trainer arguments are forwarded to every ablation run.

Empty-room curriculum diagnostics:

```bash
./scripts/run_curriculum.sh
```

This runs `MiniGrid-Empty-8x8-v0` world-model configs under
`configs/curriculum/`, writing outputs under `artifacts/curriculum/` by default.
Set `MINIDREAMER_CURRICULUM_ROOT` to choose another output root.

Resume an interrupted world-model run from a checkpoint:

```bash
python3.11 src/train_world_model.py \
  --config configs/fourrooms_world_model.yaml \
  --output-dir artifacts/world_model \
  --replay-dir artifacts/world_model/replay \
  --resume-checkpoint artifacts/world_model/checkpoints/world_model_env_steps_90021.pt
```

Planner evaluation from a checkpoint:

```bash
./scripts/eval_planner.sh /path/to/checkpoint.pt /path/to/replay
```

Planner-only options come before `--world-model-args`; held-out world-model
options come after it:

```bash
./scripts/eval_planner.sh /path/to/checkpoint.pt /path/to/replay \
  --random-action-fraction 0.0 \
  --diagnostics-output artifacts/world_model/metrics/planner_diagnostics.json \
  --world-model-args --split test
```

PPO baseline:

```bash
./scripts/train_ppo.sh
```

## Notes

- The latest completed run summary is in [results.md](/Users/patryktargosinski/minidreamer/results.md).
- The baseline run in `artifacts/world_model/` is intentionally frozen as the reference artifact.
- New world-model experiments should write to separate directories under `artifacts/`.
- The trainer refuses to overwrite an existing run directory unless you resume with `--resume-checkpoint` or explicitly pass `--allow-overwrite-existing-output`.
- Metrics, replay snapshots, and checkpoints are intentionally gitignored.
