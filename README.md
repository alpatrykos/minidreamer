# MiniDreamer

**[Open the zero-install Interactive Dream Inspector](https://alpatrykos.github.io/minidreamer/)** — three real episodes, imagined futures, and an erase-goal counterfactual.

MiniDreamer is a compact PyTorch Dreamer-style world-model RL agent for `MiniGrid-FourRooms-v0` (and `MiniGrid-Empty-8x8-v0`) trained from partial `64×64` egocentric RGB observations. It uses selected DreamerV3 stabilization components (`32×32` discrete categorical RSSM, `1%` unimix, KL balancing, `RMSNorm + SiLU` MLPs, symlog two-hot 255-bin critic, EMA return normalization) paired with decoupled Plan2Explore curiosity—it is **not** a full reimplementation of official DreamerV3 (scalar binary reward head, `ReLU+Sigmoid` CNNs, plain `GRUCell`, `Adam` + norm clip, and FourRooms-specific chroma weighting / positive oversampling; see the exact diff in [docs/world_model_field_guide.md](docs/world_model_field_guide.md)). The repository includes online & offline trainers, a world-model diagnostic suite, an interactive **Dream Inspector** (local web dashboard + zero-dependency standalone HTML export), and a guarded RunPod GPU runner (`cloudpack`).

![MiniDreamer Exp 5B-2 Agent, 15-Step Dream, and Erase-Goal Counterfactual](plots/dream_inspector_demo.gif)

*Real `Exp 5B-2` (`seed_0/dreamer_best.pt`) rollout on FourRooms `seed 108` (`WIN` in 37 steps, `R = 0.667`): real `64×64` egocentric view, world-model reconstruction, 15-step imagined dream, live `V_task(z_t)`, and the `G := R` counterfactual erasing the green goal (`V_task`: `0.937 → 0.496`, peak imagined reward: `1.004 → 0.000`).*

## Headline Results (`MiniGrid-FourRooms-v0`, Full-7 Actions, `100k` Steps)

All multi-seed rows report **per-seed outcomes and `mean ± sample SD (ddof=1)`** over training seeds (`n = 3`, `n = 2` for Baseline) on held-out validation episodes (`N = 200`, `seeds 100..299`, deterministic RSSM posterior `sample=False`, `weights_only=True`). Raw per-seed metrics live in [results/heldout_summary.json](results/heldout_summary.json), published checkpoints live on [Hugging Face (`PatrykT/minidreamer`)](https://huggingface.co/PatrykT/minidreamer), and full diagnostics + negative results live in [results.md](results.md) and [docs/world_model_field_guide.md](docs/world_model_field_guide.md).

| Method | Eval Split (`n` Seeds) | Per-Seed Win Rate (`s0 / s1 / s2`) | Mean ± SD | Mean Return | Notes |
|:---|:---|:---|---:|---:|:---|
| Random Policy | `N=100` (`s0`) | `3.0%` | `3.0%` | `0.021` | Reference floor |
| Frozen Baseline WM + CEM | `N=100` (`s0`) | `4.0%` | `4.0%` | `0.034` | Goal-blind baseline |
| PPO Baseline (`100k`) | `N=100` (`s0`) | `14.0%` | `14.0%` | `0.134` | Single untuned, memoryless POMDP baseline |
| Exp 4 Coupled Plan2Explore | `N=100` (`s0`) | `0.0%` | `0.0%` | `0.000` | Wireheaded (`V = 1.88–2.20 > R_max = 1.0`) |
| Dreamer Baseline (`latest` Greedy / Stoch) | Held-Out `N=200` (`n=2`) | `29.0 / 42.5%` · `30.5 / 43.5%` | `35.8% ± 9.6%` / `37.0% ± 9.2%` | `0.271` / `0.269` | `seed 2` pending |
| Exp 4b Decoupled Gaussian (`latest` Greedy / Stoch) | Held-Out `N=200` (`n=3`) | `41.0 / 57.5 / 43.0%` · `40.0 / 61.5 / 44.0%` | `47.2% ± 9.0%` / `48.5% ± 11.4%` | `0.351` / `0.342` | Decoupled explorer fixes wireheading (`V_task < 1.0`) |
| Exp 5B-1 Discrete `32×32` (`latest` Greedy / Stoch) | Held-Out `N=200` (`n=3`) | `79.0 / 51.5 / 59.5%` · `79.0 / 55.0 / 64.5%` | `63.3% ± 14.1%` / `66.2% ± 12.1%` | `0.473` / `0.469` | `2.53×` params (`15.51M` vs `6.12M`; no capacity-matched Gaussian control yet) |
| **Exp 5B-2 Stabilized (`latest = best` Greedy / Stoch)** | **Held-Out `N=200` (`n=3`)** | **`69.0 / 71.5 / 69.5%` · `74.5 / 76.0 / 71.5%`** | **`70.0% ± 1.3%` / `74.0% ± 2.3%`** | **`0.494` / `0.502`** | **`RMSNorm + SiLU` + 255-bin two-hot critic; greedy SD `±14.1% → ±1.3%`; stochastic SD `±12.1% → ±2.3%`; `95.5%` `succ\|gvis`** |

**Honest scope caveats:** Exp 5B-2 (`$2.05` total / `$0.68` per 100k run on a 3× GPU-packed RTX 4090) bundled `RMSNorm + SiLU` and the two-hot critic together, so single-factor attribution is open; `~87%` of remaining failures never see the goal (`goal_never_visible`); and FourRooms-specific training settings (`recon_chroma_weight=50`, `beta_recon=100`, `done_pos_weight=20`, `positive_sequence_fraction=0.25`, `binary_reward_target=true`, restricted-action bootstrap) have not yet been re-ablated on Exp 5B-2 or evaluated on a second environment. Read the full postmortem—including rejected test-time `V_task` gating and explorer saturation—in **[docs/world_model_field_guide.md](docs/world_model_field_guide.md)**.

At `n = 3` training seeds, individual adjacent steps are not separable from seed noise (Welch’s `t`, `p ≈ 0.18–0.50`); only the cumulative `Exp 4b → Exp 5B-2` gain reaches `p < 0.05`. Held-out seeds `100..299` have been reused across four experimental rounds, so they function as a shared validation split rather than a fresh unseen test set.

## Quick Start

```bash
git clone https://github.com/alpatrykos/minidreamer.git && cd minidreamer
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
curl -L -o dreamer_best.pt https://huggingface.co/PatrykT/minidreamer/resolve/main/artifacts/dreamer/exp5b2/seed_0/checkpoints/dreamer_best.pt
```

### Interactive Dream Inspector (Live Server & Standalone HTML)

```bash
# Live local dashboard at http://127.0.0.1:8765 (A/W/D, Space, P, G for Erase-Goal counterfactual, R)
minidreamer-inspect --checkpoint dreamer_best.pt --seed 108 --port 8765

# Export a self-contained zero-dependency HTML replay (no Python/PyTorch required to view)
minidreamer-inspect \
  --checkpoint dreamer_best.pt \
  --export-html dream_inspector_demo.html \
  --seeds 108,100,106 --max-steps 100
```

### Reproduce the seed_0 headline on CPU

```bash
minidreamer-evaluate dreamer --checkpoint dreamer_best.pt --seed-start 100 --episodes 200 --mode both
# greedy: 69.0% (138/200)
# stoch: 74.5% (149/200)
```

The evaluator reports returns, goal visibility, conversion, no-op rate, episode length, and checkpoint architecture; add `--json-out evaluation.json` to save them.

### Training, RunPod (`cloudpack`), Plots & Tests

```bash
# Local online MiniDreamer (Exp 5B-2 config: RMSNorm + SiLU + 255-bin two-hot critic)
PYTHONPATH=src python src/train_dreamer.py \
  --config configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml \
  --output-dir artifacts/dreamer_fourrooms_exp5b2 --device cuda

# Offline world-model ablation on a frozen replay
PYTHONPATH=src python src/train_world_model_offline.py \
  --config configs/experiments/offline_exp3_unbiased_7500.yaml \
  --replay-dir artifacts/world_model/replay --output-dir artifacts/offline_exp3

# Dry-run or launch a bounded 3-seed RTX 4090 pack via cloudpack (default remote engine)
./scripts/train_dreamer_runpod.sh --dry-run
RUNPOD_API_KEY=... PYTHONPATH=src python -m minidreamer.remote.runpod \
  --remote-config configs/remote/runpod_dreamer.yaml \
  --config configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml \
  --seeds 0,1,2 --threads-per-job 4 --output-dir artifacts/exp5b2_pack

# Full test suite & regenerating headline plots from results/heldout_summary.json
.venv/bin/python -m pytest -v
.venv/bin/python scripts/generate_dreamer_plots.py --summary-only
```

## Key Links & Repo Layout

- **[World-Model Field Guide](docs/world_model_field_guide.md)** — 5 failure modes, negative results, and exact MiniDreamer vs. official DreamerV3 diff
- **[Experimental Results](results.md)** & **[Committed Held-Out JSON](results/heldout_summary.json)** — full tables, diagnostics, and RunPod economics
- **[Published Checkpoints (Hugging Face)](https://huggingface.co/PatrykT/minidreamer)** — `Exp 4b`, `Exp 5B-1`, and `Exp 5B-2` weights (`weights_only=True`)
- **Code Layout:** `src/minidreamer/` (models, inspector, diagnostics, envs, remote), `src/cloudpack/` (stdlib-only RunPod lifecycle), `configs/`, `scripts/`, `plots/`, `tests/`
