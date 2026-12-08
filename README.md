# MiniDreamer

MiniDreamer is a world-model microscope: an interactive Dream Inspector, a compact PyTorch Dreamer-style agent, and a practical field guide to how world models fail.

**[Open the Interactive Dream Inspector (no install)](https://alpatrykos.github.io/minidreamer/)**
Try [erasing the goal at seed 108, step 29](https://alpatrykos.github.io/minidreamer/?ep=108&step=29&erase=1) and watch its predicted value fall.
The validation grid shows every greedy episode. Six ringed cells open recordings from FourRooms, the 8×8 pilot and supplementary 6×6.
For DoorKey, select **“Hold mask for whole episode”** and compare the normal and masked trajectories.
The recorded DoorKey mask rollouts cover 80 steps; the behavioural evaluation below covers 200.

![Dream Inspector: real observations, imagined futures, and goal erasure](plots/dream_inspector_demo.gif)
Compare what the agent sees, what it imagines, and what changes when its green goal disappears.

## Why look inside a world model?

- **Goal-blindness:** pixel loss fell 18× while the model erased the one tile that mattered.
- **Procrastinating planner:** a tiny positive reward bias made standing still look profitable.
- **Curiosity wireheading:** exploring more rooms produced zero wins because finishing ended the curiosity reward.
- **Rejected test-time gating:** a promising single-seed trick failed across training seeds.
- **A misleading value meter:** hide green throughout DoorKey and wins fall to **0/200** on both sizes, despite every door opening.

The [World-Model Field Guide](docs/world_model_field_guide.md) turns each story into a diagnostic test you can run on your own model.

## Results at a glance

On FourRooms, mean greedy success fell **70.0% → 66.0% (−4.0 pp)** and stochastic success fell **74.0% → 69.5% (−4.5 pp)** from validation (100..299) to sealed seeds (1000..1199). The sealed results missed two targets, with mean greedy success at 66.0% against 68% and greedy goal visibility at 69.5% against 72%. Five of six checkpoint-policy scores fell. Four rounds reused validation, which may have favored that split.
Across the three training seeds, greedy SD rose from 1.32 to 3.61 pp and stochastic SD from 2.29 to 3.12 pp. Each checkpoint saw 200 episodes per split. All six individual 95% binomial intervals for the change include zero. [Episode uncertainty and replay counts](docs/replays.md)
At n=3, adjacent improvements are not separable from seed noise (Welch’s t); only the cumulative Exp 4b → Exp 5B-2 gain clears p≈0.045.
The scope now covers **FourRooms + DoorKey-8x8 zero-retune transfer** with a Dreamer-style agent using selected DreamerV3 stabilization components, not full official DreamerV3.
Fresh pre-registered training **seeds 3, 4, 5** reached **72.7% ± 31.0 pp greedy / 87.3% ± 21.9 pp stochastic**, with **3/3 > 30%** under both policies: **Clear zero-retune transfer**.
Each latest checkpoint was evaluated on **N=200 held-out start-state recombinations**, seeds **100..299**; pilot seed0 is excluded.
This is a small factored family: **20,400** full start states, **300** key/door layouts, **20** wall/door configurations, and a fixed goal cell.
Held-out seeds do not mean unseen layouts: pilot seed0 had **177/200 novel start states**, but about **89%** of key/door layouts were seen in training.
Seed4 reached **39% greedy / 62% stochastic**. A uniform random policy won **3/200** validation episodes.
The earlier Colab pilot is separate: **endpoint incomplete; Clear vs Partial undetermined**.
On sealed seeds the amended DoorKey-8×8 cohort reached **72.8% / 86.5%** greedy / stochastic. [Recorded vs. CPU replay for all seven checkpoints](docs/replays.md) · [Reference bars and checkpoint hashes](results/bars.toml) · [Lab notebook](results.md) · [Hugging Face checkpoints](https://huggingface.co/PatrykT/minidreamer).

## Quick start

Use Python 3.11+ in a virtual environment:

```bash
git clone https://github.com/alpatrykos/minidreamer.git
cd minidreamer
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Download the seed-0 checkpoint:

```bash
curl -L -o dreamer_best.pt https://huggingface.co/PatrykT/minidreamer/resolve/main/artifacts/dreamer/exp5b2/seed_0/checkpoints/dreamer_best.pt
```

Open the live inspector locally:

```bash
minidreamer-inspect --checkpoint dreamer_best.pt --seed 108
```

Use the controls to step, play, or erase the green goal. The hosted demo replays recorded episodes; the local inspector runs the checkpoint.

Reproduce the seed-0 result on CPU (**69.0% greedy / 74.5% stochastic**):

```bash
minidreamer-evaluate dreamer --checkpoint dreamer_best.pt --seed-start 100 --episodes 200 --mode both
```

Use `--split sealed` in place of `--seed-start 100 --episodes 200` for the published sealed replay. Run `minidreamer-diagnose --checkpoint dreamer_best.pt` for the [four Field Guide probes and verdict rules](docs/replays.md#run-the-field-guide-probes).

## Go further

- **Training:** [training entry point](src/train_dreamer.py) and [Exp 5B-2 config](configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml).
- **RunPod / cloudpack:** [remote runner](src/minidreamer/remote/runpod.py) for bounded remote training.
- **Engineering lessons:** [compute waste log](docs/waste_log/README.md) records sync failures, orphan runtimes, and wall-cap censoring.
- **Tests:** install `pip install -e '.[dev]'`, then run `.venv/bin/python -m pytest -v`.

Start with the [field guide](docs/world_model_field_guide.md); keep [results.md](results.md) nearby when you want every table and experimental caveat.
