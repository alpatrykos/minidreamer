# MiniDreamer

MiniDreamer is a world-model microscope: an interactive Dream Inspector, a compact PyTorch Dreamer-style agent, and a practical field guide to how world models fail.

**[Open the Interactive Dream Inspector (no install)](https://alpatrykos.github.io/minidreamer/)**
Try [erasing the goal at seed 108, step 29](https://alpatrykos.github.io/minidreamer/?ep=108&step=29&erase=1) and watch its predicted value fall.

![Dream Inspector: real observations, imagined futures, and goal erasure](plots/dream_inspector_demo.gif)
Compare what the agent sees, what it imagines, and what changes when its green goal disappears.

## Why look inside a world model?

- **Goal-blindness:** pixel loss fell 18× while the model erased the one tile that mattered.
- **Procrastinating planner:** a tiny positive reward bias made standing still look profitable.
- **Curiosity wireheading:** exploring more rooms produced zero wins because finishing ended the curiosity reward.
- **Rejected test-time gating:** a promising single-seed trick failed across training seeds.

The [World-Model Field Guide](docs/world_model_field_guide.md) turns each story into a diagnostic test you can run on your own model.

## Results at a glance

From an early **4%** planner baseline to **70.0% ± 1.3% greedy / 74.0% ± 2.3% stochastic** success.
The final numbers are mean ± sample SD across **3 FourRooms training seeds**, evaluated on shared validation seeds **100..299**, reused across four rounds; the early baseline used a different split.
At n=3, adjacent improvements are not separable from seed noise (Welch’s t); only the cumulative Exp 4b → Exp 5B-2 gain clears p≈0.045.
This is a FourRooms case study using selected DreamerV3 components, not full official DreamerV3 or evidence of transfer to other environments.
Full evidence: [lab notebook](results.md), [per-seed JSON](results/heldout_summary.json), and [Hugging Face checkpoints](https://huggingface.co/PatrykT/minidreamer).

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

Add `--json-out evaluation.json` to save the evaluation.

## Go further

- **Training:** [training entry point](src/train_dreamer.py) and [Exp 5B-2 config](configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml).
- **RunPod / cloudpack:** [remote runner](src/minidreamer/remote/runpod.py) for bounded remote training.
- **Tests:** install `pip install -e '.[dev]'`, then run `.venv/bin/python -m pytest -v`.

Start with the [field guide](docs/world_model_field_guide.md); keep [results.md](results.md) nearby when you want every table and experimental caveat.
