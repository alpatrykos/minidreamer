# Recorded results and CPU replays

Each cell gives **greedy / stochastic wins out of 200**. Validation uses episode seeds 100–299, shared across development rounds. The seven completed checkpoints were fixed before this audit. We evaluated each once under each policy on seeds 1000–1199, a previously unused evaluation split. Its scores became public with this report.

| Checkpoint · training seed | Recorded validation | CPU validation | Replay minus recorded | Sealed CPU | Training share / replay GPU cost |
|---|---:|---:|:---|---:|---:|
| FourRooms Exp 5B-2 · 0 | 138 / 149 | 138 / 149 | Exact win-count match | 126 / 134 | ~$0.68 / $0 |
| FourRooms Exp 5B-2 · 1 | 143 / 152 | 143 / 152 | Exact win-count match | 140 / 137 | ~$0.68 / $0 |
| FourRooms Exp 5B-2 · 2 | 139 / 143 | 139 / 143 | Exact win-count match | 130 / 146 | ~$0.68 / $0 |
| DoorKey-8×8 · 3 | 200 / 200 | 200 / 200 | Exact win-count match | 200 / 200 | ~$0.59 / $0 |
| DoorKey-8×8 · 4 | 78 / 124 | 78 / 124 | Exact win-count match | 73 / 120 | ~$0.59 / $0 |
| DoorKey-8×8 · 5 | 158 / 200 | 158 / 200 | Exact win-count match | 164 / 199 | ~$0.59 / $0 |
| DoorKey-6×6 · 1 | 200 / 200 | 200 / 200 | Exact win-count match | 200 / 200 | ~2.45 CU / $0 |

All 14 validation win counts matched. The comparison checks aggregate counts. Stochastic actions use a single Torch RNG stream reset to 0 at the start of each policy and split. Each checkpoint uses the deterministic posterior and the native episode limit of 100 actions for FourRooms, 640 for DoorKey-8×8 and 360 for DoorKey-6×6.

| Completed three-seed cohort | Validation greedy | Validation stochastic | Sealed greedy | Sealed stochastic |
|---|---:|---:|---:|---:|
| FourRooms Exp 5B-2 | 70.00 ± 1.32 | 74.00 ± 2.29 | 66.00 ± 3.61 | 69.50 ± 3.12 |
| DoorKey-8×8 | 72.67 ± 30.99 | 87.33 ± 21.94 | 72.83 ± 32.73 | 86.50 ± 22.95 |

Values are mean success (%) ± sample SD (percentage points, ddof=1) across training seeds. The registered 8×8 verdict uses validation and only amended training seeds 3, 4 and 5. The 6×6 result is supplementary with one training seed, so its across-seed SD is undefined.

**Cost basis, 2026-12-08.** Training shares divide historical pack costs equally among concurrent jobs. FourRooms shared one RTX 4090 ($2.05 total). The amended 8×8 pack shared one RTX 4090 ($1.7822 estimated from allocation duration at $0.89/hour). The supplementary 6×6 checkpoint shared one Colab L4 with three pilot jobs (9.80 compute units total). Each checkpoint’s share is an estimate, and a per-job USD charge for Colab is unavailable. CPU replays incurred $0 GPU cost. Local electricity is unpriced.

Uniform full-action random policies won 3/200 FourRooms, 3/200 DoorKey-8×8 and 13/200 DoorKey-6×6 validation episodes. These floors use NumPy’s default RNG seeded with 100 and each native time limit. The JSON includes exact checkpoint hashes, library versions, counts and validation episode outcomes. [Recorded FourRooms](../results/heldout_summary.json) · [DoorKey lab notebook](../results.md) · [Colab pack accounting](waste_log/2026-12-07_move3b-colab-l4-wall-cap-censoring.md) · [CPU replay JSON](../results/sealed_eval_summary.json) · [Reference bars](../results/bars.toml)

## Replay a checkpoint

FourRooms uses the final published `dreamer_best.pt` files. For training seeds 0 and 1, the final best and latest weights were checked for equality. For seed 2, the recovered final best is the published endpoint, with equality inferred from the final metadata. [Checkpoint provenance](../results.md)

From the repository root, install with `python -m pip install -e .` in a Python 3.11–3.13 environment. Each line downloads one pinned checkpoint, verifies its SHA-256 with `shasum`, then prints both policies on both splits using one CPU thread. The lines follow the table order.

```sh
p=artifacts/dreamer/exp5b2/seed_0/checkpoints/dreamer_best.pt; curl -fsSL --create-dirs -o "$p" "https://huggingface.co/PatrykT/minidreamer/resolve/ec158d2d0c7a87112b226c8601a51e593d7f8695/$p" && printf '%s  %s\n' cc164c902d48e8bc4c28a525b69e1401f4cb0dcbd9fb19b74ccb184ec6a11e0d "$p" | shasum -a 256 -c - && minidreamer-evaluate dreamer --checkpoint "$p" --split validation && minidreamer-evaluate dreamer --checkpoint "$p" --split sealed
p=artifacts/dreamer/exp5b2/seed_1/checkpoints/dreamer_best.pt; curl -fsSL --create-dirs -o "$p" "https://huggingface.co/PatrykT/minidreamer/resolve/ec158d2d0c7a87112b226c8601a51e593d7f8695/$p" && printf '%s  %s\n' 47852d8f91328a785fb923e2b27c4ce97e304adb514170a8045475dbbae7e7be "$p" | shasum -a 256 -c - && minidreamer-evaluate dreamer --checkpoint "$p" --split validation && minidreamer-evaluate dreamer --checkpoint "$p" --split sealed
p=artifacts/dreamer/exp5b2/seed_2/checkpoints/dreamer_best.pt; curl -fsSL --create-dirs -o "$p" "https://huggingface.co/PatrykT/minidreamer/resolve/ec158d2d0c7a87112b226c8601a51e593d7f8695/$p" && printf '%s  %s\n' c0e58b47b3753d6767520a6177a2588886adf39b059276c38a1dbb4c49dddd4a "$p" | shasum -a 256 -c - && minidreamer-evaluate dreamer --checkpoint "$p" --split validation && minidreamer-evaluate dreamer --checkpoint "$p" --split sealed
p=artifacts/dreamer/doorkey_8x8_seeds345/seed_3/checkpoints/dreamer_latest.pt; curl -fsSL --create-dirs -o "$p" "https://huggingface.co/PatrykT/minidreamer/resolve/ec158d2d0c7a87112b226c8601a51e593d7f8695/$p" && printf '%s  %s\n' 06e2a1323b9c3e8a850979787b4731d542a4a90982ae2c5c529447fcec7079ba "$p" | shasum -a 256 -c - && minidreamer-evaluate dreamer --checkpoint "$p" --split validation && minidreamer-evaluate dreamer --checkpoint "$p" --split sealed
p=artifacts/dreamer/doorkey_8x8_seeds345/seed_4/checkpoints/dreamer_latest.pt; curl -fsSL --create-dirs -o "$p" "https://huggingface.co/PatrykT/minidreamer/resolve/ec158d2d0c7a87112b226c8601a51e593d7f8695/$p" && printf '%s  %s\n' d5acee10cef87e3451b6d1d01501c102058620788dcb54cf21d875f7fe855a95 "$p" | shasum -a 256 -c - && minidreamer-evaluate dreamer --checkpoint "$p" --split validation && minidreamer-evaluate dreamer --checkpoint "$p" --split sealed
p=artifacts/dreamer/doorkey_8x8_seeds345/seed_5/checkpoints/dreamer_latest.pt; curl -fsSL --create-dirs -o "$p" "https://huggingface.co/PatrykT/minidreamer/resolve/ec158d2d0c7a87112b226c8601a51e593d7f8695/$p" && printf '%s  %s\n' b99ade4d32373372875ff9442a705781aa377894132698829fd53dbde94a5682 "$p" | shasum -a 256 -c - && minidreamer-evaluate dreamer --checkpoint "$p" --split validation && minidreamer-evaluate dreamer --checkpoint "$p" --split sealed
p=artifacts/dreamer/doorkey_6x6/seed_1/checkpoints/dreamer_latest.pt; curl -fsSL --create-dirs -o "$p" "https://huggingface.co/PatrykT/minidreamer/resolve/ec158d2d0c7a87112b226c8601a51e593d7f8695/$p" && printf '%s  %s\n' be8f16700adf7692886394a306bb35325dd873d0f8fd93c544887995cdd82099 "$p" | shasum -a 256 -c - && minidreamer-evaluate dreamer --checkpoint "$p" --split validation && minidreamer-evaluate dreamer --checkpoint "$p" --split sealed
```

With those seven files under `artifacts/dreamer/`, reproduce the complete summary with `python scripts/eval_sealed_split.py --checkpoint-root . --output replay.json`. Published library versions are in the JSON. Torch sampling and floating-point kernels can vary by version or platform.

## What these evaluations cannot detect

- New seed IDs do not guarantee novel layouts. DoorKey-8×8 has 20,400 possible starts, 300 key/door layouts and a fixed goal. DoorKey-6×6 has 816 starts and 36 layouts. For supplementary seed 1, 178/200 validation starts (~89%) repeated full training starts. The sealed split’s layout overlap has not been measured.
- These are frozen-checkpoint tests inside each task generator. They cannot establish transfer to new goals, obstacle families or environments. Seven selected checkpoints cannot characterize the distribution over training seeds. If future work selects a checkpoint using these scores, it will need a fresh evaluation split.
- A win records reward and termination. A visible goal means at least 20 egocentric pixels exceeded the green-excess threshold of 0.25. Visibility does not show that the actor recognized the goal. Scores do not isolate an architecture component or diagnose imagined multi-step accuracy.

## Run the Field Guide probes

The cutoffs below are descriptive rules fixed for this battery. They have no calibrated false-positive rate.

`minidreamer-diagnose --checkpoint "$p" --episodes 50 --seed-start 100 --device cpu --max-steps 200 --json-out diagnosis.json` runs paired greedy episodes. Set `p` to any downloaded checkpoint. The action cap applies to behavioural comparisons. The blind-critic window uses decision states 0–59.

| Probe | Fixed verdict rule | Interpretation limit |
|---|---|---|
| Target-pixel reliance | For each colour, PASS when masking costs ≥10 pp of wins against both normal and matched placebo, WARN at ≥2 pp or with no baseline wins/edited decisions, otherwise FAIL. Overall verdict is the weakest colour. | Placebo edits match the number of target pixels in their own current observation. Subsequent trajectories, shapes and luminance can differ. DoorKey yellow includes key and door. |
| Blind critic | FAIL with `CRITIC_BLINDNESS` if mean V across eligible failed episodes is ≥0.5 at **each** of 60 decisions. WARN if there is no full window, only the window average is high, or a keyless world wins. | Removing the DoorKey key makes the goal unreachable. FourRooms conditions on failed, green-masked searches and remains solvable. |
| Value calibration | Compare mean decision-state V to mean discounted return-to-go at those same states. FAIL outside [0,1] or for absolute gap ≥0.25, WARN at ≥0.10, otherwise PASS. | Capping an episode omits its future rewards. Mean calibration can hide errors in individual states or offsetting biases. |
| Exploration vs control | PASS at ≥90% wins, WARN at ≥50%, otherwise FAIL. Classify the larger missed-goal cohort, report ties and zero misses explicitly. | A miss after seeing green does not identify a control error. Zero-reward-frame share measures real reward sparsity. |

On supplementary 6×6 training seed 1, the default 50 episodes gave 50 normal wins. Green and yellow masking each gave zero wins, against 50 and 48 matched-placebo wins respectively. Removing the key gave 0/50 wins while mean V over 60 decisions was 0.835. This is a different cohort and placebo protocol from the [published 200-episode intervention study](../results/doorkey_counterfactual_n200.json).
