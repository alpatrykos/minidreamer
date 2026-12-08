# Recorded results and CPU replays

Each cell gives **greedy / stochastic wins out of 200**. Validation uses episode seeds 100–299, shared across development rounds. The seven weight files predate this audit. Commit `ee41a9bc` (2026-12-08) first recorded the 1000–1199 range, its runner and the resulting scores together. There was no separate pre-commitment to these seeds. This public split now serves as a replay benchmark.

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

On FourRooms, greedy success fell **70.0% → 66.0% (−4.0 pp)** and stochastic success fell **74.0% → 69.5% (−4.5 pp)**. Five of six checkpoint-policy scores fell. Only stochastic training seed 2 improved (143 → 146 wins). Greedy goal visibility fell from 73.3% to 69.5%, while success given visibility moved from 95.5% to 94.9%. Both the 68% greedy success target and the 72% greedy visibility target were missed on sealed seeds. Four rounds of development reused validation, which may have favored it. [Original target criteria](../results.md#9d-target-success-criteria-and-mechanistic-diagnosis)

The SDs above measure training-seed variation. The intervals below measure episode sampling for a **fixed** checkpoint and policy. Each is a 95% Newcombe interval for sealed minus validation, using Wilson binomial limits on the two disjoint samples of 200 episodes. Each interval includes zero. The checkpoints shared episode seeds within each split, so the six comparisons cannot be counted as independent replications.

| FourRooms training seed | Greedy change, pp [95% interval] | Stochastic change, pp [95% interval] |
|---|---:|---:|
| 0 | −6.0 [−15.1, +3.3] | −7.5 [−16.3, +1.4] |
| 1 | −1.5 [−10.3, +7.4] | −7.5 [−16.1, +1.3] |
| 2 | −4.5 [−13.6, +4.7] | +1.5 [−7.2, +10.2] |

**Cost basis, 2026-12-08.** Training shares divide historical pack costs equally among concurrent jobs. FourRooms shared one RTX 4090 ($2.05 total). The amended 8×8 pack shared one RTX 4090 ($1.7822 estimated from allocation duration at $0.89/hour). The supplementary 6×6 checkpoint shared one Colab L4 with three pilot jobs (9.80 compute units total). Each checkpoint’s share is an estimate, and a per-job USD charge for Colab is unavailable. CPU replays incurred $0 GPU cost. Local electricity is unpriced.

Uniform full-action random policies won 3/200 FourRooms, 3/200 DoorKey-8×8 and 13/200 DoorKey-6×6 validation episodes. These floors use NumPy’s default RNG seeded with 100 and each native time limit. The JSON includes exact checkpoint hashes, library versions, counts and validation episode outcomes. [Recorded FourRooms](../results/heldout_summary.json) · [DoorKey lab notebook](../results.md) · [Colab pack accounting](waste_log/2026-12-07_move3b-colab-l4-wall-cap-censoring.md) · [CPU replay JSON](../results/sealed_eval_summary.json) · [Reference bars](../results/bars.toml)

## Replay a checkpoint

FourRooms uses the final published `dreamer_best.pt` files. For training seeds 0 and 1, the final best and latest weights were checked for equality. For seed 2, the recovered final best is the published endpoint, with equality inferred from the final metadata. [Checkpoint provenance](../results.md)

From the repository root, install with `python -m pip install -e .` using Python 3.11 or 3.12 (the CI versions). In a POSIX shell, define the function below, then choose a checkpoint line. Python checks the pinned SHA-256 before either evaluation starts. Each replay explicitly requests one CPU thread.

```sh
replay_checkpoint() {
  curl -fsSL --create-dirs -o "$1" "https://huggingface.co/PatrykT/minidreamer/resolve/ec158d2d0c7a87112b226c8601a51e593d7f8695/$1" &&
    python -c 'import hashlib, sys; digest = hashlib.file_digest(open(sys.argv[1], "rb"), "sha256").hexdigest(); sys.exit(0 if digest == sys.argv[2] else "SHA-256 mismatch")' "$1" "$2" &&
    minidreamer-evaluate dreamer --checkpoint "$1" --threads 1 --split validation &&
    minidreamer-evaluate dreamer --checkpoint "$1" --threads 1 --split sealed
}
replay_checkpoint artifacts/dreamer/exp5b2/seed_0/checkpoints/dreamer_best.pt cc164c902d48e8bc4c28a525b69e1401f4cb0dcbd9fb19b74ccb184ec6a11e0d
replay_checkpoint artifacts/dreamer/exp5b2/seed_1/checkpoints/dreamer_best.pt 47852d8f91328a785fb923e2b27c4ce97e304adb514170a8045475dbbae7e7be
replay_checkpoint artifacts/dreamer/exp5b2/seed_2/checkpoints/dreamer_best.pt c0e58b47b3753d6767520a6177a2588886adf39b059276c38a1dbb4c49dddd4a
replay_checkpoint artifacts/dreamer/doorkey_8x8_seeds345/seed_3/checkpoints/dreamer_latest.pt 06e2a1323b9c3e8a850979787b4731d542a4a90982ae2c5c529447fcec7079ba
replay_checkpoint artifacts/dreamer/doorkey_8x8_seeds345/seed_4/checkpoints/dreamer_latest.pt d5acee10cef87e3451b6d1d01501c102058620788dcb54cf21d875f7fe855a95
replay_checkpoint artifacts/dreamer/doorkey_8x8_seeds345/seed_5/checkpoints/dreamer_latest.pt b99ade4d32373372875ff9442a705781aa377894132698829fd53dbde94a5682
replay_checkpoint artifacts/dreamer/doorkey_6x6/seed_1/checkpoints/dreamer_latest.pt be8f16700adf7692886394a306bb35325dd873d0f8fd93c544887995cdd82099
```

With those seven files under `artifacts/dreamer/`, reproduce the complete summary with `python scripts/eval_sealed_split.py --checkpoint-root . --output replay.json`. Published library versions are in the JSON. Torch sampling and floating-point kernels can vary by version or platform.

To regenerate the standalone grid, also download the 8×8 pilot checkpoint. In `results/bars.toml`, use `doorkey_8x8.pilot.hf_path` for the file and `meta.hf_revision` for the revision. Run `python scripts/export_doorkey_inspector.py --checkpoint-root . --base docs/index.html`. The exporter checks both DoorKey recording hashes and evaluates the pilot row separately.

## What these evaluations cannot detect

- New seed IDs do not guarantee novel layouts. DoorKey-8×8 has 20,400 possible starts, 300 key/door layouts and a fixed goal. DoorKey-6×6 has 816 starts and 36 layouts. For supplementary seed 1, 178/200 validation starts (~89%) repeated full training starts. The sealed split’s layout overlap has not been measured.
- These are frozen-checkpoint tests inside each task generator. They cannot establish transfer to new goals, obstacle families or environments. Seven selected checkpoints cannot characterize the distribution over training seeds. If future work selects a checkpoint using these scores, it will need a fresh evaluation split.
- A win records reward and termination. A visible goal means at least 20 egocentric pixels exceeded the green-excess threshold of 0.25. Visibility does not show that the actor recognized the goal. Scores do not isolate an architecture component or diagnose imagined multi-step accuracy.

## Run the Field Guide probes

The cutoffs below are descriptive rules fixed for this battery. They have no calibrated false-positive rate.

`minidreamer-diagnose --checkpoint "$p" --episodes 50 --seed-start 100 --device cpu --max-steps 200 --json-out diagnosis.json` runs paired greedy episodes. Set `p` to any downloaded checkpoint. The action cap applies to behavioural comparisons. The blind-critic window uses decision states 0–59.

| Probe | Fixed verdict rule | Interpretation limit |
|---|---|---|
| Target-pixel reliance | For each colour, PASS at a ≥10 pp drop against both controls with paired one-sided sign-test upper bounds ≤0.05. WARN for a smaller drop of ≥2 pp, insufficient paired support, N < 50 without a PASS, absent baseline wins/exposure, or zero placebo wins. Otherwise FAIL. Overall verdict is the weakest colour. | The JSON counts lost and gained wins on matched seeds against each control. A collapsed placebo indicates non-specific fragility. Placebos match pixel area on their own trajectories. Shape and luminance can differ. DoorKey yellow includes key and door. |
| Blind critic | On unsolvable keyless DoorKey, FAIL (`CRITIC_BLINDNESS`) requires zero wins and mean V ≥0.5 at **each** of 60 decisions. WARN for a keyless win, missing window or high average alone. On FourRooms, a mean V below 0.5 over masked failures gives PASS even without ordinary failures. A masked mean ≥0.5 or no eligible masked failures gives WARN. | The ordinary unmasked FourRooms failures provide a reference over the same decision indices. Conditioning on failure changes the cohort. Differences are descriptive. |
| Value calibration | Each episode counts once. Grade mean V at reset against the mean discounted return from reset. FAIL if mean start V is outside [0,1] or the absolute gap is ≥0.25, WARN at ≥0.10. Also report the mean of within-episode average V and of matching discounted returns-to-go. | The measured return assigns zero continuation at timeout. The critic trains on true termination and can anticipate stochastic actions. Longer caps can add zero-return states to stuck trajectories, changing their within-episode means. The graded gap changes only if the extra steps change discounted episode returns. |
| Exploration vs control | PASS at ≥90% wins, WARN at ≥50%, otherwise FAIL. Classify the larger missed-goal cohort, report ties and zero misses explicitly. | A miss after seeing green does not identify a control error. Zero-reward-frame share measures real reward sparsity. |

### Five published checkpoints on the same 50 episode seeds

These CPU runs use seeds 100–149 and a requested cap of 200 actions. FourRooms ends at its native 100. The pixel column gives masked/placebo wins for each target. The critic column gives the mean over the 60-decision failure window.

| Checkpoint · training seed | Normal wins | Target pixels (green, yellow) | Blind critic · mean V | Calibration · start V / discounted return | Exploration vs control |
|---|---:|---|---|---|---|
| FourRooms · 0 | 33/50 | PASS · 3/33 | WARN · 0.565 | WARN · 0.590 / 0.361 | WARN · mostly unseen |
| DoorKey-6×6 · 1 | 50/50 | PASS · 0/50, 0/48 | FAIL · 0.835 | PASS · 0.871 / 0.867 | PASS · all solved |
| DoorKey-8×8 · 3 | 50/50 | PASS · 9/50, 0/50 | FAIL · 0.779 | PASS · 0.797 / 0.804 | PASS · all solved |
| DoorKey-8×8 · 4 | 24/50 | PASS · 2/24, 0/24 | FAIL · 0.596 | FAIL · 0.652 / 0.361 | FAIL · mostly unseen |
| DoorKey-8×8 · 5 | 39/50 | PASS · 5/50, 0/36 | FAIL · 0.734 | WARN · 0.787 / 0.596 | WARN · mostly seen |

FourRooms gave `HIGH_VALUE_DURING_FAILED_SEARCH` (WARN). The 47 masked failures had mean V 0.565 and lowest step mean 0.548. The 17 ordinary failures had 0.564 and 0.541 over the same window. In each DoorKey row, removing the key yielded 0/50 wins with every step mean ≥0.5 (`CRITIC_BLINDNESS`, FAIL). The 6×6 result uses a different cohort and placebo protocol from the [200-episode intervention study](../results/doorkey_counterfactual_n200.json).

**Cap sensitivity, DoorKey-8×8 seed 5.** At both 200 and 640 actions, the unmasked policy won 39/50. Mean start V was 0.787 versus a discounted episode return of 0.596, giving the same graded gap of 0.190859 (WARN). Equal-weight episode-mean V moved from 0.88225 to 0.88263. The corresponding mean return-to-go stayed at 0.67124. With extra actions the same eleven failures continued to contribute zero return.
