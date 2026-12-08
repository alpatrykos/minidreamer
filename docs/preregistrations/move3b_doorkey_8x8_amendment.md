# Move 3b amendment: DoorKey-8x8 seeds 3, 4, 5 on 1× RTX 4090

## Purpose and registration gate

This amendment must be committed and pushed to `main` **before** launching
the amended RunPod pack: its Git commit timestamp must strictly precede the
paid run. Preparation is strictly offline: **$0 GPU, zero RunPod, Colab, or
external network calls**. Localhost-only HTTP traffic and local process
inspection are permitted for the unit tests; external networking stays blocked.
This document registers a future experiment; preparing it
does not launch that experiment. Neon review precedes merge and push.
The [historical registration](move3b_doorkey_8x8.md) remains intact.

## Full wall-capped pilot record

The four-job Colab pack (`doorkey8x8_seed0/1/2` and
`doorkey6x6_seed1`) at commit `328fae3c`
(`328fae3c2a6c1e3943573b73207ca7011e86724c`), session
`minidreamer-colab-20261207T172317Z`, is recorded in full as a
**wall-capped pilot**, **not** the pre-registered three-seed DoorKey-8x8
endpoint. It spent **9.80 CU** over **234.5 min** (14,069.6 seconds), with
`status = budget_stopped`, exit code 1, and verified teardown.
The correct verdict is **endpoint incomplete; Clear vs Partial undetermined**.
The earlier results report's aggregate band verdict is superseded here.

Two deviations caused censoring:

1. Hardware was Google Colab **1× L4**, instead of **1× RTX 4090**.
2. `job_stop_minutes = 225`: the 240-minute wall cap minus a 15-minute
   final-sync reserve.

All rates below use N=200 evaluation episodes, seeds 100..299. Training
steps reached and evaluated checkpoint steps are separate measurements.

| Job | Training steps reached | Evaluated checkpoint | Greedy success | Stoch success |
|:---|---:|:---|---:|---:|
| `doorkey8x8_seed0` | 100,015 | `dreamer_latest.pt`, 100,015 steps | 100.0% (200/200) | 100.0% (200/200) |
| `doorkey8x8_seed2` | 93,959 | newest synced checkpoint, 91,578 steps | 61.0% (122/200) | 75.0% (150/200) |
| `doorkey8x8_seed1` | 91,565 | newest synced checkpoint, 86,048 steps | 0.5% (1/200) | 8.5% (17/200) |
| `doorkey6x6_seed1` (supplementary) | 100,028 | `dreamer_latest.pt`, 100,028 steps | 100.0% (200/200) | 100.0% (200/200) |

For `doorkey8x8_seed0`, greedy `mean_len = 20.55` (stoch 21.59).
The supplementary 6×6 seed had **zero late 90k stall**; its mean lengths
were 12.48 greedy and 13.79 stoch. The two completed jobs succeeded; the
other two were budget-stopped. No mean or SD is pooled across these
mismatched checkpoint step counts.

Censoring was **outcome-dependent**: failing agents run 640-step episodes,
and collection/evaluation takes approximately twice as long per 5k steps
while failing (~950 seconds versus ~500 after learning). Thus the wall cap
preferentially truncated slow learners. Seed0 finished because it learned
fast, not because completion was independent of outcome.

**Re-running only seed1 and seed2 is forbidden.** Replay was not synced
(`replay/* = 0`) and the session was torn down, so faithful resumption is
impossible. Starting again with an empty buffer is a different procedure;
fresh runs on another GPU are fresh draws. Keeping the best outcome,
seed0, while replacing the two worst outcomes is outcome-selection bias.

## Fresh pre-registered three-seed pack

Use the exact frozen config
`configs/dreamer/doorkey_8x8_exp5b2_zero_retune.yaml`, including its inherited
Exp 5B-2 configuration, with **zero hyperparameter changes**. Run all three
jobs from the same registered source commit, stopping on the 100k environment
step budget (normal collection overshoot is retained):

| Job | Training seed |
|:---|---:|
| `doorkey8x8_seed3` | 3 |
| `doorkey8x8_seed4` | 4 |
| `doorkey8x8_seed5` | 5 |

There are **three jobs only**, with no fourth job competing for the GPU.
Use **1× RTX 4090 SECURE via cloudpack**, `--threads-per-job 4`,
`--sync-policy essential`, `--max-run-usd 3.50`, `--max-wall-minutes 330`,
and `--assume-balance-usd 18.75`. No cross-GPU fallback is allowed; the
remote config permits only the two RTX 4090 disk-size rungs unless an
explicit cross-GPU override is supplied, which this protocol forbids.

The supplied price estimate is ~$0.59–$0.69/hour, not a live quote verified
during this offline preparation. At launch pricing `hourly_usd`,
`ttl = min(330, 3.50 / hourly_usd * 60)`: approximately **304 minutes at
$0.69/hour**, or 330 minutes at $0.59/hour. Subtract the 15-minute sync
reserve to obtain job time (~289 or 315 minutes respectively). These caps
are intended to be non-binding so all three seeds stop on the 100k step
budget; runtime is not guaranteed. The censoring rule below applies if
that intention fails.

Exact offline command, run from the repository root with the existing repo
venv (no installation or network access required):

```bash
PYTHONPATH=src /Users/patryktargosinski/minidreamer/.venv/bin/python -m minidreamer.remote.runpod \
  --dry-run \
  --engine cloudpack \
  --remote-config configs/remote/runpod_dreamer.yaml \
  --job doorkey8x8_seed3:configs/dreamer/doorkey_8x8_exp5b2_zero_retune.yaml:3 \
  --job doorkey8x8_seed4:configs/dreamer/doorkey_8x8_exp5b2_zero_retune.yaml:4 \
  --job doorkey8x8_seed5:configs/dreamer/doorkey_8x8_exp5b2_zero_retune.yaml:5 \
  --threads-per-job 4 \
  --sync-policy essential \
  --max-run-usd 3.50 \
  --max-wall-minutes 330 \
  --assume-balance-usd 18.75 \
  --output-dir /tmp/doorkey8x8_amendment_dry_run
```

Offline verification on 2026-12-08: exit **0**, three jobs with seeds
**3, 4, 5**, four threads each, only RTX 4090 rungs, SECURE, GPU count 1,
and both budget plans have `refusal = None` (JSON `null`). Offline planning
uses the configured **$0.95/hour ceiling**, giving TTL 221.0526315789474
minutes and job stop 206.0526315789474 minutes. The mathematical worst-case
bound is **$3.50**; the raw JSON float is `3.5000000000000004` (floating-point
roundoff, not additional spending authority).

**Disk-preflight finding:** initial checks reported `disk_preflight = false`,
despite exiting 0. The check requires 6.875 GB free (3 × 0.5 GB × 1.25 plus
5 GB reserve). After temporary test outputs were cleaned up and local free
space recovered, the final repeat of the exact command reported
**`disk_preflight = true`**, still with exit 0 and no budget refusal.
Do not interpret exit 0 alone as a passing disk check or proof of a
non-binding runtime cap. Repeat preflight before any authorized launch,
preserving safeguards and the registered pack. The temporary dry-run output
directory was removed after verification. No cloud instance was created.

The full repository suite passed: **1,032 passed**, one existing
`pkg_resources` deprecation warning, exit 0. Tests ran with `PYTHONPATH=src`
and the repo venv's `pytest -q -o tmp_path_retention_policy=none`, allowing
localhost HTTP and local process inspection while denying external network
traffic. Temporary-output retention was disabled after disk exhaustion in
earlier attempts; no tests were skipped and no code or safeguards changed.

## Headline endpoint, bands, and censoring rule

The headline is **the new three-seed pack (3, 4, 5) alone**. Never pool it
with pilot seed0, which completed in the pilot only because it learned fast.
For each new seed evaluate `dreamer_latest.pt` on **N=200 episodes, seeds
100..299**, greedy primary and stoch secondary. Report per-seed success
rates and **mean ± sample SD (ddof=1), n=3**, separately for each policy.
Do not select the better policy or best checkpoint after seeing results.

The original bands are unchanged:

- **Clear:** mean >=50% and 3/3 seeds >30%.
- **Partial:** mean 15%–<50%, or mean >=50% with fewer than 3/3 seeds >30%.
- **Honest Failure Mode #4:** mean <15%; this takes precedence over the
  fewer-than-three-seeds clause.

**Pre-declared censoring rule:** if any job is cut off by a budget or wall
cap despite the expanded RTX 4090 cap, score its **newest synced checkpoint
as-is**, with **no top-ups and no post-hoc reruns**. Retain all three seeds
in the headline and disclose exact checkpoint steps and censoring status.
If no checkpoint survives for a seed, report an incomplete endpoint rather
than silently dropping it or inventing a score.

Report key pickup, door opening, goal visibility, success conditional on
goal visibility, and `V_task` as supporting diagnostics. DoorKey-8x8 has
**20,400 distinct full start states**, **300 distinct (key, door) layouts**,
**20 wall/door configurations**, and a **fixed goal cell**. Held-out seed IDs
do not imply distinct unseen layouts. Frame results as recombination over
novel start states in this factored family, with possible training overlap,
not success on 200 distinct unseen layouts.

## Pre-registered behavioural counterfactual protocol ($0 CPU)

Fable's saved-checkpoint diagnostic falsified the **position-coded green
goal** prediction: persistent green masking produced **0/50 success on both
6×6 and 8×8** within its 200-step diagnostic horizon, despite door opening.
It also falsified **RSSM memory as the explanation for small ΔV**: at t=0,
before recurrent memory can preserve a prior sighting, key removal produces
the same drop. In a keyless world `V_task` remains ~0.8 for 60 steps
(~0.83 on 6×6, ~0.78 on 8×8). The critic never observed an unsolvable
episode; its high prediction is therefore not evidence that the policy can
solve a keyless world. Small single-step ΔV does not establish weak
behavioural dependence on an object. Persistent post-pickup yellow masking
also reduced success to 30/50 and 18/50 respectively, exposing door dependence
that the single-step probe missed. These are prior diagnostics, not the
prospective N=200 suite's results.

Register the following suite on the saved `dreamer_latest.pt` checkpoints
of **`doorkey6x6_seed1` and `doorkey8x8_seed0`**, on **N=200 seeds 100..299**
per checkpoint and condition, entirely on CPU at $0 GPU. Use paired normal
and intervention rollouts through the project's evaluation path, greedy
actions, the same initialization, and native episode limits (6×6: 360;
8×8: 640). Preserve the earlier 200-step diagnostics as separate evidence.
Report success, pickup/opening rates, lengths, action distributions, and
`V_task`; report denominators for eligible frames and episodes. Retain
non-triggering episodes and disclose trigger counts rather than replacing
them with more favorable seeds.

1. **Persistent masks versus normal:** mask yellow on every pre-pickup
   observation until pickup; separately mask yellow on every post-pickup
   observation; separately mask green throughout the whole episode.
   Carry the masked observation through subsequent recurrent updates.
   Record visible key, door, goal, and carrying state: yellow also masks
   the door, so it is not automatically a key-only intervention.
2. **Placebo mask control:** on the same baseline observations and recurrent
   state, mask the same number of non-object pixels with the same replacement
   value. Choose eligible pixels in deterministic row-major order, excluding
   object pixels; record any insufficient-pixel cases. Report action
   distribution total variation (`TV = 0.5 * sum(abs(p_masked - p_normal))`)
   and greedy action-flip rates for object masks and placebo, stratified by
   pickup state and visible objects. This is the noise floor, not evidence
   of object-specific dependence by itself.
3. **Post-sighting memory hold:** after the uncollected key has been visible
   for k=2 consecutive decision observations (k >=2), mask the key from the
   next observation onward and hold the mask while it remains uncollected.
   Keep the door visible. Measure visits to the remembered cell and pickup
   relative to paired normal rollouts; disclose cases picked up before the
   trigger. This tests memory after actual sighting.
4. **Mid-episode key teleport:** after the same sighting trigger, move the
   uncollected key once to a different empty cell on the accessible side of
   the locked door (first eligible cell in row-major order, excluding agent,
   original key, door, and goal). Re-render without masking or resetting the
   RSSM. Record whether the new key is visible and whether actions follow
   its pixels or the old location, with pickup and success outcomes.
5. **True key-removal parity and keyless value trajectory:** on key-only
   visible frames, compare pixel masking with deleting the grid key and
   re-rendering from the same state, including t=0 where eligible. Report
   ΔV, TV, and flips for both. In separate paired episodes remove the key
   before the first observation and track `V_task` for the first 60 steps,
   plus behaviour through the native limit; disclose early termination.

Publish all conditions and the evaluation script together. These tests
diagnose the two saved pilot checkpoints; they neither substitute for nor
enter the new pack's three-seed headline.
