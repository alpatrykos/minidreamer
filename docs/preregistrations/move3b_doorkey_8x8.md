# Move 3b: DoorKey-8x8 zero-retune pre-registration

> Follow-up: [Move 3b amendment: pilot record and fresh seeds 3, 4, 5](move3b_doorkey_8x8_amendment.md).

This document must be committed before launching the four-job pack below;
its Git commit timestamp records the pre-registration. Preparation and checks
are offline CPU only ($0 GPU, zero RunPod calls). A paid launch requires
separate authorization; no run is launched as part of this pre-registration.

## Declared deviation from Move 3

The [DoorKey-6x6 pre-registration](move3_doorkey_6x6.md) specified an N=200
endpoint on evaluation seeds 100..299. That endpoint was **not executed**:
cloudpack's final sync hit a 1 MiB inventory-cap bug (`sync_failed`). The
in-run 100-episode `FINAL_EVAL` was 100/100 on 3/3 training seeds, with
mean_return = 0.969 greedy / 0.965 stoch. These in-run results do not replace
the missing pre-registered endpoint.

The supplied preflight analysis also limits what 6×6 can establish: it has
at most ~816 distinct start states; 181/200 of evaluation seeds 100..299
overlap the start states from 2,200 other seeds. Its goal cell is fixed,
and ~12.5-step optimal paths fit inside horizon=15. Therefore, instead of
re-running three seeds of 6×6, we pivot to **DoorKey-8x8 × 3 +
DoorKey-6x6 seed_1 × 1**. The single 6×6 rerun is a supplementary check,
not completion of the original three-seed N=200 endpoint.

## Research question and frozen configuration

Does Exp 5B-2 transfer zero-retune to `MiniGrid-DoorKey-8x8-v0`, testing
optimal paths exceeding horizon=15, large unseen layout diversity, and
near-zero random bootstrap? The supplied 20k-step random baseline had
0/32 wins with native max_steps=640. Evaluation seed IDs are held out;
unseen layout diversity is the challenge, not a claim that different seed
IDs guarantee unique layouts.

Config: `configs/dreamer/doorkey_8x8_exp5b2_zero_retune.yaml`, inheriting
`fourrooms_dreamer_exp5b2_dreamerv3.yaml`. Apart from environment and project
identifiers, the sole env-mechanics change is
`collection.bootstrap_fallback_policy: random`, enabling pickup and toggle
during bootstrap. All model, loss, replay, exploration, and actor-critic
hyperparameters remain 100% identical to Exp 5B-2, including horizon=15
and 100k environment steps. Training and evaluation retain native limits.

## Four-job heterogeneous cloudpack pack

| Job | Config (`configs/dreamer/`) | Seed | Purpose |
|:---|:---|---:|:---|
| doorkey8x8_seed0 | doorkey_8x8_exp5b2_zero_retune.yaml | 0 | Primary transfer |
| doorkey8x8_seed1 | doorkey_8x8_exp5b2_zero_retune.yaml | 1 | Primary transfer |
| doorkey8x8_seed2 | doorkey_8x8_exp5b2_zero_retune.yaml | 2 | Primary transfer |
| doorkey6x6_seed1 | doorkey_6x6_exp5b2_zero_retune.yaml | 1 | Hosted Dream Inspector export, one-seed N=200 check, and testing the late 90k stall |

Hardware and caps: 1× RTX 4090 SECURE, `--threads-per-job 3`,
`--sync-policy essential`, `--max-run-usd 4.00`, `--max-wall-minutes 240`,
`--assume-balance-usd 18.75`. No cross-GPU fallback.

The offline pack check is:

```bash
PYTHONPATH=src /Users/patryktargosinski/minidreamer/.venv/bin/python -m minidreamer.remote.runpod \
  --dry-run \
  --remote-config configs/remote/runpod_dreamer.yaml \
  --job doorkey8x8_seed0:configs/dreamer/doorkey_8x8_exp5b2_zero_retune.yaml:0 \
  --job doorkey8x8_seed1:configs/dreamer/doorkey_8x8_exp5b2_zero_retune.yaml:1 \
  --job doorkey8x8_seed2:configs/dreamer/doorkey_8x8_exp5b2_zero_retune.yaml:2 \
  --job doorkey6x6_seed1:configs/dreamer/doorkey_6x6_exp5b2_zero_retune.yaml:1 \
  --threads-per-job 3 \
  --sync-policy essential \
  --max-run-usd 4.00 \
  --max-wall-minutes 240 \
  --assume-balance-usd 18.75 \
  --output-dir /tmp/doorkey8x8_4job_dry_run
```

## Headline endpoint and interpretation bands

For each 8×8 training seed, evaluate `dreamer_latest.pt` on N=200 episodes,
seeds 100..299, with both greedy and stoch policies. Report success rate
(CLI `win_rate`) per seed and mean ± SD (ddof=1) over n=3 training seeds
separately for each policy. Greedy latest is primary; report stoch latest
under the same bands without selecting the better policy post hoc.

- **Clear zero-retune transfer:** mean latest >=50% and 3/3 seeds >30%,
  supporting transfer beyond horizon=15 and near-zero bootstrap.
- **Partial transfer:** mean latest from 15% to below 50% (the 15%–49%
  band, including fractional values), or mean >=50% with fewer than 3/3
  seeds >30%. Diagnose key pickup vs. door unlock vs. horizon-15 bottleneck.
- **Honest Failure Mode #4:** mean latest <15%. This takes precedence over
  the fewer-than-three-seeds clause. Document the exact failure mechanism
  in the Field Guide and Dream Inspector.

Report key_picked_rate, door_opened_rate, goal_visible_rate,
success_given_goal_visible, and task_critic_V to support the diagnosis.
Keep the supplementary 6×6 seed_1 N=200 result separate from the 8×8
aggregate; inspect the late 90k behavior without replacing the latest
checkpoint headline with an earlier or best checkpoint.

## Dream Inspector counterfactual prediction: 6×6 seed_1

Because the green goal cell in DoorKey-6x6 sits in a fixed corner
(encodable by agent position/heading alone), we predict that erasing the
green goal (`mask="green"`) barely moves V_task, whereas erasing the yellow
key before pickup (`mask="yellow"`) causes a substantial V_task drop.
Report exact measured deltas, ΔV_task = V_task(masked) − V_task(unmasked),
either way, alongside baseline and masked values on the same observations.
These are qualitative predictions, not post hoc numerical thresholds.
The yellow mask also affects a visible yellow door; record visible objects
and pickup state so a key-specific interpretation is not assumed when the
door is masked too.
