# 2026-12-07: Move 3b Colab L4 4-Job Pack Wall-Cap Outcome-Dependent Censoring

- **Provider / Hardware:** Google Colab `1× L4`
- **Session ID:** `minidreamer-colab-20261207T172317Z`
- **Git Commit:** `328fae3c`
- **Total Run Cost:** `9.80 CU` (`21.83 → 12.03 CU`, `234.49 min` wall time, `~2.51 CU/hr`)
- **Estimated Wasted Cost:** `~4.9–5.5 CU` (the half of compute spent on censored `seed1` & `seed2`, plus invalidating the pre-registered 3-seed `DoorKey-8x8` endpoint, requiring a fresh `~$2` RunPod 3-seed pack on `seeds 3, 4, 5`)
- **Outcome:** `status = budget_stopped` (`exit_code = 1`, `teardown_verified = true`, `active_count = 0`). `doorkey6x6_seed1` (`100k`) and `doorkey8x8_seed0` (`100k`) succeeded; `doorkey8x8_seed2` stopped at `94.0k` (`91.6k` ckpt) and `doorkey8x8_seed1` stopped at `91.6k` (`86.0k` ckpt).

Historical estimates below describe the pilot; the completed fresh pack is recorded in [results.md](../../results.md#13-move-3b-doorkey-8x8-zero-retune-transfer--n200-behavioural-counterfactuals).

## What Happened
The 4-job Move 3b pack (`DoorKey-8x8 × 3` + `DoorKey-6x6 seed_1 × 1`) hit `cloudpack`'s `225 min` job-stop cap (`--max-wall-minutes 240` minus `15 min` sync reserve) ~15–25 minutes before `seed1` and `seed2` could finish `100k` steps. Fable's audit showed that calling the result "Partial Transfer" was invalid because the pre-registered `100k` endpoint existed for only 1/3 seeds, the censoring was outcome-dependent, and re-running only the 2 censored seeds would introduce selection bias (and couldn't resume because `replay/` wasn't synced).

## Why It Happened (Root Cause)
1. **Throughput mis-sizing:** We packed **4 concurrent jobs** onto a slower **Colab L4** (instead of 3 jobs on an RTX 4090) under a `240 min` (`225 min` effective) wall cap — assuming uniform step speed.
2. **Outcome-dependent slowdown:** Failing `DoorKey-8x8` agents run full **640-step episodes**, taking `~950s` per 5k steps vs `~500s` once solved (`seed0` finished `100k` at `12,839s` while `seed1` was still at `86k` at `12,917s`). Thus the wall cap selectively truncated slow learners.

## How It Happened (Exact Mechanism)
- `cloudpack` stopped all running jobs cleanly at `job_stop_minutes = 225` to preserve the `15 min` sync reserve.
- Because `doorkey6x6_seed1` shared the same L4 GPU with the three `8x8` seeds, the incident report estimated GPU contention slowed every seed by ~25–33% (not an isolated measurement), pushing `seed1` and `seed2` just past the `225m` boundary (`91.6k` and `94.0k` steps).
- Under `--sync-policy essential`, `replay/` was excluded, making exact resumption of `seed1`/`seed2` impossible.

## What Was Salvaged
Significant scientific value was still recovered (`~4–5 CU` worth):
- Completed `doorkey8x8_seed0` (`200/200` on held-out seeds, `177/200` novel start states, `20.55` mean steps) and `doorkey6x6_seed1` (`200/200`, zero 90k stall) checkpoints uploaded to HF (`PatrykT/minidreamer`, commit `08b8ed3d`).
- Powered the `$0` `N = 200` behavioural counterfactual suite (`results/doorkey_counterfactual_n200.json`) that falsified single-step `ΔV_task` & green-goal position-coding and shipped the live 6-episode persistent-mask Dream Inspector (`ec59cec2`).

## Fix & Prevention Rule
1. **Size wall caps to worst-case failing-agent throughput** (never optimistic solved-agent throughput) so pre-registered runs always terminate on step budget, never wall clock.
2. **Do not add a 4th supplementary job onto a primary 3-seed pack** on a slower GPU (L4); keep primary packs clean (3 jobs on RTX 4090 with non-binding wall cap).
3. **Always pre-declare a censoring rule** in pre-registrations before launch (added in `docs/preregistrations/move3b_doorkey_8x8_amendment.md`, commit `24c5dee5`).

## cloudpack Takeaway

Budget against failing-agent collection and evaluation throughput, including GPU contention and final-sync reserve. Surface checkpoint step counts and censoring separately from process exit status, and disclose whether the sync policy preserves replay for faithful resumption; do not silently substitute wall-clock completion for a registered step endpoint.
