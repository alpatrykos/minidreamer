# Compute & Spend Waste Log

Every time a paid or quota-consuming ML run wastes money (USD) or compute units (CU) — whether from crashes, sync failures, leaked runtimes, premature wall-clock cutoffs, misconfigured hyperparameters, or invalidated endpoints — record a dedicated post-mortem file here (`YYYY-MM-DD_<slug>.md`) explaining **how much was wasted, why it happened, how it happened mechanically, what was salvaged, and what concrete guardrail prevents a repeat**.

## Summary Ledger

| Date | Provider | Cost Wasted (Total Run) | Incident | Root Cause | Fix / Prevention | Report |
|:---|:---|---:|:---|:---|:---|:---|
| 2026-12-07 | RunPod (`1× RTX 4090`) | `$1.67` (`$1.67` total) | Move #3 `DoorKey-6x6 × 3` lost all checkpoints on final sync | Unfiltered `cloudpack` `inventory()` serialized 6,669 replay files (`1.34 MB > 1 MiB` status cap) | Scoped `inventory()` + conservative `replay/` pruning + `32 MiB` cap (`cda352ba`) | [2026-12-07_doorkey6x6-runpod-sync-cap.md](2026-12-07_doorkey6x6-runpod-sync-cap.md) |
| 2026-12-07 | Google Colab (`1× L4`) | `0.14 CU` (+ `~0.04 CU` SSH timeout smoke) | Colab provider bring-up leaked 2 unnamed `[?]` runtimes & failed 1 upload | `180s` timeout killed `colab new` mid-retry leaving unnamed `[?]` sessions; `30s` `chmod` timeout over WS SSH | `COLAB_CLI_ASSIGN_RETRIES=0`, `600s` alloc timeout, unnamed `[?]` diff reap (`4037e7fb`), `90s` SSH floor (`328fae3c`) | [2026-12-07_colab-smoke-unnamed-orphan-leak.md](2026-12-07_colab-smoke-unnamed-orphan-leak.md) |
| 2026-12-07 | Google Colab (`1× L4`) | `~4.9–5.5 CU` of `9.80 CU` total (invalidated 3-seed endpoint) | Move 3b 4-job pack hit `225m` wall cap, censoring slow learners (`seed1`/`seed2`) | Packed 4 jobs onto slower L4 under `240m` (`225m` job) cap; failing 640-step episodes run ~2× slower per 5k steps | Don't pack 4 heavy jobs on L4 under tight wall caps; size wall cap to worst-case failing-agent speed so runs stop on step budget | [2026-12-07_move3b-colab-l4-wall-cap-censoring.md](2026-12-07_move3b-colab-l4-wall-cap-censoring.md) |

## Post-Mortem Template (Copy for New Incidents)

```markdown
# YYYY-MM-DD: <Short Incident Title>

- **Provider / Hardware:**
- **Session / Pod ID:**
- **Git Commit:**
- **Total Run Cost:**
- **Estimated Wasted Cost:**
- **Outcome:**

## What Happened
...

## Why It Happened (Root Cause)
...

## How It Happened (Exact Mechanism)
...

## What Was Salvaged
...

## Fix & Prevention Rule
...

## `cloudpack` Takeaway / Feature Gap
- What guardrail, preflight check, or telemetry feature should `cloudpack` add so no user hits this again?
```
