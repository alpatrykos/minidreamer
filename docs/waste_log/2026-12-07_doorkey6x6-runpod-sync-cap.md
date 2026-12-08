# 2026-12-07: Move #3 DoorKey-6x6 3-Seed RunPod Sync Failure

- **Provider / Hardware:** RunPod `1× RTX 4090` SECURE
- **Pod ID:** `jk1pr6co3lt5je`
- **Git Commit:** `33c5275c`
- **Total Run Cost:** `$1.67` USD
- **Estimated Wasted Cost:** `$1.67` USD (pre-registered endpoint not achieved; zero checkpoints synced)
- **Outcome:** Training succeeded (`100/100` in-run `FINAL_EVAL` on 3/3 seeds), final artifact sync failed (`exit_code = 3`, `sync_failed`), pod torn down cleanly (`active_count = 0`).

## What Happened
All three `MiniGrid-DoorKey-6x6-v0` zero-retune seeds (`0, 1, 2`) trained cleanly to 100k steps and hit `100/100` in-run `FINAL_EVAL`. However, during final artifact download `cloudpack` aborted with `sync_failed` (`exit_code = 3`) and tore down the pod, losing all trained `.pt` checkpoints before local `N = 200` held-out-seed evaluation or Dream Inspector export could run.

## Why It Happened (Root Cause)
`DoorKey-6x6` episodes are very short (`~12.5` steps once solved), producing **6,669 replay files** over 100k steps — an order of magnitude more individual files than FourRooms (`~25–100` steps). `cloudpack`'s remote inventory builder had never been tested against thousands of tiny replay files.

## How It Happened (Exact Mechanism)
Even though `--sync-policy essential` excludes `replay/` from download, `cloudpack`'s remote `inventory()` serialized *every* file under the output directory before filtering. That unfiltered JSON inventory weighed **`1.34 MB`**, exceeding `cloudpack`'s `1 MiB` (`max_status_bytes`) control-channel cap and causing final sync to abort.

## What Was Salvaged
- In-run `FINAL_EVAL` logs confirmed `100/100` (`mean_return = 0.969` greedy / `0.965` stoch) across all 3 seeds, providing in-run evidence only; the registered standalone N=200 endpoint remained missing.
- Triggered Fable's audit, which revealed `DoorKey-6x6` only has `~816` start states (`181/200` eval overlap), saving us from wasting another `$1.67` re-running `6x6 × 3`.

## Fix & Prevention Rule
- Fixed and merged in commit `cda352ba`: `inventory()` now filters strictly to requested sync-class unions, `supervisor.py` prunes `replay/` conservatively, and `max_inventory_bytes` was raised to `32 MiB` (cutting `essential` inventory from `1.34 MB → 2.79 KB`).
- **Rule:** Always test sync/inventory serialization against high-file-count short-episode workloads in unit tests before paid runs.

## cloudpack Takeaway

Filter inventory before serialization, keep inventory and status size budgets separate, and exercise essential sync against thousands of short-episode replay files. Treat locally verified checkpoint recovery as a distinct success criterion from training completion; in-run N=100 evaluation cannot replace the registered N=200 endpoint.
