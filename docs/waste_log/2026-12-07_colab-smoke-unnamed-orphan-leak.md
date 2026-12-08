# 2026-12-07: Google Colab CLI Bring-Up Unnamed Orphan Leak & SSH Timeout

- **Provider / Hardware:** Google Colab `1× L4`
- **Sessions:** Live smoke #4 (unnamed `[?]` endpoints during `colab new` timeout) & live smoke #5 (`minidreamer-colab-20261207T165135Z`)
- **Git Commits:** Pre-`4037e7fb` (leak) and `4037e7fb` (SSH timeout)
- **Estimated Wasted Cost:** `0.14 CU` (confirmed on smoke #4 unnamed orphan leak; plus minor CU on smoke #5 upload timeout)
- **Outcome:** Smoke #4 timed out during allocation and leaked 2 unnamed `[?]` runtimes (caught and manually stopped); smoke #5 failed during UPLOAD (`exit_code = 3`) with clean automatic teardown.

## What Happened
During live validation of the new `ColabProvider` and `ColabTransport` (Item 110):
1. **Smoke #4:** Allocation timed out locally (`180s`/`210s`), leaving 2 unnamed `[?]` Colab runtimes running in the background that prefix-only `cloudpack audit` did not see; we spotted the non-zero usage rate in `colab usage` and stopped them manually (`0.14 CU` spent).
2. **Smoke #5:** Allocation and connection succeeded (`L4`), then UPLOAD failed (`exit_code = 3`) on a `30s` `chmod 600` timeout over Colab WebSocket SSH (teardown verified clean).

## Why It Happened (Root Cause)
1. `colab` CLI performs hidden internal allocation retries that outlived `cloudpack`'s `180s` subprocess timeout, creating server-side runtimes without local session names (`[?]`).
2. Colab's WebSocket-tunneled SSH has periodic latency spikes >30s on small remote commands (`mkdir`/`chmod`) that never fail on direct RunPod SSH.

## How It Happened (Exact Mechanism)
1. Killing `colab new` at `180s` left Google's backend finalizing an in-flight assignment under a bare endpoint ID (`[?]`), which did not match `minidreamer-colab-*` prefix filtering in `cloudpack audit`.
2. `ColabTransport.upload()` invoked `chmod 600` per file with a `30s` timeout and zero retries, aborting the entire job after `200s` of provisioning.

## What Was Salvaged
Both bugs were caught on tiny smoke runs (`<0.2 CU`) instead of a 4-hour training pack, hardening `ColabProvider` and `ColabTransport` so the subsequent live smoke (`6.41m`, `exit_code = 0`) and 4-hour Move 3b run synced `28/28` files with zero SSH failures or leaks.

## Fix & Prevention Rule
- Commit `4037e7fb`: `allocation_timeout_seconds = 600`, `COLAB_CLI_ASSIGN_RETRIES=0`, pre/post unnamed `[?]` endpoint diff cleanup on timeout, `id = endpoint` for `[?]` sessions, and usage-aware `cloudpack audit`.
- Commit `328fae3c`: `min_command_timeout_s = 90.0` floor, `_created_dirs` caching, and bounded single transient retry for internal `mkdir`/`chmod` and `wait_ready`.
- **Rule:** Always verify both `active_count == 0` AND `colab usage` (`Active assignments: 0`, `Usage rate: 0.00/hr`) after every Colab invocation.

## cloudpack Takeaway

Reconcile provider allocations by stable endpoint identity after ambiguous timeouts, including newly appearing unnamed endpoints. Bound internal retries and account for transport latency in command timeouts; verify both instance inventory and usage after teardown so prefix filtering cannot conceal a leak.
