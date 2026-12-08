# Cloudpack

Cloudpack runs a pack of jobs on one compute instance and brings their artifacts home. Compared with calling RunPod or the Colab CLI directly, it adds three safeguards.

- **Refuse before launch.** Check free disk, available budget, price ceilings and the slowest planned execution time, with explicit room for setup and final sync.
- **Verify delivery and teardown.** Download essential artifacts into private staging, verify their SHA-256 digests, then publish them with owner-only permissions. Record transfer failures and verify that the allocated instance disappears.
- **Find and reap orphans.** Reconcile the local ledger against provider inventory. Colab audit includes unnamed `[?]` endpoints and account usage. After an ambiguous allocation timeout, Cloudpack reaps newly appeared unnamed endpoints by ID. An ordinary prefix reap preserves unrelated unnamed sessions.

The [incident ledger](../../docs/waste_log/) documents the lost checkpoints, runaway allocation and slow-job wall cap behind these checks.

## A keyless 60-second smoke

From the repository root, run the following with Python 3.10 or later on a POSIX host.

```sh
output=$(mktemp -d)
PYTHONPATH=src python3 -m cloudpack run --provider fake --smoke --output-dir "$output"
PYTHONPATH=src python3 -m cloudpack status --provider fake --run-dir "$output"
PYTHONPATH=src python3 -m cloudpack audit --provider fake --prefix cloudpack --output-dir "$output"
```

Two CPU jobs write a result and log each. The controller also recovers the setup log. Open `$output/remote_runpod_job.json` for the event history, simulated GPU observation, setup and execution times, five verified digests, teardown verification and the final active count. The fake runs its supervisor synchronously, so the controller first observes finished jobs. To inspect the budget first, run `PYTHONPATH=src python3 -m cloudpack plan --provider fake --smoke`.

## Commands

All commands below follow `python3 -m cloudpack`. Save this standalone example as `pack.json` and run `PYTHONPATH=src python3 -m cloudpack plan --spec pack.json` from the checkout. The supervisor expands `{job_dir}` to each job's output directory.

```json
{
  "run_name": "example", "name_prefix": "cloudpack", "provider": "fake",
  "provider_options": {}, "image": "local", "repo_root": ".", "local_output_dir": "example-output",
  "fallback": {"security_tier": "LOCAL", "max_hourly_usd": 0,
    "ladder": [{"gpu_type": "Cloudpack Test GPU", "declared_hourly_usd": 0}]},
  "budget": {"max_wall_minutes": 5, "max_run_usd": 0, "sync_reserve_minutes": 1},
  "pack": {"jobs": [{"name": "example", "argv": ["smoke-job", "{job_dir}"]}]},
  "artifacts": {"name": "essential", "classes": [
    {"name": "telemetry", "patterns": ["train.log"]}, {"name": "final", "patterns": ["result.json"]}],
    "passes": [{"classes": ["telemetry", "final"]}], "local_min_free_gb": 0, "remote_min_free_gb": 0},
  "security": {}, "layout": {"mount_path": "/workspace", "run_dir": "/workspace/example"}
}
```

| Command | What it does |
| --- | --- |
| `plan --spec pack.json` | Check the snapshot, disk and budget offline using declared rates and balance. Exit 2 means the plan was refused. |
| `run --spec pack.json` | Preflight, provision, connect, upload, run, sync, tear down and audit. |
| `status --run-dir DIR` | Read the local redacted manifest, including the last reported job states. |
| `sync --manifest DIR/remote_runpod_job.json` | Recover available files from an active instance. While jobs run, copies are provisional, logs may grow and `pending_replay` lists unpublished steps by job. Repeat after jobs stop for final checksum verification, before teardown removes remote storage. |
| `audit --provider PROVIDER --prefix NAME` | List active instances and reconcile the ledger. Add `--account-wide` for the entire account. |
| `reap --provider PROVIDER --prefix NAME --yes` | Destroy matching ledgered instances and verify removal. `--older-than MINUTES` narrows the selection. |

Choose a dedicated output directory. Cloudpack sets the directory specified by `--output-dir` to mode `0700` (owner access only), including when it already exists.

### Budget and hardware

The hard TTL is the smaller of the wall cap and the duration affordable at the hourly rate. The plan must fit `expected_minutes × rung.wall_time_factor × worst_case_wall_time_factor + setup_budget_minutes + sync_reserve_minutes`. Set `--worst-case-wall-time-factor` for slow jobs and `--setup-budget-minutes` for provisioning, connection, upload and setup. With a setup allocation, the execution allowance starts when setup finishes. A setup overrun stops the workload. The hard TTL and the sync reserve apply throughout. Defaults are 1 and 0 respectively.

Each budget plan records its `price_source`. Observed quotes and allocated RunPod prices carry their UTC observation date. Declared rates preserve the rung's `prices_as_of`. Undated rates and fallback prices have a null date.

Each GPU allocation records the requested hardware and the observed model, memory and driver. In ordinary mode an unavailable probe can record a provider label as `provider_unverified` and prints a warning. `--strict-gpu-attestation` requires a matching model and device count from a successful driver probe (simulated for fake) before upload. A failed probe, a mismatch or a CPU-only rung triggers immediate teardown in strict mode.

### Artifact recovery

`--sync-policy essential` selects telemetry, finals and the newest retained milestone for unfinished jobs. Final verification records the path-to-digest map in `sync_sha256`, the verified file count and any mismatches. Periodic copies of growing logs are provisional. A failed required transfer or checksum leaves the run in `sync_failed`. The default policy then tears down to bound spending.

Essential sync excludes replay by default. To resume at an exact step, have the job atomically publish an immutable tar file containing the checkpoint **and its matching replay state** under `{job_dir}/replay/step-N.tar`. Repeat `--sync-replay-at-step N` for each desired step or set `artifacts.replay_sync_milestones` in JSON. Cloudpack looks up one bundle per job and selected step, verifies its digest and fails final sync if a requested bundle is missing. Raw episode files stay out of the control response. Try `--sync-replay-at-step 2` with the smoke workload in a fresh directory.

The supervisor advertises ready bundles in its heartbeat. The controller requests an inventory when a new bundle appears. Final sync compares each requested remote digest with the local file and downloads missing or changed copies.

For a workload that writes a rolling `replay/` directory, `--sync-replay-on-wall-stop` (JSON `replay_sync_on_wall_stop`) bundles that directory after a wall-budget stop. Each job yields one verified `replay/wall-stop.tar` alongside the ordinary essential checkpoints. This recovers the last state the workload flushed. Exact step alignment depends on when the workload saves replay and checkpoints. Allow enough time and disk for this transfer in the sync reserve.

An explicit `sync --sync-replay-on-wall-stop` checks the supervisor and recorded execution outcome. It exits 2 with a reason if the pack has not finished a wall-budget stop.

## Providers

| Provider | Execution and transport | Credentials and billing |
| --- | --- | --- |
| RunPod (`runpod`) | RunPod REST, OpenSSH and rsync. An independent boot watchdog enforces the pod TTL. | RunPod API key and SSH key pair. Budgets use USD. |
| Google Colab CLI (`colab`) | The installed `colab` binary allocates sessions, tunnels SSH and transfers files. | Authenticated Colab CLI. Zero-USD plans still enforce a wall cap. Account usage reports compute units. |
| Fake (`fake`) | A local account under `OUTPUT/.cloudpack`, with the real supervisor and a synthetic GPU. Accepts the bundled `smoke-setup` and `smoke-job {job_dir}` commands. | No keys, network or GPU. `--output-dir` selects the same fake account for audit and reap. |

`src/cloudpack/` runs directly from source on Python 3.10+ using the standard library. The standalone CI job covers Python 3.10, 3.11 and 3.12. Installing the full MiniDreamer distribution requires Python 3.11 or later within its declared version range. Provider adapters own allocation and billing, transports own command and file I/O, and the standalone supervisor runs on the target.
