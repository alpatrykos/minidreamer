from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping
from .security import SecurityPolicy
from .validation import Validated

JOB_DIR_TOKEN = "{job_dir}"        # replaced by the supervisor with the job's absolute output dir


@dataclass(frozen=True)
class JobSpec(Validated):
    name: str                                   # SecurityPolicy.validate_job_name
    argv: tuple[str, ...]                       # exec'd without a shell; may contain JOB_DIR_TOKEN
    env: Mapping[str, str] = field(default_factory=dict)
    labels: Mapping[str, str | int] = field(default_factory=dict)   # opaque (config path, seed); manifest only
    timeout_minutes: float | None = None        # per-job limit, enforced remotely


@dataclass(frozen=True)
class PackSpec(Validated):
    jobs: tuple[JobSpec, ...]                   # 1..SecurityPolicy.max_jobs (8 today, runpod.py:789)
    setup: tuple[tuple[str, ...], ...] = ()     # argv lists, run once in order before any job
    max_parallel: int | None = None             # None = all at once; smaller = queue on the same pod
    threads_per_job: int | None = None          # None = clamp(nproc // parallel, 1, 4) (runpod.py:871-872)
    thread_env_vars: tuple[str, ...] = ()       # adapter supplies OMP_NUM_THREADS, ...
    common_env: Mapping[str, str] = field(default_factory=dict)     # e.g. PYTHONUNBUFFERED=1
    job_log_name: str = "train.log"
    stop_grace_seconds: float = 30.0            # SIGTERM -> wait -> SIGKILL, per process group
    fail_fast: bool = False                     # False: one failure does not stop the others
    expected_minutes: float | None = None       # used by BudgetPolicy.plan
    remote_disk_estimate_gb: float = 0.0        # rungs with a smaller volume are skipped


@dataclass(frozen=True)
class ResourceRung(Validated):
    gpu_type: str
    gpu_count: int = 1
    container_disk_gb: int = 30
    volume_gb: int = 40
    declared_hourly_usd: float | None = None    # used when the provider cannot quote or report a rate
    wall_time_factor: float = 1.0               # slower GPU: scales expected_minutes, never the hard limits
    max_parallel: int | None = None             # per-rung packing cap (e.g. 24 GB cards)
    extra: Mapping[str, Any] = field(default_factory=dict)   # provider passthrough (min_vcpu_per_gpu, ...)
    prices_as_of: str | None = None             # UTC date of an operator-declared rate


@dataclass(frozen=True)
class FallbackPolicy(Validated):
    security_tier: str                          # e.g. "SECURE". One value for the whole ladder, on purpose.
    max_hourly_usd: float                       # hard ceiling for every rung
    ladder: tuple[ResourceRung, ...]            # tried in order
    on_exhausted: Literal["abort", "retry"] = "abort"
    retry_interval_seconds: int = 120
    retry_budget_minutes: float = 0.0           # total time allowed to re-walk the ladder
    allow_cross_gpu_fallback: bool = False

    def expanded_rungs(self, *, minimum_volume_gb=0):
        self.validate()
        primary = self.ladder[0].gpu_type
        return tuple(r for r in self.ladder if r.volume_gb >= minimum_volume_gb
                     and (self.allow_cross_gpu_fallback or r.gpu_type == primary))

    def effective_ladder(self):
        return self.expanded_rungs()

    @classmethod
    def from_legacy(cls, *, gpu_type=None, gpu_type_ids=None, security_tier, max_hourly_usd,
                    allow_cross_gpu_fallback=False, **rung_options):
        names = [gpu_type] if gpu_type else list(gpu_type_ids or ())
        result = cls(security_tier, max_hourly_usd,
                     tuple(ResourceRung(name, **rung_options) for name in names),
                     allow_cross_gpu_fallback=allow_cross_gpu_fallback)
        result.validate()
        return result



@dataclass(frozen=True)
class BudgetPolicy(Validated):
    max_wall_minutes: float                     # required; there is no unlimited run
    max_run_usd: float                          # required
    min_balance_reserve_usd: float = 0.50
    sync_reserve_minutes: float = 15.0          # jobs are stopped this long before the hard TTL
    on_unknown_balance: Literal["abort", "warn"] = "abort"
    assumed_balance_usd: float | None = None    # operator-supplied when the provider cannot report it
    allow_other_active_instances: bool = False  # other pods drain the same balance
    worst_case_wall_time_factor: float = 1.0
    setup_budget_minutes: float = 0.0

    def plan(self, *, hourly_usd: float, expected_minutes: float | None,
             wall_time_factor: float = 1.0, balance_usd: float | None = None,
             max_hourly_usd: float | None = None, allow_zero_hourly: bool = False,
             prices_as_of: str | None = None, price_source: str = "declared") -> "BudgetPlan":
        from .budget import plan
        return plan(self, hourly_usd=hourly_usd, expected_minutes=expected_minutes,
                    wall_time_factor=wall_time_factor, balance_usd=balance_usd,
                    max_hourly_usd=max_hourly_usd, allow_zero_hourly=allow_zero_hourly,
                    prices_as_of=prices_as_of, price_source=price_source)


@dataclass(frozen=True)
class BudgetPlan(Validated):
    hourly_usd: float
    ttl_minutes: float                 # min(max_wall_minutes, max_run_usd / hourly_usd * 60)
    job_stop_minutes: float            # execution allowance after setup and sync reserves
    worst_case_usd: float              # hourly_usd * ttl_minutes / 60
    expected_usd: float | None
    balance_usd: float | None
    refusal: str | None                # None = go; otherwise the reason this rung cannot be used
    prices_as_of: str | None = None
    price_source: Literal["declared", "observed", "fallback"] = "declared"


@dataclass(frozen=True)
class ArtifactClass(Validated):
    name: str                          # e.g. "telemetry", "final", "milestones", "replay"
    patterns: tuple[str, ...]          # fnmatchcase against the POSIX path relative to the job dir


@dataclass(frozen=True)
class SyncPass(Validated):
    classes: tuple[str, ...]           # "*" = every file not claimed by an earlier pass
    only_unfinished_jobs: bool = False # jobs whose exit code is not 0
    keep_newest: int | None = None     # per job and class, by mtime
    required: bool = True              # a failed required pass makes the run `sync_failed`
    compress: bool = False             # True only for text classes
    timeout_seconds: float = 900.0


@dataclass(frozen=True)
class RetentionRule(Validated):
    artifact_class: str
    keep_newest: int                   # the supervisor prunes older files on the pod


@dataclass(frozen=True)
class ArtifactSyncPolicy(Validated):
    name: str                                         # "minimal" | "essential" | "full" | custom
    classes: tuple[ArtifactClass, ...]
    passes: tuple[SyncPass, ...]                      # executed in order: most valuable bytes first
    remote_retention: tuple[RetentionRule, ...] = ()
    during_run_classes: tuple[str, ...] = ()          # pulled periodically while jobs run
    during_run_every_minutes: float = 0.0             # 0 disables
    estimate_gb_per_job: float = 0.5                  # for the pre-launch disk check
    estimate_safety_factor: float = 1.25
    local_min_free_gb: float = 5.0                    # must remain free after the download
    remote_min_free_gb: float = 5.0
    on_required_sync_failure: Literal["teardown", "hold"] = "teardown"
    hold_minutes: float = 10.0                        # bounded by the TTL in any case
    replay_sync_milestones: tuple[int, ...] = ()
    replay_sync_on_wall_stop: bool = False


@dataclass(frozen=True)
class RemoteLayout(Validated):
    mount_path: str                    # "/workspace"
    run_dir: str                       # f"{mount}/{prefix}-runs/{run_name}"; fresh per run, never reused
    jobs_subdir: str = ""              # "" = legacy flat layout <run>/<job>/ ; "jobs" = <run>/jobs/<job>/
    flatten_single_job: bool = False   # legacy: a single job writes straight into <run>/


@dataclass(frozen=True)
class RunSpec(Validated):
    run_name: str
    name_prefix: str
    provider: str                      # "runpod"
    provider_options: Mapping[str, Any]
    image: str
    fallback: FallbackPolicy
    budget: BudgetPolicy
    pack: PackSpec
    artifacts: ArtifactSyncPolicy
    security: "SecurityPolicy"
    layout: RemoteLayout
    repo_root: Path                    # explicit; no Path.cwd()
    local_output_dir: Path
    ssh_user: str = "root"
    ssh_private_key: Path = Path("~/.ssh/id_ed25519")
    ssh_public_key: Path = Path("~/.ssh/id_ed25519.pub")
    keep_instance_minutes: float = 0.0 # replaces unbounded --keep-pod; still under the TTL
    strict_gpu_attestation: bool = False
