"""Offline planning and guarded compute lifecycle orchestration.

Signals deferred during teardown/audit intentionally return an interrupted
RunResult with exit 130 rather than re-raising after cleanup (exit 4 takes
precedence when teardown cannot be verified).
"""
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import hashlib
import json
import shlex
import signal
import tempfile
import threading
import time
from typing import Protocol

from .artifacts import Inventory, plan_sync, check_disk_fit, classify
from .attestation import attest
from .budget import check_local_disk_preflight
from .manifest import JsonManifestStore, RunLedger, atomic_write_json
from .providers.base import InstanceRequest, CapacityUnavailable, PriceCeilingExceeded
from .security import SecretRegistry, read_public_key, require_private_key
from .snapshot import create_source_archive, list_snapshot_files
from .spec import SyncPass
from .sync import ChecksumMismatch, download_artifacts, private_directory, verified_copy
from .telemetry import parse_telemetry_status, render_summary


def json_value(value):
    return json.loads(json.dumps(value, default=lambda v: sorted(v) if isinstance(v, frozenset) else str(v)))


class PackSupervisor(Protocol):
    def start(self, pack_file: str): ...
    def status(self): ...
    def stop(self, *, grace_seconds: float): ...
    def inventory(self, sync_pass=None, *, selection=None, checksum_classes=(), replay_steps=(), wall_stop=False,
                  ready_only=False, delivered=()) -> Inventory: ...
    def prune(self) -> int: ...
    def set_deadline(self, epoch_seconds: int): ...


class SupervisorClient:
    def __init__(self, transport, remote_supervisor, run_dir, *, security=None, redactor=None,
                 legacy_inventory=False):
        from .security import SecurityPolicy
        self.transport, self.path, self.run_dir = transport, remote_supervisor, run_dir
        self.security = security or SecurityPolicy()
        self.redactor = redactor or SecretRegistry()
        self.legacy_inventory = legacy_inventory

    def _call(self, command, *args, timeout_s=60, max_bytes=None, input_text=None):
        argv = ['python3', self.path, command]
        if command == 'inventory' and (self.legacy_inventory or input_text is not None):
            # Inspect an older pack with the current read protocol without
            # replacing the program that owns its running jobs.
            script = (Path(__file__).parent / 'remote/supervisor.py').read_text()
            argv = ['python3', '-I', '-c', script, command]
        if command != 'start':
            argv += ['--run-dir', self.run_dir]
        options = {} if input_text is None else {'input_text': input_text}
        result = self.transport.run([*argv, *args], timeout_s=timeout_s, **options)
        if result.returncode:
            stdout = (result.stdout or '')[:4096]
            message = (result.stderr or stdout)[:4096].strip()
            try:
                failure = json.loads(stdout)
            except ValueError:
                pass
            else:
                if isinstance(failure, dict) and isinstance(failure.get('error'), str):
                    message = failure['error']
            raise RuntimeError(self.redactor.redact_text(message))
        if len(result.stdout.encode()) > (self.security.max_status_bytes if max_bytes is None else max_bytes):
            raise ValueError('supervisor response exceeds size cap')
        data = json.loads(result.stdout)
        if not isinstance(data, dict):
            raise ValueError('supervisor response must be an object')
        return self.redactor.redact_object(data)

    def start(self, pack_file):
        return self._call('start', '--pack', pack_file)

    def status(self):
        return parse_telemetry_status(json.dumps(self._call('status')), redactor=self.redactor)

    def stop(self, *, grace_seconds):
        return parse_telemetry_status(json.dumps(self._call('stop', '--grace-seconds', str(grace_seconds),
            timeout_s=grace_seconds + 10)), redactor=self.redactor)

    def inventory(self, sync_pass=None, *, selection=None, checksum_classes=(), replay_steps=(), wall_stop=False,
                  ready_only=False, delivered=()):
        sync_pass = sync_pass or SyncPass(('*',))
        rule = asdict(sync_pass)
        if selection:
            rule.update(selection)
        if checksum_classes:
            rule['checksum_classes'] = sorted(checksum_classes)
        if replay_steps or wall_stop:
            rule.update(replay_steps=list(replay_steps), wall_stop=wall_stop, ready_only=ready_only, delivered=sorted(delivered))
        payload = json.dumps(rule)
        # SSH joins argv into one shell argument. Stream large selections so
        # exclusions can grow without crossing the OS argument-size limit.
        stream = len(shlex.quote(payload).encode()) > 32 * 1024
        data = self._call('inventory', '--pass-json', '-' if stream else payload,
                          input_text=payload if stream else None, max_bytes=self.security.max_inventory_bytes,
                          timeout_s=sync_pass.timeout_seconds)
        return Inventory.from_mapping(data, security=self.security)

    def prune(self):
        return self._call('prune')['pruned_files']

    def set_deadline(self, epoch_seconds):
        return self._call('set-deadline', '--epoch', str(int(epoch_seconds)))


@dataclass(frozen=True)
class RunResult:
    status: str
    exit_code: int
    manifest: dict


class SyncInterrupted(BaseException):
    """Escape an in-flight transfer on the second operator signal."""


class RunInterrupted(BaseException):
    """Leave blocking provisioning, SSH, or polling and enter cleanup."""


class GpuAttestationFailed(RuntimeError):
    """The selected rung could not be confirmed on the allocated instance."""


class RunController:
    def __init__(self, spec, provider, transport=None, *, ledger=None, redactor=None,
                 clock=time.time, sleep=time.sleep, poll_interval=30, ssh_unreachable_grace=600,
                 console=print):
        self.spec, self.provider, self.transport = spec, provider, transport
        self.redactor = redactor or getattr(provider, 'redactor', None) or SecretRegistry(policy=spec.security)
        self.redactor.register_env(spec.pack.common_env)
        self.redactor.register_env(spec.provider_options.get('env', {}))
        for job in spec.pack.jobs:
            self.redactor.register_env(job.env)
        staging = getattr(provider, 'staging_dir', None)
        self.ledger = ledger or RunLedger(staging / 'ledger.jsonl' if staging else None, redactor=self.redactor)
        self.ledger.redactor = self.redactor
        self.clock, self.sleep, self.poll_interval = clock, sleep, poll_interval
        self.ssh_unreachable_grace, self.console = ssh_unreachable_grace, console
        self._teardown_armed = False
        self.signals = []
        self.state = 'PLAN'
        self.instance = None
        self.supervisor = None
        self.status, self.code = 'failed', 3
        self.telemetry = None
        self.synced = set()
        self.verified_files = {}
        self.checksum_mismatches = set()
        self.delivered_replay = set()
        self.setup_started_at = None
        self.supervisor_started_at = None

    def log(self, text):
        self.console(self.redactor.redact_text(text))

    def _update_manifest(self, **fields):
        try:
            self.manifest.update(**fields)
        except Exception as error:
            if not self._teardown_armed:
                raise
            # The run owns an allocation or an outstanding provisioning intent.
            # Recording its state must never interrupt stop, sync or destruction.
            self.log('Manifest write failed: ' + str(error))

    def event(self, state, **detail):
        self.state = state
        try:
            self.manifest.event(state, **detail)
        except Exception as error:
            self.log('Manifest write failed: ' + str(error))

    def preflight(self, directory, *, offline=False):
        s = self.spec
        s.validate()
        if not offline:
            if hasattr(self.provider, 'preflight_check'):
                self.provider.preflight_check()
            self.public_key = '' if hasattr(self.provider, 'make_transport') else read_public_key(s.ssh_public_key, required=True)
            if self.transport is None and not hasattr(self.provider, 'make_transport'):
                require_private_key(s.ssh_private_key)
        archive = Path(directory) / 'snapshot.tar.gz'
        if hasattr(self.provider, 'create_snapshot'):
            self.provider.create_snapshot(archive)
        else:
            files = [f for f in list_snapshot_files(s.repo_root)
                     if not set(Path(f).parts) & s.security.snapshot_excluded_dirs]
            create_source_archive(s.repo_root, archive, file_paths=files)
        with archive.open('rb') as stream:
            hash_value = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                hash_value.update(block)
        digest = hash_value.hexdigest()
        disk_path = next(p for p in (s.local_output_dir, *s.local_output_dir.parents) if p.exists())
        disk = check_local_disk_preflight(disk_path,
            estimate_gb=s.artifacts.estimate_gb_per_job * len(s.pack.jobs),
            safety_factor=s.artifacts.estimate_safety_factor, local_min_free_gb=s.artifacts.local_min_free_gb)
        active = [] if offline else self.provider.list_instances(s.name_prefix)
        balance = s.budget.assumed_balance_usd if offline else self.provider.get_balance()
        ladder, plans = [], []
        for rung in s.fallback.expanded_rungs(minimum_volume_gb=s.pack.remote_disk_estimate_gb):
            # Planning at the ceiling bounds cost even when REST cannot quote a rate.
            price = None if offline else self.provider.quote(rung, s.fallback.security_tier)
            if price is not None:
                source, stamp = 'observed', datetime.now(timezone.utc).date().isoformat()
            elif rung.declared_hourly_usd is not None:
                price, source, stamp = rung.declared_hourly_usd, 'declared', rung.prices_as_of
            else:
                price = 0.0 if self.provider.name == 'colab' else s.fallback.max_hourly_usd
                source, stamp = 'fallback', None
            plan = s.budget.plan(hourly_usd=price, expected_minutes=s.pack.expected_minutes,
                wall_time_factor=rung.wall_time_factor, balance_usd=balance, max_hourly_usd=s.fallback.max_hourly_usd,
                allow_zero_hourly=self.provider.name in ('colab', 'fake'), prices_as_of=stamp, price_source=source)
            ladder.append(rung)
            plans.append(plan)
        runnable = [(r, p) for r, p in zip(ladder, plans) if not p.refusal]
        if (not disk or (active and not s.budget.allow_other_active_instances)
                or any(i.name == f'{s.name_prefix}-{s.run_name}' for i in active)):
            runnable = []
        report = json_value(dict(ladder=[asdict(r) for r in ladder], budget_plans=[asdict(p) for p in plans],
            disk_preflight=disk, pack=asdict(s.pack), snapshot_sha256=digest, active_count=len(active)))
        return archive, runnable, self.redactor.redact_object(report)

    def _signal(self, number, frame=None):
        self.signals.append(number)
        if self.state == 'SYNC' and len(self.signals) > 1:
            raise SyncInterrupted()
        if self.state == 'HOLD' or (len(self.signals) == 1 and self.state in ('PROVISION', 'CONNECT', 'UPLOAD', 'EXECUTE')):
            raise RunInterrupted()

    def _stop(self):
        try:
            self.telemetry = self.supervisor.stop(grace_seconds=self.spec.pack.stop_grace_seconds)
        except Exception as error:
            self.event('EXECUTE', stop_error=str(error))
            try:
                self.provider.get(self.instance.id)
            except Exception as error:
                self.event('EXECUTE', reconciliation_error=str(error))

    def _destroy(self, instance):
        verified = False
        for attempt in range(4):
            try:
                self.provider.destroy(instance.id)
            except Exception as error:
                self.event('TEARDOWN', destroy_error=str(error))
            try:
                remaining = self.provider.list_instances(self.spec.name_prefix)
                verified = all(i.id != instance.id for i in remaining)
                if verified:
                    break
            except Exception as error:
                self.event('TEARDOWN', verification_error=str(error))
            self.sleep(min(2 ** attempt, 8))
        try:
            self.ledger.terminated(self.spec.run_name, instance.id, verified=verified)
        except OSError as error:
            self.log('Ledger termination write failed: ' + str(error))
            verified = False
        self._update_manifest(teardown_verified=verified)
        if not verified:
            self.status, self.code = 'teardown_failed', 4
            self.log(f'UNVERIFIED TEARDOWN: {instance.id}; cloudpack reap --provider {self.spec.provider} --prefix {self.spec.name_prefix} --yes')
        return verified

    def _teardown(self):
        s = self.spec
        if self.instance is None:
            try:
                matches = [i for i in self.provider.list_instances(s.name_prefix)
                           if i.name == f'{s.name_prefix}-{s.run_name}']
                if len(matches) == 1:
                    self.instance = matches[0]
                    self.ledger.created(s.run_name, self.instance.id, self.instance.hourly_usd)
                elif matches:
                    self.status, self.code = 'teardown_failed', 4
                    self.log('UNVERIFIED TEARDOWN: ' + ', '.join(i.id for i in matches) + '; cloudpack reap --provider '
                             + s.provider + ' --prefix ' + s.name_prefix + ' --include-unledgered --yes')
            except Exception as error:
                self.event('TEARDOWN', reconciliation_error=str(error))
                self.status, self.code = 'teardown_failed', 4
        if self.instance:
            self._destroy(self.instance)

    def _provision(self, runnable):
        s = self.spec
        deadline = self.clock() + s.fallback.retry_budget_minutes * 60
        first_walk = True
        while True:
            if not first_walk and self.clock() >= deadline:
                raise RuntimeError('resource ladder retry budget exhausted')
            first_walk = False
            for rung, plan in runnable:
                if self.signals:
                    self.status, self.code = 'interrupted', 130
                    return None
                self.event('PROVISION', rung=asdict(rung))
                started = self.clock()
                try:
                    instance = self.provider.create(InstanceRequest(f'{s.name_prefix}-{s.run_name}', rung,
                        s.fallback.security_tier, s.image, s.provider_options.get('env', {}),
                        self.public_key, max(1, int(plan.ttl_minutes * 60))))
                except (CapacityUnavailable, PriceCeilingExceeded) as error:
                    self.event('PROVISION', skipped=str(error))
                    continue
                if not instance.id:
                    matches = [i for i in self.provider.list_instances(s.name_prefix)
                               if i.name == f'{s.name_prefix}-{s.run_name}']
                    if len(matches) == 1:
                        self.instance = matches[0]
                        self.ledger.created(s.run_name, self.instance.id, self.instance.hourly_usd)
                    raise RuntimeError('create returned no instance id')
                self.instance = instance
                self.setup_started_at = started
                self.ledger.created(s.run_name, instance.id, instance.hourly_usd)
                self.manifest.update(instance=asdict(instance))
                # Colab echoes the request's declared USD rate on create.
                actual_plan = plan if instance.hourly_usd is None or self.provider.name == 'colab' else s.budget.plan(
                    hourly_usd=instance.hourly_usd, expected_minutes=s.pack.expected_minutes,
                    wall_time_factor=rung.wall_time_factor, balance_usd=plan.balance_usd,
                    max_hourly_usd=s.fallback.max_hourly_usd, allow_zero_hourly=self.provider.name in ('colab', 'fake'),
                    prices_as_of=datetime.now(timezone.utc).date().isoformat(), price_source='observed')
                self.manifest.update(budget_plan=asdict(actual_plan), prices_as_of=actual_plan.prices_as_of)
                if actual_plan.refusal:
                    if not self._destroy(instance):
                        return None
                    self.instance = None
                    continue
                # With a setup allocation, provisioning also consumes that allocation.
                origin = started if s.budget.setup_budget_minutes else self.clock()
                self.ttl_at = origin + min(plan.ttl_minutes, actual_plan.ttl_minutes) * 60
                self.stop_at = self.ttl_at - s.budget.sync_reserve_minutes * 60
                self.execution_budget = min(plan.job_stop_minutes, actual_plan.job_stop_minutes) * 60
                return rung
            if s.fallback.on_exhausted != 'retry' or self.clock() >= deadline:
                raise RuntimeError('resource ladder exhausted')
            self.sleep(min(s.fallback.retry_interval_seconds, max(0, deadline - self.clock())))

    def _upload(self, archive, directory, rung):
        s, t = self.spec, self.transport
        root = s.layout.run_dir
        result = t.run(['mkdir', '-p', root], timeout_s=30)
        if result.returncode:
            raise RuntimeError(result.stderr)
        pack = json_value(asdict(s.pack))
        for job in pack['jobs']:
            job['job_dir'] = root if s.layout.flatten_single_job and len(pack['jobs']) == 1 else str(PurePosixPath(root) / s.layout.jobs_subdir / job['name'])
        pack.update(run_dir=root, snapshot_path=root + '/snapshot.tar.gz', artifacts=json_value(asdict(s.artifacts)),
                    deadline_epoch=self.stop_at, poll_interval_seconds=min(5, self.poll_interval))
        if s.budget.setup_budget_minutes:
            pack.update(setup_deadline_epoch=self.setup_started_at + s.budget.setup_budget_minutes * 60,
                        execution_budget_seconds=self.execution_budget)
        if rung.max_parallel:
            pack['max_parallel'] = rung.max_parallel
        pack_path = Path(directory) / 'pack.json'
        atomic_write_json(pack_path, pack)
        for local, remote in ((archive, 'snapshot.tar.gz'), (Path(__file__).parent / 'remote/supervisor.py', 'supervisor.py'), (pack_path, 'pack.json')):
            t.upload(local, root + '/' + remote, timeout_s=120)
            result = t.run(['chmod', '600', root + '/' + remote], timeout_s=30)
            if result.returncode:
                raise RuntimeError(result.stderr)
        self.supervisor = SupervisorClient(t, root + '/supervisor.py', root, security=s.security, redactor=self.redactor)
        self.manifest.update(inventory_protocol=2)
        self.supervisor_started_at = self.clock()
        self.supervisor.start(root + '/pack.json')
        self.supervisor.set_deadline(self.ttl_at)

    def _execute(self):
        unavailable = None
        last_sync = self.clock()
        while True:
            if self.signals or self.clock() >= self.stop_at:
                if not self.signals:
                    self._update_manifest(execution_status='budget_stopped')
                self._stop()
                self.status, self.code = ('interrupted', 130) if self.signals else ('budget_stopped', 1)
                return
            try:
                status = self.supervisor.status()
                self.telemetry = status
                unavailable = None
            except Exception as error:
                unavailable = self.clock() if unavailable is None else unavailable
                self.event('EXECUTE', poll_error=str(error))
                if self.clock() - unavailable >= self.ssh_unreachable_grace:
                    try:
                        self.provider.get(self.instance.id)
                    except Exception as error:
                        self.event('EXECUTE', reconciliation_error=str(error))
                    self.status, self.code = 'lost', 3
                    return
                self.sleep(min(30, max(0.01, self.poll_interval)))
                continue
            self.log(render_summary(status))
            self.event('EXECUTE', telemetry=asdict(status))
            if status.phase in ('finished', 'setup_failed'):
                codes = [j.exit_code for j in status.jobs]
                self.status, self.code = ('succeeded', 0) if all(c == 0 for c in codes) else ('partial' if 0 in codes else 'failed', 1)
                if status.phase == 'setup_failed':
                    self.status, self.code = 'setup_failed', 3
                elif status.stop_reason == 'deadline':
                    self.status, self.code = 'budget_stopped', 1
                elif status.stop_reason == 'setup_budget_exceeded':
                    self.status, self.code = 'setup_budget_exceeded', 1
                try:
                    self.supervisor.set_deadline(self.clock() + self.spec.budget.sync_reserve_minutes * 60)
                except Exception as error:
                    self.event('EXECUTE', deadline_error=str(error))
                return
            policy = self.spec.artifacts
            if policy.replay_sync_milestones and status.phase == 'running' and set(status.ready_replay) - self.delivered_replay:
                self._sync(policy, during_run=True, replay_only=True)
            if policy.during_run_every_minutes and self.clock() - last_sync >= policy.during_run_every_minutes * 60:
                self._sync(replace(policy, passes=(SyncPass(policy.during_run_classes, required=False),)), during_run=True)
                last_sync = self.clock()
            self.sleep(self.poll_interval)

    def _record_timing(self):
        if self.setup_started_at is None:
            return
        setup = self.clock() - self.setup_started_at
        if self.telemetry and self.telemetry.setup_seconds is not None and self.supervisor_started_at is not None:
            setup = self.supervisor_started_at - self.setup_started_at + self.telemetry.setup_seconds
        self._update_manifest(setup_seconds=max(0, setup),
                             execute_seconds=self.telemetry.execute_seconds if self.telemetry else 0.0)

    def _sync(self, policy=None, *, during_run=False, telemetry_fallback=False, replay_only=False,
              allow_pending_replay=False):
        policy = policy or self.spec.artifacts
        state = 'EXECUTE' if during_run else 'SYNC'
        previous_result = self.status, self.code
        try:
            try:
                if not during_run and not telemetry_fallback:
                    self.verified_files.clear()
                    self.checksum_mismatches.clear()
                    self._update_manifest(sync_checksum_verified=False, sync_verified_file_count=0,
                                         sync_status='syncing', sync_error=None, sync_pending_replay={},
                                         sync_sha256={}, sync_checksum_mismatches=[])
                self.event(state, during_run=during_run)
                self._sync_passes(policy, during_run=during_run, telemetry_fallback=telemetry_fallback,
                                  replay_only=replay_only, allow_pending_replay=allow_pending_replay)
                if not during_run and not telemetry_fallback:
                    status = 'provisional' if self._live_sync() else 'succeeded'
                    if self.code == 130:
                        status = 'interrupted'
                    self._update_manifest(sync_status=status, sync_checksum_verified=status == 'succeeded'
                                         and bool(self.verified_files) and not self.checksum_mismatches)
            except Exception as error:
                self.event(state, error=str(error))
                if during_run:
                    return
                self.status, self.code = 'sync_failed', 3
                if not telemetry_fallback:
                    self._update_manifest(sync_status=self.status, sync_error=str(error))
                if not telemetry_fallback and any(c.name == 'telemetry' for c in policy.classes):
                    self._sync(replace(policy, passes=(SyncPass(('telemetry',), required=False),),
                                       on_required_sync_failure='teardown'), telemetry_fallback=True)
                if policy.on_required_sync_failure == 'hold' and not self.signals:
                    self.sleep(max(0, min(policy.hold_minutes * 60, self.ttl_at - self.clock())))
        except SyncInterrupted:
            self.status, self.code = 'interrupted', 130
            self._update_manifest(sync_status='interrupted', sync_checksum_verified=False)
        finally:
            if during_run:
                self.state = 'EXECUTE'
                self.status, self.code = previous_result

    def _replay_transfer(self, policy, *, ready_only=False, during_run=False):
        wall_stop = policy.replay_sync_on_wall_stop and self.status == 'budget_stopped'
        snapshots = self.supervisor.inventory(replay_steps=policy.replay_sync_milestones, wall_stop=wall_stop,
                                              ready_only=ready_only, delivered=self.delivered_replay if during_run else ())
        paths = [f'replay/step-{step}.tar' for step in policy.replay_sync_milestones]
        if wall_stop:
            paths.append('replay/wall-stop.tar')
        expected = {(job.name, path) for job in self.spec.pack.jobs for path in paths}
        observed = {(e.job, e.relpath) for e in snapshots.entries}
        if not observed <= expected or (not ready_only and observed != expected):
            raise ValueError('incomplete or unexpected replay snapshot inventory')
        if ready_only and not during_run:
            missing = {}
            for job in self.spec.pack.jobs:
                steps = [step for step in policy.replay_sync_milestones
                         if (job.name, f'replay/step-{step}.tar') not in observed]
                if steps:
                    missing[job.name] = steps
            self._update_manifest(sync_pending_replay=missing)
        pending = []
        for entry in snapshots.entries:
            if verified_copy(self.spec.local_output_dir, entry):
                self.verified_files[entry.path] = entry.sha256
                self.delivered_replay.add(entry.path)
                if not ready_only:
                    self.synced.add(entry.path)
            else:
                pending.append(entry)
        self._update_manifest(sync_sha256=self.verified_files, sync_verified_file_count=len(self.verified_files))
        return SyncPass(('replay',)), pending, {e.path for e in pending}

    def _planned_transfers(self, policy, *, during_run, telemetry_fallback, replay_only, allow_pending_replay):
        if replay_only:
            yield self._replay_transfer(policy, ready_only=True, during_run=True)
            return
        classes = {cls for p in policy.passes for cls in p.classes}
        inventory_pass = SyncPass(('*',) if '*' in classes else tuple(sorted(classes)))
        essential = {c.name for c in policy.classes if c.name in ('telemetry', 'final', 'milestones')}
        essential.update(cls for p in policy.passes if p.required for cls in p.classes if cls not in ('*', 'replay'))
        if '*' not in classes:
            essential.intersection_update(classes)
        if during_run or self._live_sync():
            essential.clear()  # Growing logs are provisional until the final, quiescent pass.
        exit_codes = {j.name: j.exit_code for j in self.telemetry.jobs} if self.telemetry else {}
        wall_stop = policy.replay_sync_on_wall_stop and self.status == 'budget_stopped'
        replay_paths = {f'replay/step-{step}.tar' for step in policy.replay_sync_milestones}
        if wall_stop:
            replay_paths.add('replay/wall-stop.tar')
        selection = dict(passes=[asdict(p) for p in policy.passes], exit_codes=exit_codes,
                         required_only=bool(self.signals),
                         exclude_relpaths=sorted(replay_paths),
                         exclude_paths=sorted(self.synced) if telemetry_fallback else [])
        inventory = self.supervisor.inventory(sync_pass=inventory_pass, checksum_classes=essential,
                                              selection=selection if essential else None)
        plan = plan_sync(inventory, policy, exit_codes=exit_codes, security=self.spec.security)
        for sync_pass, entries in zip(policy.passes, plan.passes):
            entries = tuple(e for e in entries if e.relpath not in replay_paths)
            checksummed = {e.path for e in entries
                           if classify(e.relpath or e.path.removeprefix(e.job + '/'), policy.classes) in essential}
            yield sync_pass, entries, checksummed
        if (policy.replay_sync_milestones or wall_stop) and not during_run and not telemetry_fallback:
            yield self._replay_transfer(policy, ready_only=allow_pending_replay)

    def _live_sync(self):
        return self.telemetry is not None and self.telemetry.phase not in ('finished', 'setup_failed')

    def _sync_passes(self, policy, *, during_run, telemetry_fallback, replay_only, allow_pending_replay):
        s = self.spec
        state = 'EXECUTE' if during_run else 'SYNC'
        if any(p.is_symlink() for p in (s.local_output_dir, *s.local_output_dir.parents)) or any(p.is_symlink() for p in s.local_output_dir.rglob('*')):
            raise ValueError('symlink in local output')
        private_directory(s.local_output_dir, s.local_output_dir)
        transfers = self._planned_transfers(policy, during_run=during_run,
                                            telemetry_fallback=telemetry_fallback, replay_only=replay_only,
                                            allow_pending_replay=allow_pending_replay)
        for sync_pass, entries, checksummed in transfers:
            if telemetry_fallback:
                entries = tuple(e for e in entries if e.path not in self.synced)
            if len(self.signals) > 1:
                self.status, self.code = 'interrupted', 130
                break
            if self.signals and not sync_pass.required:
                continue
            if not entries:
                continue
            try:
                if not check_disk_fit(s.local_output_dir, entries, local_min_free_bytes=int(policy.local_min_free_gb * 1e9)):
                    raise OSError('insufficient local disk')
                download_artifacts(self.transport, s.layout.run_dir, s.local_output_dir, entries,
                    checksummed=checksummed, during_run=during_run or self._live_sync(), compress=sync_pass.compress,
                    timeout_s=min(30, sync_pass.timeout_seconds) if self.signals else sync_pass.timeout_seconds,
                    attempts=2)
                if not during_run:
                    self.synced.update(e.path for e in entries)
                if replay_only:
                    self.delivered_replay.update(checksummed)
                if not during_run or replay_only:
                    self.verified_files.update({e.path: e.sha256 for e in entries if e.path in checksummed})
                    self._update_manifest(sync_sha256=self.verified_files, sync_verified_file_count=len(self.verified_files))
                self.event(state, files=[e.path for e in entries], during_run=during_run)
            except Exception as error:
                if isinstance(error, ChecksumMismatch):
                    self.checksum_mismatches.update(error.paths)
                    self._update_manifest(sync_checksum_verified=False, sync_checksum_mismatches=sorted(self.checksum_mismatches))
                self.event(state, error=str(error), required=sync_pass.required)
                if sync_pass.required or isinstance(error, ChecksumMismatch):
                    raise

    def run(self):
        s = self.spec
        # Refuse local symlink targets before even creating the private manifest.
        if (any(p.is_symlink() for p in (s.local_output_dir, *s.local_output_dir.parents))
                or (s.local_output_dir / 'remote_runpod_job.json').is_symlink()):
            return RunResult('refused', 2, {'status': 'refused', 'error': 'symlink output directory'})
        try:
            private_directory(s.local_output_dir, s.local_output_dir)
        except ValueError as error:
            return RunResult('refused', 2, {'status': 'refused', 'error': str(error)})
        try:
            if hasattr(self.provider, 'prepare_account'):
                self.provider.prepare_account()
            self.manifest = JsonManifestStore(s.local_output_dir / 'remote_runpod_job.json', redactor=self.redactor,
                                              fresh=getattr(self.provider, 'staging_dir', None) is not None)
        except FileExistsError:
            return RunResult('refused', 2, {'status': 'refused', 'error': 'choose a fresh fake run output directory'})
        previous = {}
        try:
            with tempfile.TemporaryDirectory(prefix='cloudpack-', dir=getattr(self.provider, 'staging_dir', None)) as directory:
                self.event('PLAN')
                self.manifest.update(spec=json_value(asdict(s)), setup_seconds=0.0, execute_seconds=0.0, execution_status=None,
                                     sync_checksum_verified=False, sync_verified_file_count=0, sync_checksum_mismatches=[], sync_sha256={})
                self.manifest.update(identity_file=str(s.ssh_private_key))
                try:
                    archive, runnable, report = self.preflight(directory)
                    self.event('PREFLIGHT', **report)
                except Exception as error:
                    self.event('PREFLIGHT', error=str(error))
                    runnable = []
                if not runnable:
                    self.status, self.code = 'refused', 2
                else:
                    if threading.current_thread() is threading.main_thread():
                        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                            previous[number] = signal.signal(number, self._signal)
                    self._teardown_armed = True
                    self.ledger.intent(s.run_name, s.provider, f'{s.name_prefix}-{s.run_name}', max(p.ttl_minutes for _, p in runnable))
                    rung = self._provision(runnable)
                    if rung is not None:
                        self.event('CONNECT')
                        if self.transport is None and hasattr(self.provider, 'make_transport'):
                            self.transport = self.provider.make_transport(self.instance, s, directory)
                        elif not hasattr(self.provider, 'make_transport'):
                            endpoint = self.provider.wait_endpoint(self.instance.id, user=s.ssh_user, timeout_s=600, poll_s=5)
                            if self.transport is None:
                                if self.provider.name == 'fake':
                                    raise ValueError('in-memory fake provider requires an injected local transport')
                                from .transport.ssh import OpenSshTransport
                                self.transport = OpenSshTransport(endpoint, s.ssh_private_key, run_dir=directory, host_key_mode=s.security.host_key_mode)
                        self.transport.wait_ready(timeout_s=600, poll_s=5)
                        observation = attest(self.provider, self.transport, self.instance.id, rung, strict=s.strict_gpu_attestation)
                        self.manifest.update(gpu_attestation=observation)
                        if s.strict_gpu_attestation and not observation['matched']:
                            raise GpuAttestationFailed(f'GPU attestation failed for {rung.gpu_type} ({observation["source"]})')
                        if not observation['matched'] and observation['source'] != 'not_applicable':
                            self.log(f'GPU attestation warning: requested {rung.gpu_count} × {rung.gpu_type}, '
                                     f'observed {observation["observed_gpus"]} ({observation["source"]})')
                        self.event('UPLOAD')
                        self._upload(archive, directory, rung)
                        self._execute()
                        self._update_manifest(execution_status=self.status)
                        if self.status != 'lost':
                            self._sync()
        except GpuAttestationFailed as error:
            self.event('CONNECT', error=str(error))
            self.status, self.code = 'gpu_attestation_failed', 3
        except SyncInterrupted:
            self.status, self.code = 'interrupted', 130
        except RunInterrupted:
            self.status, self.code = 'interrupted', 130
            if self.supervisor is not None:
                try:
                    self._stop()
                    self._sync()
                except SyncInterrupted:
                    self.status, self.code = 'interrupted', 130
                except Exception as error:
                    self.event(self.state, interrupt_cleanup_error=str(error))
        except Exception as error:
            self.event(self.state, error=str(error))
            if self.code != 4:
                self.status, self.code = ('interrupted', 130) if self.signals else ('failed', 3)
        finally:
            try:
                if self._teardown_armed:
                    try:
                        self._record_timing()
                        if self.instance and s.keep_instance_minutes > 0 and self.code != 4 and not self.signals and self.status != 'gpu_attestation_failed':
                            try:
                                seconds = max(0, min(s.keep_instance_minutes * 60, getattr(self, 'ttl_at', self.clock()) - self.clock()))
                                self.event('HOLD', hold_seconds=seconds)
                                if not self.signals:
                                    self.sleep(seconds)
                            except RunInterrupted:
                                self.status, self.code = 'interrupted', 130
                        self.event('TEARDOWN')
                    finally:
                        self._teardown()
                    self.event('AUDIT')
                    try:
                        active = self.provider.list_instances(s.name_prefix)
                        self._update_manifest(audit={'active_count': len(active), 'ids': [i.id for i in active]})
                        if self.instance and any(i.id == self.instance.id for i in active):
                            self.ledger.terminated(s.run_name, self.instance.id, verified=False)
                            self.status, self.code = 'teardown_failed', 4
                            self.log(f'UNVERIFIED TEARDOWN: {self.instance.id}; cloudpack reap --provider {s.provider} --prefix {s.name_prefix} --yes')
                        if not self.instance and not any(i.name == f'{s.name_prefix}-{s.run_name}' for i in active):
                            self.ledger.terminated(s.run_name, None, verified=True)
                    except Exception as error:
                        self.event('AUDIT', error=str(error))
                        self.status, self.code = 'teardown_failed', 4
                    if self.signals and self.code != 4:
                        self.status, self.code = 'interrupted', 130
                try:
                    self._update_manifest(status=self.status, exit_code=self.code, signals=self.signals)
                except Exception as error:
                    self.log('Manifest write failed: ' + str(error))
            finally:
                self._teardown_armed = False
                for number, handler in previous.items():
                    signal.signal(number, handler)
        return RunResult(self.status, self.code, self.manifest.snapshot())
