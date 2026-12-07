"""Offline planning and guarded compute lifecycle orchestration.

Signals deferred during teardown/audit intentionally return an interrupted
RunResult with exit 130 rather than re-raising after cleanup (exit 4 takes
precedence when teardown cannot be verified).
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
import hashlib
import json
import signal
import tempfile
import threading
import time
from typing import Protocol

from .artifacts import Inventory, plan_sync, check_disk_fit
from .budget import check_local_disk_preflight
from .manifest import JsonManifestStore, RunLedger, atomic_write_json
from .providers.base import InstanceRequest, CapacityUnavailable, PriceCeilingExceeded
from .security import SecretRegistry, read_public_key, require_private_key
from .snapshot import create_source_archive, list_snapshot_files
from .spec import SyncPass
from .telemetry import parse_telemetry_status, render_summary


def json_value(value):
    return json.loads(json.dumps(value, default=lambda v: sorted(v) if isinstance(v, frozenset) else str(v)))


class PackSupervisor(Protocol):
    def start(self, pack_file: str): ...
    def status(self): ...
    def stop(self, *, grace_seconds: float): ...
    def inventory(self, sync_pass=None) -> Inventory: ...
    def prune(self) -> int: ...
    def set_deadline(self, epoch_seconds: int): ...


class SupervisorClient:
    def __init__(self, transport, remote_supervisor, run_dir, *, security=None, redactor=None):
        from .security import SecurityPolicy
        self.transport, self.path, self.run_dir = transport, remote_supervisor, run_dir
        self.security = security or SecurityPolicy()
        self.redactor = redactor or SecretRegistry()

    def _call(self, command, *args, timeout_s=60, max_bytes=None):
        argv = ['python3', self.path, command]
        if command != 'start':
            argv += ['--run-dir', self.run_dir]
        result = self.transport.run([*argv, *args], timeout_s=timeout_s)
        if result.returncode:
            raise RuntimeError(self.redactor.redact_text((result.stderr or result.stdout)[:4096]))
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

    def inventory(self, sync_pass=None):
        data = self._call('inventory', '--pass-json', json.dumps(asdict(sync_pass or SyncPass(('*',)))),
                          max_bytes=self.security.max_inventory_bytes)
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
        self.ledger = ledger or RunLedger(redactor=self.redactor)
        self.ledger.redactor = self.redactor
        self.clock, self.sleep, self.poll_interval = clock, sleep, poll_interval
        self.ssh_unreachable_grace, self.console = ssh_unreachable_grace, console
        self.signals = []
        self.state = 'PLAN'
        self.instance = None
        self.supervisor = None
        self.status, self.code = 'failed', 3
        self.telemetry = None
        self.synced = set()

    def log(self, text):
        self.console(self.redactor.redact_text(text))

    def event(self, state, **detail):
        self.state = state
        try:
            self.manifest.event(state, **detail)
        except OSError as error:
            self.log('Manifest write failed: ' + str(error))

    def preflight(self, directory, *, offline=False):
        s = self.spec
        s.validate()
        if not offline:
            if hasattr(self.provider, 'preflight_check'):
                self.provider.preflight_check()
            self.public_key = '' if self.provider.name == 'colab' else read_public_key(s.ssh_public_key, required=True)
            if self.transport is None and not hasattr(self.provider, 'make_transport'):
                require_private_key(s.ssh_private_key)
        archive = Path(directory) / 'snapshot.tar.gz'
        files = [f for f in list_snapshot_files(s.repo_root)
                 if not set(Path(f).parts) & s.security.snapshot_excluded_dirs]
        create_source_archive(s.repo_root, archive, file_paths=files)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        s.local_output_dir.mkdir(parents=True, exist_ok=True)
        disk = check_local_disk_preflight(s.local_output_dir,
            estimate_gb=s.artifacts.estimate_gb_per_job * len(s.pack.jobs),
            safety_factor=s.artifacts.estimate_safety_factor, local_min_free_gb=s.artifacts.local_min_free_gb)
        active = [] if offline else self.provider.list_instances(s.name_prefix)
        balance = s.budget.assumed_balance_usd if offline else self.provider.get_balance()
        ladder, plans = [], []
        for rung in s.fallback.expanded_rungs(minimum_volume_gb=s.pack.remote_disk_estimate_gb):
            # Planning at the ceiling bounds cost even when REST cannot quote a rate.
            price = None if offline else self.provider.quote(rung, s.fallback.security_tier)
            if price is None:
                price = rung.declared_hourly_usd if rung.declared_hourly_usd is not None else s.fallback.max_hourly_usd
            plan = s.budget.plan(hourly_usd=price, expected_minutes=s.pack.expected_minutes,
                wall_time_factor=rung.wall_time_factor, balance_usd=balance, max_hourly_usd=s.fallback.max_hourly_usd,
                allow_zero_hourly=self.provider.name == 'colab')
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
        try:
            self.manifest.update(teardown_verified=verified)
        except OSError as error:
            self.log('Manifest write failed: ' + str(error))
        if not verified:
            self.status, self.code = 'teardown_failed', 4
            self.log(f'UNVERIFIED TEARDOWN: {instance.id}; cloudpack reap --provider {self.spec.provider} --prefix {self.spec.name_prefix} --yes')
        return verified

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
                self.ledger.created(s.run_name, instance.id, instance.hourly_usd)
                self.manifest.update(instance=asdict(instance))
                actual_plan = plan if instance.hourly_usd is None else s.budget.plan(
                    hourly_usd=instance.hourly_usd, expected_minutes=s.pack.expected_minutes,
                    wall_time_factor=rung.wall_time_factor, balance_usd=plan.balance_usd,
                    max_hourly_usd=s.fallback.max_hourly_usd, allow_zero_hourly=self.provider.name == 'colab')
                if actual_plan.refusal:
                    if not self._destroy(instance):
                        return None
                    self.instance = None
                    continue
                self.ttl_at = self.clock() + min(plan.ttl_minutes, actual_plan.ttl_minutes) * 60
                self.stop_at = self.clock() + min(plan.job_stop_minutes, actual_plan.job_stop_minutes) * 60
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
        self.supervisor.start(root + '/pack.json')
        self.supervisor.set_deadline(self.ttl_at)

    def _execute(self):
        unavailable = None
        last_sync = self.clock()
        while True:
            if self.signals or self.clock() >= self.stop_at:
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
                try:
                    self.supervisor.set_deadline(self.clock() + self.spec.budget.sync_reserve_minutes * 60)
                except Exception as error:
                    self.event('EXECUTE', deadline_error=str(error))
                return
            policy = self.spec.artifacts
            if policy.during_run_every_minutes and self.clock() - last_sync >= policy.during_run_every_minutes * 60:
                self._sync(replace(policy, passes=(SyncPass(policy.during_run_classes, required=False),)), during_run=True)
                last_sync = self.clock()
            self.sleep(self.poll_interval)

    def _sync(self, policy=None, *, during_run=False, telemetry_fallback=False):
        policy = policy or self.spec.artifacts
        state = 'EXECUTE' if during_run else 'SYNC'
        previous_result = self.status, self.code
        try:
            try:
                self.event(state, during_run=during_run)
                self._sync_passes(policy, during_run=during_run, telemetry_fallback=telemetry_fallback)
            except Exception as error:
                self.event(state, error=str(error))
                if during_run:
                    return
                self.status, self.code = 'sync_failed', 3
                if not telemetry_fallback and any(c.name == 'telemetry' for c in policy.classes):
                    self._sync(replace(policy, passes=(SyncPass(('telemetry',), required=False),),
                                       on_required_sync_failure='teardown'), telemetry_fallback=True)
                if policy.on_required_sync_failure == 'hold' and not self.signals:
                    self.sleep(max(0, min(policy.hold_minutes * 60, self.ttl_at - self.clock())))
        except SyncInterrupted:
            self.status, self.code = 'interrupted', 130
        finally:
            if during_run:
                self.state = 'EXECUTE'
                self.status, self.code = previous_result

    def _sync_passes(self, policy, *, during_run, telemetry_fallback):
        s = self.spec
        state = 'EXECUTE' if during_run else 'SYNC'
        if any(p.is_symlink() for p in (s.local_output_dir, *s.local_output_dir.parents)) or any(p.is_symlink() for p in s.local_output_dir.rglob('*')):
            raise ValueError('symlink in local output')
        classes = {cls for p in policy.passes for cls in p.classes}
        inventory_pass = SyncPass(('*',) if '*' in classes else tuple(sorted(classes)))
        inventory = self.supervisor.inventory(sync_pass=inventory_pass)
        plan = plan_sync(inventory, policy, exit_codes={j.name: j.exit_code for j in self.telemetry.jobs} if self.telemetry else {}, security=s.security)
        for sync_pass, entries in zip(policy.passes, plan.passes):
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
                for attempt in range(2):
                    try:
                        self.transport.download(s.layout.run_dir, s.local_output_dir,
                            files=[e.path for e in entries], compress=sync_pass.compress,
                            timeout_s=min(30, sync_pass.timeout_seconds) if self.signals else sync_pass.timeout_seconds)
                        break
                    except Exception:
                        if attempt:
                            raise
                if any(p.is_symlink() for p in s.local_output_dir.rglob('*')):
                    raise ValueError('symlink in downloaded output')
                for entry in entries:
                    target = s.local_output_dir / entry.path
                    if not target.is_file() or (target.stat().st_size < entry.size_bytes if during_run else target.stat().st_size != entry.size_bytes):
                        raise ValueError('download size mismatch')
                if not during_run:
                    self.synced.update(e.path for e in entries)
                self.event(state, files=[e.path for e in entries], during_run=during_run)
            except Exception as error:
                self.event(state, error=str(error), required=sync_pass.required)
                if sync_pass.required:
                    raise

    def run(self):
        s = self.spec
        # Refuse local symlink targets before even creating the private manifest.
        if (any(p.is_symlink() for p in (s.local_output_dir, *s.local_output_dir.parents))
                or (s.local_output_dir / 'remote_runpod_job.json').is_symlink()):
            return RunResult('refused', 2, {'status': 'refused', 'error': 'symlink output directory'})
        self.manifest = JsonManifestStore(s.local_output_dir / 'remote_runpod_job.json', redactor=self.redactor)
        previous = {}
        armed = False
        try:
            with tempfile.TemporaryDirectory(prefix='cloudpack-') as directory:
                self.event('PLAN')
                self.manifest.update(spec=json_value(asdict(s)))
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
                    armed = True
                    self.ledger.intent(s.run_name, s.provider, f'{s.name_prefix}-{s.run_name}', max(p.ttl_minutes for _, p in runnable))
                    rung = self._provision(runnable)
                    if rung is not None:
                        self.event('CONNECT')
                        if self.transport is None and hasattr(self.provider, 'make_transport'):
                            self.transport = self.provider.make_transport(self.instance, s, directory)
                        elif not hasattr(self.provider, 'make_transport'):
                            endpoint = self.provider.wait_endpoint(self.instance.id, user=s.ssh_user, timeout_s=600, poll_s=5)
                            if self.transport is None:
                                from .transport.ssh import OpenSshTransport
                                self.transport = OpenSshTransport(endpoint, s.ssh_private_key, run_dir=directory, host_key_mode=s.security.host_key_mode)
                        self.transport.wait_ready(timeout_s=600, poll_s=5)
                        self.event('UPLOAD')
                        self._upload(archive, directory, rung)
                        self._execute()
                        if self.status != 'lost':
                            self._sync()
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
                if armed:
                    if self.instance and s.keep_instance_minutes > 0 and self.code != 4 and not self.signals:
                        try:
                            seconds = max(0, min(s.keep_instance_minutes * 60, getattr(self, 'ttl_at', self.clock()) - self.clock()))
                            self.event('HOLD', hold_seconds=seconds)
                            if not self.signals:
                                self.sleep(seconds)
                        except RunInterrupted:
                            self.status, self.code = 'interrupted', 130
                    self.event('TEARDOWN')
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
                    self.event('AUDIT')
                    try:
                        active = self.provider.list_instances(s.name_prefix)
                        self.manifest.update(audit={'active_count': len(active), 'ids': [i.id for i in active]})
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
                    self.manifest.update(status=self.status, exit_code=self.code, signals=self.signals)
                except OSError as error:
                    self.log('Manifest write failed: ' + str(error))
            finally:
                for number, handler in previous.items():
                    signal.signal(number, handler)
        return RunResult(self.status, self.code, self.manifest.snapshot())
