"""Scriptable deterministic provider; never accesses a network."""
from dataclasses import replace
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import uuid
from .base import Instance, SshEndpoint, ProviderError, InvalidRequest
from ..manifest import atomic_write_json
from ..security import local_path
from ..sync import private_directory


class FakeProvider:
    name = 'fake'

    def __init__(self, *, balance_usd=100.0, hourly_usd=0.89, errors=None,
                 rates=(), destroy_errors=(), endpoint_ready_after=0):
        self.balance_usd = balance_usd
        self.hourly_usd = hourly_usd
        self.errors = {k: deque(v) for k, v in (errors or {}).items()}
        self.rates = deque(rates)
        self.destroy_errors = deque(destroy_errors)
        self.endpoint_ready_after = endpoint_ready_after
        self.instances = {}
        self.calls = []
        self._counter = 0

    def get_balance(self):
        self.calls.append(('balance',))
        return self.balance_usd

    def quote(self, rung, security_tier):
        self.calls.append(('quote', rung, security_tier))
        if self.rates:
            self.hourly_usd = self.rates.popleft()
        return self.hourly_usd

    def create(self, request):
        request.rung.validate()
        self.calls.append(('create', request))
        key = (request.rung.gpu_type, request.rung.volume_gb)
        script = self.errors.get(key, self.errors.get(request.rung.gpu_type))
        if script:
            error = script.popleft()
            if error is not None:
                raise error
        self._counter += 1
        instance = Instance(f'fake-{self._counter}', request.name, 'running', self.hourly_usd, {})
        self.instances[instance.id] = instance
        return instance

    def get(self, instance_id):
        self.calls.append(('get', instance_id))
        if instance_id not in self.instances:
            raise InvalidRequest('instance not found')
        return replace(self.instances[instance_id], hourly_usd=self.hourly_usd)

    def wait_endpoint(self, instance_id, *, user='root', timeout_s=30, poll_s=1):
        if poll_s <= 0 or timeout_s < 0:
            raise ValueError('invalid polling interval')
        for attempt in range(int(timeout_s / poll_s) + 1):
            self.calls.append(('endpoint', instance_id, attempt))
            if self.get(instance_id).status == 'terminated':
                raise ProviderError('terminated instance')
            if attempt >= self.endpoint_ready_after:
                return SshEndpoint('127.0.0.1', 22, user)
        raise TimeoutError('endpoint not ready')

    def destroy(self, instance_id):
        self.calls.append(('destroy', instance_id))
        if self.destroy_errors:
            error = self.destroy_errors.popleft()
            if error is not None:
                raise error
        if instance_id in self.instances:
            self.instances[instance_id] = replace(self.instances[instance_id], status='terminated')

    def list_instances(self, name_prefix=None):
        return [self.get(i.id) for i in self.instances.values()
                if i.status != 'terminated' and (name_prefix is None or i.name.startswith(name_prefix))]


class LocalFakeProvider(FakeProvider):
    """CLI fake account confined to one output directory, shared across processes."""

    def __init__(self, output):
        super().__init__(hourly_usd=0)
        self.output = local_path(output)
        self.staging_dir = self.output / '.cloudpack'
        self.account = self.staging_dir / 'instances'
        for directory in (self.output, self.staging_dir, self.account):
            if '..' in directory.parts or any(p.is_symlink() for p in (directory, *directory.parents)):
                raise ValueError('unsafe fake output directory')
        ledger = self.staging_dir / 'ledger.jsonl'
        if ledger.is_symlink() or (ledger.exists() and (not ledger.is_file() or ledger.stat().st_nlink != 1)):
            raise ValueError('unsafe fake ledger')

    def prepare_account(self):
        private_directory(self.output, self.account)

    def create_snapshot(self, archive):
        source = Path(__file__).resolve().parents[1] / 'remote/smoke_job.py'
        with tarfile.open(archive, 'w:gz') as snapshot:
            snapshot.add(source, arcname='smoke_job.py')

    def _runtime(self, instance_id):
        if not re.fullmatch(r'fake-[0-9a-f]{32}', instance_id):
            raise InvalidRequest('invalid fake instance id')
        path = self.account / instance_id
        if path.is_symlink():
            raise InvalidRequest('unsafe fake runtime')
        return path

    def create(self, request):
        self.prepare_account()
        instance_id = 'fake-' + uuid.uuid4().hex
        with tempfile.TemporaryDirectory(dir=self.staging_dir) as work:
            path = Path(work) / 'instance'
            path.mkdir(mode=0o700)
            atomic_write_json(path / 'instance.json', dict(name=request.name,
                              createdAt=datetime.now(timezone.utc).isoformat()))
            os.rename(path, self._runtime(instance_id))
        return self.get(instance_id)

    def get(self, instance_id):
        path = self._runtime(instance_id) / 'instance.json'
        if path.is_symlink() or not path.is_file():
            raise InvalidRequest('fake instance is no longer active')
        raw = json.loads(path.read_text())
        return Instance(instance_id, raw['name'], 'running', 0.0, raw)

    def list_instances(self, name_prefix=None):
        instances = []
        for path in sorted(self.account.glob('fake-*')):
            try:
                instance = self.get(path.name)
            except (InvalidRequest, FileNotFoundError):
                if path.exists():
                    raise
                continue  # Concurrent teardown.
            if name_prefix is None or instance.name.startswith(name_prefix):
                instances.append(instance)
        return instances

    def destroy(self, instance_id):
        path = self._runtime(instance_id)
        if not path.exists():
            return
        with tempfile.TemporaryDirectory(dir=self.staging_dir) as work:
            try:
                os.rename(path, Path(work) / 'retired')
            except FileNotFoundError:
                pass

    def make_transport(self, instance, spec, run_dir):
        from ..transport.fake import FakeTransport
        self.get(instance.id)
        return FakeTransport(self._runtime(instance.id), spec.layout.run_dir)
