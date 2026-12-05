"""Scriptable deterministic provider; never accesses a network."""
from dataclasses import replace
from collections import deque
from .base import Instance, SshEndpoint, ProviderError, InvalidRequest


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
