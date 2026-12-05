from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
from cloudpack.spec import *
from cloudpack.security import SecurityPolicy, SecretRegistry
from cloudpack.budget import check_local_disk_preflight
from cloudpack.artifacts import *
from cloudpack.manifest import JsonManifestStore, RunLedger
from cloudpack.telemetry import parse_telemetry_status, render_summary
from cloudpack.providers.base import InstanceRequest, CapacityUnavailable, ProviderError
from cloudpack.providers.fake import FakeProvider
from cloudpack.transport.local import LocalTransport


@pytest.mark.parametrize('rate,balance,expected,factor,ceiling,refused', [
    (.89, 2.83, 110, 1, None, False), (.89, 2, 110, 1, None, True),
    (0, 3, 110, 1, None, True), (-1, 3, 110, 1, None, True),
    (.89, 3, 110, 2, None, True), (.89, 3, None, 1, .8, True),
    (.89, None, 110, 1, None, True), (10, 100, None, 1, None, True),
])
def test_budget(rate, balance, expected, factor, ceiling, refused):
    result = BudgetPolicy(150, 2.25).plan(hourly_usd=rate, expected_minutes=expected,
        balance_usd=balance, wall_time_factor=factor, max_hourly_usd=ceiling)
    assert bool(result.refusal) == refused
    if not refused:
        assert result.ttl_minutes == 150
        assert result.worst_case_usd == pytest.approx(2.225)
        assert result.expected_usd == pytest.approx(.89 * 110 / 60)


def test_unknown_balance_and_assumed():
    for kwargs in ({'on_unknown_balance': 'warn'}, {'assumed_balance_usd': 2.83}):
        assert BudgetPolicy(150, 2.25, **kwargs).plan(hourly_usd=.89, expected_minutes=110).refusal is None
    assert BudgetPolicy(150, 2.25, assumed_balance_usd=2).plan(hourly_usd=.89, expected_minutes=110).refusal


def test_ladder():
    policy = FallbackPolicy('SECURE', .95, (ResourceRung('4090', volume_gb=80),
        ResourceRung('4090', volume_gb=40), ResourceRung('A40')))
    assert len(policy.expanded_rungs()) == 2
    assert len(replace(policy, allow_cross_gpu_fallback=True).expanded_rungs()) == 3
    assert len(policy.expanded_rungs(minimum_volume_gb=60)) == 1
    for key in ('security_tier', 'max_hourly_usd', 'cloudType'):
        with pytest.raises(ValueError):
            ResourceRung('4090', extra={key: 'relax'}).validate()
    for kwargs in ({'gpu_type': '4090'}, {'gpu_type_ids': ['4090', 'A40']}):
        legacy = FallbackPolicy.from_legacy(security_tier='SECURE', max_hourly_usd=.95, **kwargs)
        assert len(legacy.expanded_rungs()) == 1
        assert legacy.security_tier == 'SECURE' and legacy.max_hourly_usd == .95


@pytest.mark.parametrize('spec', [JobSpec('logs', ('true',)), JobSpec('x', ()),
    JobSpec('x', ('true',), env={'A=B': 'x'}), PackSpec(()),
    PackSpec((JobSpec('X', ('true',)), JobSpec('x', ('true',)))),
    BudgetPolicy(float('nan'), 2), ResourceRung('', gpu_count=0), SyncPass(()),
    RemoteLayout('/workspace', '/../bad'), RetentionRule('a', -1)])
def test_invalid_specs(spec):
    with pytest.raises(ValueError): spec.validate()


def test_deserialize():
    spec = PackSpec.from_mapping({'jobs': [{'name': 'job', 'argv': ['python', '{job_dir}']}], 'setup': [['true']]})
    assert spec.jobs[0].argv == ('python', '{job_dir}')
    assert spec.setup == (('true',),)
    with pytest.raises(ValueError): PackSpec.from_mapping({'jobs': [], 'unexpected': 1})


CLASSES = (ArtifactClass('telemetry', ('*.log',)), ArtifactClass('final', ('latest.pt',)),
           ArtifactClass('milestones', ('step*.pt',)), ArtifactClass('replay', ('replay*',)))


def inventory():
    return Inventory(tuple(InventoryEntry(f'{job}/{name}', 10, job, mtime=t)
        for job in ('ok', 'failed') for t, name in enumerate(('train.log', 'latest.pt', 'step1.pt', 'step2.pt', 'replay.bin', 'other'))))


def test_policies_order_and_catchall():
    inv = inventory()
    codes = {'ok': 0, 'failed': 1}
    minimal = plan_sync(inv, minimal_policy(CLASSES), exit_codes=codes)
    essential = plan_sync(inv, essential_policy(CLASSES), exit_codes=codes)
    full = plan_sync(inv, full_policy(CLASSES), exit_codes=codes)
    assert minimal.total_bytes == 20
    assert essential.total_bytes == 50
    assert [e.path for e in essential.passes[1]] == ['failed/step2.pt']
    assert full.total_bytes == 120
    assert len({e.path for p in full.passes for e in p}) == 12
    policy = ArtifactSyncPolicy('custom', CLASSES, (SyncPass(('milestones',), keep_newest=1), SyncPass(('*',))))
    assert plan_sync(inv, policy).total_bytes == 120
    assert classify('train.log', (ArtifactClass('first', ('*',)), *CLASSES)) == 'first'


@pytest.mark.parametrize('path', ['../a', '/a', 'a/../b', 'a/./b', 'a//b', 'a\\b', 'a\0b',
    'a\nb', 'pack_status.json', 'JOB/REMOTE_RUNPOD_JOB.JSON', 'logs', '.cloudpack/x'])
def test_unsafe_inventory(path):
    with pytest.raises(ValueError): SecurityPolicy().validate_artifact_relpath(path)


def test_limits_disk_and_security():
    policy = SecurityPolicy()
    policy.validate_artifact_relpath('job/logs/train.log')
    with pytest.raises(ValueError): policy.validate_job_names_unique(['Seed', 'seed'])
    with pytest.raises(ValueError): inventory().validate(replace(policy, max_inventory_entries=1))
    usage = lambda _: SimpleNamespace(free=1000)
    assert check_disk_fit('.', [InventoryEntry('a', 500, 'j')], local_min_free_bytes=500, disk_usage=usage)
    assert not check_disk_fit('.', [InventoryEntry('a', 501, 'j')], local_min_free_bytes=500, disk_usage=usage)
    usage = lambda _: SimpleNamespace(free=10_000_000_000)
    assert check_local_disk_preflight('.', estimate_gb=4, local_min_free_gb=5, disk_usage=usage)
    assert not check_local_disk_preflight('.', estimate_gb=4.1, local_min_free_gb=5, disk_usage=usage)


def test_secrets_and_manifest(tmp_path):
    registry = SecretRegistry(['explicit-value'])
    registry.register_env({'WANDB_API_KEY': 'env-value'})
    registry.register_env(['TOKEN=list-value'])
    value = registry.redact_object({'echo': ['TOKEN=list-value'], 'text': 'list-value env-value explicit-value',
        'error': RuntimeError('Bearer abc'), 'key': '-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----'})
    assert all(v not in json.dumps(value) for v in ('list-value', 'env-value', 'explicit-value', 'abc'))
    store = JsonManifestStore(tmp_path / 'manifest.json', redactor=registry)
    store.update(one=1, secret='env-value')
    store.event('started', token='list-value')
    assert store.snapshot()['one'] == 1
    assert '+00:00' in store.snapshot()['events'][0]['at']
    assert (store.path.stat().st_mode & 0o777) == 0o600
    copy = store.snapshot(); copy['one'] = 2
    assert store.snapshot()['one'] == 1


def test_ledger(tmp_path):
    ledger = RunLedger(tmp_path / 'ledger')
    ledger.intent('run', 'fake', 'instance', 150)
    assert len(ledger.open_entries()) == 1
    ledger.created('run', 'id', .89)
    ledger.terminated('run', 'id', verified=False)
    assert ledger.open_entries()[0].instance_id == 'id'
    ledger.terminated('run', 'wrong-id', verified=True)
    assert len(ledger.open_entries()) == 1
    ledger.created('run', 'id', .89)
    ledger.terminated('run', 'id', verified=True)
    assert ledger.open_entries() == []
    assert ledger.path.stat().st_mode & 0o777 == 0o600


def test_provider():
    rung = ResourceRung('4090')
    provider = FakeProvider(errors={'4090': [CapacityUnavailable('stock'), None]}, rates=[.8, .9],
                            destroy_errors=[ProviderError('retry'), None], endpoint_ready_after=2)
    request = InstanceRequest('test', rung, 'SECURE', 'image', {}, 'public', 60)
    assert provider.quote(rung, 'SECURE') == .8
    with pytest.raises(CapacityUnavailable): provider.create(request)
    instance = provider.create(request)
    assert provider.wait_endpoint(instance.id, user='root', timeout_s=2, poll_s=1).host == '127.0.0.1'
    assert provider.quote(rung, 'SECURE') == .9
    assert provider.get(instance.id).hourly_usd == .9
    with pytest.raises(ProviderError): provider.destroy(instance.id)
    assert len(provider.list_instances()) == 1
    provider.destroy(instance.id); provider.destroy(instance.id)
    assert provider.list_instances() == []


def test_local_transport(tmp_path):
    remote = tmp_path / 'remote'; local = tmp_path / 'local'
    transport = LocalTransport(remote)
    src = tmp_path / 'source'; src.write_text('data')
    transport.upload(src, 'job/data', timeout_s=1)
    assert transport.run([sys.executable, '-c', 'print(42)'], timeout_s=2).stdout.strip() == '42'
    result = transport.download('.', local, files=['job/data'], timeout_s=1)
    assert result.bytes_transferred == 4
    (remote / 'job/link').symlink_to(src)
    for name in ('../source', 'job/link'):
        with pytest.raises(ValueError): transport.download('.', local, files=[name])
    failures = iter([OSError('transient'), None])
    def hook(operation):
        failure = next(failures)
        if failure: raise failure
    transport.failure_hook = hook
    with pytest.raises(OSError): transport.wait_ready()
    transport.wait_ready()


def test_telemetry():
    data = dict(schema=1, phase='running', jobs=[dict(name='job', state='running', exit_code=None,
        started_at=1, finished_at=None, last_line='\x1b' + 'x'*400 + ' secret')],
        heartbeat_at=1, stop_reason=None, disk_free_gb=5, gpu_util_percent=[], pruned_files=0)
    raw = json.dumps(data)
    status = parse_telemetry_status(raw, redactor=SecretRegistry(['secret']))
    assert len(status.jobs[0].last_line) <= 300 and 'secret' not in status.jobs[0].last_line
    assert 'job: running' in render_summary(status)
    with pytest.raises(ValueError): parse_telemetry_status(raw, max_bytes=2)
    data['phase'] = 'bad'
    with pytest.raises(ValueError): parse_telemetry_status(json.dumps(data))


def test_redactor_untrusted_text_never_registers_secrets():
    reg = SecretRegistry(['real-secret'])
    assert reg.redact_text('auth_retry=1') == 'auth_retry=1'
    assert reg.redact_text('exit=1 real-secret') == 'exit=1 <redacted>'
    assert reg.redact_object(['AUTH=e']) == ['AUTH=<redacted>']
    assert reg.redact_text('seed1') == 'seed1'
    assert reg.redact_object({'last_line': 'AUTH=e'}) == {'last_line': 'AUTH=e'}
    reg.register_env(['not an ENV_KEY=seed', 'TOKEN=registered'])
    assert reg.redact_text('seed registered') == 'seed <redacted>'
    data = dict(schema=1, phase='running', jobs=[dict(name='seed1', state='running', exit_code=None,
        started_at=1, finished_at=None, last_line='AUTH=e')], heartbeat_at=1,
        stop_reason='auth_retry=1', disk_free_gb=1, gpu_util_percent=[], pruned_files=0)
    status = parse_telemetry_status(json.dumps(data), redactor=reg)
    assert status.jobs[0].last_line == 'AUTH=e'
    assert reg.redact_text('last_line seed1') == 'last_line seed1'


@pytest.mark.parametrize('bad', ['telemetry', b'bytes', {'key': 'value'}])
def test_collection_conversion_rejects_non_sequences(bad):
    with pytest.raises(ValueError): SyncPass.from_mapping({'classes': bad})
    with pytest.raises(ValueError): SecurityPolicy.from_mapping({'reserved_job_names': bad})
    with pytest.raises(ValueError): SecurityPolicy.from_mapping({'sensitive_key_markers': bad})


def test_custom_pack_policy_in_run_spec(tmp_path):
    pack = PackSpec(tuple(JobSpec(f'job{i}', ('true',)) for i in range(9)))
    policy = SecurityPolicy(max_jobs=10)
    pack.validate(policy=policy)
    spec = RunSpec('run', 'prefix', 'fake', {}, 'image', FallbackPolicy('SECURE', 1, (ResourceRung('GPU'),)),
        BudgetPolicy(150, 2), pack, minimal_policy(CLASSES), policy,
        RemoteLayout('/workspace', '/workspace/run'), tmp_path, tmp_path)
    spec.validate()
    from dataclasses import asdict
    assert len(RunSpec.from_mapping(asdict(spec)).pack.jobs) == 9
    with pytest.raises(ValueError): replace(spec, security=SecurityPolicy()).validate()


@pytest.mark.parametrize('rate', [-1, 0, float('nan'), float('inf'), True, 10])
def test_refused_budget_plan_is_valid(rate):
    result = BudgetPolicy(150, 2.25).plan(hourly_usd=rate, expected_minutes=None, balance_usd=100)
    assert result.refusal
    result.validate()


@pytest.mark.parametrize('changes', [dict(mtime=True), dict(mtime='bad'), dict(mtime=float('nan')), dict(artifact_class=4)])
def test_inventory_strict_fields(changes):
    with pytest.raises(ValueError): Inventory((InventoryEntry('j/a', 1, 'j', **changes),)).validate()


def test_inventory_case_collisions():
    with pytest.raises(ValueError):
        Inventory((InventoryEntry('j/A', 1, 'j'), InventoryEntry('j/a', 1, 'j'))).validate()


def test_review_validation_polish():
    for key in ('cloud-type', 'security-tier', 'max-hourly-usd'):
        with pytest.raises(ValueError): ResourceRung('gpu', extra={key: 'x'}).validate()
    for value in (ResourceRung(' '), FallbackPolicy(' ', 1, (ResourceRung('gpu'),)), ArtifactClass(' ', ('*',))):
        with pytest.raises(ValueError): value.validate()
    for policy in (SecurityPolicy(job_name_pattern=1), SecurityPolicy(sensitive_key_markers=('',))):
        with pytest.raises(ValueError): policy.validate()
    registry = SecretRegistry(policy=SecurityPolicy(sensitive_key_markers=('KEY',)))
    registry.register_env({'PUBLIC_KEY': 'public', 'SSH_PUBLIC_KEY': 'public2'})
    assert registry.redact_object({'PUBLIC_KEY': 'public'}) == {'PUBLIC_KEY': 'public'}
    assert registry.redact_text('public2') == 'public2'
    with pytest.raises(ValueError): builtin_policy(classes=(ArtifactClass('telemetry', ()),))
    with pytest.raises(ValueError): check_local_disk_preflight('.', estimate_gb=True)


def test_ledger_preserves_unverified_rungs(tmp_path):
    ledger = RunLedger(tmp_path / 'ledger')
    ledger.intent('run', 'fake', 'name', 10)
    ledger.created('run', 'rung1', .8)
    ledger.terminated('run', 'rung1', verified=False)
    with ledger.path.open('a') as stream: stream.write('\n')
    ledger.created('run', 'rung2', .9)
    ledger.terminated('run', 'rung2', verified=True)
    assert [entry.instance_id for entry in ledger.open_entries()] == ['rung1']


@pytest.mark.parametrize('bad', [['a'], 1, None])
def test_telemetry_validates_before_redacting(bad):
    class MustNotRedact:
        def redact_text(self, value):
            raise AssertionError('invalid schema reached redactor')
    data = dict(schema=1, phase='running', jobs=[dict(name='job', state='running', exit_code=None,
        started_at=1, finished_at=None, last_line=bad)], heartbeat_at=1,
        stop_reason=None, disk_free_gb=1, gpu_util_percent=[], pruned_files=0)
    with pytest.raises(ValueError): parse_telemetry_status(json.dumps(data), redactor=MustNotRedact())
