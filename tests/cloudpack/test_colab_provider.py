"""Offline Colab contracts; no Colab installation or ML dependencies required."""
from dataclasses import replace
from pathlib import Path
import json
import subprocess
import sys

import pytest
from cloudpack.providers.colab import ColabProvider
from cloudpack.providers.base import InstanceRequest, AuthError, CapacityUnavailable, InvalidRequest, ProviderError
from cloudpack.transport.colab import ColabTransport
from cloudpack.spec import ResourceRung, BudgetPolicy, ArtifactClass


class Runner:
    def __init__(self, output='', code=0):
        self.output, self.code, self.calls = output, code, []

    def __call__(self, argv, **kwargs):
        assert kwargs['shell'] is False
        self.calls.append(argv)
        return subprocess.CompletedProcess(argv, self.code, self.output, '')


def request(gpu='L4', **kwargs):
    return InstanceRequest('test-one', ResourceRung(gpu, declared_hourly_usd=0, **kwargs), 'SECURE', '', {}, '', 9000)


@pytest.mark.parametrize('gpu', ['T4', 'L4', 'G4', 'A100', 'H100', 'CPU', 'nvidia t4', 'NVIDIA L4', 'NVIDIA A100', 'NVIDIA H100'])
def test_create(gpu):
    runner = Runner('created')
    provider = ColabProvider(auth_mode='adc', config_path='/tmp/config', runner=runner)
    req = request(gpu, extra={'high_mem': True})
    expected = ['colab', '--auth', 'adc', '--config', '/tmp/config', 'new', '-s', 'test-one']
    if gpu != 'CPU':
        expected += ['--gpu', gpu.upper().replace('NVIDIA ', '')]
    expected += ['--high-mem']
    assert provider.build_create_argv(req) == expected
    instance = provider.create(req)
    assert instance.id == instance.name == req.name and instance.hourly_usd == 0
    assert runner.calls == [expected]
    assert provider.quote(req.rung, '') == 0 and provider.get_balance() is None


@pytest.mark.parametrize('name', ['', '-bad', 'a b', 'a\0', 'a/b', 'x'*129])
def test_names(name):
    with pytest.raises(InvalidRequest):
        ColabProvider(runner=Runner()).build_create_argv(replace(request(), name=name))


@pytest.mark.parametrize('message,kind', [('401', AuthError), ('403', AuthError), ('login required', AuthError),
    ('credential error', AuthError), ('auth failed', AuthError), ('quota', CapacityUnavailable),
    ('too many', CapacityUnavailable), ('unavailable', CapacityUnavailable), ('capacity', CapacityUnavailable),
    ('busy', CapacityUnavailable), ('exhausted', CapacityUnavailable), ('unsupported', InvalidRequest),
    ('invalid', InvalidRequest), ('bad parameter', InvalidRequest), ('other', ProviderError)])
def test_errors(message, kind):
    with pytest.raises(kind):
        ColabProvider(runner=Runner(message, 1)).create(request())


def test_missing_binary_and_options():
    def missing(*a, **k):
        raise FileNotFoundError()
    with pytest.raises(ProviderError, match='uv tool install google-colab-cli'):
        ColabProvider(runner=missing).create(request())
    for opts in ({'auth_mode':'bad'}, {'colab_bin':''}, {'colab_bin':'a\0'}):
        with pytest.raises(InvalidRequest):
            ColabProvider(**opts)
    p = ColabProvider(runner=Runner())
    with pytest.raises(InvalidRequest):
        p.build_create_argv(request('RTX 4090'))
    assert p.build_create_argv(request('CPU', extra={'tpu':'v5e1'}))[-2:] == ['--tpu', 'v5e1']
    with pytest.raises(InvalidRequest):
        p.build_create_argv(request(extra={'tpu':'v6e1'}))


LINE = '[test-one] endpoint | Hardware: L4 | Shape: default | Variant: standard'


def test_inventory_usage_destroy():
    r = Runner(LINE + '\n[?] orphan | Hardware: T4 | Shape: x | Variant: y')
    p = ColabProvider(runner=r)
    assert [i.id for i in p.list_instances()] == ['test-one', '?']
    assert [i.id for i in p.list_instances('test-')] == ['test-one']
    r.output = LINE + ' | Status: RUNNING'
    assert p.get('test-one').status == 'running'
    assert p.wait_endpoint('test-one', user='root', timeout_s=1, poll_s=0).host == '127.0.0.1'
    r.output = 'Current balance: 100.00 compute units\nUsage rate: 0.25/hr\nActive assignments: 1'
    assert p.get_usage() == dict(balance_compute_units=100, usage_rate_per_hr=.25, active_assignments=1)
    p.destroy('test-one')
    assert r.calls[-1] == ['colab', 'stop', '-s', 'test-one']
    for message in ('not found', 'no such session', 'no active session'):
        r.output, r.code = message, 1
        p.destroy('test-one')
    assert p.get_usage() is None
    r.code = 0
    for output in ('', 'No active sessions'):
        r.output = output
        assert p.list_instances() == []
        assert p.get('test-one').status == 'terminated'
    r.output = 'broken inventory'
    with pytest.raises(ProviderError):
        p.list_instances()


def test_ssh_argv_and_readiness():
    r = Runner()
    t = ColabTransport('test-one', auth_mode='oauth2', ssh_private_key='/key', runner=r)
    t.run(('echo', '$HOME'), timeout_s=2)
    assert r.calls[-1] == ['colab', '--auth', 'oauth2', 'ssh', '-i', '/key', '-s', 'test-one', '--', 'echo', '$HOME']
    t.run(('echo; touch /evil',), timeout_s=2)
    assert r.calls[-1][-4:] == ['--', 'env', '--', 'echo; touch /evil']
    t.wait_ready(timeout_s=1, poll_s=0)
    r.code = 255
    with pytest.raises(RuntimeError):
        t.wait_ready(timeout_s=.001, poll_s=0)
    for argv in ([], 'echo', [None], ['a\0'], ['']):
        with pytest.raises(ValueError):
            t.run(argv)


def test_upload_download(tmp_path):
    r = Runner()
    t = ColabTransport('test-one', runner=r)
    source = tmp_path / 'source'
    source.write_text('abc')
    t.upload(source, '/content/out/file')
    assert r.calls[0][-3:] == ['mkdir', '-p', '/content/out']
    assert r.calls[1][-5:] == ['upload', '-s', 'test-one', str(source), '/content/out/file']
    for path in ('relative', '/content/../evil', '/a\0'):
        with pytest.raises(ValueError):
            t.upload(source, path)
    def download(argv, **kwargs):
        assert kwargs['shell'] is False
        Path(argv[-1]).write_bytes(b'abc')
        assert Path(argv[-1]).name.startswith('.colab-')
        return subprocess.CompletedProcess(argv, 0, '', '')
    t.runner = download
    out = tmp_path / 'out'
    result = t.download('/content', out, files=['a/b', 'log'], compress=True)
    assert result.files == ('a/b', 'log') and result.bytes_transferred == 6
    assert (out / 'log').stat().st_mode & 0o777 == 0o600
    t.runner = Runner('failure', 1)
    with pytest.raises(RuntimeError):
        t.download('/content', out, files=['log'])
    assert (out / 'log').read_bytes() == b'abc' and not list(out.glob('.colab-*'))
    for name in ('../escape', '/absolute', 'a/../../escape', 'a\0'):
        with pytest.raises(ValueError):
            t.download('/content', out, files=[name])
    (out / 'link').symlink_to(tmp_path, target_is_directory=True)
    for name in ('link/file', 'link'):
        with pytest.raises(ValueError):
            t.download('/content', out, files=[name])


def test_zero_budget():
    policy = BudgetPolicy(150, 0)
    plan = policy.plan(hourly_usd=0, expected_minutes=None)
    assert plan.refusal is None and plan.ttl_minutes == 150 and plan.job_stop_minutes == 135
    assert plan.worst_case_usd == 0
    assert BudgetPolicy(150, 10).plan(hourly_usd=1, expected_minutes=None).refusal == 'unknown balance'


def test_controller_and_operator_commands(tmp_path):
    from cloudpack.artifacts import builtin_policy
    from cloudpack.cli import main
    from cloudpack.lifecycle import RunController
    from cloudpack.manifest import RunLedger
    from cloudpack.security import SecurityPolicy
    from cloudpack.spec import RunSpec, FallbackPolicy, PackSpec, JobSpec, RemoteLayout
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    (repo / 'hello').write_text('hello')
    subprocess.run(['git', '-C', str(repo), 'add', 'hello'], check=True)
    active = []
    calls = []
    def runner(argv, **kwargs):
        assert kwargs['shell'] is False
        calls.append(argv)
        op = argv[1]
        output = ''
        if op == 'new':
            active.append('test-one')
        elif op == 'sessions':
            output = LINE if active else ''
        elif op == 'stop':
            active.clear()
        elif op == 'ssh':
            args = argv[argv.index('--')+1:]
            if 'status' in args:
                output = json.dumps(dict(schema=1, phase='finished', jobs=[], heartbeat_at=0, stop_reason=None, disk_free_gb=10, gpu_util_percent=[], pruned_files=0))
            elif 'inventory' in args:
                output = json.dumps({'entries':[]})
            else:
                output = '{}'
        return subprocess.CompletedProcess(argv, 0, output, '')
    p = ColabProvider(runner=runner)
    spec = RunSpec('one', 'test', 'colab', {}, 'image', FallbackPolicy('SECURE', 0, (request().rung,)),
        BudgetPolicy(150, 0), PackSpec((JobSpec('train', ('python3', '-c', 'print(1)')),)),
        replace(builtin_policy('minimal', classes=(ArtifactClass('telemetry', ('train.log',)),)), local_min_free_gb=0), SecurityPolicy(),
        RemoteLayout('/content', '/content/run'), repo, tmp_path / 'out')
    ledger = RunLedger(tmp_path / 'ledger')
    c = RunController(spec, p, ledger=ledger, console=lambda _: None)
    result = c.run()
    assert result.exit_code == 0, result.manifest
    assert isinstance(c.transport, ColabTransport)
    assert not active and not ledger.open_entries()
    states = [e['state'] for e in result.manifest['events']]
    for state in ('PLAN', 'PREFLIGHT', 'PROVISION', 'CONNECT', 'UPLOAD', 'EXECUTE', 'SYNC', 'TEARDOWN', 'AUDIT'):
        assert state in states
    assert main(['audit', '--provider', 'colab', '--prefix', 'test', '--colab-auth', 'adc'], provider=p, ledger=ledger) == 0
    active.append('test-one')
    assert main(['reap', '--provider', 'colab', '--prefix', 'test', '--include-unledgered', '--yes'], provider=p, ledger=ledger) == 0
    assert not active
