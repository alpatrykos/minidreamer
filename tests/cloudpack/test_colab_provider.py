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
    runner = Runner('')
    provider = ColabProvider(auth_mode='adc', config_path='/tmp/config', runner=runner)
    req = request(gpu, extra={'high_mem': True})
    expected = ['colab', '--auth', 'adc', '--config', '/tmp/config', 'new', '-s', 'test-one']
    if gpu != 'CPU':
        expected += ['--gpu', gpu.upper().replace('NVIDIA ', '')]
    expected += ['--high-mem']
    assert provider.build_create_argv(req) == expected
    instance = provider.create(req)
    assert instance.id == instance.name == req.name and instance.hourly_usd == 0
    assert runner.calls == [provider.prefix + ['sessions'], expected]
    assert provider.quote(req.rung, '') is None and provider.get_balance() is None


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
    def runner(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0 if argv[1] == 'sessions' else 1,
                                           '' if argv[1] == 'sessions' else message, '')
    with pytest.raises(kind):
        ColabProvider(runner=runner).create(request())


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
ALLOCATION_TIMEOUT = ("[colab] Allocation request for L4 timed out. Run 'colab sessions' "
                      'to check if an assignment succeeded on the server, or set '
                      'COLAB_CLI_REQUEST_TIMEOUT to allow a longer wait.')

ORPHAN_ID = 'gpu-l4-s-ft-asso1b0-bsd2uegg1yr'
ORPHAN = f'[?] {ORPHAN_ID} | Hardware: L4 | Shape: Standard | Variant: GPU'


def test_unnamed_endpoint_identity_and_prefix_visibility():
    runner = Runner(ORPHAN + '\n' + LINE.replace('test-one', 'minidreamer-colab-run') + '\n' + LINE)
    provider = ColabProvider(runner=runner)
    instances = provider.list_instances('minidreamer-colab')
    assert [(i.id, i.name) for i in instances] == [
        (ORPHAN_ID, '?'), ('minidreamer-colab-run', 'minidreamer-colab-run')]
    assert instances[0].raw['endpoint'] == ORPHAN_ID
    provider.destroy(instances[0].id)
    assert runner.calls[-1] == ['colab', 'stop', '-s', ORPHAN_ID]


@pytest.mark.parametrize('subprocess_timeout', [False, True])
def test_timeout_removes_only_new_orphans(subprocess_timeout):
    old = ORPHAN.replace(ORPHAN_ID, 'gpu-t4-old')
    renamed = ORPHAN.replace(ORPHAN_ID, 'gpu-l4-existing')
    calls = []
    allocated = False
    def runner(argv, **kwargs):
        nonlocal allocated
        calls.append(argv)
        op = argv[1]
        if op == 'new':
            allocated = True
            assert kwargs['env']['COLAB_CLI_ASSIGN_RETRIES'] == '0'
            assert kwargs['env']['COLAB_CLI_REQUEST_TIMEOUT'] == '600'
            assert kwargs['timeout'] == 660
            if subprocess_timeout:
                raise subprocess.TimeoutExpired(argv, 660)
            return subprocess.CompletedProcess(argv, 1, '', ALLOCATION_TIMEOUT)
        inventory = '\n'.join([old, renamed, ORPHAN, LINE]) if allocated else '\n'.join([
            old, renamed.replace('[?]', '[unrelated]')])
        return subprocess.CompletedProcess(argv, 0, inventory if op == 'sessions' else '', '')
    with pytest.raises(CapacityUnavailable):
        ColabProvider(runner=runner, allocation_timeout_s=600).create(request())
    assert calls == [['colab', 'sessions'], ['colab', 'new', '-s', 'test-one', '--gpu', 'L4'],
                     ['colab', 'sessions'], ['colab', 'stop', '-s', ORPHAN_ID],
                     ['colab', 'stop', '-s', 'test-one']]


@pytest.mark.parametrize('inventory,assignments,expected', [(ORPHAN, 1, 1), ('', 2, 1), ('', 0, 0)])
def test_audit_cross_checks_usage(tmp_path, capsys, inventory, assignments, expected):
    from cloudpack.cli import main
    from cloudpack.manifest import RunLedger
    def runner(argv, **kwargs):
        output = inventory if argv[1] == 'sessions' else (
            f'Current balance: 21.87 compute units\nUsage rate: 4.05/hr\nActive assignments: {assignments}')
        return subprocess.CompletedProcess(argv, 0, output, '')
    assert main(['audit', '--provider', 'colab', '--prefix', 'minidreamer-colab', '--json'],
                provider=ColabProvider(runner=runner), ledger=RunLedger(tmp_path / 'ledger')) == expected
    report = json.loads(capsys.readouterr().out)
    assert report['usage']['active_assignments'] == assignments
    assert report['active_count'] == bool(inventory)
    if inventory:
        assert report['instances'] == [dict(id=ORPHAN_ID, name='?', ledgered=False)]


@pytest.mark.parametrize('include_unledgered', [False, True])
def test_reap_preserves_unnamed_sessions(tmp_path, include_unledgered):
    from cloudpack.cli import main
    from cloudpack.manifest import RunLedger
    runner = Runner(ORPHAN)
    assert main(['reap', '--provider', 'colab', '--prefix', 'minidreamer-colab', '--yes'] +
                (['--include-unledgered'] if include_unledgered else []),
                provider=ColabProvider(runner=runner), ledger=RunLedger(tmp_path / 'ledger')) == 0
    assert runner.calls == [['colab', 'sessions']]


def test_audit_usage_is_best_effort(tmp_path, capsys):
    from cloudpack.cli import main
    from cloudpack.manifest import RunLedger
    class UsageFailure(ColabProvider):
        def get_usage(self):
            raise ProviderError('usage unavailable')
    assert main(['audit', '--provider', 'colab', '--prefix', 'minidreamer-colab', '--json'],
                provider=UsageFailure(runner=Runner(ORPHAN)), ledger=RunLedger(tmp_path / 'ledger')) == 1
    assert json.loads(capsys.readouterr().out)['usage'] is None


@pytest.mark.parametrize('message', [ALLOCATION_TIMEOUT, 'TIMEOUT', 'TIMED OUT', None])
@pytest.mark.parametrize('inventory,cleanup', [('', False), (LINE, True),
    (LINE.replace('test-one', 'test-one-other'), False),
    (LINE + ' | Status: pending', True), (LINE + ' | Status: terminated', False),
    (LINE + ' | Status: exited', False), (LINE + ' | Status: unknown', True)])
def test_allocation_timeout_reconciles_exact_session(message, inventory, cleanup):
    calls = []
    def runner(argv, **kwargs):
        calls.append(argv)
        if argv[1] == 'new':
            if message is None:
                raise subprocess.TimeoutExpired(argv, 600)
            return subprocess.CompletedProcess(argv, 1, '', message)
        return subprocess.CompletedProcess(argv, 0, inventory if argv[1] == 'sessions' else '', '')
    with pytest.raises(CapacityUnavailable):
        ColabProvider(runner=runner).create(request())
    assert calls[0] == calls[2] == ['colab', 'sessions']
    assert calls[3:] == ([['colab', 'stop', '-s', 'test-one']] if cleanup else [])


@pytest.mark.parametrize('operation', ['sessions', 'stop'])
@pytest.mark.parametrize('message,kind', [('Credentials not found; login required', AuthError),
    ('capacity unavailable', ProviderError), ('request timed out', ProviderError)])
def test_allocation_cleanup_failure_blocks_fallback(operation, message, kind):
    allocated = False
    def runner(argv, **kwargs):
        nonlocal allocated
        op = argv[1]
        if op == 'sessions' and not allocated:
            return subprocess.CompletedProcess(argv, 0, '', '')
        if op == 'new':
            allocated = True
        return subprocess.CompletedProcess(argv, int(op in ('new', operation)),
            LINE if op == 'sessions' and op != operation else '',
            ALLOCATION_TIMEOUT if op == 'new' else message if op == operation else '')
    with pytest.raises(kind) as caught:
        ColabProvider(runner=runner).create(request())
    assert not isinstance(caught.value, CapacityUnavailable)


def test_allocation_cleanup_ignores_already_missing_session():
    def runner(argv, **kwargs):
        op = argv[1]
        return subprocess.CompletedProcess(argv, int(op != 'sessions'), LINE if op == 'sessions' else '',
            ALLOCATION_TIMEOUT if op == 'new' else 'no such session')
    with pytest.raises(CapacityUnavailable):
        ColabProvider(runner=runner).create(request())


@pytest.mark.parametrize('value', [True, False, 0, -1, float('nan'), float('inf'), -float('inf'), '180'])
def test_invalid_allocation_timeout(value):
    with pytest.raises(InvalidRequest, match='positive finite'):
        ColabProvider(allocation_timeout_s=value)


@pytest.mark.parametrize('value,seconds', [(180, 180), (0.1, 1), (180.5, 181), (None, 600)])
def test_allocation_timeout_environment_is_scoped(value, seconds, monkeypatch):
    monkeypatch.setenv('COLAB_CLI_REQUEST_TIMEOUT', '999')
    monkeypatch.setenv('COLAB_CLI_ASSIGN_RETRIES', '3')
    monkeypatch.setenv('COLAB_TEST_ENV', 'preserved')
    calls = []
    def runner(argv, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(argv, 0, '', '')
    p = ColabProvider(runner=runner, allocation_timeout_s=value)
    p.create(request())
    p.list_instances()
    p.get('test-one')
    p.destroy('test-one')
    assert calls[1]['env']['COLAB_CLI_REQUEST_TIMEOUT'] == str(seconds)
    assert calls[1]['env']['COLAB_CLI_ASSIGN_RETRIES'] == '0'
    assert calls[1]['env']['COLAB_TEST_ENV'] == 'preserved'
    assert calls[1]['timeout'] == seconds + 60
    assert all('env' not in call and call['timeout'] == 600 for call in calls[:1] + calls[2:])
    import os
    assert os.environ['COLAB_CLI_REQUEST_TIMEOUT'] == '999'
    assert os.environ['COLAB_CLI_ASSIGN_RETRIES'] == '3'


@pytest.mark.parametrize('operation', ['destroy', 'list_instances', 'get'])
@pytest.mark.parametrize('message', ['capacity unavailable: TIMED OUT', 'TIMEOUT', None])
def test_nonallocation_timeouts_are_provider_errors(operation, message):
    def runner(argv, **kwargs):
        if message is None:
            raise subprocess.TimeoutExpired(argv, 600)
        return subprocess.CompletedProcess(argv, 1, '', message)
    p = ColabProvider(runner=runner)
    with pytest.raises(ProviderError) as caught:
        getattr(p, operation)(*(() if operation == 'list_instances' else ('test-one',)))
    assert not isinstance(caught.value, CapacityUnavailable)


def test_allocation_auth_timeout_never_falls_back():
    def runner(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0 if argv[1] == 'sessions' else 1,
                                           '' if argv[1] == 'sessions' else 'authentication timed out', '')
    with pytest.raises(AuthError):
        ColabProvider(runner=runner).create(request())


def test_inventory_usage_destroy():
    r = Runner(LINE + '\n[?] orphan | Hardware: T4 | Shape: x | Variant: y')
    p = ColabProvider(runner=r)
    assert [i.id for i in p.list_instances()] == ['test-one', 'orphan']
    assert [i.id for i in p.list_instances('test-')] == ['test-one', 'orphan']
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
    assert r.calls[0][-4:] == ['mkdir', '-p', '--', '/content/out']
    assert r.calls[1][-5:] == ['upload', '-s', 'test-one', str(source), '/content/out/file']
    assert r.calls[2][-4:] == ['chmod', '600', '--', '/content/out/file']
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


@pytest.mark.parametrize('auth_override', [None, 'oauth2'])
@pytest.mark.parametrize('allocation_timeout', [False, True])
def test_controller_and_operator_commands(tmp_path, monkeypatch, auth_override, allocation_timeout):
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
        op = argv[3] if argv[1] == '--auth' else argv[1]
        output = ''
        if op == 'new':
            active.append('test-one')
            if allocation_timeout and argv[-1] == 'L4':
                return subprocess.CompletedProcess(argv, 1, '', ALLOCATION_TIMEOUT)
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
    key = tmp_path / 'identity'
    p = ColabProvider(auth_mode='adc', ssh_private_key=key, runner=runner)
    spec = RunSpec('one', 'test', 'colab', {'auth_mode': 'adc', 'ssh_private_key': str(key)},
        'image', FallbackPolicy('SECURE', 0, (request().rung, request('T4').rung),
                                allow_cross_gpu_fallback=allocation_timeout),
        BudgetPolicy(150, 0), PackSpec((JobSpec('train', ('python3', '-c', 'print(1)')),)),
        replace(builtin_policy('minimal', classes=(ArtifactClass('telemetry', ('train.log',)),)), local_min_free_gb=0), SecurityPolicy(),
        RemoteLayout('/content', '/content/run'), repo, tmp_path / 'out', ssh_private_key=key)
    ledger = RunLedger(tmp_path / 'ledger')
    c = RunController(spec, p, ledger=ledger, console=lambda _: None)
    result = c.run()
    assert result.exit_code == 0, result.manifest
    creations = [argv for argv in calls if 'new' in argv]
    assert [argv[-1] for argv in creations] == (['L4', 'T4'] if allocation_timeout else ['L4'])
    if allocation_timeout:
        assert any('stop' in argv for argv in calls[calls.index(creations[0])+1:calls.index(creations[1])])
    assert isinstance(c.transport, ColabTransport)
    assert not active and not ledger.open_entries()
    states = [e['state'] for e in result.manifest['events']]
    for state in ('PLAN', 'PREFLIGHT', 'PROVISION', 'CONNECT', 'UPLOAD', 'EXECUTE', 'SYNC', 'TEARDOWN', 'AUDIT'):
        assert state in states
    assert main(['audit', '--provider', 'colab', '--prefix', 'test', '--colab-auth', 'adc'], provider=p, ledger=ledger) == 0
    active.append('test-one')
    assert main(['reap', '--provider', 'colab', '--prefix', 'test', '--include-unledgered', '--yes'], provider=p, ledger=ledger) == 0
    assert not active

    # Use the actual serialized manifest, including SecretRegistry redaction,
    # and let the CLI construct its own provider and transport for recovery.
    manifest_path = spec.local_output_dir / 'remote_runpod_job.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['spec']['provider_options'] == {'auth_mode': '<redacted>', 'ssh_private_key': '<redacted>'}
    assert manifest['identity_file'] == str(key)
    monkeypatch.setattr(subprocess, 'run', runner)
    calls.clear()
    args = ['sync', '--manifest', str(manifest_path)]
    if auth_override:
        args += ['--colab-auth', auth_override]
    assert main(args, ledger=ledger) == 0
    assert calls
    for argv in calls:
        assert '<redacted>' not in argv
        assert argv[argv.index('-i') + 1] == str(key)
        if auth_override:
            assert argv[:3] == ['colab', '--auth', auth_override]
        else:
            assert '--auth' not in argv
    assert json.loads(manifest_path.read_text())['sync_status'] == 'succeeded'


@pytest.mark.parametrize('command,flag', [('plan', '--spec'), ('run', '--spec'), ('sync', '--manifest')])
@pytest.mark.parametrize('content', [None, 'not json', '{}'])
def test_cli_loading_errors_are_redacted_json(tmp_path, monkeypatch, capsys, command, flag, content):
    from cloudpack.cli import main
    secret = 'private-token-123'
    monkeypatch.setenv('RUNPOD_API_KEY', secret)
    path = tmp_path / secret
    if content is not None:
        path.write_text(content)
    def no_subprocess(*args, **kwargs):
        raise AssertionError('unexpected subprocess')
    monkeypatch.setattr(subprocess, 'run', no_subprocess)
    assert main([command, flag, str(path)]) == 3
    captured = capsys.readouterr()
    assert captured.err == ''
    assert set(json.loads(captured.out)) == {'error'}
    assert secret not in captured.out
    if content is None:
        assert '<redacted>' in captured.out


def test_cli_provider_initialization_error_is_json(capsys):
    from cloudpack.cli import main
    assert main(['audit', '--provider', 'colab', '--prefix', 'test', '--colab-config=-unsafe']) == 3
    captured = capsys.readouterr()
    assert captured.err == ''
    assert json.loads(captured.out) == {'error': 'invalid Colab config_path'}


def test_destroy_does_not_hide_missing_credentials():
    with pytest.raises(AuthError, match='Credentials not found'):
        ColabProvider(runner=Runner('Credentials not found; run colab login', 1)).destroy('test-one')


@pytest.mark.parametrize('path', ['-config', '--flag=value', Path('-file')])
def test_reject_option_like_operator_paths(path):
    with pytest.raises(InvalidRequest, match='config_path'):
        ColabProvider(config_path=path, runner=Runner())
    with pytest.raises(InvalidRequest, match='config_path'):
        ColabTransport('test-one', config_path=path, runner=Runner())
    with pytest.raises(ValueError, match='SSH key path'):
        ColabTransport('test-one', ssh_private_key=path, runner=Runner())


@pytest.mark.parametrize('operation', ['mkdir', 'upload', 'chmod', 'download'])
def test_transfer_errors_include_stdout(tmp_path, operation):
    def runner(argv, **kwargs):
        assert kwargs['shell'] is False
        failed = operation in argv
        return subprocess.CompletedProcess(argv, int(failed), 'transfer failed on stdout' if failed else '', '')
    transport = ColabTransport('test-one', runner=runner)
    source = tmp_path / 'source'
    source.write_text('data')
    with pytest.raises(RuntimeError, match='transfer failed on stdout'):
        if operation == 'download':
            transport.download('/content', tmp_path / 'out', files=['log'])
        else:
            transport.upload(source, '/content/file')
    if operation == 'download':
        assert not list((tmp_path / 'out').iterdir())


@pytest.mark.parametrize('floor,requested,expected', [
    (90.0, 30, 90.0), (90.0, 300, 300.0), (150.0, 30, 150.0), (2, 1, 2.0)])
def test_ssh_command_timeout_floor(floor, requested, expected):
    calls = []
    def runner(argv, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(argv, 0, '', '')
    transport = ColabTransport('test-one', runner=runner, min_command_timeout_s=floor)
    transport.run(('chmod', '600', '/content/file'), timeout_s=requested)
    assert calls[0]['timeout'] == expected
    assert isinstance(calls[0]['timeout'], float)
    assert ColabTransport('test-one').min_command_timeout_s == 90.0


@pytest.mark.parametrize('value', [True, False, 0, -1, float('nan'), float('inf'),
                                  -float('inf'), '90', None])
def test_invalid_command_timeout_floor(value):
    with pytest.raises(ValueError, match='positive finite'):
        ColabTransport('test-one', min_command_timeout_s=value)


def test_upload_caches_only_successful_parent_creation(tmp_path):
    source = tmp_path / 'source'
    source.write_text('data')
    runner = Runner('mkdir denied', 1)
    transport = ColabTransport('test-one', runner=runner)
    with pytest.raises(RuntimeError, match='mkdir denied'):
        transport.upload(source, '/content/run/first')
    assert transport._created_dirs == set()
    runner.code = 0
    runner.calls.clear()
    for path in ('/content/run/first', '/content/run/second', '/content/other/third'):
        transport.upload(source, path)
    assert [a[-1] for a in runner.calls if 'mkdir' in a] == ['/content/run', '/content/other']
    assert len([a for a in runner.calls if 'upload' in a]) == 3
    assert len([a for a in runner.calls if 'chmod' in a]) == 3
    assert transport._created_dirs == {'/content/run', '/content/other'}


@pytest.mark.parametrize('operation', ['mkdir', 'chmod', 'ready'])
@pytest.mark.parametrize('failure', ['timeout', '429 Too Many Requests', 'Connection timed out',
                                    'Connection closed', 'WebSocket failure'])
@pytest.mark.parametrize('stream', ['stdout', 'stderr'])
def test_internal_ssh_transient_retry(tmp_path, operation, failure, stream):
    source = tmp_path / 'source'
    source.write_text('data')
    attempts, sleeps = [], []
    def runner(argv, **kwargs):
        assert kwargs['timeout'] == 90.0 if 'ssh' in argv else kwargs['timeout'] == 30
        if (operation == 'ready' and 'python3' in argv) or operation in argv:
            attempts.append(argv)
            if len(attempts) == 1:
                if failure == 'timeout':
                    raise subprocess.TimeoutExpired(argv, kwargs['timeout'])
                return subprocess.CompletedProcess(argv, 255,
                    failure if stream == 'stdout' else '', failure if stream == 'stderr' else '')
        return subprocess.CompletedProcess(argv, 0, '', '')
    transport = ColabTransport('test-one', runner=runner, sleep=sleeps.append)
    if operation == 'ready':
        transport.wait_ready(timeout_s=30, poll_s=2)
    else:
        transport.upload(source, '/content/run/file', timeout_s=30)
    assert len(attempts) == 2
    assert sleeps == [2.0]


@pytest.mark.parametrize('operation', ['mkdir', 'chmod', 'ready', 'run', 'upload'])
@pytest.mark.parametrize('failure,code,retry', [
    ('timeout', None, True), ('429', 255, True), ('permission denied', 255, False),
    ('429', 1, False), ('command failed', 1, False)])
def test_ssh_retry_is_bounded_and_scoped(tmp_path, operation, failure, code, retry):
    source = tmp_path / 'source'
    source.write_text('data')
    attempts, sleeps = [], []
    def runner(argv, **kwargs):
        target = ('start' if operation == 'run' else 'python3' if operation == 'ready' else operation)
        if target in argv:
            attempts.append(argv)
            if code is None:
                raise subprocess.TimeoutExpired(argv, kwargs['timeout'])
            return subprocess.CompletedProcess(argv, code, '', failure)
        return subprocess.CompletedProcess(argv, 0, '', '')
    transport = ColabTransport('test-one', runner=runner, sleep=sleeps.append)
    if operation == 'run' and code is not None:
        assert transport.run(('supervisor', 'start')).returncode == code
    else:
        error = RuntimeError if operation == 'ready' or code is not None else subprocess.TimeoutExpired
        with pytest.raises(error):
            if operation == 'run':
                transport.run(('supervisor', 'start'))
            elif operation == 'ready':
                transport.wait_ready(timeout_s=30, poll_s=2)
            else:
                transport.upload(source, '/content/run/file')
    should_retry = retry and operation not in ('run', 'upload')
    assert len(attempts) == (2 if should_retry else 1)
    assert sleeps == ([2.0] if should_retry else [])
    if operation == 'mkdir':
        assert transport._created_dirs == set()


def test_readiness_does_not_retry_after_deadline(monkeypatch):
    now = [0.0]
    monkeypatch.setattr('cloudpack.transport.colab.time.monotonic', lambda: now[0])
    calls, sleeps = [], []
    def runner(argv, **kwargs):
        calls.append(argv)
        now[0] += kwargs['timeout']
        raise subprocess.TimeoutExpired(argv, kwargs['timeout'])
    transport = ColabTransport('test-one', runner=runner, sleep=sleeps.append)
    with pytest.raises(RuntimeError, match='Timed out waiting'):
        transport.wait_ready(timeout_s=30)
    assert len(calls) == 1
    assert sleeps == [0]
