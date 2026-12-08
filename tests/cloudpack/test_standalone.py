from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from cloudpack.artifacts import InventoryEntry
from cloudpack.attestation import attest
from cloudpack.cli import main
from cloudpack.lifecycle import RunController
from cloudpack.manifest import RunLedger
from cloudpack.providers.base import InstanceRequest, SshEndpoint
from cloudpack.providers.fake import LocalFakeProvider
from cloudpack.smoke import smoke_spec
from cloudpack.spec import ArtifactSyncPolicy, BudgetPolicy, ResourceRung
from cloudpack.sync import download_artifacts
from cloudpack.transport.base import CommandResult
from cloudpack.transport.colab import ColabTransport
from cloudpack.transport.local import LocalTransport
from cloudpack.transport.ssh import OpenSshTransport


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = 'remote_runpod_job.json'


def command(*args, home):
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'HOME': str(home), 'PYTHONDONTWRITEBYTECODE': '1'}
    env.pop('RUNPOD_API_KEY', None)
    return subprocess.run([sys.executable, '-m', 'cloudpack', *map(str, args)], cwd=home, env=env,
                          capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize('steps', [(), (2,)])
def test_keyless_cli(tmp_path, steps):
    home = tmp_path / 'home'
    home.mkdir()
    out = tmp_path / 'output with spaces'
    args = ['--provider', 'fake', '--smoke', '--output-dir', out, '--strict-gpu-attestation']
    if steps:
        args += ['--sync-replay-at-step', '2']
    preview = command('plan', *args, home=home)
    assert preview.returncode == 0, preview.stdout
    plan = json.loads(preview.stdout)['budget_plans'][0]
    assert plan['worst_case_usd'] == 0
    assert plan['prices_as_of'] is None and plan['price_source'] == 'declared'
    result = command('run', *args, home=home)
    assert result.returncode == 0, (result.stdout, result.stderr)
    state = command('status', '--provider', 'fake', '--run-dir', out, home=home)
    data = json.loads(state.stdout)
    assert state.returncode == 0 and data['exit_code'] == 0
    assert data['spec']['ssh_private_key'] == '<redacted>'
    assert list(dict.fromkeys(e['state'] for e in data['events'])) == [
        'PLAN', 'PREFLIGHT', 'PROVISION', 'CONNECT', 'UPLOAD', 'EXECUTE', 'SYNC', 'TEARDOWN', 'AUDIT']
    observation = data['gpu_attestation']
    assert observation['source'] == 'simulated' and observation['strict'] and observation['matched']
    assert observation['observed_gpus'] == [dict(name='Cloudpack Test GPU', memory_mb=1024, driver='simulated')]
    assert data['execute_seconds'] > 0 and data['setup_seconds'] > 0
    assert data['prices_as_of'] == data['budget_plan']['prices_as_of']
    assert data['sync_checksum_verified'] and data['sync_checksum_mismatches'] == []
    assert data['teardown_verified'] and data['audit'] == {'active_count': 0, 'ids': []}
    for path, digest in data['sync_sha256'].items():
        target = out / path
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700
    assert data['sync_verified_file_count'] == len(data['sync_sha256']) == 5 + len(steps) * 2
    snapshots = sorted(out.glob('*/replay/*'))
    assert len(snapshots) == len(steps) * 2
    for path in snapshots:
        assert path.name == 'step-2.tar'
        with tarfile.open(path) as archive:
            checkpoint = json.load(archive.extractfile('checkpoint.json'))
            replay = json.load(archive.extractfile('replay.json'))
        assert checkpoint == json.loads((path.parents[1] / 'result.json').read_text())
        assert sum(replay) == checkpoint['total']
    audit = command('audit', '--provider', 'fake', '--prefix', 'cloudpack', '--output-dir', out, home=home)
    assert audit.returncode == 0 and json.loads(audit.stdout)['active_count'] == 0
    assert list(home.iterdir()) == []
    assert not list((out / '.cloudpack/instances').iterdir())
    gone = command('sync', '--provider', 'fake', '--manifest', out / MANIFEST, home=home)
    assert gone.returncode == 3 and 'no longer active' in gone.stdout
    before = (out / MANIFEST).read_bytes()
    assert command('run', *args, home=home).returncode == 2
    assert (out / MANIFEST).read_bytes() == before


def test_reap_uses_only_selected_fake_account(tmp_path):
    spec = smoke_spec(tmp_path / 'one')
    request = InstanceRequest('cloudpack-test', spec.fallback.ladder[0], 'LOCAL', 'fake', {}, '', 30)
    first, second = [LocalFakeProvider(tmp_path / name) for name in ('one', 'two')]
    ids = [p.create(request).id for p in (first, second)]
    args = ['--provider', 'fake', '--prefix', 'cloudpack', '--output-dir', str(first.output)]
    assert main(['audit', *args]) == 1
    assert main(['reap', *args, '--yes', '--include-unledgered']) == 0
    assert not first.list_instances()
    assert second.list_instances()[0].id == ids[1]


def test_cli_sync_recovers_from_active_fake_instance(tmp_path, monkeypatch):
    original = LocalFakeProvider.destroy
    def recover(provider, instance_id):
        result = tmp_path / 'alpha/result.json'
        result.unlink()
        args = ['sync', '--provider', 'fake', '--manifest', str(tmp_path / MANIFEST)]
        before = (tmp_path / MANIFEST).read_bytes()
        assert json.loads(before)['sync_status'] == 'succeeded'
        assert main([*args, '--sync-replay-on-wall-stop']) == 2
        assert (tmp_path / MANIFEST).read_bytes() == before
        assert main([*args, '--sync-replay-at-step', '2']) == 0
        assert {p.parent.parent.name for p in tmp_path.glob('*/replay/step-2.tar')} == {'alpha', 'beta'}
        assert result.is_file()
        assert json.loads((tmp_path / MANIFEST).read_text())['sync_checksum_verified']
        original(provider, instance_id)
    monkeypatch.setattr(LocalFakeProvider, 'destroy', recover)
    assert main(['run', '--smoke', '--output-dir', str(tmp_path)]) == 0


def test_fake_control_paths_and_workload_are_confined(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    out = tmp_path / 'fake'
    out.mkdir()
    (out / '.cloudpack').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='unsafe'):
        LocalFakeProvider(out)
    (out / '.cloudpack').unlink()
    spec = smoke_spec(out)
    provider = LocalFakeProvider(out)
    job = replace(spec.pack.jobs[0], argv=('touch', str(outside / 'executed')))
    controller = RunController(replace(spec, pack=replace(spec.pack, jobs=(job,))), provider,
                               ledger=RunLedger(out / '.cloudpack/ledger.jsonl'))
    result = controller.run()
    assert result.exit_code == 3 and result.manifest['teardown_verified']
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize('factor', [0.99, float('nan'), float('inf'), True])
def test_invalid_worst_case_factor(factor):
    with pytest.raises(ValueError):
        BudgetPolicy(12, 4, worst_case_wall_time_factor=factor).validate()


def test_budget_separates_setup_slowdown_and_sync():
    policy = BudgetPolicy(90, 8, sync_reserve_minutes=10, setup_budget_minutes=20,
                          worst_case_wall_time_factor=2, assumed_balance_usd=100)
    exact = policy.plan(hourly_usd=1, expected_minutes=20, wall_time_factor=1.5)
    assert exact.refusal is None and exact.job_stop_minutes == 60
    assert exact.expected_usd == pytest.approx(50 / 60)
    assert policy.plan(hourly_usd=1, expected_minutes=20.01, wall_time_factor=1.5).refusal == 'worst-case duration exceeds TTL'
    legacy = BudgetPolicy(90, 8, sync_reserve_minutes=10, assumed_balance_usd=100)
    assert legacy.plan(hourly_usd=1, expected_minutes=80).job_stop_minutes == 80
    assert legacy.plan(hourly_usd=1, expected_minutes=81).refusal == 'expected duration exceeds TTL'
    assert legacy.plan(hourly_usd=1, expected_minutes=10, prices_as_of='2026-01-05').prices_as_of == '2026-01-05'
    with pytest.raises(ValueError):
        ResourceRung('L4', prices_as_of='not a date').validate()


def test_run_refuses_worst_case_before_create(tmp_path):
    assert main(['run', '--smoke', '--output-dir', str(tmp_path), '--worst-case-wall-time-factor', '6']) == 2
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert manifest['events'][-1]['budget_plans'][0]['refusal'] == 'worst-case duration exceeds TTL'
    assert 'instance' not in manifest


def test_setup_overrun_starts_no_jobs(tmp_path):
    assert main(['run', '--smoke', '--setup-budget-minutes', '0.000001', '--output-dir', str(tmp_path)]) == 1
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert manifest['status'] == 'setup_budget_exceeded'
    assert manifest['execute_seconds'] == 0 and manifest['setup_seconds'] > 0
    assert not (tmp_path / 'alpha/result.json').exists()
    assert manifest['teardown_verified']


def test_gpu_mismatch_skips_upload_and_hold(tmp_path):
    provider = LocalFakeProvider(tmp_path)
    spec = smoke_spec(tmp_path)
    spec = replace(spec, keep_instance_minutes=1, strict_gpu_attestation=True,
                   fallback=replace(spec.fallback, ladder=(ResourceRung('RTX 4090', declared_hourly_usd=0),)))
    controller = RunController(spec, provider, ledger=RunLedger(tmp_path / 'ledger'),
                               sleep=lambda _: pytest.fail('unexpected wait'))
    result = controller.run()
    assert (result.status, result.exit_code) == ('gpu_attestation_failed', 3)
    assert result.manifest['gpu_attestation']['matched'] is False
    assert result.manifest['teardown_verified'] and not provider.list_instances()
    assert not any(e['state'] in ('UPLOAD', 'HOLD') for e in result.manifest['events'])


@pytest.mark.parametrize('wanted,actual,matched', [
    ('NVIDIA GeForce RTX 4090', 'RTX 4090', True), ('L4', 'L40', False), ('L4', 'RTX 4090', False),
    ('A100', 'NVIDIA A100-SXM4-40GB', True), ('RTX 4090', 'RTX 4090 Laptop GPU', False)])
def test_gpu_observation_and_count(wanted, actual, matched):
    provider = SimpleNamespace(name='runpod')
    transport = SimpleNamespace(run=lambda *a, **k: CommandResult(0, f'{actual}, 24000, 555.0', ''))
    observation = attest(provider, transport, 'pod', ResourceRung(wanted), strict=True)
    assert observation['matched'] is matched
    assert observation['observed_gpus'][0]['driver'] == '555.0'
    assert not attest(provider, transport, 'pod', ResourceRung(wanted, gpu_count=2), strict=True)['matched']


@pytest.mark.parametrize('name', ['fake', 'colab', 'runpod'])
def test_simulated_driver_is_only_trusted_on_fake(name):
    transport = SimpleNamespace(run=lambda *a, **k: CommandResult(0, 'L4, 24000, simulated', ''))
    observation = attest(SimpleNamespace(name=name), transport, 'test', ResourceRung('L4'), strict=True)
    assert observation['matched'] is (name == 'fake')
    assert observation['source'] == ('simulated' if name == 'fake' else 'unavailable')


def test_gpu_provider_fallback_has_no_invented_fields():
    provider = SimpleNamespace(name='colab', get=lambda _: SimpleNamespace(raw={'hardware': 'L4'}))
    transport = SimpleNamespace(run=lambda *a, **k: CommandResult(127, '', 'not installed'))
    observation = attest(provider, transport, 'colab', ResourceRung('RTX 4090'), strict=False)
    assert observation['source'] == 'provider_unverified' and not observation['matched']
    assert observation['observed_gpus'] == [dict(name='L4', driver=None, memory_mb=None)]
    provider.get = lambda _: SimpleNamespace(raw={'requested_gpu': 'RTX 4090'})
    assert not attest(provider, transport, 'colab', ResourceRung('RTX 4090'), strict=True)['matched']


@pytest.mark.parametrize('provider_name,raw', [
    ('colab', {'hardware': 'L4'}),
    ('runpod', {'gpu': {'displayName': 'L4', 'count': 1}})])
def test_strict_gpu_probe_failure_tears_down_despite_matching_label(tmp_path, monkeypatch, provider_name, raw):
    from cloudpack.transport.fake import FakeTransport
    provider = LocalFakeProvider(tmp_path)
    provider.name = provider_name
    get = provider.get
    monkeypatch.setattr(provider, 'get', lambda key: replace(get(key), raw=raw))
    monkeypatch.setattr(FakeTransport, 'run', lambda *args, **kw: CommandResult(127, None, 'no driver'))
    spec = smoke_spec(tmp_path)
    spec = replace(spec, strict_gpu_attestation=True, keep_instance_minutes=1,
                   fallback=replace(spec.fallback, ladder=(ResourceRung('L4', declared_hourly_usd=0),)))
    ledger = RunLedger(tmp_path / 'ledger')
    result = RunController(spec, provider, ledger=ledger, sleep=lambda _: pytest.fail('unexpected wait')).run()
    assert (result.status, result.exit_code) == ('gpu_attestation_failed', 3)
    observation = result.manifest['gpu_attestation']
    assert not observation['matched'] and observation['source'] == 'unavailable'
    assert result.manifest['teardown_verified'] and not provider.list_instances() and not ledger.open_entries()
    assert not any(e['state'] in ('UPLOAD', 'HOLD') for e in result.manifest['events'])


@pytest.mark.parametrize('raw,expected', [
    # Hardware fields retained from a recorded RunPod GET response.
    ({'gpu': {'count': 1, 'id': 'NVIDIA GeForce RTX 4090', 'memory': 31, 'vcpuCount': 12},
      'runtime': {'gpus': [{'memoryUtil': 0, 'util': 0}]}}, ['NVIDIA GeForce RTX 4090']),
    ({'gpu': {'displayName': 'L4', 'count': 2}}, ['L4', 'L4']),
    ({'runtime': {'gpus': [{'displayName': 'L4'}]}}, ['L4'])])
def test_runpod_reported_names_are_always_unverified(raw, expected):
    provider = SimpleNamespace(name='runpod', get=lambda _: SimpleNamespace(raw=raw))
    transport = SimpleNamespace(run=lambda *a, **k: CommandResult(0, None, ''))
    result = attest(provider, transport, 'pod', ResourceRung(expected[0], gpu_count=len(expected)), strict=False)
    assert result['source'] == 'provider_unverified' and not result['matched']
    assert result['observed_gpus'] == [dict(name=name, memory_mb=None, driver=None) for name in expected]


@pytest.mark.parametrize('wanted,model,match', [
    ('V100', 'Tesla V100-SXM2-16GB', True),
    ('G4', 'NVIDIA RTX PRO 6000 Blackwell Server Edition', True),
    ('G4', 'NVIDIA RTX 6000 Ada Generation', False),
    ('NVIDIA', 'Tesla', False)])
def test_probe_warnings_blanks_and_family_names(wanted, model, match):
    probe = CommandResult(0, f'Warning: persistence mode disabled\n{model}, 1024, 570.1\n\n', '')
    transport = SimpleNamespace(run=lambda *a, **k: probe)
    result = attest(SimpleNamespace(name='colab'), transport, 'pod', ResourceRung(wanted), strict=True)
    assert result['matched'] == match


def test_cpu_rung_has_no_gpu_attestation():
    result = attest(SimpleNamespace(name='colab'), None, 'pod', ResourceRung('CPU'), strict=True)
    assert not result['matched'] and result['source'] == 'not_applicable'


def test_non_strict_gpu_mismatch_warns_and_continues(tmp_path):
    output = []
    spec = smoke_spec(tmp_path)
    spec = replace(spec, fallback=replace(spec.fallback, ladder=(ResourceRung('L4', declared_hourly_usd=0),)))
    result = RunController(spec, LocalFakeProvider(tmp_path), console=output.append, poll_interval=.02).run()
    assert result.exit_code == 0
    assert any('GPU attestation warning' in line and 'L4' in line and 'Cloudpack Test GPU' in line for line in output)


@pytest.mark.parametrize('offline,quote,declared,stamp,source', [
    (False, 0.69, 0.1, '2025-01-01', 'observed'),
    (False, None, 0.1, '2025-01-01', 'declared'),
    (True, None, 0.1, None, 'declared'),
    (True, None, None, '2025-01-01', 'fallback')])
def test_price_provenance(tmp_path, offline, quote, declared, stamp, source):
    spec = smoke_spec(tmp_path)
    rung = ResourceRung('L4', declared_hourly_usd=declared, prices_as_of=stamp)
    spec = replace(spec, fallback=replace(spec.fallback, max_hourly_usd=1, ladder=(rung,)))
    provider = LocalFakeProvider(tmp_path)
    provider.quote = lambda *a: quote
    today = datetime.now(timezone.utc).date().isoformat()
    _, _, report = RunController(spec, provider).preflight(tmp_path, offline=offline)
    plan = report['budget_plans'][0]
    assert plan['price_source'] == source
    assert plan['prices_as_of'] == {'observed': today, 'declared': stamp, 'fallback': None}[source]
    assert plan['hourly_usd'] == {'observed': quote, 'declared': declared, 'fallback': 1}[source]


def test_future_price_date_is_refused():
    with pytest.raises(ValueError, match='future'):
        ResourceRung('L4', prices_as_of='9999-12-31').validate()


@pytest.mark.parametrize('backend', ['ssh', 'colab', 'local'])
def test_private_publish_after_permissive_transfer(tmp_path, backend):
    filename = 'job/nested/final'
    content = b'checkpoint'
    def permissive(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        path.chmod(0o666)
    if backend == 'ssh':
        def runner(argv, **kwargs):
            if '--help' not in argv:
                permissive(Path(argv[-1]) / filename)
            return subprocess.CompletedProcess(argv, 0, '--protect-args', '')
        key = tmp_path / 'key'
        key.touch(mode=0o600)
        transport = OpenSshTransport(SshEndpoint('127.0.0.1'), key, run_dir=tmp_path, runner=runner)
        remote = '/workspace'
    elif backend == 'colab':
        def runner(argv, **kwargs):
            permissive(Path(argv[-1]))
            return subprocess.CompletedProcess(argv, 0, '', '')
        transport = ColabTransport('session', runner=runner)
        remote = '/content'
    else:
        transport = LocalTransport(tmp_path / 'remote')
        remote = str(transport.root)
        permissive(transport.root / filename)
    out = tmp_path / 'out'
    out.mkdir()
    out.chmod(0o755)
    entry = InventoryEntry(filename, len(content), 'job', sha256=hashlib.sha256(content).hexdigest())
    download_artifacts(transport, remote, out, [entry], checksummed={filename}, during_run=False,
                       compress=False, timeout_s=10)
    assert (out / filename).read_bytes() == content
    assert stat.S_IMODE((out / filename).stat().st_mode) == 0o600
    for path in ('.', 'job', 'job/nested'):
        assert stat.S_IMODE((out / path).stat().st_mode) == 0o700


@pytest.mark.parametrize('corruption', ['same-size', 'truncated', 'missing-digest'])
def test_corrupt_delivery_fails_before_publication(tmp_path, monkeypatch, corruption):
    from cloudpack.transport.fake import FakeTransport
    original_download, original_run = FakeTransport.download, FakeTransport.run
    def download(self, remote, local, **kwargs):
        result = original_download(self, remote, local, **kwargs)
        target = Path(local) / 'alpha/result.json'
        if target.exists() and corruption != 'missing-digest':
            target.write_bytes(b'!' * (target.stat().st_size if corruption == 'same-size' else 1))
        return result
    def run(self, argv, **kwargs):
        result = original_run(self, argv, **kwargs)
        if 'inventory' in argv and corruption == 'missing-digest':
            data = json.loads(result.stdout)
            for entry in data['entries']:
                if entry['path'] == 'alpha/result.json':
                    entry.pop('sha256')
            return CommandResult(0, json.dumps(data), '')
        return result
    monkeypatch.setattr(FakeTransport, 'download', download)
    monkeypatch.setattr(FakeTransport, 'run', run)
    assert main(['run', '--smoke', '--output-dir', str(tmp_path)]) == 3
    data = json.loads((tmp_path / MANIFEST).read_text())
    assert data['status'] == 'sync_failed' and data['sync_checksum_verified'] is False
    assert data['sync_checksum_mismatches'] == ['alpha/result.json']
    assert not (tmp_path / 'alpha/result.json').exists()
    assert data['sync_verified_file_count'] == 3 and data['teardown_verified']


def test_missing_replay_snapshot_is_required(tmp_path, capsys):
    assert main(['run', '--smoke', '--output-dir', str(tmp_path), '--sync-replay-at-step', '3']) == 3
    outcome = json.loads(capsys.readouterr().out)
    assert outcome['status'] == 'sync_failed' and outcome['error'] == 'missing replay bundle: alpha/replay/step-3.tar'
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert manifest['status'] == 'sync_failed' and not manifest['sync_checksum_verified']
    assert manifest['sync_verified_file_count'] == 5 and not list(tmp_path.glob('*/replay'))


def test_final_sync_rejects_corrupt_requested_replay(tmp_path, monkeypatch):
    from cloudpack.transport.fake import FakeTransport
    download = FakeTransport.download

    def corrupt(transport, remote, local, **kwargs):
        result = download(transport, remote, local, **kwargs)
        if 'alpha/replay/step-2.tar' in kwargs['files']:
            with (Path(local) / 'alpha/replay/step-2.tar').open('r+b') as stream:
                stream.write(b'!')
        return result

    monkeypatch.setattr(FakeTransport, 'download', corrupt)
    assert main(['run', '--smoke', '--output-dir', str(tmp_path), '--sync-replay-at-step', '2']) == 3
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert manifest['sync_status'] == 'sync_failed' and manifest['teardown_verified']
    assert manifest['sync_checksum_mismatches'] == ['alpha/replay/step-2.tar']
    assert not list(tmp_path.glob('*/replay/step-2.tar'))


@pytest.mark.parametrize('steps', [[0], [-1], [1, 1], [True], list(range(1, 66))])
def test_replay_milestone_validation(tmp_path, steps):
    data = asdict(smoke_spec(tmp_path).artifacts)
    with pytest.raises(ValueError):
        ArtifactSyncPolicy.from_mapping({**data, 'replay_sync_milestones': steps})


@pytest.mark.parametrize('args,reason', [
    (['--worst-case-wall-time-factor', 'nan'], 'worst_case_wall_time_factor'),
    (['--worst-case-wall-time-factor', '6'], 'worst-case duration exceeds TTL'),
    (['--setup-budget-minutes', '-1'], 'setup_budget_minutes')])
def test_cli_run_reports_refusals(tmp_path, capsys, args, reason):
    assert main(['run', '--smoke', '--output-dir', str(tmp_path), *args]) == 2
    result = json.loads(capsys.readouterr().out)
    assert (result['status'], result['exit_code']) == ('refused', 2)
    assert reason in result['error']


@pytest.mark.parametrize('directory', ['sticky', 'root'])
def test_run_refuses_shared_output_directory_before_account_creation(tmp_path, capsys, monkeypatch, directory):
    target = tmp_path if directory == 'sticky' else Path(tmp_path.anchor)
    if directory == 'sticky':
        target.chmod(0o1777)
    monkeypatch.setattr(os, 'fchmod', lambda *args: pytest.fail('refusal must precede chmod'))
    mode = stat.S_IMODE(target.stat().st_mode)
    assert main(['run', '--smoke', '--output-dir', str(target)]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report == {'status': 'refused', 'exit_code': 2,
                      'error': 'choose a private output directory inside the shared directory'}
    assert stat.S_IMODE(target.stat().st_mode) == mode
    assert not list(tmp_path.iterdir())


def test_fake_plan_and_audit_leave_no_account(tmp_path, capsys):
    out = tmp_path / 'missing' / 'output'
    assert main(['plan', '--smoke', '--output-dir', str(out)]) == 0
    capsys.readouterr()
    assert main(['audit', '--provider', 'fake', '--prefix', 'cloudpack', '--output-dir', str(out)]) == 0
    assert json.loads(capsys.readouterr().out)['active_count'] == 0
    LocalFakeProvider(out).destroy('fake-' + '0' * 32)
    assert not out.parent.exists()


def test_fake_accepts_system_temp_alias_but_refuses_nested_links(tmp_path):
    from cloudpack.security import local_path
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        target = Path(temporary).resolve()
        if target.is_relative_to('/private/var') and Path('/var').is_symlink():
            path = Path('/var') / target.relative_to('/private/var')
        else:
            path = target
        assert LocalFakeProvider(path).output == local_path(path) == target
        (path / 'alias').symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(ValueError, match='unsafe'):
            LocalFakeProvider(path / 'alias' / 'child')
        assert not (tmp_path / 'child').exists()


def test_smoke_job_never_publishes_incomplete_tar(tmp_path, monkeypatch):
    from cloudpack.remote import smoke_job
    addfile = tarfile.TarFile.addfile
    def interrupt(archive, member, *args):
        assert not (tmp_path / 'replay/step-1.tar').exists()
        if member.name == 'replay.json':
            raise OSError('simulated interruption')
        return addfile(archive, member, *args)
    monkeypatch.setattr(tarfile.TarFile, 'addfile', interrupt)
    with pytest.raises(OSError, match='interruption'):
        smoke_job.main(tmp_path)
    assert list((tmp_path / 'replay').iterdir()) == []


def test_readme_example_is_a_runnable_spec(tmp_path, capsys):
    readme = (ROOT / 'src/cloudpack/README.md').read_text()
    raw = readme.split('```json\n', 1)[1].split('\n```', 1)[0]
    assert main(['plan', '--spec', raw, '--output-dir', str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)['budget_plans'][0]['refusal'] is None
    assert main(['run', '--spec', raw, '--output-dir', str(tmp_path)]) == 0
    assert (tmp_path / 'example/result.json').is_file()


def test_rsync_resumes_private_partial_and_delta_matches_published_basis(tmp_path):
    import re
    import shlex
    import shutil
    if not shutil.which('rsync'):
        pytest.skip('local rsync required to measure matched bytes')
    source, output = tmp_path / 'source', tmp_path / 'out'
    source.mkdir()
    output.mkdir()
    previous = os.urandom(1024 * 1024)
    partial = previous + b'new blocks'
    complete = partial + b'last block'
    (source / 'checkpoint').write_bytes(complete)
    (output / 'checkpoint').write_bytes(previous)
    # Replace SSH by a direct, pipe-connected local rsync sender.
    shim = tmp_path / 'local-rsh'
    shim.write_text('#!/bin/sh\nif [ "$1" = "-l" ]; then shift 2; fi\nshift\nexec "$@"\n')
    shim.chmod(0o700)
    key = tmp_path / 'key'
    key.touch(mode=0o600)
    attempts = []
    def runner(argv, **kwargs):
        if '--help' in argv or '--version' in argv:
            return subprocess.run(argv, **kwargs)
        path = Path(argv[-1]) / 'checkpoint'
        attempts.append(path)
        assert (output / 'checkpoint').read_bytes() == previous
        if len(attempts) == 1:
            assert path.read_bytes() == previous
            path.write_bytes(partial)
            raise subprocess.TimeoutExpired(argv, 1)
        assert path == attempts[0] and path.read_bytes() == partial
        argv = [*argv[:1], '--stats', *argv[1:]]
        argv[argv.index('-e') + 1] = shlex.quote(str(shim))
        result = subprocess.run(argv, env={**os.environ, 'LC_ALL': 'C'}, **kwargs)
        matched = re.search(r'Matched data:\s*([\d,]+)', result.stdout)
        assert matched and int(matched[1].replace(',', '')) >= len(previous) - 8192, result.stdout
        return result
    transport = OpenSshTransport(SshEndpoint('localhost'), key, run_dir=tmp_path, runner=runner)
    entry = InventoryEntry('checkpoint', len(complete), 'one', sha256=hashlib.sha256(complete).hexdigest())
    download_artifacts(transport, str(source), output, [entry], checksummed={'checkpoint'},
                       during_run=False, compress=False, timeout_s=10, attempts=2)
    assert len(attempts) == 2 and (output / 'checkpoint').read_bytes() == complete
    assert stat.S_IMODE((output / 'checkpoint').stat().st_mode) == 0o600


def test_rsync_rejects_link_in_partial_before_chmod(tmp_path):
    key, outside = tmp_path / 'key', tmp_path / 'outside'
    key.touch(mode=0o600)
    outside.write_bytes(b'outside')
    outside.chmod(0o644)
    def runner(argv, **kw):
        if '--help' not in argv:
            (Path(argv[-1]) / 'result').symlink_to(outside)
        return subprocess.CompletedProcess(argv, 0, '', '')
    transport = OpenSshTransport(SshEndpoint('localhost'), key, run_dir=tmp_path, runner=runner)
    with pytest.raises(ValueError, match='symlink'):
        transport.download('/remote', tmp_path / 'out', files=['result'])
    assert stat.S_IMODE(outside.stat().st_mode) == 0o644
    assert not (tmp_path / 'out/result').exists()
