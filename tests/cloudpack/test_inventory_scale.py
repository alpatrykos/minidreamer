"""Large inventories through the standalone supervisor and real sync transfers."""
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from cloudpack.artifacts import builtin_policy, classify
from cloudpack.lifecycle import RunController, SupervisorClient
from cloudpack.manifest import JsonManifestStore
from cloudpack.security import SecurityPolicy
from cloudpack.spec import ArtifactClass, SyncPass
from cloudpack.transport.local import LocalTransport


SUPERVISOR = Path(__file__).resolve().parents[2] / 'src/cloudpack/remote/supervisor.py'
CLASSES = (
    ArtifactClass('telemetry', ('train.log', 'logs/*', 'metrics/*')),
    ArtifactClass('final', ('checkpoints/dreamer_latest.pt', 'checkpoints/dreamer_best.pt')),
    ArtifactClass('milestones', ('checkpoints/dreamer_env_steps_*.pt',)),
    ArtifactClass('replay', ('replay/*',)),
    ArtifactClass('other', ('*',)),
)


@pytest.fixture(scope='module')
def large_run(tmp_path_factory):
    root = tmp_path_factory.mktemp('inventory')
    jobs = []
    for seed in range(3):
        name = f'seed{seed}'
        job = root / name
        for directory in ('metrics', 'checkpoints', 'replay'):
            (job / directory).mkdir(parents=True)
        for filename in ('metrics/train_metrics.jsonl', 'metrics/eval_metrics.jsonl',
                         'checkpoints/dreamer_latest.pt', 'checkpoints/dreamer_best.pt',
                         'checkpoints/dreamer_env_steps_50000.pt', 'other.txt'):
            (job / filename).write_text('data\n')
        for index in range(2501):
            (job / 'replay' / f'episode_{index:08d}.npz').write_bytes(b'replay')
        jobs.append(dict(name=name, job_dir=str(job), argv=[sys.executable, '-c', 'pass']))
    data = dict(run_dir=str(root), jobs=jobs, artifacts={'classes': [asdict(c) for c in CLASSES]})
    (root / '.cloudpack-pack.json').write_text(json.dumps(data))
    (root / 'pack_status.json').write_text(json.dumps({'jobs': [dict(name=j['name'], exit_code=0) for j in jobs]}))
    return root, data


class RecordingTransport(LocalTransport):
    def __init__(self, root):
        super().__init__(root)
        self.inventories = []
        self.fail_final = False

    def run(self, argv, **kwargs):
        # Exercise the standalone script on the interpreter running this suite.
        result = super().run([sys.executable, *argv[1:]], **kwargs)
        if argv[2] == 'inventory':
            self.inventories.append((json.loads(argv[-1]), result.stdout))
        return result

    def download(self, *args, files, **kwargs):
        if self.fail_final and any('dreamer_' in f for f in files):
            raise OSError('injected final transfer failure')
        return super().download(*args, files=files, **kwargs)


def sync_controller(large_run, tmp_path, policy_name='essential'):
    root, _ = large_run
    transport = RecordingTransport(root)
    policy = replace(builtin_policy(policy_name, classes=CLASSES), local_min_free_gb=0)
    spec = SimpleNamespace(artifacts=policy, security=SecurityPolicy(),
                           local_output_dir=tmp_path, layout=SimpleNamespace(run_dir=str(root)),
                           pack=SimpleNamespace(common_env={}, jobs=[]), provider_options={})
    controller = RunController(spec, SimpleNamespace(), transport, console=lambda _: None)
    controller.manifest = JsonManifestStore(tmp_path / 'manifest.json')
    controller.supervisor = SupervisorClient(transport, str(SUPERVISOR), str(root))
    controller.telemetry = SimpleNamespace(phase='finished',
        jobs=[SimpleNamespace(name=f'seed{i}', exit_code=0) for i in range(3)])
    controller.status, controller.code = 'succeeded', 0
    return controller, transport


def test_standalone_scoped_inventory(large_run):
    root, _ = large_run
    result = subprocess.run([sys.executable, str(SUPERVISOR), 'inventory', '--run-dir', str(root),
                             '--pass-json', json.dumps({'classes': ['telemetry', 'final']})],
                            capture_output=True, check=True, timeout=30)
    entries = json.loads(result.stdout)['entries']
    assert len(result.stdout) < 10_000
    assert len(entries) == 12
    assert {e['artifact_class'] for e in entries} == {'telemetry', 'final'}
    assert not any('/replay/' in e['path'] for e in entries)


@pytest.mark.parametrize('policy_name', ['essential', 'full'])
def test_lifecycle_sync_large_inventory(large_run, tmp_path, policy_name):
    controller, transport = sync_controller(large_run, tmp_path, policy_name)
    controller._sync()
    assert (controller.status, controller.code) == ('succeeded', 0)
    rule, response = transport.inventories[0]
    if policy_name == 'essential':
        assert rule['classes'] == ['final', 'milestones', 'telemetry']
        assert len(response.encode()) < 10_000
        assert {e['path'] for e in json.loads(response)['entries'] if e.get('sha256')} == controller.synced
        assert len(controller.synced) == 12
        assert not list(tmp_path.glob('*/replay'))
        assert not list(tmp_path.glob('*/checkpoints/dreamer_env_steps*'))
    else:
        assert rule['classes'] == ['*']
        assert SecurityPolicy().max_status_bytes < len(response.encode()) < SecurityPolicy().max_inventory_bytes
        assert len(controller.synced) == 7521
    for seed in range(3):
        for filename in ('metrics/train_metrics.jsonl', 'metrics/eval_metrics.jsonl',
                         'checkpoints/dreamer_latest.pt', 'checkpoints/dreamer_best.pt'):
            assert (tmp_path / f'seed{seed}' / filename).read_text() == 'data\n'


def test_telemetry_fallback_is_scoped_and_transfers(large_run, tmp_path):
    controller, transport = sync_controller(large_run, tmp_path)
    transport.fail_final = True
    controller._sync()
    assert controller.status == 'sync_failed'
    assert [r['classes'] for r, _ in transport.inventories] == [
        ['final', 'milestones', 'telemetry'], ['telemetry']]
    assert len(controller.synced) == 6
    assert all('/metrics/' in path for path in controller.synced)
    assert all(len(response.encode()) < 10_000 for _, response in transport.inventories)
    assert all((tmp_path / path).read_text() == 'data\n' for path in controller.synced)


def test_independent_response_and_entry_caps(large_run):
    root, _ = large_run
    transport = RecordingTransport(root)
    client = SupervisorClient(transport, str(SUPERVISOR), str(root))
    assert len(client.inventory(SyncPass(('*',))).entries) == 7521
    response = transport.inventories[-1][1]
    size = len(response.encode())
    client.security = replace(SecurityPolicy(), max_inventory_bytes=size)
    assert len(client.inventory().entries) == 7521
    client.security = replace(client.security, max_inventory_bytes=size - 1)
    with pytest.raises(ValueError, match='response exceeds size cap'):
        client.inventory()
    client.security = replace(SecurityPolicy(), max_inventory_entries=12)
    assert len(client.inventory(SyncPass(('telemetry', 'final'))).entries) == 12
    with pytest.raises(ValueError, match='inventory too large'):
        client.inventory()
    # Control responses retain their original cap even when inventory is larger.
    client.transport = SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=0, stdout=response))
    with pytest.raises(ValueError, match='response exceeds size cap'):
        client._call('status')


@pytest.mark.parametrize('value', [True, False, 0, -1, 1.5, '100', None])
def test_inventory_byte_cap_validation(value):
    with pytest.raises(ValueError, match='positive integers'):
        SecurityPolicy.from_mapping({'max_inventory_bytes': value})


def test_inventory_byte_cap_round_trip():
    policy = SecurityPolicy.from_mapping({'max_inventory_bytes': 123})
    assert policy.max_inventory_bytes == 123
    assert policy.max_status_bytes == 1 << 20
    assert SecurityPolicy.from_mapping(asdict(policy)) == policy


def test_scan_prunes_without_changing_classification(large_run, monkeypatch):
    root, data = large_run
    spec = importlib.util.spec_from_file_location('standalone_inventory', SUPERVISOR)
    remote = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(remote)
    real_walk = remote.os.walk
    visited = []

    def walk(*args, **kwargs):
        for item in real_walk(*args, **kwargs):
            visited.append(Path(item[0]))
            yield item

    monkeypatch.setattr(remote.os, 'walk', walk)
    entries = list(remote.scan(data, ['telemetry', 'final', 'other']))
    assert len(entries) == 15
    assert not any('replay' in p.parts for p in visited)
    assert all(e['artifact_class'] == classify(e['relpath'], CLASSES) for e in entries)
    # An earlier custom telemetry rule within replay must remain reachable.
    custom = json.loads(json.dumps(data))
    custom['artifacts']['classes'][0]['patterns'].append('replay/episode_00000000.npz')
    entries = list(remote.scan(custom, ['telemetry']))
    assert len(entries) == 9
    assert sum('/replay/' in e['path'] for e in entries) == 3


def test_scoped_scan_symlink_safety(tmp_path):
    spec = importlib.util.spec_from_file_location('standalone_safety', SUPERVISOR)
    remote = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(remote)
    job = tmp_path / 'job'
    job.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'secret').write_text('secret')
    (job / 'metrics').symlink_to(outside, target_is_directory=True)
    (job / 'train.log').symlink_to(outside / 'secret')
    data = dict(run_dir=str(tmp_path), jobs=[dict(name='job', job_dir=str(job))],
                artifacts={'classes': [asdict(c) for c in CLASSES]})
    assert list(remote.scan(data, ['telemetry'])) == []


def test_remote_hashes_only_files_selected_across_overlapping_passes(tmp_path, monkeypatch):
    from cloudpack.remote import supervisor
    classes = [dict(name='milestones', patterns=['step*']), dict(name='final', patterns=['final'])]
    jobs = []
    for name in ('finished', 'running'):
        directory = tmp_path / name
        directory.mkdir()
        for i in range(12):
            (directory / f'step-{i:02}').write_text('checkpoint')
        (directory / 'final').write_text('final')
        jobs.append(dict(job_dir=str(directory), name=name))
    data = dict(run_dir=str(tmp_path), jobs=jobs, artifacts=dict(classes=classes))
    hashed = []
    def digest(path):
        hashed.append(path.relative_to(tmp_path).as_posix())
        return '0' * 64
    monkeypatch.setattr(supervisor, 'digest', digest)
    codes = {'finished': 0, 'running': None}
    rule = dict(classes=['milestones', 'final'], passes=[
        dict(classes=['final']), dict(classes=['milestones'], keep_newest=1, only_unfinished_jobs=True)],
        exit_codes=codes, checksum_classes=['final', 'milestones'])
    selected = supervisor.inventory_entries(data, rule, codes)
    assert set(hashed) == {e['path'] for e in selected if 'sha256' in e} == {
        'finished/final', 'running/final', 'running/step-11'}
    assert len(hashed) == 3
