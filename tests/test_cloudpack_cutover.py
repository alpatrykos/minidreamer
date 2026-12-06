"""Offline coverage for the default-engine migration."""
import json
from pathlib import Path
import tomllib

import pytest
from packaging.requirements import Requirement
from minidreamer.remote import app, runpod
from cloudpack.providers.base import InstanceRequest
from cloudpack.providers.runpod import RunPodProvider

ROOT = Path(__file__).resolve().parents[1]


def arguments(tmp_path, name='dreamer', extra=()):
    return runpod.build_arg_parser().parse_args([
        '--remote-config', f'configs/remote/runpod_{name}.yaml',
        '--config', 'configs/dreamer/fourrooms_dreamer.yaml',
        '--output-dir', str(tmp_path), '--run-name', 'cutover', *extra])


def test_engine_selection(monkeypatch, tmp_path):
    monkeypatch.delenv('MINIDREAMER_REMOTE_ENGINE', raising=False)
    assert arguments(tmp_path).engine == 'cloudpack'
    assert arguments(tmp_path, extra=['--engine', 'legacy']).engine == 'legacy'
    monkeypatch.setenv('MINIDREAMER_REMOTE_ENGINE', 'legacy')
    assert arguments(tmp_path).engine == 'legacy'
    assert arguments(tmp_path, extra=['--engine', 'cloudpack']).engine == 'cloudpack'


@pytest.mark.parametrize('name,wall,cost,reserve', [('dreamer', 150, 2.25, 15), ('world_model', 45, .70, 10)])
@pytest.mark.parametrize('cross', [False, True])
def test_configs_and_real_payload(tmp_path, monkeypatch, capsys, name, wall, cost, reserve, cross):
    monkeypatch.chdir(ROOT)
    args = arguments(tmp_path, name, ['--dry-run', '--assume-balance-usd', '100'] +
                     (['--allow-cross-gpu-fallback'] if cross else []))
    config = runpod.load_runpod_config(args.remote_config)
    spec = app.build_run_spec(args, config, ROOT)
    assert spec.artifacts.name == 'essential'
    assert spec.artifacts.during_run_every_minutes == 10
    assert (spec.budget.max_wall_minutes, spec.budget.max_run_usd, spec.budget.sync_reserve_minutes) == (wall, cost, reserve)
    assert spec.budget.min_balance_reserve_usd == .50
    rungs = spec.fallback.expanded_rungs()
    assert [(r.gpu_type, r.container_disk_gb, r.volume_gb) for r in rungs[:2]] == [
        ('NVIDIA GeForce RTX 4090', 50, 80), ('NVIDIA GeForce RTX 4090', 30, 40)]
    assert len(rungs) == (4 if cross else 2)
    if cross:
        assert [(r.gpu_type, r.wall_time_factor) for r in rungs[2:]] == [('NVIDIA RTX A5000', 1.5), ('NVIDIA A40', 1.3)]
    def no_network(*args, **kwargs):
        pytest.fail('offline preview made a provider request')
    monkeypatch.setattr(RunPodProvider, 'request', no_network)
    assert app.run(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert {'pod_payload', 'train_script', 'jobs', 'threads_per_job', 'ladder', 'budget_plans', 'disk_preflight', 'pack'} <= report.keys()
    ttl = int(report['budget_plans'][0]['ttl_minutes'] * 60)
    request = InstanceRequest(f'{spec.name_prefix}-{spec.run_name}', rungs[0], 'SECURE', spec.image, {}, '', ttl)
    assert report['pod_payload'] == RunPodProvider.build_payload(request)
    assert report['pod_payload']['cmd'] == [RunPodProvider.boot_command(ttl)]
    assert '00-cloudpack.conf' in report['pod_payload']['cmd'][0]
    # Provisioning must use that exact builder too, verified with a fake transport.
    calls = []
    provider = RunPodProvider('')
    monkeypatch.setattr(provider, 'request', lambda *args: calls.append(args) or {'id': 'offline'})
    request = InstanceRequest(request.name, request.rung, request.security_tier, request.image, {}, 'ssh-ed25519 AAAA', ttl)
    provider.create(request)
    assert calls == [('POST', '/pods', provider.build_payload(request))]


@pytest.mark.parametrize('pip_args,expected', [(['-e', '.', '--no-deps'], ('-e', '.', '--no-deps')),
    ('-e . --find-links "wheel dir"', ('-e', '.', '--find-links', 'wheel dir'))])
def test_remote_setup_overrides(tmp_path, pip_args, expected):
    spec = app.build_run_spec(arguments(tmp_path), {'remote': {'pip_install_args': pip_args,
        'python': 'python3.11', 'python_bin': 'python3.12'}}, ROOT)
    assert spec.pack.setup[0] == ('python3.12', '-m', 'venv', '--system-site-packages', '.venv')
    assert spec.pack.setup[1] == (app.PY, '-m', 'pip', 'install', *expected)


def test_remote_setup_defaults_and_legacy_python(tmp_path):
    assert app.build_run_spec(arguments(tmp_path), {}, ROOT).pack.setup == app.SETUP
    spec = app.build_run_spec(arguments(tmp_path), {'remote': {'python': 'python3.12'}}, ROOT)
    assert spec.pack.setup[0][0] == 'python3.12'


@pytest.mark.parametrize('remote', [{'pip_install_args': None}, {'pip_install_args': [1]},
    {'pip_install_args': {}}, {'pip_install_args': '"unclosed'}, {'python_bin': None}, {'python_bin': ''}])
def test_invalid_remote_setup(tmp_path, remote):
    with pytest.raises(ValueError):
        app.build_run_spec(arguments(tmp_path), {'remote': remote}, ROOT)


def test_dependency_cap_accepts_pod_torch():
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    deps = {r.name: r for r in map(Requirement, project['dependencies'])}
    assert str(deps['stable-baselines3'].specifier) == '<2.9,>=2.3.0'
    assert deps['torch'].specifier.contains('2.8.0.dev20250319+cu128', prereleases=True)
    assert 'torchvision' not in deps
    assert project['requires-python'] == '>=3.11,<3.13'
