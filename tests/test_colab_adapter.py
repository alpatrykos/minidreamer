"""Colab adapter previews must never invoke provider commands."""
import json
from pathlib import Path
import pytest
from minidreamer.remote.runpod import build_arg_parser
from minidreamer.remote.app import build_run_spec, run


@pytest.mark.parametrize('provider,default_python,venv_flags', [
    ('colab', 'python3', ('--without-pip',)),
    ('runpod', 'python3.11', ()),
])
@pytest.mark.parametrize('python_override', [None, 'python3.12'])
def test_provider_venv_setup(tmp_path, provider, default_python, venv_flags, python_override):
    args = build_arg_parser().parse_args([
        '--remote-config', 'configs/remote/colab_dreamer.yaml',
        '--config', 'configs/dreamer/fourrooms_dreamer.yaml',
        '--output-dir', str(tmp_path), '--run-name', 'setup-preview',
    ])
    config = {'provider': provider}
    if python_override:
        config['remote'] = {'python_bin': python_override}
    spec = build_run_spec(args, config, Path.cwd())
    assert spec.pack.setup[0] == (
        python_override or default_python, '-m', 'venv', '--system-site-packages',
        *venv_flags, '.venv',
    )
    assert spec.pack.setup[1] == ('.venv/bin/python', '-m', 'pip', 'install', '-e', '.')


@pytest.mark.parametrize('cross', [False, True])
def test_colab_dry_run(tmp_path, monkeypatch, capsys, cross):
    monkeypatch.delenv('RUNPOD_API_KEY', raising=False)
    def forbidden(*args, **kwargs):
        raise AssertionError('live Colab call')
    monkeypatch.setattr('cloudpack.providers.colab.ColabProvider._call', forbidden)
    args = build_arg_parser().parse_args(['--remote-config', 'configs/remote/colab_dreamer.yaml',
        '--config', 'configs/dreamer/fourrooms_dreamer.yaml', '--output-dir', str(tmp_path),
        '--run-name', 'preview', '--dry-run'] + (['--allow-cross-gpu-fallback'] if cross else []))
    assert run(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['provider'] == 'colab'
    assert report['colab_create_argv'] == ['colab', 'new', '-s', 'minidreamer-colab-preview', '--gpu', 'L4']
    assert len(report['ladder']) == (2 if cross else 1)
    assert all(p['refusal'] is None and p['worst_case_usd'] == 0 and p['ttl_minutes'] == 150 for p in report['budget_plans'])
    assert report['pack']['setup'][0][0] == 'python3'
    assert report['train_script'] == 'src/train_dreamer.py'
    assert report['jobs'] and 'threads_per_job' in report


@pytest.mark.parametrize('timeout', [None, 180, 0.5])
def test_colab_allocation_timeout_yaml_wiring(tmp_path, monkeypatch, capsys, timeout):
    from cloudpack.providers.colab import ColabProvider
    from minidreamer.remote import runpod
    config = runpod.load_runpod_config('configs/remote/colab_dreamer.yaml')
    assert config['colab']['allocation_timeout_seconds'] == 600
    config['colab'] = {} if timeout is None else {'allocation_timeout_seconds': timeout}
    monkeypatch.setattr(runpod, 'load_runpod_config', lambda _: config)
    original = ColabProvider.__init__
    observed = []
    def initialize(self, **kwargs):
        observed.append(kwargs['allocation_timeout_s'])
        original(self, **kwargs)
    monkeypatch.setattr(ColabProvider, '__init__', initialize)
    args = build_arg_parser().parse_args(['--remote-config', 'configs/remote/colab_dreamer.yaml',
        '--config', 'configs/dreamer/fourrooms_dreamer.yaml', '--output-dir', str(tmp_path),
        '--run-name', 'timeout-preview', '--dry-run'])
    assert run(args) == 0
    assert observed == [timeout]
