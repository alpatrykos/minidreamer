"""Colab adapter previews must never invoke provider commands."""
import json
from pathlib import Path
import pytest
from minidreamer.remote.runpod import build_arg_parser
from minidreamer.remote.app import run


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
