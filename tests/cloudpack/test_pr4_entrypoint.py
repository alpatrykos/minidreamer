"""Package entrypoint checks with no network or ML dependencies."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('args', [[], ['audit'], ['plan'], ['reap']])
def test_module_help(args, tmp_path):
    result = subprocess.run([sys.executable, '-m', 'cloudpack', *args, '--help'],
        cwd=tmp_path, env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'usage: cloudpack' in result.stdout


def test_module_audit_offline(monkeypatch, tmp_path, capsys):
    import runpy
    from cloudpack import cli
    from cloudpack.manifest import RunLedger
    from cloudpack.providers.runpod import RunPodProvider
    monkeypatch.setattr(cli, 'RunLedger', lambda **kwargs: RunLedger(tmp_path / 'ledger.jsonl', **kwargs))
    monkeypatch.setattr(RunPodProvider, 'list_instances', lambda self, prefix: [])
    monkeypatch.setattr(sys, 'argv', ['cloudpack', 'audit', '--prefix', 'cutover', '--json'])
    with pytest.raises(SystemExit) as result:
        runpy.run_module('cloudpack', run_name='__main__')
    assert result.value.code == 0
    assert json.loads(capsys.readouterr().out)['active_count'] == 0
