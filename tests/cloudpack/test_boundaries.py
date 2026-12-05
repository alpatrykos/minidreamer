"""Import and compatibility contracts, runnable without ML dependencies."""
import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest

from cloudpack import security, snapshot
from cloudpack.providers import runpod as provider
from cloudpack.transport import ssh
from minidreamer.remote import runpod

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = {"minidreamer", "torch", "numpy", "yaml", "pickle"}


def test_stdlib_import_and_unsafe_primitive_boundaries():
    for path in (ROOT / "src/cloudpack").rglob("*.py"):
        tree = ast.parse(path.read_text())
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for name in node.names:
                    root = name.name.split(".")[0]
                    assert root not in FORBIDDEN, (path, node.lineno)
                    assert root in sys.stdlib_module_names | {"cloudpack"}, (path, root)
                    aliases[name.asname or name.name] = name.name
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                assert root not in FORBIDDEN, (path, node.lineno)
                assert node.level or root in sys.stdlib_module_names | {"cloudpack"}
                for name in node.names:
                    aliases[name.asname or name.name] = f"{node.module}.{name.name}"
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            head, *tail = name.split(".")
            name = ".".join([aliases.get(head, head), *tail])
            assert name not in {"eval", "exec", "builtins.eval", "builtins.exec", "yaml.load"}
            assert not name.startswith("pickle.")
            if name in {"__import__", "builtins.__import__", "importlib.import_module"}:
                assert node.args and isinstance(node.args[0], ast.Constant)
                root = node.args[0].value.split(".")[0]
                assert root not in FORBIDDEN
                assert root in sys.stdlib_module_names | {"cloudpack"}


@pytest.mark.parametrize("module", ["cloudpack", "minidreamer.remote.runpod"])
def test_fresh_import_blocks_ml_dependencies(module, tmp_path):
    code = '''
import sys
class BlockML:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockML())
__import__(sys.argv[1])
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", code, module], cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module,names", [
    (security, "scrub_secrets redact_for_manifest validate_run_name validate_remote_path validate_api_base validate_https_url require_private_key read_public_key RESERVED_JOB_NAMES SENSITIVE_KEY_MARKERS BEARER_TOKEN_PATTERN PRIVATE_KEY_BLOCK_PATTERN"),
    (provider, "RunPodClient RunPodApiError SshTarget delete_pod_with_retries extract_pod_id parse_ssh_target wait_for_ssh_target"),
    (ssh, "ssh_options ssh_command scp_upload_command create_known_hosts_file shell_join"),
    (snapshot, "should_include_source_path _normalize_tarinfo"),
])
def test_reexport_identity(module, names):
    for name in names.split():
        assert getattr(runpod, name) is getattr(module, name)


def test_snapshot_facades_bind_runner_at_call_time(monkeypatch, tmp_path):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        output = "file.txt\0" if "ls-files" in command else "commit\n"
        return subprocess.CompletedProcess(command, 0, output, "")
    monkeypatch.setattr(runpod, "run_command", run)
    (tmp_path / "file.txt").write_text("hello")
    assert runpod.git_output(tmp_path, ["rev-parse", "HEAD"]) == "commit"
    assert runpod.list_snapshot_files(tmp_path) == ["file.txt"]
    assert runpod.git_snapshot_metadata(tmp_path)["git_commit"] == "commit"
    assert runpod.create_source_archive(tmp_path, tmp_path / "source.tar.gz")["file_count"] == 1
    assert len(calls) == 7


def test_transport_facades_bind_runner_and_probe_at_call_time(monkeypatch, tmp_path):
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "--protect-args", "")
    monkeypatch.setattr(runpod, "run_command", run)
    cached_probe = runpod.rsync_supports_protect_args
    cached_probe.cache_clear()
    try:
        assert runpod.rsync_supports_protect_args()
        target = provider.SshTarget("example.com", 22, "root")
        runpod.wait_for_ssh_ready(target, tmp_path / "key", strict_host_key_checking=True,
                                 timeout_seconds=1, poll_interval_seconds=0)
        assert [c[0][0] for c in calls] == ["rsync", "ssh"]
        assert all(c[1]["check"] is False for c in calls)
        monkeypatch.setattr(runpod, "rsync_supports_protect_args", lambda: False)
        command = runpod.rsync_download_command(target, tmp_path / "key",
                    strict_host_key_checking=True, remote_dir="/out", local_dir=tmp_path)
        assert "--protect-args" not in command
    finally:
        cached_probe.cache_clear()
