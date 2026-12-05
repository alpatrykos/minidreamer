"""Offline leaf behavior and failure cleanup."""
import json
from pathlib import Path
import stat
import subprocess
import tarfile

import pytest

from cloudpack import manifest, security, snapshot
from cloudpack.providers.runpod import SshTarget
from cloudpack.transport import ssh


def test_manifest_atomic_private_replacement(monkeypatch, tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("old")
    path.chmod(0o644)
    replace = manifest.os.replace
    observed = []
    def checked_replace(source, target):
        assert path.read_text() == "old"
        assert Path(source).parent == tmp_path
        assert stat.S_IMODE(Path(source).stat().st_mode) == 0o600
        observed.append(source)
        replace(source, target)
    monkeypatch.setattr(manifest.os, "replace", checked_replace)
    manifest.atomic_write_json(path, {"status": "ready"})
    assert json.loads(path.read_text()) == {"status": "ready"}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert observed and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("failure", ["serialize", "replace", "chmod"])
def test_manifest_failure_preserves_previous_and_cleans_temp(monkeypatch, tmp_path, failure):
    path = tmp_path / "manifest.json"
    path.write_text("old")
    def fail(*args):
        raise OSError("injected failure")
    if failure != "serialize":
        monkeypatch.setattr(manifest.os, failure, fail)
    with pytest.raises((TypeError, OSError)):
        manifest.atomic_write_json(path, {"value": object() if failure == "serialize" else "ok"})
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_security_redaction_and_validation(tmp_path):
    assert security.scrub_secrets("Bearer example-token") == "Bearer <redacted>"
    assert security.redact_for_manifest({"PASSWORD": "example", "message": "value"}, secrets=("value",)) == {"PASSWORD": "<redacted>", "message": "<redacted>"}
    assert security.validate_run_name("trial-1") == "trial-1"
    with pytest.raises(ValueError):
        security.validate_remote_path("/out/../escape")
    with pytest.raises(ValueError):
        security.validate_https_url("http://example.com")
    key = tmp_path / "key"
    key.write_text("placeholder")
    key.chmod(0o644)
    with pytest.raises(PermissionError):
        security.require_private_key(key)
    key.chmod(0o600)
    assert security.require_private_key(key) == key


def test_transport_argv_and_private_known_hosts(tmp_path):
    target = SshTarget("example.com", 2222, "root")
    known_hosts = ssh.create_known_hosts_file(tmp_path)
    assert stat.S_IMODE(known_hosts.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        ssh.create_known_hosts_file(tmp_path)
    command = ssh.ssh_command(target, tmp_path / "key", strict_host_key_checking=False,
                              known_hosts_path=known_hosts, remote_command="true")
    assert command[:3] == ["ssh", "-p", "2222"]
    assert "StrictHostKeyChecking=accept-new" in command
    assert command[-3:] == ["--", "root@example.com", "true"]
    assert ssh.scp_upload_command(tmp_path / "source", target, tmp_path / "key",
        strict_host_key_checking=True, remote_path="/source")[-1] == "root@example.com:/source"
    for protect in (False, True):
        command = ssh.rsync_download_command(target, tmp_path / "key",
            strict_host_key_checking=True, remote_dir="/out", local_dir=tmp_path, protect_args=protect)
        assert ("--protect-args" in command) == protect
        assert "--no-links" in command


@pytest.mark.parametrize("path", ["../escape", "/outside", ".env", ".ssh/key", "a/id_rsa", "a/credentials.json", "artifacts/file"])
def test_snapshot_exclusions(path):
    assert not snapshot.should_include_source_path(path)


def test_snapshot_archive_containment_and_injected_runner(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "source.py").write_text("pass")
    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "", "")
    archive = tmp_path / "source.tar.gz"
    metadata = snapshot.create_source_archive(repo, archive, file_paths=["source.py"], run=run)
    assert metadata["file_count"] == 1
    with tarfile.open(archive) as handle:
        assert handle.getnames() == ["source.py", snapshot.SNAPSHOT_MANIFEST_NAME]
    for path in ("../escape", str(tmp_path / "absolute")):
        with pytest.raises(ValueError, match="unsafe source path"):
            snapshot.create_source_archive(repo, archive, file_paths=[path], run=run)
    (repo / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        snapshot.create_source_archive(repo, archive, file_paths=["link/source.py"], run=run)
