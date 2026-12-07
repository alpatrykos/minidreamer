from __future__ import annotations

import io
import json
import os
import pickle
import re
import signal
import stat
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import train_world_model
import train_dreamer
import train_world_model_offline
from minidreamer.config import load_config, save_config
from minidreamer.data.replay_buffer import ReplayBuffer
from minidreamer.diagnostics import infer_action_dim_from_checkpoint
from minidreamer.envs.make_env import make_env, validate_env_id
from minidreamer.models.world_model import WorldModel
from minidreamer.remote import runpod
from minidreamer.serialization import (
    load_checkpoint_payload,
    load_world_model_checkpoint,
    sanitize_checkpoint_value,
    save_world_model_checkpoint,
)
from minidreamer.utils.common import write_json, write_jsonl


REPO_ROOT = Path(__file__).resolve().parents[1]


class _ExploitPayload:
    """Pickle gadget used to verify weights_only=True rejects arbitrary code execution."""

    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __reduce__(self):
        return (Path.write_text, (Path(self.marker_path), "pwned"))


# ---------------------------------------------------------------------------
# H-1: Safe checkpoint serialization (weights_only=True everywhere)
# ---------------------------------------------------------------------------


def test_h1_no_weights_only_false_in_source_or_tests():
    for root in (REPO_ROOT / "src", REPO_ROOT / "tests"):
        for py_file in root.rglob("*.py"):
            if py_file.name == "test_security_hardening.py":
                continue
            text = py_file.read_text(encoding="utf-8")
            assert "weights_only=False" not in text, f"Found weights_only=False in {py_file}"


def test_h1_checkpoint_loaders_reject_pickle_exploit(tmp_path: Path):
    marker = tmp_path / "exploit_executed.txt"
    malicious_ckpt = tmp_path / "malicious.pt"
    torch.save({"evil": _ExploitPayload(str(marker))}, malicious_ckpt)

    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        load_checkpoint_payload(malicious_ckpt, map_location="cpu")
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        load_world_model_checkpoint(malicious_ckpt, action_dim=7, map_location="cpu")
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        train_world_model.load_training_state(malicious_ckpt, config={}, action_dim=7, device=torch.device("cpu"))
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        infer_action_dim_from_checkpoint(malicious_ckpt)

    assert not marker.exists(), "Untrusted pickle payload executed!"


def test_h1_rng_state_and_checkpoint_roundtrip_under_weights_only_true(tmp_path: Path):
    config = {
        "model": {
            "embedding_dim": 32,
            "deter_dim": 32,
            "stoch_dim": 8,
            "hidden_dim": 32,
            "use_decoder": False,
        },
        "training": {"lr": 1e-3},
    }
    model = WorldModel.from_config(config, action_dim=7)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(42)
    rng_state = train_world_model_offline._capture_rng_state(rng)

    ckpt_path = tmp_path / "safe_ckpt.pt"
    save_world_model_checkpoint(
        ckpt_path,
        model=model,
        config=config,
        optimizer=optimizer,
        metadata={"update": np.int64(7), "path": tmp_path / "x", "score": np.float32(0.5)},
        rng_state=rng_state,
    )

    loaded_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded_payload["metadata"]["update"] == 7
    assert isinstance(loaded_payload["metadata"]["path"], str)
    assert isinstance(loaded_payload["rng_state"]["numpy"], dict)
    assert infer_action_dim_from_checkpoint(ckpt_path) == 7

    expected_np = float(np.random.rand())
    expected_gen = float(rng.random())
    # Advance RNGs, then restore and verify exact reproducibility
    _ = np.random.rand()
    _ = rng.random()
    restored = train_world_model_offline._restore_rng_state(loaded_payload["rng_state"], rng)
    assert restored is True
    assert float(np.random.rand()) == expected_np
    assert float(rng.random()) == expected_gen


def test_h1_sanitize_checkpoint_value_rejects_custom_objects():
    with pytest.raises(TypeError, match="Unsupported type"):
        sanitize_checkpoint_value({"bad": object()})


# ---------------------------------------------------------------------------
# H-2: SSH host key verification, agent hardening, private key permissions
# ---------------------------------------------------------------------------


def test_h2_require_private_key_validates_type_and_permissions(tmp_path: Path):
    missing = tmp_path / "missing_key"
    with pytest.raises(FileNotFoundError):
        runpod.require_private_key(missing)

    directory = tmp_path / "dir_key"
    directory.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        runpod.require_private_key(directory)

    broken_link = tmp_path / "broken_key"
    broken_link.symlink_to(tmp_path / "nonexistent")
    with pytest.raises(FileNotFoundError):
        runpod.require_private_key(broken_link)

    permissive = tmp_path / "id_ed25519_permissive"
    permissive.write_text("KEY", encoding="utf-8")
    os.chmod(permissive, 0o644)
    with pytest.raises(PermissionError, match="overly permissive"):
        runpod.require_private_key(permissive)

    group_readable = tmp_path / "id_ed25519_group"
    group_readable.write_text("KEY", encoding="utf-8")
    os.chmod(group_readable, 0o640)
    with pytest.raises(PermissionError, match="overly permissive"):
        runpod.require_private_key(group_readable)

    valid_key = tmp_path / "id_ed25519"
    valid_key.write_text("KEY", encoding="utf-8")
    os.chmod(valid_key, 0o600)
    assert runpod.require_private_key(valid_key) == valid_key


def test_h2_create_known_hosts_file_uses_0600_mode(tmp_path: Path):
    kh = runpod.create_known_hosts_file(tmp_path)
    assert kh.exists()
    assert stat.S_IMODE(kh.stat().st_mode) == 0o600


# ---------------------------------------------------------------------------
# H-3: Option / shell injection validation & safe rsync/scp/ssh
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_run_name",
    ["", "../escape", "-flag", "run name", "run;id", "a/b", "x" * 65, ".hidden"],
)
def test_h3_validate_run_name_rejects_unsafe_values(bad_run_name: str):
    with pytest.raises(ValueError, match="Invalid run_name"):
        runpod.validate_run_name(bad_run_name)


@pytest.mark.parametrize(
    "bad_host",
    ["", "-oProxyCommand=evil", "203.0.113.7;id", "host with space", "bad_host!"],
)
def test_h3_ssh_target_rejects_unsafe_hosts(bad_host: str):
    with pytest.raises(ValueError, match="Invalid SSH host"):
        runpod.SshTarget(host=bad_host, port=22, user="root")


@pytest.mark.parametrize("bad_port", [0, -1, 65536, True, False])
def test_h3_ssh_target_rejects_invalid_ports(bad_port):
    with pytest.raises(ValueError, match="Invalid SSH port"):
        runpod.SshTarget(host="203.0.113.7", port=bad_port, user="root")


@pytest.mark.parametrize("bad_user", ["", "-root", "root;id", "UPPER", "user name", "a" * 33])
def test_h3_ssh_target_rejects_unsafe_users(bad_user: str):
    with pytest.raises(ValueError, match="Invalid SSH user"):
        runpod.SshTarget(host="203.0.113.7", port=22, user=bad_user)


def test_h3_ssh_target_accepts_ipv4_ipv6_and_hostname():
    assert runpod.SshTarget(host="203.0.113.7", port=22, user="root").host == "203.0.113.7"
    assert runpod.SshTarget(host="2001:db8::1", port=2222, user="ubuntu").host == "2001:db8::1"
    assert runpod.SshTarget(host="pod-1.runpod.io", port=22, user="user_1").host == "pod-1.runpod.io"


def test_h3_scp_and_rsync_reject_shell_metacharacters_in_remote_paths(tmp_path: Path):
    target = runpod.SshTarget(host="203.0.113.7", port=22, user="root")
    key = tmp_path / "id_ed25519"
    for bad_path in ("/workspace/a;id", "/workspace/../etc/passwd", "relative/path", "/workspace/a b"):
        with pytest.raises(ValueError):
            runpod.scp_upload_command(
                tmp_path / "src.tar.gz",
                target,
                key,
                strict_host_key_checking=False,
                remote_path=bad_path,
            )
        with pytest.raises(ValueError):
            runpod.rsync_download_command(
                target,
                key,
                strict_host_key_checking=False,
                remote_dir=bad_path,
                local_dir=tmp_path / "out",
            )


# ---------------------------------------------------------------------------
# M-1: API base TLS, redirect blocking, secret redaction, 0o600 manifest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://rest.runpod.io/v1",
        "file:///etc/passwd",
        "ftp://example.com",
        "https://",
        "https://user:pass@rest.runpod.io/v1",
        "",
    ],
)
def test_m1_validate_api_base_enforces_https_and_hostname(bad_url: str):
    with pytest.raises(ValueError):
        runpod.RunPodClient(api_key="rp_secret", api_base=bad_url)


def test_m1_redirect_handler_blocks_redirects():
    handler = runpod._NoRedirectHandler()
    req = urllib.request.Request(
        "https://rest.runpod.io/v1/pods",
        headers={"Authorization": "Bearer supersecret"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        handler.redirect_request(req, io.BytesIO(b""), 302, "Found", {}, "https://evil.example/steal")
    assert exc_info.value.code == 302
    assert "Refusing to follow HTTP redirect" in str(exc_info.value)


def test_m1_redact_for_manifest_broad_coverage_and_error_redaction(tmp_path: Path):
    data = {
        "PUBLIC_KEY": "ssh-ed25519 AAAAC3Nza",
        "SSH_PUBLIC_KEY": "ssh-ed25519 AAAAC3Nza",
        "SECRET": "s1",
        "TOKEN": "s2",
        "PASSWORD": "s3",
        "DB_PASSWD": "s4",
        "SSH_PRIVATE_KEY": "s5",
        "MY_API_KEY": "s6",
        "AWS_ACCESS_KEY_ID": "s7",
        "AUTHORIZATION": "Bearer xyz123",
        "GOOGLE_APPLICATION_CREDENTIALS": "s8",
        "SENTRY_DSN": "https://key@sentry.io/1",
        "note": "Authorization: Bearer leaked-token-999",
    }
    redacted = runpod.redact_for_manifest(data)
    assert redacted["PUBLIC_KEY"] == "ssh-ed25519 AAAAC3Nza"
    assert redacted["SSH_PUBLIC_KEY"] == "ssh-ed25519 AAAAC3Nza"
    for key in (
        "SECRET",
        "TOKEN",
        "PASSWORD",
        "DB_PASSWD",
        "SSH_PRIVATE_KEY",
        "MY_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AUTHORIZATION",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "SENTRY_DSN",
    ):
        assert redacted[key] == "<redacted>", f"{key} should be redacted"
    assert "leaked-token-999" not in redacted["note"]

    with pytest.raises(runpod.RunPodApiError) as exc_info:
        runpod.extract_pod_id({"env": {"MY_SECRET": "topsecret-value"}})
    assert "topsecret-value" not in str(exc_info.value)

    runpod.write_job_manifest(tmp_path, {"status": "ok"})
    manifest_file = tmp_path / "remote_runpod_job.json"
    assert stat.S_IMODE(manifest_file.stat().st_mode) == 0o600


# ---------------------------------------------------------------------------
# M-2: YAML extends: traversal & depth limit
# ---------------------------------------------------------------------------


def test_m2_load_config_rejects_absolute_extends_and_traversal_and_depth(tmp_path: Path):
    outside = tmp_path / "secret.yaml"
    outside.write_text("leaked: true\n", encoding="utf-8")

    cfg_root = tmp_path / "configs"
    cfg_root.mkdir()

    abs_cfg = cfg_root / "abs.yaml"
    abs_cfg.write_text(f"extends: {outside}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Absolute 'extends'"):
        load_config(abs_cfg, allowed_root=cfg_root)

    trav_cfg = cfg_root / "trav.yaml"
    trav_cfg.write_text("extends: ../secret.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside allowed root"):
        load_config(trav_cfg, allowed_root=cfg_root)

    sym = cfg_root / "sym.yaml"
    sym.symlink_to(outside)
    sym_child = cfg_root / "sym_child.yaml"
    sym_child.write_text("extends: sym.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside allowed root"):
        load_config(sym_child, allowed_root=cfg_root)

    # Inheritance depth > 10 rejected
    for i in range(12):
        node = cfg_root / f"level_{i}.yaml"
        if i == 0:
            node.write_text("x: 0\n", encoding="utf-8")
        else:
            node.write_text(f"extends: level_{i - 1}.yaml\nx: {i}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="depth"):
        load_config(cfg_root / "level_11.yaml", allowed_root=cfg_root)


# ---------------------------------------------------------------------------
# M-3: .gitignore, git -C, tracked-only snapshot, sensitive denylist, symlinks
# ---------------------------------------------------------------------------


def test_m3_gitignore_contains_secret_patterns():
    patterns = set((REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())
    for required in (
        ".env",
        ".env.*",
        "*.pem",
        "*.key",
        "*.p12",
        "id_rsa*",
        "id_ed25519*",
        "*credentials*.json",
        "remote_runpod_job.json",
    ):
        assert required in patterns


def test_m3_git_output_uses_minus_c_and_snapshot_uses_cached_only(monkeypatch, tmp_path: Path):
    commands: list[list[str]] = []

    def fake_run_command(cmd, *, check=True, timeout=None):
        commands.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="src/a.py\x00.env\x00", stderr="")

    monkeypatch.setattr(runpod, "run_command", fake_run_command)
    files = runpod.list_snapshot_files(tmp_path)

    assert commands == [["git", "-C", str(tmp_path), "ls-files", "--cached", "-z"]]
    assert files == ["src/a.py"]


@pytest.mark.parametrize(
    "blocked",
    [
        ".env",
        ".env.local",
        "certs/server.pem",
        "tls.key",
        "cert.p12",
        "id_rsa",
        "id_ed25519",
        "gcp_credentials.json",
        "remote_runpod_job.json",
        "../outside.py",
        "/etc/passwd",
    ],
)
def test_m3_should_include_source_path_denies_sensitive_files(blocked: str):
    assert runpod.should_include_source_path(blocked) is False


def test_m3_create_source_archive_rejects_traversal_and_symlinks(tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "link.txt").symlink_to(outside)

    with pytest.raises(ValueError, match="unsafe source path"):
        runpod.create_source_archive(repo, tmp_path / "a.tar.gz", file_paths=["../outside.txt"])
    with pytest.raises(ValueError, match="symlink"):
        runpod.create_source_archive(repo, tmp_path / "b.tar.gz", file_paths=["link.txt"])


# ---------------------------------------------------------------------------
# M-4: Pod cleanup retries, interrupt handling, stream_command reaping, timeouts
# ---------------------------------------------------------------------------


def test_m4_delete_pod_with_retries_recovers_from_transient_errors():
    class FlakyClient:
        def __init__(self) -> None:
            self.calls = 0

        def delete_pod(self, pod_id: str) -> dict:
            self.calls += 1
            if self.calls < 3:
                raise runpod.RunPodApiError("503 temporary")
            return {"deleted": pod_id}

    sleeps: list[float] = []
    client = FlakyClient()
    result = runpod.delete_pod_with_retries(
        client,  # type: ignore[arg-type]
        "pod-1",
        max_attempts=4,
        base_backoff_seconds=0.5,
        sleep_fn=sleeps.append,
    )
    assert result == {"deleted": "pod-1"}
    assert client.calls == 3
    assert sleeps == [0.5, 1.0]


def test_m4_run_remote_training_interrupt_skips_rsync_and_deletes_pod(tmp_path: Path, monkeypatch):
    (tmp_path / "configs").mkdir()
    train_cfg = tmp_path / "configs" / "train.yaml"
    train_cfg.write_text("training: {device: null}\n", encoding="utf-8")
    pub_key = tmp_path / "id_ed25519.pub"
    pub_key.write_text("ssh-ed25519 AAAA\n", encoding="utf-8")
    priv_key = tmp_path / "id_ed25519"
    priv_key.write_text("PRIVATE\n", encoding="utf-8")
    os.chmod(priv_key, 0o600)

    remote_cfg = tmp_path / "remote.yaml"
    remote_cfg.write_text(
        f"""
provider: runpod
pod:
  name_prefix: test
ssh:
  user: root
  private_key_path: {priv_key}
  public_key_path: {pub_key}
  strict_host_key_checking: false
remote: {{}}
cleanup:
  terminate_pod: true
  delete_backoff_seconds: 0.0
""",
        encoding="utf-8",
    )

    deleted_pods: list[str] = []
    seen_known_hosts: list[Path | None] = []
    rsync_called = False

    class FakeClient:
        def __init__(self, api_key: str, api_base: str) -> None:
            self.api_key = api_key
            self.api_base = api_base

        def create_pod(self, payload: dict) -> dict:
            return {"id": "pod-xyz"}

        def get_pod(self, pod_id: str) -> dict:
            return {"id": pod_id, "publicIp": "203.0.113.7", "portMappings": {"22": 22022}}

        def delete_pod(self, pod_id: str) -> dict:
            deleted_pods.append(pod_id)
            return {}

    def fake_wait_ready(target, private_key, *, strict_host_key_checking, timeout_seconds, poll_interval_seconds, known_hosts_path=None):
        seen_known_hosts.append(known_hosts_path)

    def fake_run_command(cmd, *, check=True, timeout=None):
        nonlocal rsync_called
        if cmd[0] == "rsync":
            rsync_called = True
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_stream(cmd, local_log_path=None):
        raise KeyboardInterrupt("user cancelled with super-secret-api-key")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "super-secret-api-key")
    monkeypatch.setattr(runpod, "RunPodClient", FakeClient)
    monkeypatch.setattr(runpod, "wait_for_ssh_ready", fake_wait_ready)
    monkeypatch.setattr(runpod, "create_source_archive", lambda root, dst: {"file_count": 1})
    monkeypatch.setattr(runpod, "run_command", fake_run_command)
    monkeypatch.setattr(runpod, "stream_command", fake_stream)

    out_dir = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        runpod.run_remote_training(
            Namespace(
                remote_config=remote_cfg,
                config=train_cfg,
                output_dir=out_dir,
                run_name="testrun",
                keep_pod=False,
                dry_run=False,
                api_key_env="RUNPOD_API_KEY",
                api_base=runpod.RUNPOD_API_BASE,
            )
        )

    assert deleted_pods == ["pod-xyz"]
    assert rsync_called is False
    assert seen_known_hosts[0] is not None
    manifest = json.loads((out_dir / "remote_runpod_job.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "interrupted"
    assert manifest["cleanup"]["terminated"] is True
    assert manifest["artifact_download_skipped"] == "interrupted"
    assert "super-secret-api-key" not in json.dumps(manifest)


def test_m4_stream_command_reaps_child_on_interrupt():
    events: list[str] = []

    class FakeStdout:
        def __iter__(self):
            yield "line1\n"
            raise KeyboardInterrupt("stop")

        def close(self):
            events.append("stdout.close")

    class FakePopen:
        def __init__(self, *args, **kwargs):
            self.stdout = FakeStdout()
            self._terminated = False

        def poll(self):
            return None if not self._terminated else -15

        def terminate(self):
            self._terminated = True
            events.append("terminate")

        def wait(self, timeout=None):
            events.append("wait")
            return -15

    orig_popen = runpod.subprocess.Popen
    runpod.subprocess.Popen = FakePopen  # type: ignore[assignment]
    try:
        with pytest.raises(KeyboardInterrupt):
            runpod.stream_command(["fake"])
    finally:
        runpod.subprocess.Popen = orig_popen  # type: ignore[assignment]

    assert events == ["terminate", "wait", "stdout.close"]


def test_m4_wait_for_ssh_ready_passes_timeout(monkeypatch, tmp_path: Path):
    timeouts: list[float | None] = []

    def fake_run(cmd, *, text, capture_output, timeout=None):
        timeouts.append(timeout)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(runpod.subprocess, "run", fake_run)
    target = runpod.SshTarget(host="203.0.113.7", port=22, user="root")
    runpod.wait_for_ssh_ready(
        target,
        tmp_path / "id_ed25519",
        strict_host_key_checking=False,
        timeout_seconds=30,
        poll_interval_seconds=1,
    )
    assert len(timeouts) == 1
    assert timeouts[0] is not None and 0 < timeouts[0] <= 20.0


# ---------------------------------------------------------------------------
# M-5: ReplayBuffer.load() episode_order validation & symlink check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_order", [["../../other"], [True], [-1], [1.5], ["0"]])
def test_m5_replay_buffer_load_rejects_invalid_episode_order(tmp_path: Path, bad_order):
    replay_dir = tmp_path / "replay"
    (replay_dir / "episodes").mkdir(parents=True)
    metadata = {
        "capacity_episodes": 10,
        "sequence_length": 4,
        "batch_size": 2,
        "train_fraction": 0.7,
        "val_fraction": 0.15,
        "test_fraction": 0.15,
        "split_seed": 0,
        "next_episode_id": 1,
        "episode_order": bad_order,
    }
    (replay_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid episode_id"):
        ReplayBuffer.load(replay_dir)


def test_m5_replay_buffer_load_rejects_symlink_escaping_episode_dir(tmp_path: Path):
    outside_npz = tmp_path / "outside.npz"
    np.savez_compressed(outside_npz, obs=np.zeros((2, 4, 4, 3)))

    replay_dir = tmp_path / "replay"
    ep_dir = replay_dir / "episodes"
    ep_dir.mkdir(parents=True)
    (ep_dir / "0.npz").symlink_to(outside_npz)
    metadata = {
        "capacity_episodes": 10,
        "sequence_length": 4,
        "batch_size": 2,
        "train_fraction": 0.7,
        "val_fraction": 0.15,
        "test_fraction": 0.15,
        "split_seed": 0,
        "next_episode_id": 1,
        "episode_order": [0],
    }
    (replay_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="resolves outside"):
        ReplayBuffer.load(replay_dir)


# ---------------------------------------------------------------------------
# M-6: GitHub Actions workflow hardening
# ---------------------------------------------------------------------------


def test_m6_github_workflow_pinned_to_shas_with_minimal_permissions():
    workflow_text = (REPO_ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_text)
    assert workflow["permissions"] == {"contents": "read"}

    steps = workflow["jobs"]["pytest"]["steps"]
    checkout_step = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    setup_py_step = next(s for s in steps if str(s.get("uses", "")).startswith("actions/setup-python@"))

    assert re.fullmatch(r"actions/checkout@[0-9a-f]{40}", checkout_step["uses"])
    assert checkout_step["with"]["persist-credentials"] is False
    assert re.fullmatch(r"actions/setup-python@[0-9a-f]{40}", setup_py_step["uses"])


# ---------------------------------------------------------------------------
# L-1, L-2, L-3, L-4, L-5: Hygiene & hardening checks
# ---------------------------------------------------------------------------


def test_l1_readme_has_no_local_user_paths():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "/Users/" not in readme


def test_l2_shell_scripts_avoid_leading_colon_pythonpath():
    scripts = sorted((REPO_ROOT / "scripts").glob("*.sh"))
    assert len(scripts) == 9
    for script in scripts:
        content = script.read_text(encoding="utf-8")
        assert '${PYTHONPATH:-}:' not in content, f"Leading-colon PYTHONPATH in {script.name}"
        assert 'BASH_SOURCE[0]' in content, f"Missing BASH_SOURCE[0] in {script.name}"
        assert '${PYTHONPATH:+:${PYTHONPATH}}' in content, f"Missing safe PYTHONPATH expansion in {script.name}"


def test_l3_env_id_validation_rejects_module_import_syntax():
    with pytest.raises(ValueError, match="module import syntax"):
        validate_env_id("os:system")
    with pytest.raises(ValueError, match="module import syntax"):
        make_env("malicious_mod:EvilEnv-v0")
    assert validate_env_id("MiniGrid-FourRooms-v0") == "MiniGrid-FourRooms-v0"


def test_l4_bootstrap_sshd_hardening_and_source_dir_validation():
    for directive in (
        "PasswordAuthentication no",
        "PermitRootLogin prohibit-password",
        "AllowTcpForwarding no",
        "X11Forwarding no",
        "/etc/ssh/sshd_config.d/00-minidreamer-hardening.conf",
    ):
        assert directive in runpod.DEFAULT_BOOTSTRAP_COMMAND
    assert "99-minidreamer-hardening.conf" not in runpod.DEFAULT_BOOTSTRAP_COMMAND

    for bad_source in ("/", "/workspace", "/etc/evil", "/workspace/../../etc"):
        cfg = {
            "provider": "runpod",
            "pod": {"volume_mount_path": "/workspace"},
            "remote": {"source_dir": bad_source},
        }
        with pytest.raises(ValueError):
            runpod.remote_paths(cfg, "run1")


def test_l5_atomic_writers_replace_symlinks_without_modifying_target(tmp_path: Path):
    victim = tmp_path / "victim.txt"
    victim.write_text("DO_NOT_TOUCH", encoding="utf-8")

    json_link = tmp_path / "out.json"
    json_link.symlink_to(victim)
    write_json(json_link, {"ok": True})
    assert not json_link.is_symlink()
    assert victim.read_text(encoding="utf-8") == "DO_NOT_TOUCH"

    jsonl_link = tmp_path / "out.jsonl"
    jsonl_link.symlink_to(victim)
    write_jsonl(jsonl_link, [{"a": 1}])
    assert not jsonl_link.is_symlink()
    assert victim.read_text(encoding="utf-8") == "DO_NOT_TOUCH"

    yaml_link = tmp_path / "resolved.yaml"
    yaml_link.symlink_to(victim)
    save_config({"a": 1}, yaml_link)
    assert not yaml_link.is_symlink()
    assert victim.read_text(encoding="utf-8") == "DO_NOT_TOUCH"

    offline_jsonl_link = tmp_path / "offline.jsonl"
    offline_jsonl_link.symlink_to(victim)
    train_world_model_offline._write_jsonl_atomic(offline_jsonl_link, [{"update": 1}])
    assert not offline_jsonl_link.is_symlink()
    assert victim.read_text(encoding="utf-8") == "DO_NOT_TOUCH"


# ---------------------------------------------------------------------------
# Audit cb86ac9 follow-up: H-1 (openrsync) & M-1..M-5 (runpod.py hardening)
# ---------------------------------------------------------------------------


def test_audit_h1_rsync_protect_args_detection_openrsync_vs_gnu(monkeypatch, tmp_path: Path):
    target = runpod.SshTarget(host="203.0.113.7", port=22, user="root")
    key = tmp_path / "id_ed25519"

    def fake_openrsync(cmd, *, capture_output, text, timeout):
        if "--help" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="usage: rsync [-rz]\n", stderr="")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="openrsync: protocol version 29\nrsync version 2.6.9 compatible\n",
            stderr="",
        )

    runpod.rsync_supports_protect_args.cache_clear()
    monkeypatch.setattr(runpod.subprocess, "run", fake_openrsync)
    assert runpod.rsync_supports_protect_args() is False
    cmd_open = runpod.rsync_download_command(
        target,
        key,
        strict_host_key_checking=False,
        remote_dir="/workspace/out",
        local_dir=tmp_path / "out",
    )
    assert "--protect-args" not in cmd_open
    for required_flag in ("-rz", "--no-links", "--no-perms", "--no-owner", "--no-group", "--no-devices", "--no-specials"):
        assert required_flag in cmd_open

    def fake_gnu_rsync_help(cmd, *, capture_output, text, timeout):
        return subprocess.CompletedProcess(cmd, 0, stdout="  -s, --protect-args   no space-splitting\n", stderr="")

    runpod.rsync_supports_protect_args.cache_clear()
    monkeypatch.setattr(runpod.subprocess, "run", fake_gnu_rsync_help)
    assert runpod.rsync_supports_protect_args() is True
    cmd_gnu = runpod.rsync_download_command(
        target,
        key,
        strict_host_key_checking=False,
        remote_dir="/workspace/out",
        local_dir=tmp_path / "out",
    )
    assert "--protect-args" in cmd_gnu

    def fake_gnu_rsync_v327(cmd, *, capture_output, text, timeout):
        if "--help" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="  -s, --secluded-args\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="rsync  version 3.2.7  protocol version 31\n", stderr="")

    runpod.rsync_supports_protect_args.cache_clear()
    monkeypatch.setattr(runpod.subprocess, "run", fake_gnu_rsync_v327)
    assert runpod.rsync_supports_protect_args() is True
    runpod.rsync_supports_protect_args.cache_clear()


@pytest.mark.parametrize(
    "valid_key",
    [
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA user@host",
        "ssh-rsa AAAAB3NzaC1yc2EAAAABIwAAAQEA user@host",
        "ecdsa-sha2-nistp256 AAAAE2VjZHNhLXNoYTItbmlzdHAyNTY= user@host",
        "ecdsa-sha2-nistp384 AAAAE2VjZHNhLXNoYTItbmlzdHAzODQ= user@host",
        "ecdsa-sha2-nistp521 AAAAE2VjZHNhLXNoYTItbmlzdHA1MjE= user@host",
        "sk-ssh-ed25519@openssh.com AAAAGnNrLXNzaC1lZDI1NTE5QG9wZW5zc2guY29t user@host",
        "sk-ecdsa-sha2-nistp256@openssh.com AAAA user@host",
    ],
)
def test_audit_m1_read_public_key_accepts_valid_openssh_keys(tmp_path: Path, valid_key: str):
    key_file = tmp_path / "id.pub"
    key_file.write_text(f"{valid_key}\n", encoding="utf-8")
    assert runpod.read_public_key(key_file, required=True) == valid_key


@pytest.mark.parametrize(
    "invalid_key",
    [
        "",
        "   \n",
        "ssh-ed25519 AAAA\nssh-ed25519 BBBB\n",
        "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n-----END OPENSSH PRIVATE KEY-----\n",
        "ssh-ed25519 AAAA PRIVATE KEY",
        "ssh-dss AAAAB3NzaC1kc3M= user@host",
        "ssh-ed25519 not!valid!base64",
        "ssh-ed25519",
        "ecdsa-sha2-nistp999 AAAA",
    ],
)
def test_audit_m1_read_public_key_rejects_invalid_and_private_keys(tmp_path: Path, invalid_key: str):
    key_file = tmp_path / "bad.pub"
    key_file.write_text(invalid_key, encoding="utf-8")
    with pytest.raises(ValueError):
        runpod.read_public_key(key_file, required=True)


def test_audit_m1_scrub_secrets_redacts_private_key_blocks():
    pem = (
        "prefix -----BEGIN OPENSSH PRIVATE KEY-----\n"
        "b3BlbnNzaC1rZXktdjEAAAAABG5vbmU=\n"
        "-----END OPENSSH PRIVATE KEY----- suffix"
    )
    scrubbed = runpod.scrub_secrets(pem)
    assert "b3BlbnNzaC1rZXktdjE" not in scrubbed
    assert "BEGIN OPENSSH PRIVATE KEY" not in scrubbed
    assert scrubbed == "prefix <redacted> suffix"

    truncated = "err: -----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA"
    scrubbed_truncated = runpod.scrub_secrets(truncated)
    assert "MIIEpAIBAAKCAQEA" not in scrubbed_truncated
    assert scrubbed_truncated == "err: <redacted>"


def test_audit_m2_bootstrap_uses_00_first_match_precedence():
    assert "/etc/ssh/sshd_config.d/00-minidreamer-hardening.conf" in runpod.DEFAULT_BOOTSTRAP_COMMAND
    assert "99-minidreamer-hardening.conf" not in runpod.DEFAULT_BOOTSTRAP_COMMAND


@pytest.mark.parametrize("interrupt_exc", [KeyboardInterrupt("ctrl-c"), runpod.RemoteTerminationRequested("sigterm")])
def test_audit_m3_rsync_interrupt_still_deletes_pod_and_restores_sigterm(
    tmp_path: Path, monkeypatch, interrupt_exc: BaseException
):
    (tmp_path / "configs").mkdir()
    train_cfg = tmp_path / "configs" / "train.yaml"
    train_cfg.write_text("training: {device: null}\n", encoding="utf-8")
    pub_key = tmp_path / "id_ed25519.pub"
    pub_key.write_text("ssh-ed25519 AAAA\n", encoding="utf-8")
    priv_key = tmp_path / "id_ed25519"
    priv_key.write_text("PRIVATE\n", encoding="utf-8")
    os.chmod(priv_key, 0o600)

    remote_cfg = tmp_path / "remote.yaml"
    remote_cfg.write_text(
        f"""
provider: runpod
pod:
  name_prefix: test
ssh:
  user: root
  private_key_path: {priv_key}
  public_key_path: {pub_key}
  strict_host_key_checking: false
remote: {{}}
cleanup:
  terminate_pod: true
  delete_backoff_seconds: 0.0
""",
        encoding="utf-8",
    )

    orig_sigterm = signal.getsignal(signal.SIGTERM)
    observed_handlers: dict[str, object] = {}
    deleted_pods: list[str] = []

    class FakeClient:
        def __init__(self, api_key: str, api_base: str) -> None:
            self.api_key = api_key
            self.api_base = api_base

        def create_pod(self, payload: dict) -> dict:
            return {"id": "pod-m3"}

        def get_pod(self, pod_id: str) -> dict:
            return {"id": pod_id, "publicIp": "203.0.113.7", "portMappings": {"22": 22022}}

        def delete_pod(self, pod_id: str) -> dict:
            handler = signal.getsignal(signal.SIGTERM)
            observed_handlers["during_delete"] = handler
            # Simulate SIGTERM arriving during pod deletion: must be deferred, not abort delete!
            assert callable(handler)
            handler(signal.SIGTERM, None)
            deleted_pods.append(pod_id)
            return {}

    def fake_run_command(cmd, *, check=True, timeout=None):
        if cmd[0] == "rsync":
            observed_handlers["during_rsync"] = signal.getsignal(signal.SIGTERM)
            raise interrupt_exc
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "secret-m3")
    monkeypatch.setattr(runpod, "RunPodClient", FakeClient)
    monkeypatch.setattr(runpod, "wait_for_ssh_ready", lambda *a, **kw: None)
    monkeypatch.setattr(runpod, "create_source_archive", lambda root, dst: {"file_count": 1})
    monkeypatch.setattr(runpod, "run_command", fake_run_command)
    monkeypatch.setattr(runpod, "stream_command", lambda *a, **kw: None)

    out_dir = tmp_path / "out"
    with pytest.raises(type(interrupt_exc)):
        runpod.run_remote_training(
            Namespace(
                remote_config=remote_cfg,
                config=train_cfg,
                output_dir=out_dir,
                run_name="testm3",
                keep_pod=False,
                dry_run=False,
                api_key_env="RUNPOD_API_KEY",
                api_base=runpod.RUNPOD_API_BASE,
            )
        )

    assert deleted_pods == ["pod-m3"]
    assert observed_handlers["during_rsync"] is not orig_sigterm
    assert observed_handlers["during_delete"] is not orig_sigterm
    assert signal.getsignal(signal.SIGTERM) == orig_sigterm

    manifest = json.loads((out_dir / "remote_runpod_job.json").read_text(encoding="utf-8"))
    assert manifest["artifact_download_skipped"] == "interrupted"
    assert manifest["cleanup"]["terminated"] is True
    assert manifest["status"] == "interrupted"
    assert "finished_at" in manifest


@pytest.mark.parametrize(
    "bad_pod_id",
    ["", "../other", "pod/123", "pod?x=1", "pod#frag", "-leading-dash", "pod space", "a" * 129, 12345],
)
def test_audit_m4_validate_pod_id_rejects_unsafe_values(bad_pod_id):
    with pytest.raises(ValueError, match="Invalid RunPod pod_id"):
        runpod.validate_pod_id(bad_pod_id)  # type: ignore[arg-type]

    client = runpod.RunPodClient(api_key="secret", api_base="https://example.test/v1")
    with pytest.raises(ValueError, match="Invalid RunPod pod_id"):
        client.get_pod(bad_pod_id)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid RunPod pod_id"):
        client.delete_pod(bad_pod_id)  # type: ignore[arg-type]

    if isinstance(bad_pod_id, str) and bad_pod_id:
        with pytest.raises(ValueError, match="Invalid RunPod pod_id"):
            runpod.extract_pod_id({"id": bad_pod_id})


def test_audit_m4_valid_pod_id_accepted_and_quoted(monkeypatch):
    seen_urls: list[str] = []

    class FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"id": "pod_abc-123"}'

    def fake_urlopen(request, timeout):
        seen_urls.append(request.full_url)
        return FakeResp()

    monkeypatch.setattr(runpod.urllib.request, "urlopen", fake_urlopen)
    assert runpod.extract_pod_id({"id": "pod_abc-123"}) == "pod_abc-123"
    client = runpod.RunPodClient(api_key="secret", api_base="https://example.test/v1")
    client.get_pod("pod_abc-123")
    client.delete_pod("pod_abc-123")
    assert seen_urls == [
        "https://example.test/v1/pods/pod_abc-123",
        "https://example.test/v1/pods/pod_abc-123",
    ]


@pytest.mark.parametrize(
    "case_variant",
    [
        ".ENV",
        ".ENV.PRODUCTION",
        "Artifacts/model.pt",
        "LOGS/train.log",
        ".SSH/id_ed25519",
        "ID_RSA",
        "ID_ED25519.PUB",
        "Certs/Server.PEM",
        "Remote_RunPod_Job.json",
        "GCP_CREDENTIALS.JSON",
        "Sub/.DS_STORE",
    ],
)
def test_audit_m5_should_include_source_path_is_case_insensitive(case_variant: str):
    assert runpod.should_include_source_path(case_variant) is False


def test_audit_m5_create_source_archive_rejects_ancestor_symlink_and_normalizes_tar_ids(tmp_path: Path):
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "secret.py").write_text("SECRET = 1\n", encoding="utf-8")

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "clean.py").write_text("print('ok')\n", encoding="utf-8")
    (repo / "symdir").symlink_to(outside_dir)

    with pytest.raises(ValueError, match="symlink"):
        runpod.create_source_archive(repo, tmp_path / "bad.tar.gz", file_paths=["symdir/secret.py"])

    archive_path = tmp_path / "good.tar.gz"
    runpod.create_source_archive(repo, archive_path, file_paths=["src/clean.py"])
    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        assert len(members) == 2
        for member in members:
            assert member.uid == 0
            assert member.gid == 0
            assert member.uname == ""
            assert member.gname == ""


def test_audit_m5_git_snapshot_metadata_excludes_untracked_files(monkeypatch, tmp_path: Path):
    commands: list[list[str]] = []

    def fake_run_command(cmd, *, check=True, timeout=None):
        commands.append(list(cmd))
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=" M src/a.py\n", stderr="")

    monkeypatch.setattr(runpod, "run_command", fake_run_command)
    meta = runpod.git_snapshot_metadata(tmp_path)
    assert meta["git_commit"] == "deadbeef"
    assert meta["git_status_short"] == ["M src/a.py"]
    assert ["git", "-C", str(tmp_path), "status", "--short", "--untracked-files=no"] in commands


@pytest.mark.parametrize(
    "bad_script",
    [
        "",
        "src/train_world_model.py; id",
        "../evil.py",
        "/etc/passwd",
        "src/train_ppo.py",
        "src/train_dreamer.py --extra",
        "-c",
        None,
        123,
    ],
)
def test_train_script_allowlist_rejects_arbitrary_paths_and_scripts(bad_script):
    with pytest.raises(ValueError, match="Unsupported train script"):
        runpod.validate_train_script(bad_script)  # type: ignore[arg-type]

    cfg = {
        "provider": "runpod",
        "pod": {"volume_mount_path": "/workspace"},
        "remote": {},
        "training": {"script": bad_script},
    }
    with pytest.raises(ValueError, match="Unsupported train script"):
        runpod.build_remote_training_script(cfg, config_path="configs/dreamer/fourrooms_dreamer.yaml", run_name="r1")


def test_train_script_allowlist_accepts_only_approved_scripts():
    assert runpod.ALLOWED_TRAIN_SCRIPTS == frozenset({"src/train_world_model.py", "src/train_dreamer.py"})
    assert runpod.validate_train_script("src/train_world_model.py") == "src/train_world_model.py"
    assert runpod.validate_train_script("src/train_dreamer.py") == "src/train_dreamer.py"


@pytest.mark.parametrize("name", ["..", "a..b", "../a", "a/b", "a b", "; rm -rf /", "$(id)", "`id`", "a" * 65])
def test_multi_rejects_unsafe_names(name):
    with pytest.raises(ValueError):
        runpod.validate_jobs([{"job_name": name, "config": "configs/dreamer/fourrooms_dreamer.yaml", "seed": 0}], REPO_ROOT)


@pytest.mark.parametrize("seeds", ["", "0,", "0,0", "-1", "1.5", "true", "$(id)", "`id`", "0,1,2,3,4,5,6,7,8"])
def test_multi_rejects_invalid_seed_lists(seeds):
    with pytest.raises(ValueError):
        runpod.parse_jobs(Namespace(config="configs/dreamer/fourrooms_dreamer.yaml", seeds=seeds), REPO_ROOT)


@pytest.mark.parametrize("seed", [-1, True, 1.5, "1"])
def test_multi_rejects_non_integer_seed(seed):
    with pytest.raises(ValueError):
        runpod.validate_jobs([{"job_name": "ok", "config": "configs/dreamer/fourrooms_dreamer.yaml", "seed": seed}], REPO_ROOT)


@pytest.mark.parametrize("path", ["../outside.yaml", "/etc/passwd", "configs", "missing.yaml", "; rm -rf /", "$(id)", "`id`"])
def test_multi_rejects_invalid_config(path):
    with pytest.raises(ValueError):
        runpod.validate_jobs([{"job_name": "ok", "config": path, "seed": 0}], REPO_ROOT)


def test_multi_rejects_symlink_escape_duplicate_names_and_conflicting_modes(tmp_path):
    (tmp_path / "escape").symlink_to(REPO_ROOT / "configs/dreamer/fourrooms_dreamer.yaml")
    with pytest.raises(ValueError):
        runpod.validate_jobs([{"job_name": "ok", "config": "escape", "seed": 0}], tmp_path)
    spec = "ok:configs/dreamer/fourrooms_dreamer.yaml:1"
    for args in [Namespace(job=[spec, spec]), Namespace(job=[spec], config="anything"),
                 Namespace(job=[spec], seeds="0"), Namespace(seeds="0"), Namespace()]:
        with pytest.raises(ValueError):
            runpod.parse_jobs(args, REPO_ROOT)
    jobs = [{"job_name": "ok", "config": "configs/dreamer/fourrooms_dreamer.yaml", "seed": 1}]
    for script in ["src/train_world_model.py", "src/train_dreamer.py; id"]:
        with pytest.raises(ValueError):
            runpod.build_multi_job_launcher(jobs, "/tmp/out", train_script=script)
    with pytest.raises(ValueError):
        runpod.build_multi_job_launcher(jobs, "/tmp/out", train_script="src/train_dreamer.py", extra_args=["--seed=9"])


@pytest.mark.parametrize("threads", [0, -1, 33, True, "2"])
def test_multi_rejects_invalid_threads(threads):
    with pytest.raises(ValueError):
        runpod.validate_threads_per_job(threads)


@pytest.mark.parametrize("threads", ["0", "-1", "abc", "1.5", " ", "$(id)"])
def test_dreamer_rejects_invalid_threads(monkeypatch, threads):
    monkeypatch.setenv("MINIDREAMER_TORCH_NUM_THREADS", threads)
    monkeypatch.setattr(sys, "argv", ["train", "--config", "unused", "--output-dir", "unused"])
    with pytest.raises(ValueError, match="positive integer"):
        train_dreamer.main()


def test_dreamer_rejects_negative_seed(monkeypatch):
    monkeypatch.delenv("MINIDREAMER_TORCH_NUM_THREADS", raising=False)
    monkeypatch.setattr(sys, "argv", ["train", "--config", "unused", "--output-dir", "unused", "--seed", "-1"])
    with pytest.raises(ValueError, match="non-negative"):
        train_dreamer.main()
