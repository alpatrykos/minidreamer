import io
import json
import sys
import tarfile
import urllib.error
from argparse import Namespace
from pathlib import Path

import pytest

import train_world_model
from minidreamer.remote import runpod


def minimal_remote_config() -> dict:
    return {
        "provider": "runpod",
        "pod": {
            "name_prefix": "test-minidreamer",
            "image": "runpod/pytorch:test",
            "gpu_type": "NVIDIA GeForce RTX 4090",
            "gpu_count": 1,
            "cloud_type": "SECURE",
            "container_disk_gb": 50,
            "volume_gb": 80,
            "volume_mount_path": "/workspace",
            "ports": ["22/tcp"],
        },
        "ssh": {"user": "root"},
        "remote": {
            "python": "python3.11",
            "source_dir": "/workspace/src",
            "archive_path": "/workspace/source.tar.gz",
            "runs_root": "/workspace/runs",
        },
    }


def test_train_world_model_main_applies_device_override(monkeypatch, tmp_path: Path):
    captured: dict = {}

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_world_model.py",
            "--config",
            str(tmp_path / "config.yaml"),
            "--output-dir",
            str(tmp_path / "out"),
            "--device",
            "cuda",
        ],
    )
    monkeypatch.setattr(train_world_model, "load_config", lambda path: {"training": {"device": None}})
    monkeypatch.setattr(
        train_world_model,
        "run_training",
        lambda config, *args, **kwargs: captured.setdefault("config", config) or {"ok": True},
    )

    train_world_model.main()

    assert captured["config"]["training"]["device"] == "cuda"


def test_build_pod_payload_uses_runpod_gpu_and_ssh_public_key():
    payload = runpod.build_pod_payload(minimal_remote_config(), "ssh-ed25519 example", "testrun")

    assert payload["name"] == "test-minidreamer-testrun"
    assert payload["cloud"] == "SECURE"
    assert payload["image"] == "runpod/pytorch:test"
    assert payload["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1}
    assert payload["disk"] == 50
    assert payload["mounts"] == {"persistent": {"size": 80, "path": "/workspace"}}
    assert payload["ports"] == ["22/tcp"]
    assert payload["entrypoint"] == ["bash", "-lc"]
    assert isinstance(payload["cmd"], list) and len(payload["cmd"]) == 1
    assert payload["env"]["SSH_PUBLIC_KEY"] == "ssh-ed25519 example"
    assert payload["env"]["PUBLIC_KEY"] == "ssh-ed25519 example"
    assert "RUNPOD_API_KEY" not in json.dumps(payload)


def test_redact_for_manifest_keeps_public_key_but_removes_secrets():
    redacted = runpod.redact_for_manifest(
        {
            "env": {
                "PUBLIC_KEY": "ssh-ed25519 example",
                "RUNPOD_API_KEY": "secret",
                "HF_TOKEN": "token",
                "DATABASE_PASSWORD": "password",
            }
        }
    )

    assert redacted["env"]["PUBLIC_KEY"] == "ssh-ed25519 example"
    assert redacted["env"]["RUNPOD_API_KEY"] == "<redacted>"
    assert redacted["env"]["HF_TOKEN"] == "<redacted>"
    assert redacted["env"]["DATABASE_PASSWORD"] == "<redacted>"


def test_parse_ssh_target_accepts_public_ip_and_port_mapping():
    pod_v1 = {"publicIp": "203.0.113.7", "portMappings": {"22": 19122}}
    assert runpod.parse_ssh_target(pod_v1, "root") == runpod.SshTarget(host="203.0.113.7", port=19122, user="root")

    pod_v2_starting = {
        "status": "STARTING",
        "ssh": {"direct": {"host": "203.0.113.8", "port": 22022, "username": "root", "command": "ssh ..."}},
    }
    assert runpod.parse_ssh_target(pod_v2_starting, "root") is None

    pod_v2_running = {
        "status": "RUNNING",
        "ssh": {"direct": {"host": "203.0.113.8", "port": 22022, "username": "root", "command": "ssh ..."}},
    }
    assert runpod.parse_ssh_target(pod_v2_running, "root") == runpod.SshTarget(host="203.0.113.8", port=22022, user="root")

    pod_v2_runtime_ports = {
        "status": "RUNNING",
        "ssh": {"direct": None},
        "runtime": {"ports": [{"private": 22, "public": 23022, "type": "tcp", "ip": "203.0.113.9"}]},
    }
    assert runpod.parse_ssh_target(pod_v2_runtime_ports, "root") == runpod.SshTarget(
        host="203.0.113.9", port=23022, user="root"
    )


def test_create_source_archive_excludes_local_artifacts(tmp_path: Path):
    repo_root = tmp_path
    (repo_root / "src").mkdir()
    (repo_root / "src" / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (repo_root / "README.md").write_text("# test\n", encoding="utf-8")
    archive_path = tmp_path / "source.tar.gz"

    metadata = runpod.create_source_archive(
        repo_root,
        archive_path,
        file_paths=[
            "src/app.py",
            "README.md",
            ".git/config",
            ".venv/lib/site.py",
            "artifacts/run/checkpoint.pt",
            "logs/train.log",
            "metrics/run_summary.json",
            "__pycache__/app.cpython-311.pyc",
            ".DS_Store",
        ],
    )

    with tarfile.open(archive_path, "r:gz") as tar:
        names = set(tar.getnames())

    assert metadata["file_count"] == 2
    assert "src/app.py" in names
    assert "README.md" in names
    assert runpod.SNAPSHOT_MANIFEST_NAME in names
    assert "artifacts/run/checkpoint.pt" not in names
    assert ".venv/lib/site.py" not in names


def test_remote_training_script_forces_cuda_device():
    script = runpod.build_remote_training_script(
        minimal_remote_config(),
        config_path="configs/fourrooms_world_model.yaml",
        run_name="testrun",
    )

    assert "python3.11 -m venv --system-site-packages .venv" in script
    assert "torch.cuda.is_available()" in script
    assert "--config configs/fourrooms_world_model.yaml" in script
    assert "--device cuda" in script
    assert "/workspace/runs/testrun/logs/remote_train.log" in script


def test_ssh_scp_and_rsync_commands_include_key_port_and_strict_options(tmp_path: Path):
    key = tmp_path / "id_ed25519"
    known_hosts = tmp_path / "known_hosts"
    target = runpod.SshTarget(host="203.0.113.7", port=19122, user="root")

    ssh = runpod.ssh_command(
        target,
        key,
        strict_host_key_checking=False,
        known_hosts_path=known_hosts,
        remote_command="true",
    )
    ssh_strict = runpod.ssh_command(
        target,
        key,
        strict_host_key_checking=True,
        known_hosts_path=known_hosts,
        remote_command="true",
    )
    scp = runpod.scp_upload_command(
        tmp_path / "source.tar.gz",
        target,
        key,
        strict_host_key_checking=False,
        known_hosts_path=known_hosts,
        remote_path="/workspace/source.tar.gz",
    )
    rsync_with_protect = runpod.rsync_download_command(
        target,
        key,
        strict_host_key_checking=False,
        known_hosts_path=known_hosts,
        remote_dir="/workspace/out",
        local_dir=tmp_path / "out",
        protect_args=True,
    )
    rsync_without_protect = runpod.rsync_download_command(
        target,
        key,
        strict_host_key_checking=False,
        known_hosts_path=known_hosts,
        remote_dir="/workspace/out",
        local_dir=tmp_path / "out",
        protect_args=False,
    )

    assert ssh[:4] == ["ssh", "-p", "19122", "-i"]
    assert f"root@{target.host}" in ssh
    assert "StrictHostKeyChecking=accept-new" in ssh
    assert "StrictHostKeyChecking=no" not in ssh
    assert "UserKnownHostsFile=/dev/null" not in ssh
    assert f"UserKnownHostsFile={known_hosts}" in ssh
    assert "IdentitiesOnly=yes" in ssh
    assert "ForwardAgent=no" in ssh
    assert "ClearAllForwardings=yes" in ssh
    assert ssh[-3:] == ["--", f"root@{target.host}", "true"]

    assert "StrictHostKeyChecking=yes" in ssh_strict

    assert scp[:4] == ["scp", "-P", "19122", "-i"]
    assert scp[-3:] == ["--", str(tmp_path / "source.tar.gz"), "root@203.0.113.7:/workspace/source.tar.gz"]

    assert rsync_with_protect[:10] == [
        "rsync",
        "-rz",
        "--protect-args",
        "--no-links",
        "--no-perms",
        "--no-owner",
        "--no-group",
        "--no-devices",
        "--no-specials",
        "-e",
    ]
    assert rsync_with_protect[-3:] == ["--", "root@203.0.113.7:/workspace/out/", f"{tmp_path / 'out'}/"]

    assert rsync_without_protect[:9] == [
        "rsync",
        "-rz",
        "--no-links",
        "--no-perms",
        "--no-owner",
        "--no-group",
        "--no-devices",
        "--no-specials",
        "-e",
    ]
    assert "--protect-args" not in rsync_without_protect
    assert rsync_without_protect[-3:] == ["--", "root@203.0.113.7:/workspace/out/", f"{tmp_path / 'out'}/"]


def test_runpod_client_sends_bearer_auth_and_json(monkeypatch):
    seen: dict = {}

    class FakeResponse:
        status = 201

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"podId": "pod-123"}'

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["method"] = request.get_method()
        seen["headers"] = dict(request.header_items())
        seen["payload"] = json.loads(request.data.decode("utf-8"))
        seen["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(runpod.urllib.request, "urlopen", fake_urlopen)

    client = runpod.RunPodClient(api_key="secret", api_base="https://example.test/v1", timeout_seconds=12)
    response = client.create_pod({"name": "test"})

    assert response == {"podId": "pod-123"}
    assert seen["url"] == "https://example.test/v1/pods"
    assert seen["method"] == "POST"
    assert seen["headers"]["Authorization"] == "Bearer secret"
    assert seen["headers"]["Content-type"] == "application/json"
    assert seen["payload"] == {"name": "test"}
    assert seen["timeout"] == 12


def test_runpod_client_raises_api_error_with_response_body(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            400,
            "bad request",
            hdrs={},
            fp=io.BytesIO(b'{"error": "invalid gpu"}'),
        )

    monkeypatch.setattr(runpod.urllib.request, "urlopen", fake_urlopen)
    client = runpod.RunPodClient(api_key="secret", api_base="https://example.test/v1")

    with pytest.raises(runpod.RunPodApiError, match="invalid gpu"):
        client.create_pod({"name": "test"})


def test_dry_run_does_not_require_api_or_ssh_keys(tmp_path: Path, monkeypatch, capsys):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "train.yaml").write_text("training: {device: null}\n", encoding="utf-8")
    remote_config = tmp_path / "remote.yaml"
    remote_config.write_text(
        """
provider: runpod
pod:
  name_prefix: dry-run
ssh:
  public_key_path: missing.pub
remote: {}
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)

    summary = runpod.run_remote_training(
        Namespace(
            remote_config=remote_config,
            config=tmp_path / "configs" / "train.yaml",
            output_dir=tmp_path / "out",
            run_name="testrun",
            keep_pod=False,
            dry_run=True,
            api_key_env="RUNPOD_API_KEY",
            api_base=runpod.RUNPOD_API_BASE,
        )
    )

    captured = capsys.readouterr()
    assert summary["dry_run"] is True
    assert "remote_training_script" in captured.out
    assert "--device cuda" in captured.out


def test_runpod_smoke_test_config_is_bounded():
    config = runpod.load_config("configs/experiments/runpod_smoke_test.yaml")
    assert config["project"]["name"] == "minidreamer-runpod-smoke-test"
    assert config["collection"]["bootstrap_env_steps"] == 1000
    assert config["collection"]["bootstrap_success_threshold"] == 1
    assert config["collection"]["bootstrap_env_step_cap"] == 1500
    assert config["collection"]["collect_steps_per_iteration"] == 200
    assert config["collection"]["gradient_updates_per_iteration"] == 100
    assert config["training"]["train_steps"] == 250
    assert config["evaluation"]["episodes"] == 4
    assert config["evaluation"]["seeds"] == [0]
    assert config["evaluation"]["eval_every_env_steps"] == 1200
    assert config["comparison"]["env_steps"] == [1200]


def test_runpod_v2_config_and_terminal_status_fail_fast():
    remote_cfg = runpod.load_runpod_config("configs/remote/runpod_world_model.yaml")
    payload = runpod.build_pod_payload(remote_cfg, "ssh-ed25519 AAAA", "smoke1")
    assert runpod.RUNPOD_API_BASE == "https://api.runpod.io/v2"
    assert payload["image"] == "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
    assert payload["gpu"] == {
        "id": "NVIDIA GeForce RTX 4090",
        "count": 1,
        "minVcpuCountPerGpu": 2,
        "minRamPerGpu": 8,
    }
    assert payload["mounts"] == {"persistent": {"size": 80, "path": "/workspace"}}
    assert payload["entrypoint"] == ["bash", "-lc"]

    class FailedPodClient:
        def get_pod(self, pod_id: str) -> dict:
            return {"id": pod_id, "status": "ERROR"}

    with pytest.raises(runpod.RunPodApiError, match="terminal status 'ERROR'"):
        runpod.wait_for_ssh_target(
            FailedPodClient(),  # type: ignore[arg-type]
            "pod-err",
            "root",
            timeout_seconds=10,
            poll_interval_seconds=1,
        )


def test_train_script_selection_via_yaml_and_cli_override():
    base_cfg = minimal_remote_config()
    default_script = runpod.build_remote_training_script(
        base_cfg,
        config_path="configs/fourrooms_world_model.yaml",
        run_name="run1",
    )
    assert "python src/train_world_model.py --config configs/fourrooms_world_model.yaml" in default_script

    yaml_cfg = {**base_cfg, "training": {"script": "src/train_dreamer.py"}}
    yaml_script = runpod.build_remote_training_script(
        yaml_cfg,
        config_path="configs/dreamer/fourrooms_dreamer.yaml",
        run_name="run2",
    )
    assert "python src/train_dreamer.py --config configs/dreamer/fourrooms_dreamer.yaml" in yaml_script
    assert "export PYTHONUNBUFFERED=1" in yaml_script

    cli_override_script = runpod.build_remote_training_script(
        base_cfg,
        config_path="configs/dreamer/fourrooms_dreamer.yaml",
        run_name="run3",
        train_script="src/train_dreamer.py",
    )
    assert "python src/train_dreamer.py --config configs/dreamer/fourrooms_dreamer.yaml" in cli_override_script

    with pytest.raises(ValueError, match="Unsupported train script"):
        runpod.build_remote_training_script(
            base_cfg,
            config_path="configs/dreamer/fourrooms_dreamer.yaml",
            run_name="run4",
            train_script="scripts/evil.py",
        )


def test_runpod_dreamer_config_dry_run(tmp_path: Path, monkeypatch, capsys):
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo_root)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)

    remote_cfg = runpod.load_runpod_config("configs/remote/runpod_dreamer.yaml")
    assert remote_cfg["pod"]["name_prefix"] == "minidreamer-dreamer"
    assert remote_cfg["training"]["script"] == "src/train_dreamer.py"
    assert remote_cfg["cleanup"]["terminate_pod"] is True

    summary = runpod.run_remote_training(
        Namespace(
            remote_config=Path("configs/remote/runpod_dreamer.yaml"),
            config=Path("configs/dreamer/fourrooms_dreamer.yaml"),
            output_dir=tmp_path / "dreamer_out",
            run_name="dreamer-dry-check",
            train_script=None,
            keep_pod=False,
            dry_run=True,
            api_key_env="RUNPOD_API_KEY",
            api_base=runpod.RUNPOD_API_BASE,
        )
    )
    captured = capsys.readouterr()
    assert summary["dry_run"] is True
    assert summary["train_script"] == "src/train_dreamer.py"
    assert summary["pod_payload"]["name"] == "minidreamer-dreamer-dreamer-dry-check"
    assert "python src/train_dreamer.py --config configs/dreamer/fourrooms_dreamer.yaml" in summary["remote_training_script"]
    assert "--device cuda" in summary["remote_training_script"]
    assert "src/train_dreamer.py" in captured.out
