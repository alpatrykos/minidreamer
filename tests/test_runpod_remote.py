import io
import json
import sys
import socket
import subprocess
import tarfile
import urllib.error
from argparse import Namespace
from pathlib import Path

import pytest

import train_world_model
import train_dreamer
from minidreamer.remote import runpod


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("threads", [None, 2])
def test_multi_launcher_real_parallel_bash(tmp_path, monkeypatch, failure, threads):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "config with ' quotes.yaml").touch()
    (tmp_path / "src/train_dreamer.py").write_text('''import argparse, json, os, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--config'); p.add_argument('--output-dir'); p.add_argument('--seed', type=int)
a = p.parse_args()
out = Path(a.output_dir)
(out / 'started').touch()
deadline = time.monotonic() + 5
while len(list(out.parent.glob('*/started'))) != 2:
    if time.monotonic() > deadline: raise SystemExit(9)
    time.sleep(.01)
assert all(os.environ[k] == '2' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'MINIDREAMER_TORCH_NUM_THREADS'))
assert os.environ['PYTHONUNBUFFERED'] == '1'
print('progress', flush=True)
time.sleep(.1)
(out / 'finished').touch()
raise SystemExit(a.seed)
''')
    jobs = [{"job_name": "first", "config": "config with ' quotes.yaml", "seed": 0},
            {"job_name": "second", "config": "config with ' quotes.yaml", "seed": int(failure)}]
    output = str(tmp_path / "output ' $(touch INJECTED)")
    script = runpod.build_multi_job_launcher(jobs, output, train_script="src/train_dreamer.py",
                                            threads_per_job=threads, python=sys.executable)
    # Remote hosts use nproc; supply a deterministic CPU count on macOS too.
    script = "nproc() { echo 4; }\n" + script
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == int(failure), result.stderr
    records = json.loads((Path(output) / "multi_job_status.json").read_text())
    assert [records[name]["exit_code"] for name in ("first", "second")] == [0, int(failure)]
    assert all((Path(output) / name / "finished").exists() for name in records)
    assert not (tmp_path / "INJECTED").exists()
    assert 'trap cleanup EXIT' in script


def test_dreamer_cli_defaults_unchanged(monkeypatch, tmp_path):
    captured = {}
    config = {"project": {"seed": 13}}
    monkeypatch.delenv("MINIDREAMER_TORCH_NUM_THREADS", raising=False)
    monkeypatch.setattr(sys, "argv", ["train", "--config", "unused", "--output-dir", str(tmp_path)])
    monkeypatch.setattr(train_dreamer, "load_config", lambda p: config)
    monkeypatch.setattr(train_dreamer, "run_online_dreamer_training", lambda **kw: captured.update(kw))
    def unexpected(*args):
        raise AssertionError("Default thread count must remain unchanged")
    monkeypatch.setattr(train_dreamer.torch, "set_num_threads", unexpected)
    train_dreamer.main()
    assert captured["config"] is config


@pytest.mark.parametrize("mode", ["seeds", "pack"])
def test_multi_offline_dry_run(tmp_path, monkeypatch, mode):
    def blocked(*a, **kw):
        raise AssertionError("Network forbidden")
    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(runpod, "RunPodClient", blocked)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    options = ["--config", "configs/dreamer/fourrooms_dreamer.yaml", "--seeds", "0,1,2"] if mode == "seeds" else [
        "--job", "exp4b_seed1:configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml:1",
        "--job", "exp4b_seed2:configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml:2",
        "--job", "baseline_seed1:configs/dreamer/fourrooms_dreamer.yaml:1"]
    args = runpod.build_arg_parser().parse_args([
        "--remote-config", "configs/remote/runpod_dreamer.yaml", "--output-dir", str(tmp_path),
        "--dry-run", *options])
    result = runpod.run_remote_training(args)
    assert len(result["jobs"]) == 3
    assert "cpus=$(nproc)" in result["remote_training_script"]
    path = tmp_path / "remote_runpod_job.json"
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text())["jobs"] == result["jobs"]


@pytest.mark.parametrize("threads", [None, "", "3"])
def test_dreamer_cli_seed_and_threads(monkeypatch, tmp_path, threads):
    captured = {}
    monkeypatch.setattr(sys, "argv", ["train", "--config", "unused", "--output-dir", str(tmp_path), "--seed", "7"])
    monkeypatch.setattr(train_dreamer, "load_config", lambda p: {"project": {"seed": 0}})
    monkeypatch.setattr(train_dreamer, "run_online_dreamer_training", lambda **kw: captured.update(kw))
    calls = []
    monkeypatch.setattr(train_dreamer.torch, "set_num_threads", calls.append)
    monkeypatch.delenv("MINIDREAMER_TORCH_NUM_THREADS", raising=False)
    if threads is not None:
        monkeypatch.setenv("MINIDREAMER_TORCH_NUM_THREADS", threads)
    train_dreamer.main()
    assert captured["config"]["seed"] == captured["config"]["project"]["seed"] == 7
    assert calls == ([3] if threads else [])


def test_dreamer_seed_persisted_real_training(monkeypatch, tmp_path):
    config = runpod.load_config("configs/dreamer/fourrooms_dreamer.yaml")
    config["env"]["id"] = "MiniGrid-Empty-5x5-v0"
    config["env"]["max_steps"] = 8
    config["collection"].update(bootstrap_env_steps=16, bootstrap_success_threshold=0,
        bootstrap_env_step_cap=16, total_env_steps=16, initial_wm_warmup_updates=0, initial_joint_updates=0)
    config["evaluation"].update(episodes=1, final_episodes=1)
    config["training"]["device"] = "cpu"
    monkeypatch.setattr(train_dreamer, "load_config", lambda p: config)
    monkeypatch.setattr(sys, "argv", ["train", "--config", "unused", "--output-dir", str(tmp_path), "--seed", "7"])
    train_dreamer.main()
    resolved = runpod.load_config(tmp_path / "resolved_config.yaml")
    assert resolved["seed"] == resolved["project"]["seed"] == 7
    assert json.loads((tmp_path / "metrics/run_summary.json").read_text())["seed"] == 7


def test_multi_failure_downloads_and_terminates(tmp_path, monkeypatch):
    events = []
    monkeypatch.setenv("RUNPOD_API_KEY", "test-secret")
    monkeypatch.setattr(runpod, "read_public_key", lambda *a, **k: "ssh-ed25519 AAAA")
    monkeypatch.setattr(runpod, "require_private_key", lambda *a: tmp_path / "key")
    class Client:
        def __init__(self, **kw): pass
        def create_pod(self, payload): return {"id": "test-pod"}
        def delete_pod(self, pod): events.append("terminate")
    monkeypatch.setattr(runpod, "RunPodClient", Client)
    monkeypatch.setattr(runpod, "wait_for_ssh_target", lambda *a, **k: ({}, runpod.SshTarget("203.0.113.1", 22, "root")))
    monkeypatch.setattr(runpod, "wait_for_ssh_ready", lambda *a, **k: None)
    monkeypatch.setattr(runpod, "create_source_archive", lambda *a: {})
    monkeypatch.setattr(runpod, "rsync_supports_protect_args", lambda: False)
    def command(cmd, **kw):
        events.append(cmd[0])
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(runpod, "run_command", command)
    def fail(*a, **kw):
        raise subprocess.CalledProcessError(1, "ssh")
    monkeypatch.setattr(runpod, "stream_command", fail)
    args = runpod.build_arg_parser().parse_args(["--remote-config", "configs/remote/runpod_dreamer.yaml",
        "--config", "configs/dreamer/fourrooms_dreamer.yaml", "--seeds", "0,1", "--output-dir", str(tmp_path)])
    with pytest.raises(subprocess.CalledProcessError):
        runpod.run_remote_training(args)
    assert events[-2:] == ["rsync", "terminate"]
    manifest = json.loads((tmp_path / "remote_runpod_job.json").read_text())
    assert manifest["status"] == "failed" and manifest["cleanup"]["terminated"]
    assert len(manifest["jobs"]) == 2
    assert "test-secret" not in json.dumps(manifest)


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
