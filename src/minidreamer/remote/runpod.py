from __future__ import annotations

import argparse
import io
import json
import os
import shlex
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from minidreamer.config import load_config
from minidreamer.utils.common import write_json

RUNPOD_API_BASE = "https://rest.runpod.io/v1"
SNAPSHOT_MANIFEST_NAME = ".minidreamer_remote_snapshot.json"
DEFAULT_BOOTSTRAP_COMMAND = (
    "apt-get update && "
    "DEBIAN_FRONTEND=noninteractive apt-get install -y openssh-server rsync && "
    "mkdir -p /run/sshd /root/.ssh && chmod 700 /root/.ssh && "
    "PUBLIC_KEY_VALUE=\"${SSH_PUBLIC_KEY:-${PUBLIC_KEY:-}}\" && "
    "if [ -n \"$PUBLIC_KEY_VALUE\" ]; then "
    "printf '%s\\n' \"$PUBLIC_KEY_VALUE\" > /root/.ssh/authorized_keys; "
    "chmod 600 /root/.ssh/authorized_keys; "
    "fi && "
    "service ssh start && "
    "sleep infinity"
)
SENSITIVE_KEY_NAMES = {"API_KEY", "RUNPOD_API_KEY"}
SENSITIVE_KEY_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")


def is_sensitive_manifest_key(key: str) -> bool:
    normalized = key.upper()
    return normalized in SENSITIVE_KEY_NAMES or normalized.endswith(SENSITIVE_KEY_SUFFIXES)


def redact_for_manifest(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "<redacted>" if is_sensitive_manifest_key(str(key)) else redact_for_manifest(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_for_manifest(item) for item in value]
    return value


class RunPodApiError(RuntimeError):
    """Raised when RunPod's REST API returns an error response."""


@dataclass(frozen=True)
class SshTarget:
    host: str
    port: int
    user: str


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def expand_path(path: str | Path) -> Path:
    return Path(path).expanduser()


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping.")
    return value


def load_runpod_config(path: str | Path) -> dict[str, Any]:
    config = load_config(path)
    provider = config.get("provider")
    if provider != "runpod":
        raise ValueError(f"Remote config provider must be 'runpod', got {provider!r}.")
    return config


def read_public_key(path: str | Path, *, required: bool) -> str:
    expanded = expand_path(path)
    if expanded.exists():
        return expanded.read_text(encoding="utf-8").strip()
    if required:
        raise FileNotFoundError(f"SSH public key not found: {expanded}")
    return f"<contents of {expanded}>"


def require_private_key(path: str | Path) -> Path:
    expanded = expand_path(path)
    if not expanded.exists():
        raise FileNotFoundError(f"SSH private key not found: {expanded}")
    return expanded


def build_bootstrap_command(remote_config: dict[str, Any]) -> str:
    pod_cfg = require_mapping(remote_config.get("pod", {}), "pod")
    return str(pod_cfg.get("bootstrap_command", DEFAULT_BOOTSTRAP_COMMAND))


def build_pod_payload(remote_config: dict[str, Any], public_key: str, run_name: str) -> dict[str, Any]:
    pod_cfg = require_mapping(remote_config.get("pod", {}), "pod")
    env = dict(require_mapping(pod_cfg.get("env", {}), "pod.env"))
    env.setdefault("SSH_PUBLIC_KEY", public_key)
    env.setdefault("PUBLIC_KEY", public_key)

    gpu_type_ids = pod_cfg.get("gpu_type_ids")
    if gpu_type_ids is None:
        gpu_type = pod_cfg.get("gpu_type", "NVIDIA GeForce RTX 4090")
        gpu_type_ids = [gpu_type]

    payload: dict[str, Any] = {
        "name": f"{pod_cfg.get('name_prefix', 'minidreamer')}-{run_name}",
        "computeType": "GPU",
        "cloudType": pod_cfg.get("cloud_type", "SECURE"),
        "imageName": pod_cfg.get("image", "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu"),
        "gpuTypeIds": list(gpu_type_ids),
        "gpuCount": int(pod_cfg.get("gpu_count", 1)),
        "gpuTypePriority": pod_cfg.get("gpu_type_priority", "availability"),
        "containerDiskInGb": int(pod_cfg.get("container_disk_gb", 50)),
        "volumeInGb": int(pod_cfg.get("volume_gb", 80)),
        "volumeMountPath": pod_cfg.get("volume_mount_path", "/workspace"),
        "ports": list(pod_cfg.get("ports", ["22/tcp"])),
        "supportPublicIp": bool(pod_cfg.get("support_public_ip", True)),
        "dockerStartCmd": ["bash", "-lc", build_bootstrap_command(remote_config)],
        "env": env,
    }

    optional_int_fields = {
        "min_vcpu_per_gpu": "minVCPUPerGPU",
        "min_ram_per_gpu": "minRAMPerGPU",
        "min_download_mbps": "minDownloadMbps",
        "min_upload_mbps": "minUploadMbps",
    }
    for config_key, payload_key in optional_int_fields.items():
        if config_key in pod_cfg:
            payload[payload_key] = int(pod_cfg[config_key])

    if "allowed_cuda_versions" in pod_cfg:
        payload["allowedCudaVersions"] = list(pod_cfg["allowed_cuda_versions"])
    if "country_codes" in pod_cfg:
        payload["countryCodes"] = list(pod_cfg["country_codes"])
    if "data_center_ids" in pod_cfg:
        payload["dataCenterIds"] = list(pod_cfg["data_center_ids"])

    return payload


class RunPodClient:
    def __init__(self, api_key: str, api_base: str = RUNPOD_API_BASE, timeout_seconds: int = 60) -> None:
        if not api_key:
            raise ValueError("RUNPOD_API_KEY is required.")
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        expected_statuses: Iterable[int] = (200,),
    ) -> dict[str, Any]:
        data = None
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.api_base}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                status = int(response.status)
                body = response.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RunPodApiError(f"RunPod API {method} {path} failed with {exc.code}: {body}") from exc

        if status not in set(expected_statuses):
            decoded = body.decode("utf-8", errors="replace")
            raise RunPodApiError(f"RunPod API {method} {path} returned {status}: {decoded}")
        if not body:
            return {}
        return json.loads(body.decode("utf-8"))

    def create_pod(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/pods", payload, expected_statuses=(200, 201))

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self.request("GET", f"/pods/{pod_id}", expected_statuses=(200,))

    def delete_pod(self, pod_id: str) -> dict[str, Any]:
        return self.request("DELETE", f"/pods/{pod_id}", expected_statuses=(200, 202, 204))


def extract_pod_id(response: dict[str, Any]) -> str:
    pod_id = response.get("id") or response.get("podId")
    if not pod_id:
        raise RunPodApiError(f"RunPod create response did not include a pod id: {response}")
    return str(pod_id)


def parse_ssh_target(pod: dict[str, Any], user: str) -> SshTarget | None:
    host = pod.get("publicIp")
    port_mappings = pod.get("portMappings") or {}
    port = port_mappings.get("22") or port_mappings.get(22)
    if host and port:
        return SshTarget(host=str(host), port=int(port), user=user)
    return None


def wait_for_ssh_target(
    client: RunPodClient,
    pod_id: str,
    user: str,
    *,
    timeout_seconds: int,
    poll_interval_seconds: int,
) -> tuple[dict[str, Any], SshTarget]:
    deadline = time.monotonic() + timeout_seconds
    latest_pod: dict[str, Any] = {}
    while time.monotonic() < deadline:
        latest_pod = client.get_pod(pod_id)
        target = parse_ssh_target(latest_pod, user)
        if target is not None:
            return latest_pod, target
        time.sleep(poll_interval_seconds)
    raise TimeoutError(f"Timed out waiting for public SSH mapping on RunPod pod {pod_id}: {latest_pod}")


def run_command(command: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=check, text=True, capture_output=True)


def stream_command(command: Sequence[str], local_log_path: Path | None = None) -> None:
    local_log_path_handle = None
    if local_log_path is not None:
        local_log_path.parent.mkdir(parents=True, exist_ok=True)
        local_log_path_handle = local_log_path.open("a", encoding="utf-8")
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            if local_log_path_handle is not None:
                local_log_path_handle.write(line)
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, list(command))
    finally:
        if local_log_path_handle is not None:
            local_log_path_handle.close()


def git_output(repo_root: Path, args: Sequence[str], *, check: bool = True) -> str:
    result = run_command(["git", *args], check=check)
    return result.stdout.strip()


def list_snapshot_files(repo_root: Path) -> list[str]:
    output = git_output(repo_root, ["ls-files", "--cached", "--others", "--exclude-standard"])
    return [line for line in output.splitlines() if line and should_include_source_path(line)]


def should_include_source_path(path: str) -> bool:
    parts = Path(path).parts
    excluded_dirs = {
        ".git",
        ".venv",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "artifacts",
        "checkpoints",
        "metrics",
        "logs",
    }
    if any(part in excluded_dirs for part in parts):
        return False
    name = Path(path).name
    if name == ".DS_Store" or name.endswith((".pyc", ".pyo")):
        return False
    return True


def git_snapshot_metadata(repo_root: Path) -> dict[str, Any]:
    try:
        commit = git_output(repo_root, ["rev-parse", "HEAD"])
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    try:
        status = git_output(repo_root, ["status", "--short"])
    except (subprocess.CalledProcessError, FileNotFoundError):
        status = ""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_status_short": status.splitlines() if status else [],
    }


def create_source_archive(
    repo_root: str | Path,
    archive_path: str | Path,
    *,
    file_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    archive_path = Path(archive_path)
    selected_files = list(file_paths) if file_paths is not None else list_snapshot_files(repo_root)
    selected_files = [path for path in selected_files if should_include_source_path(path)]

    metadata = git_snapshot_metadata(repo_root)
    metadata["file_count"] = len(selected_files)
    metadata["snapshot_manifest"] = SNAPSHOT_MANIFEST_NAME

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        for relative_path in selected_files:
            source_path = repo_root / relative_path
            if source_path.is_file():
                tar.add(source_path, arcname=relative_path, recursive=False)
        manifest_bytes = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8")
        manifest_info = tarfile.TarInfo(SNAPSHOT_MANIFEST_NAME)
        manifest_info.size = len(manifest_bytes)
        manifest_info.mtime = int(time.time())
        tar.addfile(manifest_info, io.BytesIO(manifest_bytes))
    return metadata


def repo_relative_path(path: str | Path, repo_root: str | Path) -> str:
    return str(Path(path).resolve().relative_to(Path(repo_root).resolve()))


def remote_paths(remote_config: dict[str, Any], run_name: str) -> dict[str, str]:
    pod_cfg = require_mapping(remote_config.get("pod", {}), "pod")
    remote_cfg = require_mapping(remote_config.get("remote", {}), "remote")
    mount_path = str(pod_cfg.get("volume_mount_path", "/workspace")).rstrip("/")
    source_dir = str(remote_cfg.get("source_dir", f"{mount_path}/minidreamer-src"))
    archive_path = str(remote_cfg.get("archive_path", f"{mount_path}/minidreamer-source.tar.gz"))
    runs_root = str(remote_cfg.get("runs_root", f"{mount_path}/minidreamer-runs")).rstrip("/")
    output_dir = str(remote_cfg.get("output_dir", f"{runs_root}/{run_name}"))
    return {
        "source_dir": source_dir,
        "archive_path": archive_path,
        "output_dir": output_dir,
    }


def shell_join(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def build_remote_training_script(
    remote_config: dict[str, Any],
    *,
    config_path: str,
    run_name: str,
) -> str:
    remote_cfg = require_mapping(remote_config.get("remote", {}), "remote")
    paths = remote_paths(remote_config, run_name)
    python_bin = str(remote_cfg.get("python", "python3.11"))
    pip_install_args = list(remote_cfg.get("pip_install_args", ["-e", "."]))
    install_command = shell_join(["python", "-m", "pip", "install", *pip_install_args])
    training_command = shell_join(
        [
            "python",
            "src/train_world_model.py",
            "--config",
            config_path,
            "--output-dir",
            paths["output_dir"],
            "--device",
            "cuda",
        ]
    )
    return "\n".join(
        [
            "set -euo pipefail",
            f"rm -rf {shlex.quote(paths['source_dir'])}",
            f"mkdir -p {shlex.quote(paths['source_dir'])} {shlex.quote(paths['output_dir'])}/logs",
            f"tar -xzf {shlex.quote(paths['archive_path'])} -C {shlex.quote(paths['source_dir'])}",
            f"cd {shlex.quote(paths['source_dir'])}",
            f"{shlex.quote(python_bin)} -m venv --system-site-packages .venv",
            ". .venv/bin/activate",
            "python -m pip install --upgrade pip",
            install_command,
            "python - <<'PY'",
            "import torch",
            "if not torch.cuda.is_available():",
            "    raise SystemExit('CUDA is not available inside the RunPod container.')",
            "print({'cuda': True, 'device_count': torch.cuda.device_count(), 'device': torch.cuda.get_device_name(0)})",
            "PY",
            f"{training_command} 2>&1 | tee {shlex.quote(paths['output_dir'])}/logs/remote_train.log",
        ]
    )


def ssh_options(private_key: Path, *, strict_host_key_checking: bool) -> list[str]:
    options = [
        "-i",
        str(private_key),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=30",
    ]
    if not strict_host_key_checking:
        options.extend(["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"])
    return options


def ssh_command(target: SshTarget, private_key: Path, *, strict_host_key_checking: bool, remote_command: str) -> list[str]:
    return [
        "ssh",
        "-p",
        str(target.port),
        *ssh_options(private_key, strict_host_key_checking=strict_host_key_checking),
        f"{target.user}@{target.host}",
        remote_command,
    ]


def scp_upload_command(
    source_path: Path,
    target: SshTarget,
    private_key: Path,
    *,
    strict_host_key_checking: bool,
    remote_path: str,
) -> list[str]:
    return [
        "scp",
        "-P",
        str(target.port),
        *ssh_options(private_key, strict_host_key_checking=strict_host_key_checking),
        str(source_path),
        f"{target.user}@{target.host}:{remote_path}",
    ]


def rsync_download_command(
    target: SshTarget,
    private_key: Path,
    *,
    strict_host_key_checking: bool,
    remote_dir: str,
    local_dir: Path,
) -> list[str]:
    ssh_parts = [
        "ssh",
        "-p",
        str(target.port),
        *ssh_options(private_key, strict_host_key_checking=strict_host_key_checking),
    ]
    return [
        "rsync",
        "-az",
        "-e",
        shell_join(ssh_parts),
        f"{target.user}@{target.host}:{remote_dir.rstrip('/')}/",
        f"{local_dir}/",
    ]


def wait_for_ssh_ready(
    target: SshTarget,
    private_key: Path,
    *,
    strict_host_key_checking: bool,
    timeout_seconds: int,
    poll_interval_seconds: int,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    command = ssh_command(
        target,
        private_key,
        strict_host_key_checking=strict_host_key_checking,
        remote_command="true",
    )
    while time.monotonic() < deadline:
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode == 0:
            return
        time.sleep(poll_interval_seconds)
    raise TimeoutError(f"Timed out waiting for SSH readiness at {target.user}@{target.host}:{target.port}")


def write_job_manifest(local_output_dir: Path, manifest: dict[str, Any]) -> None:
    write_json(local_output_dir / "remote_runpod_job.json", manifest)


def run_remote_training(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path.cwd()
    remote_config = load_runpod_config(args.remote_config)
    run_name = args.run_name or utc_timestamp()
    ssh_cfg = require_mapping(remote_config.get("ssh", {}), "ssh")
    local_output_dir = Path(args.output_dir)
    public_key = read_public_key(ssh_cfg.get("public_key_path", "~/.ssh/id_ed25519.pub"), required=not args.dry_run)
    payload = build_pod_payload(remote_config, public_key, run_name)
    config_rel = repo_relative_path(args.config, repo_root)
    remote_script = build_remote_training_script(remote_config, config_path=config_rel, run_name=run_name)

    if args.dry_run:
        dry_run_summary = {"pod_payload": redact_for_manifest(payload), "remote_training_script": remote_script}
        print(json.dumps(dry_run_summary, indent=2, sort_keys=True))
        return {"dry_run": True, **dry_run_summary}

    private_key = require_private_key(ssh_cfg.get("private_key_path", "~/.ssh/id_ed25519"))
    local_output_dir.mkdir(parents=True, exist_ok=True)
    api_key_env = str(args.api_key_env)
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise ValueError(f"{api_key_env} is required in the environment.")

    strict_host_key_checking = bool(ssh_cfg.get("strict_host_key_checking", False))
    wait_timeout = int(ssh_cfg.get("max_wait_seconds", 900))
    poll_interval = int(ssh_cfg.get("poll_interval_seconds", 10))
    ssh_user = str(ssh_cfg.get("user", "root"))
    cleanup_cfg = require_mapping(remote_config.get("cleanup", {}), "cleanup")
    terminate_pod = bool(cleanup_cfg.get("terminate_pod", True)) and not args.keep_pod
    paths = remote_paths(remote_config, run_name)
    manifest: dict[str, Any] = {
        "run_name": run_name,
        "provider": "runpod",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pod_payload": redact_for_manifest(payload),
        "local_output_dir": str(local_output_dir),
        "remote_paths": paths,
        "pod": None,
        "ssh_target": None,
        "source_snapshot": None,
        "status": "starting",
        "cleanup": {"requested": terminate_pod, "terminated": False},
    }

    client = RunPodClient(api_key=api_key, api_base=args.api_base)
    pod_id: str | None = None
    target: SshTarget | None = None
    try:
        create_response = client.create_pod(payload)
        pod_id = extract_pod_id(create_response)
        manifest["pod"] = {"id": pod_id, "create_response": redact_for_manifest(create_response)}
        write_job_manifest(local_output_dir, manifest)
        print(f"Created RunPod pod {pod_id}; waiting for public SSH mapping.")

        pod, target = wait_for_ssh_target(
            client,
            pod_id,
            ssh_user,
            timeout_seconds=wait_timeout,
            poll_interval_seconds=poll_interval,
        )
        manifest["pod"]["latest_response"] = redact_for_manifest(pod)
        manifest["ssh_target"] = {"host": target.host, "port": target.port, "user": target.user}
        write_job_manifest(local_output_dir, manifest)

        print(f"Waiting for SSH readiness at {target.user}@{target.host}:{target.port}.")
        wait_for_ssh_ready(
            target,
            private_key,
            strict_host_key_checking=strict_host_key_checking,
            timeout_seconds=wait_timeout,
            poll_interval_seconds=poll_interval,
        )

        with tempfile.TemporaryDirectory(prefix="minidreamer-runpod-") as temp_dir:
            archive_path = Path(temp_dir) / "source.tar.gz"
            snapshot = create_source_archive(repo_root, archive_path)
            manifest["source_snapshot"] = snapshot
            write_job_manifest(local_output_dir, manifest)

            print(f"Uploading source snapshot to {paths['archive_path']}.")
            run_command(
                scp_upload_command(
                    archive_path,
                    target,
                    private_key,
                    strict_host_key_checking=strict_host_key_checking,
                    remote_path=paths["archive_path"],
                )
            )

        print("Starting remote world-model training.")
        remote_command = "bash -lc " + shlex.quote(remote_script)
        stream_command(
            ssh_command(
                target,
                private_key,
                strict_host_key_checking=strict_host_key_checking,
                remote_command=remote_command,
            ),
            local_log_path=local_output_dir / "logs" / "remote_launcher.log",
        )
        manifest["status"] = "training_completed"
        write_job_manifest(local_output_dir, manifest)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        write_job_manifest(local_output_dir, manifest)
        raise
    finally:
        if target is not None:
            try:
                print(f"Downloading remote artifacts from {paths['output_dir']}.")
                download_result = run_command(
                    rsync_download_command(
                        target,
                        private_key,
                        strict_host_key_checking=strict_host_key_checking,
                        remote_dir=paths["output_dir"],
                        local_dir=local_output_dir,
                    ),
                    check=False,
                )
                if download_result.returncode != 0:
                    manifest["artifact_download_error"] = download_result.stderr or download_result.stdout
            except Exception as download_exc:
                manifest["artifact_download_error"] = str(download_exc)
        if pod_id is not None and terminate_pod:
            try:
                client.delete_pod(pod_id)
                manifest["cleanup"]["terminated"] = True
                print(f"Terminated RunPod pod {pod_id}.")
            except Exception as delete_exc:
                manifest["cleanup"]["delete_error"] = str(delete_exc)
                print(f"Failed to terminate RunPod pod {pod_id}: {delete_exc}")
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_job_manifest(local_output_dir, manifest)

    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the MiniDreamer world model on a RunPod GPU Pod.")
    parser.add_argument("--remote-config", type=Path, required=True, help="RunPod remote training config.")
    parser.add_argument("--config", type=Path, required=True, help="World-model training config from this repository.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local artifact directory to download into.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional stable name for the remote run.")
    parser.add_argument("--keep-pod", action="store_true", help="Leave the RunPod pod running after training finishes.")
    parser.add_argument("--dry-run", action="store_true", help="Print the RunPod payload and remote script without network access.")
    parser.add_argument("--api-key-env", type=str, default="RUNPOD_API_KEY", help="Environment variable containing the RunPod API key.")
    parser.add_argument("--api-base", type=str, default=RUNPOD_API_BASE, help="RunPod REST API base URL.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    manifest = run_remote_training(args)
    if not args.dry_run:
        print(json.dumps({"status": manifest["status"], "output_dir": str(args.output_dir)}, sort_keys=True))


if __name__ == "__main__":
    main()
