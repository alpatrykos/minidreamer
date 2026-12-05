from __future__ import annotations

import argparse
import base64
import binascii
import functools
import io
import ipaddress
import json
import os
import re
import shlex
import signal
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Sequence

from minidreamer.config import load_config
from minidreamer.utils.common import write_json

RUNPOD_API_BASE = "https://api.runpod.io/v2"
DEFAULT_RUNPOD_IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
DEFAULT_TRAIN_SCRIPT = "src/train_world_model.py"
ALLOWED_TRAIN_SCRIPTS = frozenset({"src/train_world_model.py", "src/train_dreamer.py"})
SNAPSHOT_MANIFEST_NAME = ".minidreamer_remote_snapshot.json"
DEFAULT_BOOTSTRAP_COMMAND = (
    "apt-get update && "
    "DEBIAN_FRONTEND=noninteractive apt-get install -y openssh-server rsync && "
    "mkdir -p /run/sshd /root/.ssh /etc/ssh/sshd_config.d && chmod 700 /root/.ssh && "
    "printf '%s\\n' "
    "'PasswordAuthentication no' "
    "'KbdInteractiveAuthentication no' "
    "'ChallengeResponseAuthentication no' "
    "'PermitRootLogin prohibit-password' "
    "'AllowTcpForwarding no' "
    "'X11Forwarding no' "
    "> /etc/ssh/sshd_config.d/00-minidreamer-hardening.conf && "
    "PUBLIC_KEY_VALUE=\"${SSH_PUBLIC_KEY:-${PUBLIC_KEY:-}}\" && "
    "if [ -n \"$PUBLIC_KEY_VALUE\" ]; then "
    "printf '%s\\n' \"$PUBLIC_KEY_VALUE\" > /root/.ssh/authorized_keys; "
    "chmod 600 /root/.ssh/authorized_keys; "
    "fi && "
    "ssh-keygen -A && "
    "service ssh start && "
    "sleep infinity"
)

ALLOWED_PUBLIC_KEY_NAMES = frozenset({"PUBLIC_KEY", "SSH_PUBLIC_KEY"})
SENSITIVE_KEY_SUBSTRINGS = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "PRIVATE_KEY",
    "API_KEY",
    "ACCESS_KEY",
    "AUTH",
    "CREDENTIAL",
    "DSN",
)
_BEARER_PATTERN = re.compile(r"(?i)(Bearer\s+)[^\s\"',;]+")
_PRIVATE_KEY_BLOCK_PATTERN = re.compile(
    r"-----BEGIN [A-Z0-9 _-]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 _-]*PRIVATE KEY-----|$)"
)
_RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_POD_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_ALLOWED_PUBLIC_KEY_PREFIXES = (
    "ssh-ed25519 ",
    "ssh-rsa ",
    "ecdsa-sha2-nistp",
    "sk-ssh-ed25519@openssh.com ",
    "sk-ecdsa-sha2-nistp256@openssh.com ",
)
_ALLOWED_PUBLIC_KEY_EXACT_TYPES = frozenset(
    {
        "ssh-ed25519",
        "ssh-rsa",
        "sk-ssh-ed25519@openssh.com",
        "sk-ecdsa-sha2-nistp256@openssh.com",
    }
)
_ECDSA_KEY_TYPE_PATTERN = re.compile(r"^ecdsa-sha2-nistp(?:256|384|521)$")
_HOSTNAME_PATTERN = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)
_SSH_USER_PATTERN = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
_SAFE_REMOTE_PATH_PATTERN = re.compile(r"^/[A-Za-z0-9/._-]+$")

DEFAULT_GIT_TIMEOUT_SECONDS = 60.0
DEFAULT_SCP_TIMEOUT_SECONDS = 300.0
DEFAULT_RSYNC_TIMEOUT_SECONDS = 600.0
DEFAULT_SSH_PROBE_TIMEOUT_SECONDS = 20.0
DEFAULT_DELETE_MAX_ATTEMPTS = 4
DEFAULT_DELETE_BACKOFF_SECONDS = 1.0

_DEFAULT_URLOPEN = urllib.request.urlopen


def is_sensitive_manifest_key(key: str) -> bool:
    normalized = key.upper()
    if normalized in ALLOWED_PUBLIC_KEY_NAMES:
        return False
    return any(marker in normalized for marker in SENSITIVE_KEY_SUBSTRINGS)


def scrub_secrets(text: str, *, secrets: Iterable[str] = ()) -> str:
    scrubbed = text
    for secret in secrets:
        if secret:
            scrubbed = scrubbed.replace(secret, "<redacted>")
    scrubbed = _PRIVATE_KEY_BLOCK_PATTERN.sub("<redacted>", scrubbed)
    scrubbed = _BEARER_PATTERN.sub(r"\1<redacted>", scrubbed)
    return scrubbed


def redact_for_manifest(value: Any, *, secrets: Iterable[str] = ()) -> Any:
    secret_list = tuple(secret for secret in secrets if secret)
    if isinstance(value, dict):
        return {
            key: "<redacted>"
            if is_sensitive_manifest_key(str(key))
            else redact_for_manifest(item, secrets=secret_list)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_for_manifest(item, secrets=secret_list) for item in value]
    if isinstance(value, tuple):
        return [redact_for_manifest(item, secrets=secret_list) for item in value]
    if isinstance(value, str):
        return scrub_secrets(value, secrets=secret_list)
    return value


def validate_run_name(run_name: str) -> str:
    if not isinstance(run_name, str) or not _RUN_NAME_PATTERN.fullmatch(run_name):
        raise ValueError(
            f"Invalid run_name {run_name!r}; must match {_RUN_NAME_PATTERN.pattern!r}."
        )
    return run_name


def validate_pod_id(pod_id: str) -> str:
    if not isinstance(pod_id, str) or not _POD_ID_PATTERN.fullmatch(pod_id):
        raise ValueError(
            f"Invalid RunPod pod_id {pod_id!r}; must match {_POD_ID_PATTERN.pattern!r}."
        )
    return pod_id


def validate_ssh_host(host: str) -> str:
    if not isinstance(host, str) or not host or host.startswith("-"):
        raise ValueError(f"Invalid SSH host: {host!r}")
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    if len(host) <= 253 and _HOSTNAME_PATTERN.fullmatch(host):
        return host
    raise ValueError(f"Invalid SSH host: {host!r}")


def validate_ssh_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"Invalid SSH port: {port!r}; expected integer in 1..65535.")
    return port


def validate_ssh_user(user: str) -> str:
    if not isinstance(user, str) or not _SSH_USER_PATTERN.fullmatch(user):
        raise ValueError(
            f"Invalid SSH user {user!r}; must match {_SSH_USER_PATTERN.pattern!r}."
        )
    return user


def validate_remote_path(path: str, *, name: str = "remote path") -> str:
    if not isinstance(path, str) or not _SAFE_REMOTE_PATH_PATTERN.fullmatch(path):
        raise ValueError(
            f"Invalid {name} {path!r}; must be an absolute POSIX path containing only safe characters."
        )
    if ".." in PurePosixPath(path).parts:
        raise ValueError(f"Invalid {name} {path!r}; '..' path traversal is not allowed.")
    return path


def validate_train_script(script: str) -> str:
    if not isinstance(script, str) or script not in ALLOWED_TRAIN_SCRIPTS:
        allowed = ", ".join(sorted(ALLOWED_TRAIN_SCRIPTS))
        raise ValueError(f"Unsupported train script {script!r}; allowed scripts: {allowed}.")
    return script


def resolve_train_script(remote_config: dict[str, Any], cli_train_script: str | None = None) -> str:
    if cli_train_script is not None:
        return validate_train_script(cli_train_script)
    training_cfg = require_mapping(remote_config.get("training", {}), "training")
    script = training_cfg.get("script", DEFAULT_TRAIN_SCRIPT)
    return validate_train_script(script)


def validate_api_base(api_base: str) -> str:
    if not isinstance(api_base, str) or not api_base.strip():
        raise ValueError("RunPod API base URL must be a non-empty https:// URL.")
    parsed = urllib.parse.urlparse(api_base)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError(
            f"RunPod API base URL must use https:// with a valid hostname, got {api_base!r}."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("RunPod API base URL must not embed credentials.")
    return api_base.rstrip("/")


class RunPodApiError(RuntimeError):
    """Raised when RunPod's REST API returns an error response."""


class RemoteTerminationRequested(KeyboardInterrupt):
    """Raised when SIGTERM requests a clean shutdown of the remote RunPod job."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects so Authorization headers are never forwarded across hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Refusing to follow HTTP redirect ({code}) to {newurl}",
            headers,
            fp,
        )


@dataclass(frozen=True)
class SshTarget:
    host: str
    port: int
    user: str

    def __post_init__(self) -> None:
        validate_ssh_host(self.host)
        validate_ssh_port(self.port)
        validate_ssh_user(self.user)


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


def validate_public_key(content: str, *, source: str = "SSH public key") -> str:
    stripped = content.strip()
    if not stripped:
        raise ValueError(f"{source} is empty.")
    if "\n" in stripped or "\r" in stripped:
        raise ValueError(f"{source} must be a single-line OpenSSH public key.")
    if "PRIVATE KEY" in stripped.upper():
        raise ValueError(f"{source} contains a PRIVATE KEY marker; refusing to use a private key as a public key.")
    if not stripped.startswith(_ALLOWED_PUBLIC_KEY_PREFIXES):
        raise ValueError(
            f"{source} does not start with a recognized OpenSSH public-key prefix."
        )
    parts = stripped.split()
    if len(parts) < 2:
        raise ValueError(f"{source} is missing its base64 key blob.")
    key_type, key_blob = parts[0], parts[1]
    if key_type not in _ALLOWED_PUBLIC_KEY_EXACT_TYPES and not _ECDSA_KEY_TYPE_PATTERN.fullmatch(key_type):
        raise ValueError(f"{source} has an unsupported OpenSSH public-key type {key_type!r}.")
    try:
        decoded = base64.b64decode(key_blob.encode("ascii"), validate=True)
    except (ValueError, binascii.Error, UnicodeEncodeError) as exc:
        raise ValueError(f"{source} does not contain a valid base64 key blob.") from exc
    if not decoded:
        raise ValueError(f"{source} has an empty key blob.")
    return stripped


def read_public_key(path: str | Path, *, required: bool) -> str:
    expanded = expand_path(path)
    if expanded.exists():
        raw = expanded.read_text(encoding="utf-8")
        return validate_public_key(raw, source=f"SSH public key '{expanded}'")
    if required:
        raise FileNotFoundError(f"SSH public key not found: {expanded}")
    return f"<contents of {expanded}>"


def require_private_key(path: str | Path) -> Path:
    expanded = expand_path(path)
    if not expanded.exists():
        raise FileNotFoundError(f"SSH private key not found: {expanded}")
    st = expanded.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"SSH private key must be a regular file: {expanded}")
    mode = stat.S_IMODE(st.st_mode)
    if (mode & 0o077) != 0:
        raise PermissionError(
            f"SSH private key '{expanded}' has overly permissive mode {oct(mode)}; "
            "remove group and other permissions (e.g. chmod 600)."
        )
    return expanded


def build_bootstrap_command(remote_config: dict[str, Any]) -> str:
    pod_cfg = require_mapping(remote_config.get("pod", {}), "pod")
    return str(pod_cfg.get("bootstrap_command", DEFAULT_BOOTSTRAP_COMMAND))


def build_pod_payload(remote_config: dict[str, Any], public_key: str, run_name: str) -> dict[str, Any]:
    validate_run_name(run_name)
    pod_cfg = require_mapping(remote_config.get("pod", {}), "pod")
    env = {str(k): str(v) for k, v in require_mapping(pod_cfg.get("env", {}), "pod.env").items()}
    env.setdefault("SSH_PUBLIC_KEY", public_key)
    env.setdefault("PUBLIC_KEY", public_key)

    gpu_type = pod_cfg.get("gpu_type")
    if not gpu_type:
        gpu_type_ids = pod_cfg.get("gpu_type_ids")
        if isinstance(gpu_type_ids, (list, tuple)) and gpu_type_ids:
            gpu_type = gpu_type_ids[0]
        else:
            gpu_type = "NVIDIA GeForce RTX 4090"

    gpu: dict[str, Any] = {
        "id": str(gpu_type),
        "count": int(pod_cfg.get("gpu_count", 1)),
    }
    if "min_vcpu_per_gpu" in pod_cfg:
        gpu["minVcpuCountPerGpu"] = int(pod_cfg["min_vcpu_per_gpu"])
    elif "min_vcpu_count_per_gpu" in pod_cfg:
        gpu["minVcpuCountPerGpu"] = int(pod_cfg["min_vcpu_count_per_gpu"])
    if "min_ram_per_gpu" in pod_cfg:
        gpu["minRamPerGpu"] = int(pod_cfg["min_ram_per_gpu"])
    if "allowed_cuda_versions" in pod_cfg:
        gpu["allowedCudaVersions"] = [str(v) for v in pod_cfg["allowed_cuda_versions"]]
    if "min_cuda_version" in pod_cfg:
        gpu["minCudaVersion"] = str(pod_cfg["min_cuda_version"])

    volume_gb = int(pod_cfg.get("volume_gb", 80))
    volume_mount_path = validate_remote_path(
        str(pod_cfg.get("volume_mount_path", "/workspace")),
        name="pod.volume_mount_path",
    )

    payload: dict[str, Any] = {
        "name": f"{pod_cfg.get('name_prefix', 'minidreamer')}-{run_name}",
        "cloud": str(pod_cfg.get("cloud_type", "SECURE")),
        "image": str(pod_cfg.get("image", DEFAULT_RUNPOD_IMAGE)),
        "gpu": gpu,
        "disk": int(pod_cfg.get("container_disk_gb", 50)),
        "ports": [str(p) for p in pod_cfg.get("ports", ["22/tcp"])],
        "entrypoint": ["bash", "-lc"],
        "cmd": [build_bootstrap_command(remote_config)],
        "env": env,
    }
    if volume_gb > 0:
        payload["mounts"] = {
            "persistent": {
                "size": volume_gb,
                "path": volume_mount_path,
            }
        }
    if "data_center_ids" in pod_cfg:
        payload["dataCenterIds"] = [str(dc) for dc in pod_cfg["data_center_ids"]]

    return payload


class RunPodClient:
    def __init__(self, api_key: str, api_base: str = RUNPOD_API_BASE, timeout_seconds: int = 60) -> None:
        if not api_key:
            raise ValueError("RUNPOD_API_KEY is required.")
        self.api_key = api_key
        self.api_base = validate_api_base(api_base)
        self.timeout_seconds = timeout_seconds
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        expected_statuses: Iterable[int] = (200,),
    ) -> dict[str, Any]:
        data = None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "minidreamer-runpod/0.1",
        }
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.api_base}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        open_fn = self._opener.open if urllib.request.urlopen is _DEFAULT_URLOPEN else urllib.request.urlopen
        try:
            with open_fn(request, timeout=self.timeout_seconds) as response:
                status = int(response.status)
                body = response.read()
        except urllib.error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
            safe_body = scrub_secrets(body_text or str(exc.reason), secrets=(self.api_key,))
            raise RunPodApiError(f"RunPod API {method} {path} failed with {exc.code}: {safe_body}") from exc

        if status not in set(expected_statuses):
            decoded = scrub_secrets(body.decode("utf-8", errors="replace"), secrets=(self.api_key,))
            raise RunPodApiError(f"RunPod API {method} {path} returned {status}: {decoded}")
        if not body:
            return {}
        return json.loads(body.decode("utf-8"))

    def create_pod(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/pods", payload, expected_statuses=(200, 201))

    def list_pods(self) -> dict[str, Any]:
        return self.request("GET", "/pods", expected_statuses=(200,))

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        validated_id = validate_pod_id(pod_id)
        encoded_id = urllib.parse.quote(validated_id, safe="")
        return self.request("GET", f"/pods/{encoded_id}", expected_statuses=(200,))

    def delete_pod(self, pod_id: str) -> dict[str, Any]:
        validated_id = validate_pod_id(pod_id)
        encoded_id = urllib.parse.quote(validated_id, safe="")
        return self.request("DELETE", f"/pods/{encoded_id}", expected_statuses=(200, 202, 204))


def delete_pod_with_retries(
    client: RunPodClient,
    pod_id: str,
    *,
    max_attempts: int = DEFAULT_DELETE_MAX_ATTEMPTS,
    base_backoff_seconds: float = DEFAULT_DELETE_BACKOFF_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    attempts = max(1, int(max_attempts))
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return client.delete_pod(pod_id)
        except Exception as exc:
            last_exc = exc
            if attempt == attempts:
                raise
            sleep_fn(base_backoff_seconds * (2 ** (attempt - 1)))
    assert last_exc is not None
    raise last_exc


def extract_pod_id(response: dict[str, Any]) -> str:
    pod_id = response.get("id") or response.get("podId")
    if not pod_id or not isinstance(pod_id, str):
        raise RunPodApiError(f"RunPod create response did not include a pod id: {redact_for_manifest(response)}")
    return validate_pod_id(pod_id)


def _parse_port_int(port: Any) -> int:
    if isinstance(port, bool):
        raise ValueError(f"Invalid SSH port: {port!r}")
    if isinstance(port, str):
        if not port.isdigit():
            raise ValueError(f"Invalid SSH port: {port!r}")
        return int(port)
    if isinstance(port, int):
        return port
    raise ValueError(f"Invalid SSH port: {port!r}")


def parse_ssh_target(pod: dict[str, Any], user: str) -> SshTarget | None:
    status = pod.get("status")
    if isinstance(status, str) and status.upper() != "RUNNING":
        return None

    ssh_block = pod.get("ssh")
    if isinstance(ssh_block, dict):
        direct = ssh_block.get("direct")
        if isinstance(direct, dict):
            host = direct.get("host")
            port = direct.get("port")
            if host is not None and port is not None:
                return SshTarget(host=str(host), port=_parse_port_int(port), user=user)

    runtime_block = pod.get("runtime")
    if isinstance(runtime_block, dict):
        runtime_ports = runtime_block.get("ports")
        if isinstance(runtime_ports, list):
            for entry in runtime_ports:
                if not isinstance(entry, dict):
                    continue
                if entry.get("private") == 22 and entry.get("ip") is not None and entry.get("public") is not None:
                    return SshTarget(host=str(entry["ip"]), port=_parse_port_int(entry["public"]), user=user)

    host = pod.get("publicIp")
    port_mappings = pod.get("portMappings") or {}
    port = port_mappings.get("22") or port_mappings.get(22)
    if host is not None and port is not None:
        return SshTarget(host=str(host), port=_parse_port_int(port), user=user)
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
        status = latest_pod.get("status")
        if isinstance(status, str) and status.upper() in {"ERROR", "TERMINATED", "EXITED"}:
            raise RunPodApiError(
                f"RunPod pod {pod_id} entered terminal status {status!r}: {redact_for_manifest(latest_pod)}"
            )
        target = parse_ssh_target(latest_pod, user)
        if target is not None:
            return latest_pod, target
        time.sleep(poll_interval_seconds)
    raise TimeoutError(
        f"Timed out waiting for public SSH mapping on RunPod pod {pod_id}: {redact_for_manifest(latest_pod)}"
    )


def run_command(
    command: Sequence[str],
    *,
    check: bool = True,
    timeout: float | None = DEFAULT_SCP_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=check, text=True, capture_output=True, timeout=timeout)


def stream_command(command: Sequence[str], local_log_path: Path | None = None) -> None:
    local_log_path_handle = None
    process: subprocess.Popen[str] | None = None
    if local_log_path is not None:
        local_log_path.parent.mkdir(parents=True, exist_ok=True)
        local_log_path_handle = local_log_path.open("a", encoding="utf-8")
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            if local_log_path_handle is not None:
                local_log_path_handle.write(line)
                local_log_path_handle.flush()
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, list(command))
    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            if process.stdout is not None:
                process.stdout.close()
        if local_log_path_handle is not None:
            local_log_path_handle.close()


def git_output(repo_root: Path, args: Sequence[str], *, check: bool = True) -> str:
    result = run_command(
        ["git", "-C", str(repo_root), *args],
        check=check,
        timeout=DEFAULT_GIT_TIMEOUT_SECONDS,
    )
    return result.stdout.strip()


def list_snapshot_files(repo_root: Path) -> list[str]:
    result = run_command(
        ["git", "-C", str(repo_root), "ls-files", "--cached", "-z"],
        check=True,
        timeout=DEFAULT_GIT_TIMEOUT_SECONDS,
    )
    return [entry for entry in result.stdout.split("\x00") if entry and should_include_source_path(entry)]


def should_include_source_path(path: str) -> bool:
    if not path or "\x00" in path:
        return False
    path_obj = Path(path)
    if path_obj.is_absolute():
        return False
    parts = path_obj.parts
    if ".." in parts:
        return False
    excluded_dirs = {
        ".git",
        ".ssh",
        ".venv",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "artifacts",
        "checkpoints",
        "metrics",
        "logs",
    }
    lower_parts = tuple(part.lower() for part in parts)
    if any(part in excluded_dirs for part in lower_parts):
        return False
    lower_name = path_obj.name.lower()
    if lower_name == ".ds_store" or lower_name.endswith((".pyc", ".pyo")):
        return False
    if lower_name == ".env" or lower_name.startswith(".env."):
        return False
    if lower_name.endswith((".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx")):
        return False
    if lower_name.startswith(("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa")):
        return False
    if "credentials" in lower_name and lower_name.endswith(".json"):
        return False
    if lower_name in {"remote_runpod_job.json", ".netrc", ".pypirc", ".npmrc", "authorized_keys", "known_hosts"}:
        return False
    return True


def git_snapshot_metadata(repo_root: Path) -> dict[str, Any]:
    try:
        commit = git_output(repo_root, ["rev-parse", "HEAD"])
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    try:
        status = git_output(repo_root, ["status", "--short", "--untracked-files=no"])
    except (subprocess.CalledProcessError, FileNotFoundError):
        status = ""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_status_short": status.splitlines() if status else [],
    }


def _normalize_tarinfo(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo:
    tarinfo.uid = 0
    tarinfo.gid = 0
    tarinfo.uname = ""
    tarinfo.gname = ""
    return tarinfo


def create_source_archive(
    repo_root: str | Path,
    archive_path: str | Path,
    *,
    file_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    resolved_root = repo_root.resolve()
    archive_path = Path(archive_path)
    raw_files = list(file_paths) if file_paths is not None else list_snapshot_files(repo_root)

    for raw_path in raw_files:
        raw_obj = Path(raw_path)
        if raw_obj.is_absolute() or ".." in raw_obj.parts:
            raise ValueError(f"Refusing to archive unsafe source path outside repo root: {raw_path!r}")

    selected_files = [path for path in raw_files if should_include_source_path(path)]

    resolved_sources: list[tuple[str, Path]] = []
    for relative_path in selected_files:
        current = repo_root
        for part in Path(relative_path).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(
                    f"Refusing to archive symlink or symlink ancestor in source snapshot: {relative_path!r}"
                )
        source_path = repo_root / relative_path
        if source_path.exists():
            resolved_source = source_path.resolve()
            if not resolved_source.is_relative_to(resolved_root):
                raise ValueError(
                    f"Refusing to archive source path resolving outside repo root: {relative_path!r}"
                )
            resolved_relative = resolved_source.relative_to(resolved_root).as_posix()
            if not should_include_source_path(resolved_relative):
                continue
            if resolved_source.is_file():
                resolved_sources.append((relative_path, resolved_source))

    metadata = git_snapshot_metadata(repo_root)
    metadata["file_count"] = len(resolved_sources)
    metadata["snapshot_manifest"] = SNAPSHOT_MANIFEST_NAME

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        for relative_path, resolved_source in resolved_sources:
            tar.add(resolved_source, arcname=relative_path, recursive=False, filter=_normalize_tarinfo)
        manifest_bytes = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8")
        manifest_info = _normalize_tarinfo(tarfile.TarInfo(SNAPSHOT_MANIFEST_NAME))
        manifest_info.size = len(manifest_bytes)
        manifest_info.mtime = int(time.time())
        tar.addfile(manifest_info, io.BytesIO(manifest_bytes))
    return metadata


def repo_relative_path(path: str | Path, repo_root: str | Path) -> str:
    return str(Path(path).resolve().relative_to(Path(repo_root).resolve()))


def remote_paths(remote_config: dict[str, Any], run_name: str) -> dict[str, str]:
    validate_run_name(run_name)
    pod_cfg = require_mapping(remote_config.get("pod", {}), "pod")
    remote_cfg = require_mapping(remote_config.get("remote", {}), "remote")
    mount_path = validate_remote_path(
        str(pod_cfg.get("volume_mount_path", "/workspace")),
        name="pod.volume_mount_path",
    ).rstrip("/")
    if not mount_path:
        raise ValueError("pod.volume_mount_path must not be '/'.")
    source_dir = validate_remote_path(
        str(remote_cfg.get("source_dir", f"{mount_path}/minidreamer-src")),
        name="remote.source_dir",
    )
    mount_posix = PurePosixPath(mount_path)
    source_posix = PurePosixPath(source_dir)
    if source_posix == mount_posix or not source_posix.is_relative_to(mount_posix):
        raise ValueError(
            f"remote.source_dir ({source_dir!r}) must be a strict subdirectory of "
            f"pod.volume_mount_path ({mount_path!r})."
        )
    archive_path = validate_remote_path(
        str(remote_cfg.get("archive_path", f"{mount_path}/minidreamer-source.tar.gz")),
        name="remote.archive_path",
    )
    runs_root = validate_remote_path(
        str(remote_cfg.get("runs_root", f"{mount_path}/minidreamer-runs")),
        name="remote.runs_root",
    ).rstrip("/")
    output_dir = validate_remote_path(
        str(remote_cfg.get("output_dir", f"{runs_root}/{run_name}")),
        name="remote.output_dir",
    )
    return {
        "source_dir": source_dir,
        "archive_path": archive_path,
        "output_dir": output_dir,
    }


def shell_join(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


MAX_SEED = 2**32 - 1
RESERVED_JOB_NAMES = frozenset({
    "logs", "multi_job_status.json", "remote_runpod_job.json", "pack_status.json", ".cloudpack",
})


def validate_jobs(jobs: list[dict[str, Any]], repo_root: Path) -> list[dict[str, Any]]:
    if not 1 <= len(jobs) <= 8:
        raise ValueError("Multi-job execution requires 1 to 8 jobs.")
    validated = []
    names: set[str] = set()
    for job in jobs:
        name = job["job_name"]
        if not isinstance(name, str) or not _RUN_NAME_PATTERN.fullmatch(name) or ".." in name:
            raise ValueError("Invalid job name.")
        if name.casefold() in RESERVED_JOB_NAMES:
            raise ValueError("Reserved job name.")
        if name.casefold() in names:
            raise ValueError("Duplicate job name.")
        names.add(name.casefold())
        seed = job["seed"]
        if type(seed) is not int or not 0 <= seed <= MAX_SEED:
            raise ValueError(f"Job seed must be a non-negative integer <= {MAX_SEED}.")
        path = Path(job["config"])
        if ".." in path.parts:
            raise ValueError("Job config must not contain path traversal.")
        path = path if path.is_absolute() else repo_root / path
        config = repo_relative_path(path, repo_root)
        if not path.is_file():
            raise ValueError("Job config must be an existing file inside the repository.")
        validated.append({"job_name": name, "config": config, "seed": seed})
    return validated


def parse_jobs(args: argparse.Namespace, repo_root: Path) -> list[dict[str, Any]] | None:
    specs = getattr(args, "job", None)
    seeds = getattr(args, "seeds", None)
    config = getattr(args, "config", None)
    if specs is not None:
        if seeds is not None or config is not None:
            raise ValueError("--job is mutually exclusive with --config and --seeds.")
        jobs = []
        for spec in specs:
            parts = spec.split(":")
            if len(parts) != 3:
                raise ValueError("--job must be name:config_path:seed.")
            name, path, seed = parts
            jobs.append({"job_name": name, "config": path, "seed": parse_job_seed(seed)})
    elif seeds is not None:
        if config is None:
            raise ValueError("--seeds requires --config.")
        values = [parse_job_seed(value.strip()) for value in seeds.split(",")]
        if len(set(values)) != len(values):
            raise ValueError("Duplicate seeds are not allowed.")
        jobs = [{"job_name": f"seed_{seed}", "config": config, "seed": seed} for seed in values]
    else:
        if config is None:
            raise ValueError("--config or --job is required.")
        return None
    return validate_jobs(jobs, repo_root)


def parse_job_seed(value: str) -> int:
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        raise ValueError("Job seed must be a non-negative integer.")
    seed = int(value)
    if seed > MAX_SEED:
        raise ValueError(f"Job seed must be <= {MAX_SEED}.")
    return seed


def validate_threads_per_job(value: int | None) -> None:
    if value is not None and (type(value) is not int or not 1 <= value <= 32):
        raise ValueError("--threads-per-job must be an integer from 1 to 32.")


def build_multi_job_launcher(
    jobs: list[dict[str, Any]], output_dir: str, *,
    train_script: str, threads_per_job: int | None = None,
    python: str = "python", extra_args: Sequence[str] = (),
) -> str:
    """Standalone bash orchestration, also executable against CPU stubs in tests."""
    validate_train_script(train_script)
    if train_script != "src/train_dreamer.py":
        raise ValueError("Multi-job --seed requires src/train_dreamer.py.")
    jobs = validate_jobs(jobs, Path.cwd())
    validate_threads_per_job(threads_per_job)
    # Prevent extra arguments from overriding isolation or seed ownership.
    if any(arg.split("=", 1)[0] in {"--config", "--output-dir", "--seed"} for arg in extra_args):
        raise ValueError("Multi-job extra_args cannot override config, output-dir, or seed.")
    records = [{**job, "output_dir": str(PurePosixPath(output_dir) / job["job_name"])} for job in jobs]
    count = len(jobs)
    lines = ["set -euo pipefail"]
    if threads_per_job is None:
        lines += ["cpus=$(nproc)", f"threads=$((cpus / {count}))",
                  "(( threads >= 1 )) || threads=1", "(( threads <= 4 )) || threads=4"]
    else:
        lines.append(f"threads={shlex.quote(str(threads_per_job))}")
    lines.append("export PYTHONUNBUFFERED=1")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "MINIDREAMER_TORCH_NUM_THREADS"):
        lines.append(f'export {variable}="$threads"')
    lines += ["pids=()", "heartbeat_pid=", "jobs_finished=0", "cleanup() {",
              "  trap '' INT TERM",
              '  if [ -n "$heartbeat_pid" ]; then',
              '    kill "$heartbeat_pid" 2>/dev/null || true',
              '    wait "$heartbeat_pid" 2>/dev/null || true', "  fi",
              '  if [ "$jobs_finished" -eq 0 ] && [ "${#pids[@]}" -gt 0 ]; then',
              '    kill -TERM "${pids[@]}" 2>/dev/null || true',
              '    for ((attempt=0; attempt<20; attempt++)); do',
              '      alive=0',
              '      for pid in "${pids[@]}"; do',
              '        if kill -0 "$pid" 2>/dev/null; then alive=1; fi',
              '      done',
              '      [ "$alive" -ne 0 ] || break',
              '      sleep 0.1',
              '    done',
              '    for pid in "${pids[@]}"; do',
              '      if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi',
              '      wait "$pid" 2>/dev/null || true',
              '    done', "  fi", "}",
              "trap cleanup EXIT", "trap 'exit 130' INT", "trap 'exit 143' TERM"]
    for job in records:
        directory = job["output_dir"]
        command = shell_join([python, train_script, "--config", job["config"],
                              "--output-dir", directory, "--seed", str(job["seed"]), *extra_args])
        lines += [shell_join(["mkdir", "-p", directory]),
                  f"{command} > {shlex.quote(directory + '/train.log')} 2>&1 &", 'pids+=("$!")']
    # A single Python heartbeat process avoids orphaned sleep children holding SSH stdout open.
    heartbeat = '''import json, os, sys, time
jobs = json.loads(sys.argv[1])
pids = [int(p) for p in sys.argv[2:]]
while True:
    active = 0
    for pid in pids:
        try:
            os.kill(pid, 0)
            active += 1
        except OSError:
            pass
    print(f"Active jobs: {active}/{len(jobs)}", flush=True)
    for job in jobs:
        try:
            with open(job['output_dir'] + '/train.log', 'rb') as log:
                size = log.seek(0, os.SEEK_END)
                log.seek(max(0, size - 4096))
                tail = log.read(4096).decode(encoding='utf-8', errors='replace')
            last = next((line.strip() for line in reversed(tail.splitlines()) if line.strip()), '(waiting)')
            last = ''.join(char if char.isprintable() else ' ' for char in last)
            print(job['job_name'] + ': ' + last, flush=True)
        except OSError:
            pass
    time.sleep(60)
'''
    lines += [shell_join([python, "-u", "-c", heartbeat, json.dumps(records)]) + ' "${pids[@]}" &',
              "heartbeat_pid=$!", "codes=()", "failed=0", 'for pid in "${pids[@]}"; do',
              '  if wait "$pid"; then code=0; else code=$?; fi',
              '  codes+=("$code")', '  if [ "$code" -ne 0 ]; then failed=1; fi', "done",
              "jobs_finished=1", "cleanup", "heartbeat_pid="]
    status_writer = '''import json, sys
jobs = json.loads(sys.argv[1])
for job, code in zip(jobs, sys.argv[3:], strict=True):
    job['exit_code'] = int(code)
with open(sys.argv[2], 'w') as stream:
    json.dump({job['job_name']: job for job in jobs}, stream, indent=2)
'''
    lines += [shell_join([python, "-c", status_writer, json.dumps(records),
                          str(PurePosixPath(output_dir) / "multi_job_status.json")]) + ' "${codes[@]}"',
              'exit "$failed"']
    return "\n".join(lines)


def build_remote_training_script(
    remote_config: dict[str, Any],
    *,
    config_path: str,
    run_name: str,
    train_script: str | None = None,
    jobs: list[dict[str, Any]] | None = None,
    threads_per_job: int | None = None,
) -> str:
    remote_cfg = require_mapping(remote_config.get("remote", {}), "remote")
    resolved_script = resolve_train_script(remote_config, train_script)
    paths = remote_paths(remote_config, run_name)
    python_bin = str(remote_cfg.get("python", "python3.11"))
    pip_install_args = list(remote_cfg.get("pip_install_args", ["-e", "."]))
    install_command = shell_join(["python", "-m", "pip", "install", *pip_install_args])
    training_command = shell_join(
        [
            "python",
            resolved_script,
            "--config",
            config_path,
            "--output-dir",
            paths["output_dir"],
            "--device",
            "cuda",
        ]
    )
    launcher = None if jobs is None else build_multi_job_launcher(
        jobs, paths["output_dir"], train_script=resolved_script,
        threads_per_job=threads_per_job, extra_args=["--device", "cuda"],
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
            "export PYTHONUNBUFFERED=1",
            launcher if launcher is not None else f"{training_command} 2>&1 | tee {shlex.quote(paths['output_dir'])}/logs/remote_train.log",
        ]
    )


def create_known_hosts_file(directory: Path) -> Path:
    known_hosts = directory / "known_hosts"
    fd = os.open(known_hosts, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    return known_hosts


def ssh_options(
    private_key: Path,
    *,
    strict_host_key_checking: bool,
    known_hosts_path: Path | None = None,
) -> list[str]:
    options = [
        "-i",
        str(private_key),
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=30",
    ]
    if strict_host_key_checking:
        options.extend(["-o", "StrictHostKeyChecking=yes"])
    else:
        options.extend(["-o", "StrictHostKeyChecking=accept-new"])
    if known_hosts_path is not None:
        options.extend(["-o", f"UserKnownHostsFile={known_hosts_path}"])
    return options


def ssh_command(
    target: SshTarget,
    private_key: Path,
    *,
    strict_host_key_checking: bool,
    remote_command: str,
    known_hosts_path: Path | None = None,
) -> list[str]:
    return [
        "ssh",
        "-p",
        str(target.port),
        *ssh_options(
            private_key,
            strict_host_key_checking=strict_host_key_checking,
            known_hosts_path=known_hosts_path,
        ),
        "--",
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
    known_hosts_path: Path | None = None,
) -> list[str]:
    validated_remote = validate_remote_path(remote_path, name="remote_path")
    return [
        "scp",
        "-P",
        str(target.port),
        *ssh_options(
            private_key,
            strict_host_key_checking=strict_host_key_checking,
            known_hosts_path=known_hosts_path,
        ),
        "--",
        str(source_path),
        f"{target.user}@{target.host}:{validated_remote}",
    ]


@functools.lru_cache(maxsize=1)
def rsync_supports_protect_args() -> bool:
    try:
        help_result = subprocess.run(
            ["rsync", "--help"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        help_text = f"{help_result.stdout or ''}\n{help_result.stderr or ''}"
        if "--protect-args" in help_text:
            return True
    except (OSError, subprocess.SubprocessError):
        return False

    try:
        version_result = subprocess.run(
            ["rsync", "--version"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        version_text = f"{version_result.stdout or ''}\n{version_result.stderr or ''}"
        lower_version = version_text.lower()
        if "openrsync" in lower_version or "compatible" in lower_version:
            return False
        match = re.search(r"rsync\s+version\s+(\d+)\.(\d+)", lower_version)
        if match is not None and int(match.group(1)) >= 3:
            return True
    except (OSError, subprocess.SubprocessError):
        return False

    return False


def rsync_download_command(
    target: SshTarget,
    private_key: Path,
    *,
    strict_host_key_checking: bool,
    remote_dir: str,
    local_dir: Path,
    known_hosts_path: Path | None = None,
    protect_args: bool | None = None,
) -> list[str]:
    validated_remote = validate_remote_path(remote_dir, name="remote_dir")
    ssh_parts = [
        "ssh",
        "-p",
        str(target.port),
        *ssh_options(
            private_key,
            strict_host_key_checking=strict_host_key_checking,
            known_hosts_path=known_hosts_path,
        ),
    ]
    use_protect_args = rsync_supports_protect_args() if protect_args is None else protect_args
    command = [
        "rsync",
        "-rz",
    ]
    if use_protect_args:
        command.append("--protect-args")
    command.extend(
        [
            "--no-links",
            "--no-perms",
            "--no-owner",
            "--no-group",
            "--no-devices",
            "--no-specials",
            "-e",
            shell_join(ssh_parts),
            "--",
            f"{target.user}@{target.host}:{validated_remote.rstrip('/')}/",
            f"{local_dir}/",
        ]
    )
    return command


def wait_for_ssh_ready(
    target: SshTarget,
    private_key: Path,
    *,
    strict_host_key_checking: bool,
    timeout_seconds: int,
    poll_interval_seconds: int,
    known_hosts_path: Path | None = None,
    probe_timeout_seconds: float = DEFAULT_SSH_PROBE_TIMEOUT_SECONDS,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    command = ssh_command(
        target,
        private_key,
        strict_host_key_checking=strict_host_key_checking,
        remote_command="true",
        known_hosts_path=known_hosts_path,
    )
    while time.monotonic() < deadline:
        remaining = max(1.0, deadline - time.monotonic())
        try:
            result = subprocess.run(
                command,
                text=True,
                capture_output=True,
                timeout=min(probe_timeout_seconds, remaining),
            )
            if result.returncode == 0:
                return
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic() >= deadline:
            break
        time.sleep(min(poll_interval_seconds, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(f"Timed out waiting for SSH readiness at {target.user}@{target.host}:{target.port}")


def write_job_manifest(local_output_dir: Path, manifest: dict[str, Any]) -> None:
    write_json(local_output_dir / "remote_runpod_job.json", manifest, mode=0o600)


def run_remote_training(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path.cwd()
    remote_config = load_runpod_config(args.remote_config)
    run_name = validate_run_name(args.run_name or utc_timestamp())
    ssh_cfg = require_mapping(remote_config.get("ssh", {}), "ssh")
    ssh_user = validate_ssh_user(str(ssh_cfg.get("user", "root")))
    local_output_dir = Path(args.output_dir)
    public_key = read_public_key(ssh_cfg.get("public_key_path", "~/.ssh/id_ed25519.pub"), required=not args.dry_run)
    payload = build_pod_payload(remote_config, public_key, run_name)
    jobs = parse_jobs(args, repo_root)
    threads_per_job = getattr(args, "threads_per_job", None)
    validate_threads_per_job(threads_per_job)
    if jobs is None and threads_per_job is not None:
        raise ValueError("--threads-per-job requires --job or --seeds.")
    config_rel = jobs[0]["config"] if jobs else repo_relative_path(args.config, repo_root)
    train_script = resolve_train_script(remote_config, getattr(args, "train_script", None))
    remote_script = build_remote_training_script(
        remote_config,
        config_path=config_rel,
        run_name=run_name,
        train_script=train_script,
        jobs=jobs,
        threads_per_job=threads_per_job,
    )

    if args.dry_run:
        dry_run_summary = {
            "pod_payload": redact_for_manifest(payload),
            "train_script": train_script,
            "remote_training_script": remote_script,
        }
        if jobs is not None:
            dry_run_summary.update(jobs=jobs, threads_per_job=threads_per_job)
            write_job_manifest(local_output_dir, {"dry_run": True, **dry_run_summary})
        print(json.dumps(dry_run_summary, indent=2, sort_keys=True))
        return {"dry_run": True, **dry_run_summary}

    api_base = validate_api_base(args.api_base)
    private_key = require_private_key(ssh_cfg.get("private_key_path", "~/.ssh/id_ed25519"))
    local_output_dir.mkdir(parents=True, exist_ok=True)
    api_key_env = str(args.api_key_env)
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise ValueError(f"{api_key_env} is required in the environment.")

    strict_host_key_checking = bool(ssh_cfg.get("strict_host_key_checking", False))
    wait_timeout = int(ssh_cfg.get("max_wait_seconds", 900))
    poll_interval = int(ssh_cfg.get("poll_interval_seconds", 10))
    scp_timeout = float(ssh_cfg.get("scp_timeout_seconds", DEFAULT_SCP_TIMEOUT_SECONDS))
    rsync_timeout = float(ssh_cfg.get("rsync_timeout_seconds", DEFAULT_RSYNC_TIMEOUT_SECONDS))
    cleanup_cfg = require_mapping(remote_config.get("cleanup", {}), "cleanup")
    terminate_pod = bool(cleanup_cfg.get("terminate_pod", True)) and not args.keep_pod
    delete_max_attempts = int(cleanup_cfg.get("delete_max_attempts", DEFAULT_DELETE_MAX_ATTEMPTS))
    delete_backoff_seconds = float(cleanup_cfg.get("delete_backoff_seconds", DEFAULT_DELETE_BACKOFF_SECONDS))
    paths = remote_paths(remote_config, run_name)
    manifest: dict[str, Any] = {
        "run_name": run_name,
        "provider": "runpod",
        "train_script": train_script,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pod_payload": redact_for_manifest(payload, secrets=(api_key,)),
        "local_output_dir": str(local_output_dir),
        "remote_paths": paths,
        "pod": None,
        "ssh_target": None,
        "source_snapshot": None,
        "status": "starting",
        "timings": {},
        "cleanup": {"requested": terminate_pod, "terminated": False},
    }

    client = RunPodClient(api_key=api_key, api_base=api_base)
    if jobs is not None:
        manifest.update(jobs=jobs, threads_per_job=threads_per_job)
    pod_id: str | None = None
    target: SshTarget | None = None
    interrupted = False

    previous_sigterm_handler = None
    install_sigterm = threading.current_thread() is threading.main_thread()
    deferred_sigterm: int | None = None
    had_main_exception = False

    def _handle_sigterm(signum: int, frame: Any) -> None:
        raise RemoteTerminationRequested(f"Received signal {signum}; terminating remote RunPod job.")

    def _defer_sigterm(signum: int, frame: Any) -> None:
        nonlocal deferred_sigterm
        deferred_sigterm = signum

    with tempfile.TemporaryDirectory(prefix="minidreamer-runpod-") as temp_dir:
        temp_path = Path(temp_dir)
        known_hosts_path: Path | None = None if strict_host_key_checking else create_known_hosts_file(temp_path)
        if install_sigterm:
            previous_sigterm_handler = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _handle_sigterm)
        try:
            create_response = client.create_pod(payload)
            pod_id = extract_pod_id(create_response)
            manifest["timings"]["pod_created_at"] = datetime.now(timezone.utc).isoformat()
            manifest["pod"] = {
                "id": pod_id,
                "create_response": redact_for_manifest(create_response, secrets=(api_key,)),
            }
            write_job_manifest(local_output_dir, manifest)
            print(f"Created RunPod pod {pod_id}; waiting for public SSH mapping.")

            pod, target = wait_for_ssh_target(
                client,
                pod_id,
                ssh_user,
                timeout_seconds=wait_timeout,
                poll_interval_seconds=poll_interval,
            )
            manifest["timings"]["ssh_target_ready_at"] = datetime.now(timezone.utc).isoformat()
            manifest["pod"]["latest_response"] = redact_for_manifest(pod, secrets=(api_key,))
            manifest["ssh_target"] = {"host": target.host, "port": target.port, "user": target.user}
            write_job_manifest(local_output_dir, manifest)

            print(f"Waiting for SSH readiness at {target.user}@{target.host}:{target.port}.")
            wait_for_ssh_ready(
                target,
                private_key,
                strict_host_key_checking=strict_host_key_checking,
                known_hosts_path=known_hosts_path,
                timeout_seconds=wait_timeout,
                poll_interval_seconds=poll_interval,
            )
            manifest["timings"]["ssh_ready_at"] = datetime.now(timezone.utc).isoformat()

            archive_path = temp_path / "source.tar.gz"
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
                    known_hosts_path=known_hosts_path,
                    remote_path=paths["archive_path"],
                ),
                timeout=scp_timeout,
            )
            manifest["timings"]["snapshot_uploaded_at"] = datetime.now(timezone.utc).isoformat()

            print(f"Starting remote training ({train_script}).", flush=True)
            remote_command = "bash -lc " + shlex.quote(remote_script)
            stream_command(
                ssh_command(
                    target,
                    private_key,
                    strict_host_key_checking=strict_host_key_checking,
                    known_hosts_path=known_hosts_path,
                    remote_command=remote_command,
                ),
                local_log_path=local_output_dir / "logs" / "remote_launcher.log",
            )
            manifest["timings"]["training_finished_at"] = datetime.now(timezone.utc).isoformat()
            manifest["status"] = "training_completed"
            write_job_manifest(local_output_dir, manifest)
        except (KeyboardInterrupt, RemoteTerminationRequested) as exc:
            had_main_exception = True
            interrupted = True
            manifest["status"] = "interrupted"
            manifest["error"] = scrub_secrets(str(exc) or exc.__class__.__name__, secrets=(api_key,))
            write_job_manifest(local_output_dir, manifest)
            raise
        except Exception as exc:
            had_main_exception = True
            manifest["status"] = "failed"
            manifest["error"] = scrub_secrets(str(exc), secrets=(api_key,))
            write_job_manifest(local_output_dir, manifest)
            raise
        finally:
            cleanup_interrupt: BaseException | None = None
            try:
                if target is not None:
                    if interrupted:
                        manifest["artifact_download_skipped"] = "interrupted"
                        print("Skipping remote artifact download after interrupt to terminate pod promptly.")
                    else:
                        try:
                            print(f"Downloading remote artifacts from {paths['output_dir']}.")
                            download_result = run_command(
                                rsync_download_command(
                                    target,
                                    private_key,
                                    strict_host_key_checking=strict_host_key_checking,
                                    known_hosts_path=known_hosts_path,
                                    remote_dir=paths["output_dir"],
                                    local_dir=local_output_dir,
                                ),
                                check=False,
                                timeout=rsync_timeout,
                            )
                            if download_result.returncode != 0:
                                raw_err = download_result.stderr or download_result.stdout
                                manifest["artifact_download_error"] = scrub_secrets(raw_err, secrets=(api_key,))
                            manifest["timings"]["artifacts_downloaded_at"] = datetime.now(timezone.utc).isoformat()
                        except (KeyboardInterrupt, RemoteTerminationRequested) as download_exc:
                            interrupted = True
                            cleanup_interrupt = download_exc
                            manifest["artifact_download_skipped"] = "interrupted"
                            manifest["artifact_download_error"] = scrub_secrets(
                                str(download_exc) or download_exc.__class__.__name__,
                                secrets=(api_key,),
                            )
                            if manifest["status"] not in ("failed", "interrupted"):
                                manifest["status"] = "interrupted"
                            print("Artifact download interrupted; proceeding directly to pod termination.")
                        except Exception as download_exc:
                            manifest["artifact_download_error"] = scrub_secrets(
                                str(download_exc),
                                secrets=(api_key,),
                            )
                if manifest["status"] == "training_completed" and "artifact_download_error" in manifest:
                    manifest["status"] = "artifacts_incomplete"
                if install_sigterm:
                    signal.signal(signal.SIGTERM, _defer_sigterm)
                if pod_id is not None and terminate_pod:
                    try:
                        delete_pod_with_retries(
                            client,
                            pod_id,
                            max_attempts=delete_max_attempts,
                            base_backoff_seconds=delete_backoff_seconds,
                        )
                        manifest["cleanup"]["terminated"] = True
                        manifest["timings"]["pod_terminated_at"] = datetime.now(timezone.utc).isoformat()
                        print(f"Terminated RunPod pod {pod_id}.")
                    except Exception as delete_exc:
                        safe_err = scrub_secrets(str(delete_exc), secrets=(api_key,))
                        manifest["cleanup"]["delete_error"] = safe_err
                        print(f"Failed to terminate RunPod pod {pod_id}: {safe_err}")
                manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
                write_job_manifest(local_output_dir, manifest)
            finally:
                if install_sigterm and previous_sigterm_handler is not None:
                    signal.signal(signal.SIGTERM, previous_sigterm_handler)
            if not had_main_exception:
                if cleanup_interrupt is not None:
                    raise cleanup_interrupt
                if deferred_sigterm is not None:
                    raise RemoteTerminationRequested(
                        f"Received signal {deferred_sigterm} during RunPod pod cleanup."
                    )

    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train MiniDreamer on a RunPod GPU Pod.", allow_abbrev=False)
    parser.add_argument("--remote-config", type=Path, required=True, help="RunPod remote training config.")
    parser.add_argument("--config", type=Path, default=None, help="Training config from this repository.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--seeds", help="Comma-separated non-negative seeds for --config.")
    modes.add_argument("--job", action="append", help="Repeatable name:config_path:seed job.")
    parser.add_argument("--threads-per-job", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True, help="Local artifact directory to download into.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional stable name for the remote run.")
    parser.add_argument(
        "--train-script",
        type=str,
        default=None,
        help=(
            "Training entrypoint to run remotely "
            f"(allowed: {', '.join(sorted(ALLOWED_TRAIN_SCRIPTS))}). "
            "Overrides training.script in the remote config."
        ),
    )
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
        if manifest["status"] == "artifacts_incomplete":
            raise SystemExit(3)


if __name__ == "__main__":
    main()
