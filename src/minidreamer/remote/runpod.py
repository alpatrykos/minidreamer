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
from cloudpack.manifest import atomic_write_json
from cloudpack import snapshot as _snapshot
from cloudpack.transport import ssh as _ssh
from cloudpack.security import (
    SENSITIVE_KEY_MARKERS,
    BEARER_TOKEN_PATTERN,
    PRIVATE_KEY_BLOCK_PATTERN,
    validate_https_url,
    ALLOWED_PUBLIC_KEY_NAMES,
    SENSITIVE_KEY_SUBSTRINGS,
    _BEARER_PATTERN,
    _PRIVATE_KEY_BLOCK_PATTERN,
    _RUN_NAME_PATTERN,
    _POD_ID_PATTERN,
    _ALLOWED_PUBLIC_KEY_PREFIXES,
    _ALLOWED_PUBLIC_KEY_EXACT_TYPES,
    _ECDSA_KEY_TYPE_PATTERN,
    _HOSTNAME_PATTERN,
    _SSH_USER_PATTERN,
    _SAFE_REMOTE_PATH_PATTERN,
    RESERVED_JOB_NAMES,
    is_sensitive_manifest_key,
    scrub_secrets,
    redact_for_manifest,
    validate_run_name,
    validate_pod_id,
    validate_ssh_host,
    validate_ssh_port,
    validate_ssh_user,
    validate_remote_path,
    validate_api_base,
    expand_path,
    require_mapping,
    validate_public_key,
    read_public_key,
    require_private_key,
)
from cloudpack.providers.runpod import (
    RUNPOD_API_BASE,
    DEFAULT_DELETE_MAX_ATTEMPTS,
    DEFAULT_DELETE_BACKOFF_SECONDS,
    _DEFAULT_URLOPEN,
    RunPodApiError,
    _NoRedirectHandler,
    SshTarget,
    RunPodClient,
    delete_pod_with_retries,
    extract_pod_id,
    _parse_port_int,
    parse_ssh_target,
    wait_for_ssh_target,
)
from cloudpack.transport.ssh import (
    DEFAULT_SSH_PROBE_TIMEOUT_SECONDS,
    shell_join,
    create_known_hosts_file,
    ssh_options,
    ssh_command,
    scp_upload_command,
)
from cloudpack.snapshot import (
    DEFAULT_GIT_TIMEOUT_SECONDS,
    SNAPSHOT_MANIFEST_NAME,
    should_include_source_path,
    _normalize_tarinfo,
)


DEFAULT_RUNPOD_IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
DEFAULT_TRAIN_SCRIPT = "src/train_world_model.py"
ALLOWED_TRAIN_SCRIPTS = frozenset({"src/train_world_model.py", "src/train_dreamer.py"})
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


DEFAULT_SCP_TIMEOUT_SECONDS = 300.0
DEFAULT_RSYNC_TIMEOUT_SECONDS = 600.0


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


class RemoteTerminationRequested(KeyboardInterrupt):
    """Raised when SIGTERM requests a clean shutdown of the remote RunPod job."""


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_runpod_config(path: str | Path) -> dict[str, Any]:
    config = load_config(path)
    provider = config.get("provider")
    if provider not in ("runpod", "colab"):
        raise ValueError(f"Remote config provider must be 'runpod' or 'colab', got {provider!r}.")
    return config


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


def run_command(
    command: Sequence[str],
    *,
    check: bool = True,
    timeout: float | None = DEFAULT_SCP_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=check, text=True, capture_output=True, timeout=timeout)


# Probes historically call subprocess.run without check; retain that call shape
# while allowing callers of the facade to replace its command runner.
_DEFAULT_RUN_COMMAND = run_command

def _run_probe(command, *, text=True, capture_output=True, timeout=None):
    if run_command is _DEFAULT_RUN_COMMAND:
        return subprocess.run(command, text=text, capture_output=capture_output, timeout=timeout)
    return run_command(command, check=False, timeout=timeout)


def git_snapshot_metadata(repo_root: Path) -> dict[str, Any]:
    return _snapshot.git_snapshot_metadata(repo_root, run=run_command)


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
    if protect_args is None:
        protect_args = rsync_supports_protect_args()
    return _ssh.rsync_download_command(target, private_key, strict_host_key_checking=strict_host_key_checking, remote_dir=remote_dir, local_dir=local_dir, known_hosts_path=known_hosts_path, protect_args=protect_args)


def git_output(repo_root: Path, args: Sequence[str], *, check: bool = True) -> str:
    return _snapshot.git_output(repo_root, args, check=check, run=run_command)


def list_snapshot_files(repo_root: Path) -> list[str]:
    return _snapshot.list_snapshot_files(repo_root, run=run_command)


def create_source_archive(
    repo_root: str | Path,
    archive_path: str | Path,
    *,
    file_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    return _snapshot.create_source_archive(repo_root, archive_path, file_paths=file_paths, run=run_command)


@functools.lru_cache(maxsize=1)
def rsync_supports_protect_args() -> bool:
    return _ssh.rsync_supports_protect_args(run=_run_probe)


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
    return _ssh.wait_for_ssh_ready(target, private_key, strict_host_key_checking=strict_host_key_checking, timeout_seconds=timeout_seconds, poll_interval_seconds=poll_interval_seconds, known_hosts_path=known_hosts_path, probe_timeout_seconds=probe_timeout_seconds, run=_run_probe)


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


MAX_SEED = 2**32 - 1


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


def write_job_manifest(local_output_dir: Path, manifest: dict[str, Any]) -> None:
    atomic_write_json(local_output_dir / "remote_runpod_job.json", manifest, mode=0o600)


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
    default_engine = os.environ.get('MINIDREAMER_REMOTE_ENGINE', 'cloudpack')
    def engine(value):
        if value not in ('legacy', 'cloudpack'):
            raise argparse.ArgumentTypeError('engine / MINIDREAMER_REMOTE_ENGINE must be legacy or cloudpack')
        return value
    parser.add_argument('--engine', choices=('legacy', 'cloudpack'), type=engine, default=default_engine)
    parser.add_argument('--sync-policy', choices=('minimal', 'essential', 'full'))
    parser.add_argument('--max-wall-minutes', type=float)
    parser.add_argument('--max-run-usd', type=float)
    parser.add_argument('--assume-balance-usd', type=float)
    parser.add_argument('--allow-cross-gpu-fallback', action='store_true')
    parser.add_argument("--provider", choices=("runpod", "colab"))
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
    if args.engine == 'cloudpack':
        from .app import run
        raise SystemExit(run(args))
    if args.provider == 'colab' or load_runpod_config(args.remote_config).get('provider') == 'colab':
        parser.error('Colab requires --engine cloudpack')
    manifest = run_remote_training(args)
    if not args.dry_run:
        print(json.dumps({"status": manifest["status"], "output_dir": str(args.output_dir)}, sort_keys=True))
        if manifest["status"] == "artifacts_incomplete":
            raise SystemExit(3)


if __name__ == "__main__":
    main()
