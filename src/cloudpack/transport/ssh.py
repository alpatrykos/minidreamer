from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Callable, Sequence
from cloudpack.providers.runpod import SshTarget
from cloudpack.security import validate_remote_path

DEFAULT_SSH_PROBE_TIMEOUT_SECONDS = 20.0


def shell_join(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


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


def rsync_supports_protect_args(*, run: Callable = subprocess.run) -> bool:
    try:
        help_result = run(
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
        version_result = run(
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
    protect_args: bool,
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
    use_protect_args = protect_args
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
    run: Callable = subprocess.run,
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
            result = run(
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
