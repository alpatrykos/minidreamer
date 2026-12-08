from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Sequence
from cloudpack.providers.runpod import SshTarget
from cloudpack.security import validate_remote_path
from cloudpack.sync import inspect_file, private_directory

DEFAULT_SSH_PROBE_TIMEOUT_SECONDS = 20.0


class OpenSshTransport:
    def __init__(self, target, private_key, *, run_dir, host_key_mode='tofu_per_run', runner=subprocess.run):
        from cloudpack.security import require_private_key
        if host_key_mode not in ('tofu_per_run', 'user_known_hosts'):
            raise ValueError('invalid host_key_mode')
        self.target = target
        self.private_key = require_private_key(private_key)
        self.runner = runner
        self._protect_args = None
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        self.options = dict(strict_host_key_checking=host_key_mode == 'user_known_hosts',
                           known_hosts_path=create_known_hosts_file(Path(run_dir)) if host_key_mode == 'tofu_per_run' else None)

    def run(self, argv, *, timeout_s=60, input_text=None):
        from .base import CommandResult
        options = {} if input_text is None else {'input': input_text}
        result = self.runner(ssh_command(self.target, self.private_key, remote_command=shell_join(argv), **self.options),
                             capture_output=True, text=True, timeout=timeout_s, **options)
        return CommandResult(result.returncode, result.stdout, result.stderr)

    def wait_ready(self, *, timeout_s=600, poll_s=5):
        wait_for_ssh_ready(self.target, self.private_key, timeout_seconds=timeout_s,
                          poll_interval_seconds=poll_s, run=self.runner, **self.options)

    def upload(self, local, remote_path, *, timeout_s=120):
        self.runner(scp_upload_command(local, self.target, self.private_key, remote_path=remote_path, **self.options),
                    check=True, capture_output=True, text=True, timeout=timeout_s)
        result = self.run(['chmod', '600', remote_path], timeout_s=timeout_s)
        if result.returncode:
            raise RuntimeError(result.stderr)

    def download(self, remote_root, local_root, *, files, compress=False, timeout_s=900):
        destination = Path(local_root).absolute()
        private_directory(destination, destination)
        with tempfile.TemporaryDirectory(dir=destination) as stage:
            result = self.download_staged(remote_root, Path(stage), files=files, basis=destination,
                                          compress=compress, timeout_s=timeout_s)
            for name in result.files:
                target = destination / name
                private_directory(destination, target.parent)
                (Path(stage) / name).replace(target)
            return result

    def download_staged(self, remote_root, staging, *, files, basis, compress, timeout_s):
        """Receive into a private, reusable stage. Only its owner publishes it."""
        from .base import TransferResult
        from cloudpack.security import SecurityPolicy
        files = tuple(files)
        if not files:
            return TransferResult((), 0)
        for name in files:
            SecurityPolicy().validate_artifact_relpath(name)
            # macOS openrsync does not advertise --from0; refuse comment lines.
            if name.startswith(('#', ';')):
                raise ValueError('files-from comment prefix forbidden')
            for directory in (staging, basis):
                target = directory / name
                if target.resolve() != target or (target.exists() and
                        (not target.is_file() or target.stat().st_nlink != 1)):
                    raise ValueError('unsafe rsync basis or partial file')
            partial = staging / name
            previous = basis / name
            if not partial.exists() and previous.is_file():
                # openrsync only delta-matches a changed file when its basis
                # is in the receiving tree. Keep the published inode isolated.
                private_directory(staging, partial.parent)
                with previous.open('rb') as source, partial.open('xb') as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
        if self._protect_args is None:
            self._protect_args = rsync_supports_protect_args(run=self.runner)
        with tempfile.NamedTemporaryFile(mode='w') as listing:
            listing.write('\n'.join(files) + '\n')
            listing.flush()
            command = rsync_download_command(self.target, self.private_key, remote_dir=remote_root,
                local_dir=staging, protect_args=self._protect_args, **self.options)
            command[1] = '-rz' if compress else '-r'
            command[2:2] = ['--files-from=' + listing.name, '--partial', '--inplace', '-I',
                            '--timeout=' + str(max(1, int(timeout_s)))]
            self.runner(command, check=True, capture_output=True, text=True, timeout=timeout_s)
            total = sum(inspect_file(staging / name, checksum=False)[0] for name in files)
        return TransferResult(tuple(files), total)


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
