"""Explicit-argv Colab SSH and atomic file transfers."""
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import time
from collections.abc import Sequence

from .base import CommandResult, TransferResult
from ..providers.colab import command_prefix, session_name
from ..security import SecurityPolicy
from ..sync import private_directory


def absolute_path(value):
    if not isinstance(value, str) or '\0' in value or not value.startswith('/') or '..' in value.split('/'):
        raise ValueError('unsafe remote path')
    return value


class ColabTransport:
    def __init__(self, session, *, colab_bin='colab', auth_mode=None, config_path=None,
                 ssh_private_key=None, runner=None, min_command_timeout_s: float = 90.0,
                 sleep=None):
        if (isinstance(min_command_timeout_s, bool)
                or not isinstance(min_command_timeout_s, (int, float))
                or not math.isfinite(min_command_timeout_s) or min_command_timeout_s <= 0):
            raise ValueError('min_command_timeout_s must be a positive finite number')
        self.min_command_timeout_s = float(min_command_timeout_s)
        self.sleep = sleep or time.sleep
        self._created_dirs: set[str] = set()
        self.session = session_name(session)
        self.prefix = command_prefix(colab_bin, auth_mode, config_path)
        self.key = str(ssh_private_key) if ssh_private_key is not None else None
        if self.key is not None and (not self.key or '\0' in self.key or self.key.startswith('-')):
            raise ValueError('invalid SSH key path')
        self.runner = runner or subprocess.run

    def _call(self, args, timeout_s, *, input_text=None):
        options = {} if input_text is None else {'input': input_text}
        return self.runner(self.prefix + args, shell=False, capture_output=True, text=True,
                           timeout=timeout_s, **options)

    def run(self, argv, *, timeout_s=60, input_text=None):
        if (not isinstance(argv, Sequence) or isinstance(argv, (str, bytes)) or not argv
                or any(not isinstance(a, str) or '\0' in a for a in argv) or not argv[0]):
            raise ValueError('invalid argv')
        safe = ['env', '--', argv[0]] if len(argv) == 1 else list(argv)
        # Every command opens a new HTTPS/WebSocket tunnel and SSH handshake.
        effective_timeout = max(float(timeout_s), self.min_command_timeout_s)
        result = self._call(['ssh'] + (['-i', self.key] if self.key else [])
                            + ['-s', self.session, '--'] + safe, effective_timeout, input_text=input_text)
        return CommandResult(result.returncode, result.stdout, result.stderr)

    def _run_idempotent(self, argv, *, timeout_s):
        """Retry one transient tunnel failure, only for safe internal commands."""
        for attempt in range(2):
            try:
                result = self.run(argv, timeout_s=timeout_s)
            except subprocess.TimeoutExpired:
                if attempt:
                    raise
            else:
                if attempt or not self._transient_ssh_failure(result):
                    return result
            self.sleep(2.0)

    @staticmethod
    def _transient_ssh_failure(result):
        message = (result.stdout + '\n' + result.stderr).lower()
        return result.returncode == 255 and any(
            hint in message for hint in ('429', 'timed out', 'connection closed', 'websocket'))

    def wait_ready(self, *, timeout_s=600, poll_s=5):
        deadline = time.monotonic() + timeout_s
        # Permit one transient retry, respecting the readiness deadline between
        # attempts. Each attempt still needs the minimum SSH handshake budget.
        for attempt in range(2):
            if time.monotonic() >= deadline:
                break
            try:
                result = self.run(('python3', '-c', 'print("cloudpack-ready")'),
                                 timeout_s=min(20, max(.001, deadline - time.monotonic())))
                if result.returncode == 0:
                    return
                if not self._transient_ssh_failure(result):
                    raise RuntimeError(result.stderr or result.stdout or 'Colab SSH readiness probe failed')
            except subprocess.TimeoutExpired:
                pass
            if attempt:
                break
            self.sleep(min(poll_s, max(0, deadline - time.monotonic())))
        raise RuntimeError('Timed out waiting for Colab SSH')

    def upload(self, local, remote_path, *, timeout_s=120):
        local = Path(local).absolute()
        if not local.is_file():
            raise ValueError('upload requires a regular file')
        absolute_path(remote_path)
        parent = str(PurePosixPath(remote_path).parent)
        if parent not in self._created_dirs:
            result = self._run_idempotent(('mkdir', '-p', '--', parent), timeout_s=timeout_s)
            if result.returncode:
                raise RuntimeError(result.stderr or result.stdout)
            self._created_dirs.add(parent)
        result = self._call(['upload', '-s', self.session, str(local), remote_path], timeout_s)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        result = self._run_idempotent(('chmod', '600', '--', remote_path), timeout_s=timeout_s)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)

    def download(self, remote_root, local_root, *, files, compress=False, timeout_s=900):
        absolute_path(remote_root)
        root = Path(local_root).absolute()
        files = tuple(files)
        def safe_target(name):
            SecurityPolicy().validate_artifact_relpath(name)
            target = root / name
            if any(p.is_symlink() for p in (target, *target.parents)):
                raise ValueError('symlink download destination')
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError('download escapes local root')
            return target
        targets = [(name, safe_target(name)) for name in files]
        total = 0
        for name, target in targets:
            private_directory(root, target.parent)
            fd, temporary = tempfile.mkstemp(prefix='.colab-', dir=target.parent)
            os.close(fd)
            try:
                result = self._call(['download', '-s', self.session,
                    remote_root.rstrip('/') + '/' + name, temporary], timeout_s)
                if result.returncode:
                    raise RuntimeError(result.stderr or result.stdout)
                if Path(temporary).is_symlink() or not Path(temporary).is_file():
                    raise ValueError('invalid downloaded file')
                safe_target(name)
                os.chmod(temporary, 0o600)
                size = os.stat(temporary).st_size
                os.replace(temporary, target)
                total += size
            finally:
                if os.path.lexists(temporary):
                    os.unlink(temporary)
        return TransferResult(files, total)
