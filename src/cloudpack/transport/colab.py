"""Explicit-argv Colab SSH and atomic file transfers."""
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import time
from collections.abc import Sequence

from .base import CommandResult, TransferResult
from ..providers.colab import command_prefix, session_name
from ..security import SecurityPolicy


def absolute_path(value):
    if not isinstance(value, str) or '\0' in value or not value.startswith('/') or '..' in value.split('/'):
        raise ValueError('unsafe remote path')
    return value


class ColabTransport:
    def __init__(self, session, *, colab_bin='colab', auth_mode=None, config_path=None,
                 ssh_private_key=None, runner=None):
        self.session = session_name(session)
        self.prefix = command_prefix(colab_bin, auth_mode, config_path)
        self.key = str(ssh_private_key) if ssh_private_key is not None else None
        if self.key is not None and (not self.key or '\0' in self.key or self.key.startswith('-')):
            raise ValueError('invalid SSH key path')
        self.runner = runner or subprocess.run

    def _call(self, args, timeout_s):
        return self.runner(self.prefix + args, shell=False, capture_output=True, text=True, timeout=timeout_s)

    def run(self, argv, *, timeout_s=60):
        if (not isinstance(argv, Sequence) or isinstance(argv, (str, bytes)) or not argv
                or any(not isinstance(a, str) or '\0' in a for a in argv) or not argv[0]):
            raise ValueError('invalid argv')
        safe = ['env', '--', argv[0]] if len(argv) == 1 else list(argv)
        result = self._call(['ssh'] + (['-i', self.key] if self.key else [])
                            + ['-s', self.session, '--'] + safe, timeout_s)
        return CommandResult(result.returncode, result.stdout, result.stderr)

    def wait_ready(self, *, timeout_s=600, poll_s=5):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                if self.run(('python3', '-c', 'print("cloudpack-ready")'),
                            timeout_s=min(20, max(.001, deadline - time.monotonic()))).returncode == 0:
                    return
            except subprocess.TimeoutExpired:
                pass
            time.sleep(min(poll_s, max(0, deadline - time.monotonic())))
        raise RuntimeError('Timed out waiting for Colab SSH')

    def upload(self, local, remote_path, *, timeout_s=120):
        local = Path(local).absolute()
        if not local.is_file():
            raise ValueError('upload requires a regular file')
        absolute_path(remote_path)
        parent = str(PurePosixPath(remote_path).parent)
        result = self.run(('mkdir', '-p', '--', parent), timeout_s=timeout_s)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        result = self._call(['upload', '-s', self.session, str(local), remote_path], timeout_s)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        result = self.run(('chmod', '600', '--', remote_path), timeout_s=timeout_s)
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
            target.parent.mkdir(parents=True, exist_ok=True)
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
