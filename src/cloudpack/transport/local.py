"""Local subprocess transport for offline lifecycle tests, not a sandbox."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from .base import CommandResult, TransferResult
from ..security import SecurityPolicy
from ..sync import private_directory


class LocalTransport:
    def __init__(self, root=None, *, failure_hook=None):
        self._temp = tempfile.TemporaryDirectory() if root is None else None
        self.root = Path(root or self._temp.name).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.failure_hook = failure_hook
        self.calls = []

    def _call(self, operation):
        self.calls.append(operation)
        if self.failure_hook:
            self.failure_hook(operation)

    def _path(self, value):
        path = Path(value)
        if not path.is_absolute():
            path = self.root / path
        self._safe(path, self.root)
        return path

    @staticmethod
    def _safe(path, root):
        if '..' in path.parts or not path.is_relative_to(root):
            raise ValueError('path escapes transport root')
        for part in (path, *path.parents):
            if part.is_symlink():
                raise ValueError('symlinks are forbidden')
            if part == root:
                break
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('path escapes root')

    def wait_ready(self, *, timeout_s=30, poll_s=1):
        self._call('wait_ready')

    def run(self, argv, *, timeout_s=30, input_text=None):
        self._call('run')
        result = subprocess.run(argv, cwd=self.root, timeout=timeout_s, capture_output=True,
                                input=input_text.encode() if input_text is not None else None)
        return CommandResult(result.returncode, result.stdout.decode(errors='replace'), result.stderr.decode(errors='replace'))

    def upload(self, local, remote_path, *, timeout_s=30):
        self._call('upload')
        local, target = Path(local), self._path(remote_path)
        if local.is_symlink() or not local.is_file():
            raise ValueError('upload requires regular file')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, target)

    def download(self, remote_root, local_root, *, files, compress=False, timeout_s=30):
        self._call('download')
        remote, local = self._path(remote_root), Path(local_root).absolute()
        pairs = []
        for name in files:
            SecurityPolicy().validate_artifact_relpath(name)
            source, target = remote / name, local / name
            self._safe(source, self.root)
            self._safe(target, local)
            if not source.is_file():
                raise ValueError('download requires regular file')
            pairs.append((name, source, target))
        total = 0
        for name, source, target in pairs:
            private_directory(local, target.parent)
            with tempfile.TemporaryDirectory(dir=target.parent) as stage:
                temporary = Path(stage) / 'file'
                shutil.copyfile(source, temporary)
                temporary.chmod(0o600)
                temporary.replace(target)
            total += target.stat().st_size
        return TransferResult(tuple(p[0] for p in pairs), total)

    def close(self):
        if self._temp:
            self._temp.cleanup()
