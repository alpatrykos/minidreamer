"""Publish verified artifacts from private staging on the destination filesystem."""
import hashlib
import os
from pathlib import Path
import stat
import tempfile


class ChecksumMismatch(ValueError):
    def __init__(self, paths):
        self.paths = paths
        super().__init__('essential checksum mismatch or missing digest: ' + ', '.join(paths))


def private_directory(root, parent):
    if root.is_symlink():
        raise ValueError('symlink in artifact directory')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = root
    for part in parent.relative_to(root).parts:
        directory /= part
        if directory.is_symlink():
            raise ValueError('symlink in artifact directory')
        directory.mkdir(mode=0o700, exist_ok=True)
        directory.chmod(0o700)


def download_artifacts(transport, remote, destination, entries, *, checksummed, during_run,
                       compress, timeout_s):
    destination = Path(destination)
    with tempfile.TemporaryDirectory(prefix='.cloudpack-download-', dir=destination) as stage:
        staging = Path(stage).resolve()
        transport.download(remote, staging, files=[e.path for e in entries],
                           compress=compress, timeout_s=timeout_s)
        # Validate the whole pass before publishing even its first member.
        mismatches = []
        for entry in entries:
            path = staging / entry.path
            if path.resolve() != path:
                raise ValueError('symlink in downloaded output')
            info = path.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError('download is not a private regular file')
            if entry.path in checksummed:
                value = hashlib.sha256()
                with path.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        value.update(chunk)
                if value.hexdigest() != entry.sha256:
                    mismatches.append(entry.path)
                    continue
            if (info.st_size < entry.size_bytes if during_run else info.st_size != entry.size_bytes):
                raise ValueError('download size mismatch: ' + entry.path)
            path.chmod(0o600)
        if mismatches:
            raise ChecksumMismatch(mismatches)
        for entry in entries:
            target = destination / entry.path
            private_directory(destination, target.parent)
            os.replace(staging / entry.path, target)
