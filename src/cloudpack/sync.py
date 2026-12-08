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
    root, parent = root.absolute(), parent.absolute()
    if '..' in root.parts or any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError('symlink in artifact directory')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        if root == Path(root.anchor) or os.fstat(fd).st_mode & stat.S_ISVTX:
            raise ValueError('choose a private output directory inside the shared directory')
        os.fchmod(fd, 0o700)
        for part in parent.relative_to(root).parts:
            if part == '..':
                raise ValueError('unsafe artifact directory')
            try:
                os.mkdir(part, mode=0o700, dir_fd=fd)
            except FileExistsError:
                pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def inspect_file(path, *, checksum):
    path = path.absolute()
    if path.resolve() != path:
        raise ValueError('symlink in downloaded output')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('download is not a private regular file')
        os.fchmod(stream.fileno(), 0o600)
        digest = None
        if checksum:
            value = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                value.update(chunk)
            digest = value.hexdigest()
        return info.st_size, digest


def verified_copy(destination, entry):
    if not entry.sha256:
        return False
    try:
        return inspect_file(destination / entry.path, checksum=True) == (entry.size_bytes, entry.sha256)
    except FileNotFoundError:
        return False


def validate_download(staging, entries, checksummed, during_run):
    mismatches = []
    for entry in entries:
        size, digest = inspect_file(staging / entry.path, checksum=entry.path in checksummed)
        if entry.path in checksummed and (not entry.sha256 or digest != entry.sha256):
            mismatches.append(entry.path)
        elif size < entry.size_bytes or (not during_run and size != entry.size_bytes):
            raise ValueError('download size mismatch: ' + entry.path)
    if mismatches:
        raise ChecksumMismatch(mismatches)


def download_artifacts(transport, remote, destination, entries, *, checksummed, during_run,
                       compress, timeout_s, attempts=1):
    destination = Path(destination).absolute()
    private_directory(destination, destination)
    with tempfile.TemporaryDirectory(prefix='.cloudpack-download-', dir=destination) as stage:
        staging = Path(stage)
        options = dict(files=[e.path for e in entries], compress=compress, timeout_s=timeout_s)
        for attempt in range(attempts):
            try:
                if hasattr(transport, 'download_staged'):
                    transport.download_staged(remote, staging, basis=destination, **options)
                else:
                    transport.download(remote, staging, **options)
                validate_download(staging, entries, checksummed, during_run)
                break
            except Exception:
                if attempt + 1 == attempts:
                    raise
        # Publish only after every member passes validation.
        for entry in entries:
            target = destination / entry.path
            private_directory(destination, target.parent)
            os.replace(staging / entry.path, target)
