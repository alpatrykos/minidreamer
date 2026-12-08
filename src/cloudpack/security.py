from __future__ import annotations

import base64
import binascii
import ipaddress
import re
import stat
import urllib.parse
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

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


RESERVED_JOB_NAMES = frozenset({
    "logs", "multi_job_status.json", "remote_runpod_job.json", "pack_status.json", ".cloudpack",
})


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


def expand_path(path: str | Path) -> Path:
    return Path(path).expanduser()


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping.")
    return value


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


# Descriptive public aliases; legacy spellings remain available to the facade.
SENSITIVE_KEY_MARKERS = SENSITIVE_KEY_SUBSTRINGS
BEARER_TOKEN_PATTERN = _BEARER_PATTERN
PRIVATE_KEY_BLOCK_PATTERN = _PRIVATE_KEY_BLOCK_PATTERN
validate_https_url = validate_api_base

# PR 2 policies are additive: the legacy helpers above retain their contracts.
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Literal


@dataclass(frozen=True)
class SecurityPolicy:
    reserved_job_names: frozenset[str] = RESERVED_JOB_NAMES
    max_jobs: int = 8
    job_name_pattern: str = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
    host_key_mode: Literal['tofu_per_run', 'user_known_hosts'] = 'tofu_per_run'
    snapshot_excluded_dirs: frozenset[str] = frozenset()
    sensitive_key_markers: tuple[str, ...] = SENSITIVE_KEY_SUBSTRINGS
    max_status_bytes: int = 1 << 20
    max_inventory_entries: int = 100_000
    max_inventory_bytes: int = 32 * 1024 * 1024

    @classmethod
    def from_mapping(cls, data):
        if not isinstance(data, Mapping):
            raise ValueError('security policy must be a mapping')
        values = dict(data)
        for name in ('reserved_job_names', 'snapshot_excluded_dirs', 'sensitive_key_markers'):
            if name in values and isinstance(values[name], (str, bytes, Mapping)):
                raise ValueError('expected collection for ' + name)
        for name in ('reserved_job_names', 'snapshot_excluded_dirs'):
            if name in values:
                values[name] = frozenset(values[name])
        if 'sensitive_key_markers' in values:
            values['sensitive_key_markers'] = tuple(values['sensitive_key_markers'])
        try:
            result = cls(**values)
            result.validate()
            return result
        except TypeError as error:
            raise ValueError('invalid security policy') from error

    def validate(self):
        if self.host_key_mode not in ('tofu_per_run', 'user_known_hosts'):
            raise ValueError('invalid host key mode')
        for value in (self.max_jobs, self.max_status_bytes, self.max_inventory_entries, self.max_inventory_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError('security limits must be positive integers')
        if not isinstance(self.job_name_pattern, str):
            raise ValueError('invalid job name pattern')
        if any(not isinstance(m, str) or not m for m in self.sensitive_key_markers):
            raise ValueError('invalid sensitive marker')
        try:
            re.compile(self.job_name_pattern)
        except re.error as error:
            raise ValueError('invalid job name pattern') from error

    def validate_job_name(self, name):
        if (not isinstance(name, str) or not re.fullmatch(self.job_name_pattern, name)
                or name.casefold() in {v.casefold() for v in RESERVED_JOB_NAMES | self.reserved_job_names}):
            raise ValueError('invalid or reserved job name')
        return name

    def validate_job_names_unique(self, names):
        seen = set()
        for name in names:
            self.validate_job_name(name)
            if name.casefold() in seen:
                raise ValueError('case-insensitive duplicate job name')
            seen.add(name.casefold())

    def validate_remote_path(self, path, *, name):
        return validate_remote_path(path, name=name)

    def validate_artifact_relpath(self, path):
        reserved = {v.casefold() for v in RESERVED_JOB_NAMES | self.reserved_job_names}
        if (not isinstance(path, str) or not path or '\\' in path
                or any(ord(c) < 32 or ord(c) == 127 for c in path)
                or any(p in ('', '.', '..') for p in path.split('/'))
                or any(p.casefold() in reserved - {'logs'} for p in path.split('/'))
                or path.casefold() == 'logs'):
            raise ValueError('unsafe artifact relative path')
        return path


class SecretRegistry:
    def __init__(self, secrets=(), *, policy=None):
        self.policy = policy or SecurityPolicy()
        self._secrets = set()
        for value in secrets:
            self.register(value)

    def register(self, value):
        if isinstance(value, str) and value:
            self._secrets.add(value)

    def _sensitive(self, key):
        key = str(key).upper()
        return key not in ALLOWED_PUBLIC_KEY_NAMES and any(
            marker.upper() in key for marker in self.policy.sensitive_key_markers)

    def _env_pair(self, value):
        if isinstance(value, str) and '=' in value:
            key, secret = value.split('=', 1)
            if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) and self._sensitive(key):
                return key, secret
        return None

    def register_env(self, env):
        if isinstance(env, Mapping):
            for key, value in env.items():
                if isinstance(key, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) and self._sensitive(key):
                    self.register(value)
        elif isinstance(env, Sequence) and not isinstance(env, (str, bytes)):
            for item in env:
                pair = self._env_pair(item)
                if pair:
                    self.register(pair[1])

    def redact_text(self, text):
        return scrub_secrets(str(text), secrets=sorted(self._secrets, key=len, reverse=True))

    def redact_object(self, value):
        def visit(item):
            if isinstance(item, Mapping):
                return {k: '<redacted>' if self._sensitive(k) else visit(v)
                        for k, v in item.items()}
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                return [f'{pair[0]}=<redacted>' if (pair := self._env_pair(v)) else visit(v)
                        for v in item]
            if isinstance(item, (str, BaseException)):
                return self.redact_text(item)
            return item
        return visit(value)


def local_path(path):
    """Canonicalize macOS system aliases while preserving user symlinks for validation."""
    path = Path(path).absolute()
    for alias in (Path('/tmp'), Path('/var')):
        canonical = Path('/private') / alias.name
        if path.is_relative_to(alias) and alias.is_symlink() and alias.resolve() == canonical:
            return canonical / path.relative_to(alias)
    return path
