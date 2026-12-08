"""Deterministic artifact selection and exact transfer sizing."""
from dataclasses import dataclass
from fnmatch import fnmatchcase
import math
import re
import shutil
from .security import SecurityPolicy
from .spec import ArtifactSyncPolicy, SyncPass, RetentionRule


@dataclass(frozen=True)
class InventoryEntry:
    path: str
    size_bytes: int
    job: str
    artifact_class: str | None = None
    mtime: float = 0.0
    relpath: str | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class Inventory:
    entries: tuple[InventoryEntry, ...]

    def validate(self, security=None):
        security = security or SecurityPolicy()
        if len(self.entries) > security.max_inventory_entries:
            raise ValueError('inventory too large')
        seen = set()
        for entry in self.entries:
            security.validate_artifact_relpath(entry.path)
            security.validate_job_name(entry.job)
            if entry.relpath is not None:
                security.validate_artifact_relpath(entry.relpath)
            if (type(entry.size_bytes) is not int or entry.size_bytes < 0
                    or type(entry.mtime) not in (int, float) or not math.isfinite(entry.mtime)
                    or (entry.artifact_class is not None and not isinstance(entry.artifact_class, str))
                    or (entry.sha256 is not None and (not isinstance(entry.sha256, str)
                                                      or not re.fullmatch('[0-9a-f]{64}', entry.sha256)))
                    or entry.path.casefold() in seen):
                raise ValueError('invalid or duplicate inventory entry')
            seen.add(entry.path.casefold())

    @classmethod
    def from_mapping(cls, data, *, security=None):
        try:
            result = cls(tuple(InventoryEntry(**e) for e in data['entries']))
            result.validate(security)
            return result
        except (KeyError, TypeError) as error:
            raise ValueError('invalid inventory') from error


@dataclass(frozen=True)
class SyncPlan:
    passes: tuple[tuple[InventoryEntry, ...], ...]

    @property
    def total_bytes(self):
        return sum(e.size_bytes for p in self.passes for e in p)


def classify(relpath, classes):
    return next((c.name for c in classes if any(fnmatchcase(relpath, p) for p in c.patterns)), None)


def plan_sync(inventory, policy, *, exit_codes=None, security=None):
    inventory.validate(security)
    policy.validate()
    exit_codes = exit_codes or {}
    claimed, passes = set(), []
    for sync_pass in policy.passes:
        groups = {}
        for entry in inventory.entries:
            relative = entry.relpath or entry.path.removeprefix(entry.job + '/')
            artifact_class = classify(relative, policy.classes)
            if entry.path in claimed or (sync_pass.only_unfinished_jobs and exit_codes.get(entry.job) == 0):
                continue
            if '*' not in sync_pass.classes and artifact_class not in sync_pass.classes:
                continue
            groups.setdefault((entry.job, artifact_class), []).append(entry)
        selected = []
        for group in groups.values():
            group.sort(key=lambda e: (e.mtime, e.relpath or e.path), reverse=True)
            selected.extend(group if sync_pass.keep_newest is None else group[:sync_pass.keep_newest])
        selected.sort(key=lambda e: e.path)
        claimed.update(e.path for e in selected)
        passes.append(tuple(selected))
    return SyncPlan(tuple(passes))


def check_disk_fit(path, entries, *, local_min_free_bytes=0, disk_usage=shutil.disk_usage):
    if type(local_min_free_bytes) is not int or local_min_free_bytes < 0:
        raise ValueError('invalid disk reserve')
    entries = tuple(entries)
    if any(type(e.size_bytes) is not int or e.size_bytes < 0 for e in entries):
        raise ValueError('invalid byte size')
    return disk_usage(path).free - sum(e.size_bytes for e in entries) >= local_min_free_bytes


def builtin_policy(name='essential', *, classes):
    classes = tuple(classes)
    names = {c.name for c in classes}
    first = tuple(n for n in (('telemetry',) if name == 'minimal' else ('telemetry', 'final')) if n in names)
    passes = [SyncPass(first)] if first else []
    retention = (RetentionRule('milestones', 1),) if name in ('minimal', 'essential') and 'milestones' in names else ()
    if name == 'essential' and 'milestones' in names:
        passes.append(SyncPass(('milestones',), only_unfinished_jobs=True, keep_newest=1))
    elif name == 'full':
        passes.append(SyncPass(('*',), required=False))
    elif name != 'minimal' and name != 'essential':
        raise ValueError('unknown built-in policy')
    if not passes:
        raise ValueError('built-in policy requires telemetry or final classes')
    policy = ArtifactSyncPolicy(name, classes, tuple(passes), remote_retention=retention)
    policy.validate()
    return policy


def minimal_policy(classes):
    return builtin_policy('minimal', classes=classes)


def essential_policy(classes):
    return builtin_policy('essential', classes=classes)


def full_policy(classes):
    return builtin_policy('full', classes=classes)
