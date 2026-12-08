"""Pure dataclass validation and typed mapping conversion."""
from dataclasses import fields, is_dataclass
from datetime import date, datetime, timezone
from collections.abc import Mapping
from pathlib import Path
import math
import types
from typing import get_args, get_origin, get_type_hints, Literal, Union


def validate_price_date(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError('prices_as_of must be a UTC date in YYYY-MM-DD format')
    if value > datetime.now(timezone.utc).date().isoformat():
        raise ValueError('prices_as_of cannot be in the future')


def convert(value, annotation):
    origin, args = get_origin(annotation), get_args(annotation)
    if is_dataclass(annotation) and isinstance(value, Mapping):
        return annotation.from_mapping(value) if hasattr(annotation, 'from_mapping') else annotation(**value)
    if (origin in (tuple, frozenset) or annotation is frozenset) and isinstance(value, (str, bytes, Mapping)):
        raise ValueError('expected collection')
    if origin is tuple:
        return tuple(convert(v, args[0]) for v in value)
    if origin is frozenset or annotation is frozenset:
        return frozenset(value)
    if annotation is Path:
        return Path(value)
    return value


def check(value, annotation, name):
    origin, args = get_origin(annotation), get_args(annotation)
    if str(annotation) == 'typing.Any':
        return
    if origin in (types.UnionType, Union):
        for option in args:
            try:
                check(value, option, name)
                return
            except ValueError:
                pass
        raise ValueError(f'invalid {name}')
    if origin is Literal:
        valid = value in args
    elif origin is tuple:
        valid = isinstance(value, tuple)
        if valid:
            for item in value:
                check(item, args[0], name)
    elif origin is Mapping:
        valid = isinstance(value, Mapping)
        if valid:
            for k, v in value.items():
                check(k, args[0], name)
                check(v, args[1], name)
    elif annotation is float:
        valid = type(value) in (float, int) and math.isfinite(value)
    elif annotation in (int, bool, str, type(None)):
        valid = type(value) is annotation
    else:
        valid = isinstance(value, annotation)
    if not valid:
        raise ValueError(f'invalid {name}')
    if hasattr(value, 'validate'):
        value.validate()


class Validated:
    @classmethod
    def from_mapping(cls, data, *, policy=None):
        if not isinstance(data, Mapping):
            raise ValueError('expected mapping')
        try:
            hints = get_type_hints(cls)
            if cls.__name__ == 'RunSpec':
                from .security import SecurityPolicy
                security = convert(data['security'], SecurityPolicy)
                converted = {k: (hints[k].from_mapping(v, policy=security) if k == 'pack'
                                  else convert(v, hints[k])) for k, v in data.items()}
            else:
                converted = {k: convert(v, hints[k]) for k, v in data.items()}
            result = cls(**converted)
            if policy is None:
                result.validate()
            else:
                result.validate(policy=policy)
            return result
        except (KeyError, TypeError) as error:
            raise ValueError('invalid spec mapping') from error

    def validate(self, *, policy=None):
        from .security import SecurityPolicy, validate_ssh_user
        hints = get_type_hints(type(self))
        for field in fields(self):
            value = getattr(self, field.name)
            if type(self).__name__ == 'RunSpec' and field.name == 'pack':
                if not isinstance(value, hints[field.name]):
                    raise ValueError('invalid pack')
                value.validate(policy=self.security)
            else:
                check(value, hints[field.name], field.name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0:
                raise ValueError(f'{field.name} must be nonnegative')
        positive = ('gpu_count', 'container_disk_gb', 'volume_gb', 'wall_time_factor',
                    'max_wall_minutes', 'timeout_seconds',
                    'estimate_safety_factor', 'retry_interval_seconds')
        optional_positive = ('timeout_minutes', 'max_parallel', 'threads_per_job')
        for name in positive + optional_positive:
            value = getattr(self, name, None)
            if value is not None and value <= 0:
                raise ValueError(f'{name} must be positive')
        kind = type(self).__name__
        policy = policy or SecurityPolicy()
        if kind == 'JobSpec':
            policy.validate_job_name(self.name)
            _argv(self.argv)
            _env(self.env)
        elif kind == 'PackSpec':
            if not 1 <= len(self.jobs) <= policy.max_jobs:
                raise ValueError('invalid job count')
            policy.validate_job_names_unique(j.name for j in self.jobs)
            for argv in self.setup:
                _argv(argv)
            _env(self.common_env)
            _env({k: '1' for k in self.thread_env_vars})
            policy.validate_artifact_relpath(self.job_log_name)
        elif kind == 'ResourceRung':
            if self.prices_as_of is not None:
                validate_price_date(self.prices_as_of)
            if not self.gpu_type.strip() or {'securitytier', 'maxhourlyusd', 'cloudtype'} & {k.replace('_', '').replace('-', '').lower() for k in self.extra}:
                raise ValueError('rung cannot override ladder invariants')
        elif kind == 'FallbackPolicy':
            if not self.ladder or not self.security_tier.strip():
                raise ValueError('empty ladder or security tier')
        elif kind == 'BudgetPolicy' and self.worst_case_wall_time_factor < 1:
            raise ValueError('worst_case_wall_time_factor must be at least one')
        elif kind == 'BudgetPlan' and self.prices_as_of is not None:
            validate_price_date(self.prices_as_of)
        elif kind == 'ArtifactClass':
            if not self.name.strip() or self.name == '*' or not self.patterns or not all(self.patterns):
                raise ValueError('invalid artifact class')
        elif kind == 'SyncPass':
            if not self.classes:
                raise ValueError('empty pass')
        elif kind == 'ArtifactSyncPolicy':
            steps = self.replay_sync_milestones
            if len(steps) > 64 or len(set(steps)) != len(steps) or any(step <= 0 for step in steps):
                raise ValueError('replay_sync_milestones requires up to 64 distinct positive steps')
            names = [c.name for c in self.classes]
            if not self.name.strip() or len(set(names)) != len(names) or not self.passes:
                raise ValueError('invalid artifact policy')
            references = set(self.during_run_classes) | {r.artifact_class for r in self.remote_retention}
            references |= {c for p in self.passes for c in p.classes if c != '*'}
            if references - set(names):
                raise ValueError('unknown artifact class')
        elif kind == 'RemoteLayout':
            policy.validate_remote_path(self.mount_path, name='mount_path')
            policy.validate_remote_path(self.run_dir, name='run_dir')
            if self.jobs_subdir:
                policy.validate_artifact_relpath(self.jobs_subdir)
        elif kind == 'RunSpec':
            policy.validate_job_name(self.run_name)
            policy.validate_job_name(self.name_prefix)
            validate_ssh_user(self.ssh_user)
            if not self.provider.strip() or not self.image.strip():
                raise ValueError('provider and image required')
            self.security.validate_job_names_unique(j.name for j in self.pack.jobs)
            if len(self.pack.jobs) > self.security.max_jobs:
                raise ValueError('too many jobs')


def _argv(argv):
    if not argv or not argv[0] or any('\0' in arg for arg in argv):
        raise ValueError('invalid argv')


def _env(env):
    if any(not k or '=' in k or '\0' in k or '\0' in v for k, v in env.items()):
        raise ValueError('invalid environment')
