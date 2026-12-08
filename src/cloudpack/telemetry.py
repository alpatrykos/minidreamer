"""Bounded, redacted telemetry at the trust boundary."""
from dataclasses import dataclass, replace
import json
from typing import Literal
from .validation import Validated
from .security import SecretRegistry


@dataclass(frozen=True)
class JobStatus(Validated):
    name: str
    state: Literal['pending', 'running', 'succeeded', 'failed', 'timed_out', 'killed']
    exit_code: int | None
    started_at: float | None
    finished_at: float | None
    last_line: str

    def validate(self):
        # Exit codes can be negative (POSIX signals).
        from .validation import check
        from typing import get_type_hints
        for key, annotation in get_type_hints(type(self)).items():
            check(getattr(self, key), annotation, key)
        from .security import SecurityPolicy
        SecurityPolicy().validate_job_name(self.name)
        if len(self.last_line) > 300:
            raise ValueError('last line too long')


@dataclass(frozen=True)
class TelemetryStatus(Validated):
    schema: int
    phase: Literal['starting', 'setup', 'running', 'stopping', 'finished', 'setup_failed']
    jobs: tuple[JobStatus, ...]
    heartbeat_at: float
    stop_reason: str | None
    disk_free_gb: float
    gpu_util_percent: tuple[float, ...]
    pruned_files: int
    execution_started_at: float | None = None
    execute_seconds: float = 0.0
    setup_seconds: float | None = None
    ready_replay: tuple[str, ...] = ()


def clean_text(value):
    return ''.join(c for c in value if c.isprintable())


def parse_telemetry_status(raw_bytes_or_text, *, max_bytes=1 << 20, redactor=None):
    raw = raw_bytes_or_text
    if not isinstance(raw, (str, bytes)):
        raise ValueError('status must be bytes or text')
    if len(raw.encode('utf-8') if isinstance(raw, str) else raw) > max_bytes:
        raise ValueError('status exceeds size cap')
    try:
        data = json.loads(raw.decode('utf-8', errors='replace') if isinstance(raw, bytes) else raw)
        redactor = redactor or SecretRegistry()
        original_lines = [job['last_line'] for job in data['jobs']]
        original_reason = data.get('stop_reason')
        for job in data['jobs']:
            if not isinstance(job['last_line'], str):
                raise ValueError('last_line must be a string')
            job['last_line'] = clean_text(job['last_line'])[-300:]
        if data.get('stop_reason') is not None:
            if not isinstance(data['stop_reason'], str):
                raise ValueError('stop_reason must be a string')
            data['stop_reason'] = clean_text(data['stop_reason'])
        status = TelemetryStatus.from_mapping(data)
        if status.schema != 1:
            raise ValueError('unsupported schema')
        from .security import SecurityPolicy
        SecurityPolicy().validate_job_names_unique(j.name for j in status.jobs)
        return replace(status, jobs=tuple(replace(j, last_line=clean_text(
            redactor.redact_text(original))[-300:]) for j, original in zip(status.jobs, original_lines)),
            stop_reason=None if status.stop_reason is None else clean_text(
                redactor.redact_text(original_reason)))
    except (TypeError, KeyError, AttributeError) as error:
        raise ValueError('invalid telemetry schema') from error


def render_summary(status):
    jobs = ', '.join(f'{j.name}: {j.state}' for j in status.jobs)
    return f'{status.phase} | {jobs} | free {status.disk_free_gb:.1f} GB | pruned {status.pruned_files}'
