"""Atomic private JSON manifests without ML dependencies."""
from __future__ import annotations

import fcntl
import json
import os
import tempfile
from pathlib import Path
from typing import Any

def _write_text_atomic(path: str | Path, content: str, *, mode: int | None = 0o600) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: str | Path, payload: dict[str, Any], *, mode: int | None = 0o600) -> None:
    content = json.dumps(payload, indent=2, sort_keys=True)
    _write_text_atomic(path, content, mode=mode)


from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Protocol
from .security import SecretRegistry


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


class ManifestStore(Protocol):
    def update(self, **fields: Any) -> None: ...
    def event(self, state: str, **detail: Any) -> None: ...
    def snapshot(self) -> dict[str, Any]: ...


class JsonManifestStore:
    def __init__(self, path, *, redactor=None, fresh=False):
        self.path = Path(path)
        self.redactor = redactor or SecretRegistry()
        if fresh:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, 'w') as stream:
                stream.write('{}')
            self._data = {}
        else:
            self._data = self._read() if self.path.exists() else {}

    def _read(self):
        data = json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or not isinstance(data.get('events', []), list):
            raise TypeError('invalid manifest document')
        return data

    def update(self, **fields):
        self._write(fields)

    def event(self, state, **detail):
        self._write({}, event={**detail, 'state': state, 'at': _timestamp()})

    def _write(self, fields, event=None):
        # A rescue CLI and a live controller can update the same manifest.
        # Lock its stable parent, since atomic replacement changes the inode.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                data = {**self._data, **self._read()}
            except (OSError, ValueError, TypeError):
                # Includes missing files, bad UTF-8 and malformed JSON.
                data = dict(self._data)
            data.update(fields)
            if event is not None:
                data['events'] = [*data.get('events', []), event]
            data = self.redactor.redact_object(data)
            atomic_write_json(self.path, data, mode=0o600)
            self._data = data
        finally:
            os.close(fd)

    def snapshot(self):
        return json.loads(json.dumps(self.redactor.redact_object(self._data)))


@dataclass(frozen=True)
class LedgerEntry:
    run_id: str
    provider: str | None = None
    instance_name: str | None = None
    ttl_minutes: float | None = None
    instance_id: str | None = None
    hourly_usd: float | None = None
    verified: bool = False


class RunLedger:
    def __init__(self, path=None, *, redactor=None):
        self.path = Path(path) if path is not None else Path('~/.local/state/cloudpack/ledger.jsonl').expanduser()
        self.redactor = redactor or SecretRegistry()

    def _append(self, event, **data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = (json.dumps(self.redactor.redact_object(dict(event=event, at=_timestamp(), **data))) + '\n').encode()
        fd = os.open(self.path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        try:
            os.fchmod(fd, 0o600)
            if os.write(fd, line) != len(line):
                raise OSError('short ledger write')
            os.fsync(fd)
        finally:
            os.close(fd)

    def intent(self, run_id, provider, instance_name, ttl_minutes):
        self._append('intent', run_id=run_id, provider=provider, instance_name=instance_name, ttl_minutes=ttl_minutes)

    def created(self, run_id, instance_id, hourly_usd):
        self._append('created', run_id=run_id, instance_id=instance_id, hourly_usd=hourly_usd)

    def terminated(self, run_id, instance_id, *, verified):
        self._append('terminated', run_id=run_id, instance_id=instance_id, verified=verified)

    def open_entries(self):
        if not self.path.exists():
            return []
        entries, intents = {}, {}
        lines = self.path.read_text().splitlines()
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if not any(v.strip() for v in lines[i + 1:]):
                    break  # interrupted final append cannot close a run
                raise
            run_id = event['run_id']
            if event['event'] == 'intent':
                intents[run_id] = LedgerEntry(**{k: v for k, v in event.items()
                                               if k in LedgerEntry.__dataclass_fields__})
                entries[(run_id, None)] = intents[run_id]
            elif event['event'] == 'created':
                entries.pop((run_id, None), None)
                data = asdict(intents.get(run_id, LedgerEntry(run_id)))
                data.update(instance_id=event['instance_id'], hourly_usd=event['hourly_usd'], verified=False)
                entries[(run_id, event['instance_id'])] = LedgerEntry(**data)
            elif event['event'] == 'terminated':
                key = (run_id, event['instance_id'])
                if key in entries:
                    data = asdict(entries[key])
                    data['verified'] = event['verified']
                    entries[key] = LedgerEntry(**data)
        return [entry for entry in entries.values() if not entry.verified]
