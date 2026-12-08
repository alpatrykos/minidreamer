"""Explicit-argv and explicit-file transport contracts."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class TransferResult:
    files: tuple[str, ...]
    bytes_transferred: int


class RemoteTransport(Protocol):
    def wait_ready(self, *, timeout_s: float, poll_s: float) -> None: ...
    def run(self, argv: Sequence[str], *, timeout_s: float, input_text: str | None = None) -> CommandResult: ...
    def upload(self, local: Path, remote_path: str, *, timeout_s: float) -> None: ...
    def download(self, remote_root: str, local_root: Path, *, files: Sequence[str],
                 compress: bool, timeout_s: float) -> TransferResult: ...
