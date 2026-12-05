"""Provider-independent compute contracts."""
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Literal
from ..spec import ResourceRung


class ProviderError(RuntimeError): pass
class CapacityUnavailable(ProviderError): pass
class PriceCeilingExceeded(ProviderError): pass
class InsufficientFunds(ProviderError): pass
class AuthError(ProviderError): pass
class InvalidRequest(ProviderError): pass


@dataclass(frozen=True)
class SshEndpoint:
    host: str
    port: int = 22
    user: str = 'root'

    def __post_init__(self):
        from ..security import validate_ssh_host, validate_ssh_port, validate_ssh_user
        validate_ssh_host(self.host)
        validate_ssh_port(self.port)
        validate_ssh_user(self.user)


@dataclass(frozen=True)
class Instance:
    id: str
    name: str
    status: Literal['pending', 'running', 'exited', 'terminated', 'unknown']
    hourly_usd: float | None
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class InstanceRequest:
    name: str
    rung: ResourceRung
    security_tier: str
    image: str
    env: Mapping[str, str]
    ssh_public_key: str
    ttl_seconds: int


class ComputeProvider(Protocol):
    name: str
    def get_balance(self) -> float | None: ...
    def quote(self, rung: ResourceRung, security_tier: str) -> float | None: ...
    def create(self, request: InstanceRequest) -> Instance: ...
    def get(self, instance_id: str) -> Instance: ...
    def wait_endpoint(self, instance_id: str, *, user: str, timeout_s: float, poll_s: float) -> SshEndpoint: ...
    def destroy(self, instance_id: str) -> None: ...
    def list_instances(self, name_prefix: str | None = None) -> list[Instance]: ...
