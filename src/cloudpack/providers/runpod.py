from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterable
from cloudpack.security import validate_api_base, validate_pod_id, validate_ssh_host, validate_ssh_port, validate_ssh_user, scrub_secrets, redact_for_manifest

RUNPOD_API_BASE = "https://api.runpod.io/v2"


DEFAULT_DELETE_MAX_ATTEMPTS = 4


DEFAULT_DELETE_BACKOFF_SECONDS = 1.0


_DEFAULT_URLOPEN = urllib.request.urlopen


class RunPodApiError(RuntimeError):
    """Raised when RunPod's REST API returns an error response."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects so Authorization headers are never forwarded across hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Refusing to follow HTTP redirect ({code}) to {newurl}",
            headers,
            fp,
        )


@dataclass(frozen=True)
class SshTarget:
    host: str
    port: int
    user: str

    def __post_init__(self) -> None:
        validate_ssh_host(self.host)
        validate_ssh_port(self.port)
        validate_ssh_user(self.user)


class RunPodClient:
    def __init__(self, api_key: str, api_base: str = RUNPOD_API_BASE, timeout_seconds: int = 60) -> None:
        if not api_key:
            raise ValueError("RUNPOD_API_KEY is required.")
        self.api_key = api_key
        self.api_base = validate_api_base(api_base)
        self.timeout_seconds = timeout_seconds
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        expected_statuses: Iterable[int] = (200,),
    ) -> dict[str, Any]:
        data = None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "minidreamer-runpod/0.1",
        }
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.api_base}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        open_fn = self._opener.open if urllib.request.urlopen is _DEFAULT_URLOPEN else urllib.request.urlopen
        try:
            with open_fn(request, timeout=self.timeout_seconds) as response:
                status = int(response.status)
                body = response.read()
        except urllib.error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
            safe_body = scrub_secrets(body_text or str(exc.reason), secrets=(self.api_key,))
            raise RunPodApiError(f"RunPod API {method} {path} failed with {exc.code}: {safe_body}") from exc

        if status not in set(expected_statuses):
            decoded = scrub_secrets(body.decode("utf-8", errors="replace"), secrets=(self.api_key,))
            raise RunPodApiError(f"RunPod API {method} {path} returned {status}: {decoded}")
        if not body:
            return {}
        return json.loads(body.decode("utf-8"))

    def create_pod(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/pods", payload, expected_statuses=(200, 201))

    def list_pods(self) -> dict[str, Any]:
        return self.request("GET", "/pods", expected_statuses=(200,))

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        validated_id = validate_pod_id(pod_id)
        encoded_id = urllib.parse.quote(validated_id, safe="")
        return self.request("GET", f"/pods/{encoded_id}", expected_statuses=(200,))

    def delete_pod(self, pod_id: str) -> dict[str, Any]:
        validated_id = validate_pod_id(pod_id)
        encoded_id = urllib.parse.quote(validated_id, safe="")
        return self.request("DELETE", f"/pods/{encoded_id}", expected_statuses=(200, 202, 204))


def delete_pod_with_retries(
    client: RunPodClient,
    pod_id: str,
    *,
    max_attempts: int = DEFAULT_DELETE_MAX_ATTEMPTS,
    base_backoff_seconds: float = DEFAULT_DELETE_BACKOFF_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    attempts = max(1, int(max_attempts))
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return client.delete_pod(pod_id)
        except Exception as exc:
            last_exc = exc
            if attempt == attempts:
                raise
            sleep_fn(base_backoff_seconds * (2 ** (attempt - 1)))
    assert last_exc is not None
    raise last_exc


def extract_pod_id(response: dict[str, Any]) -> str:
    pod_id = response.get("id") or response.get("podId")
    if not pod_id or not isinstance(pod_id, str):
        raise RunPodApiError(f"RunPod create response did not include a pod id: {redact_for_manifest(response)}")
    return validate_pod_id(pod_id)


def _parse_port_int(port: Any) -> int:
    if isinstance(port, bool):
        raise ValueError(f"Invalid SSH port: {port!r}")
    if isinstance(port, str):
        if not port.isdigit():
            raise ValueError(f"Invalid SSH port: {port!r}")
        return int(port)
    if isinstance(port, int):
        return port
    raise ValueError(f"Invalid SSH port: {port!r}")


def parse_ssh_target(pod: dict[str, Any], user: str) -> SshTarget | None:
    status = pod.get("status")
    if isinstance(status, str) and status.upper() != "RUNNING":
        return None

    ssh_block = pod.get("ssh")
    if isinstance(ssh_block, dict):
        direct = ssh_block.get("direct")
        if isinstance(direct, dict):
            host = direct.get("host")
            port = direct.get("port")
            if host is not None and port is not None:
                return SshTarget(host=str(host), port=_parse_port_int(port), user=user)

    runtime_block = pod.get("runtime")
    if isinstance(runtime_block, dict):
        runtime_ports = runtime_block.get("ports")
        if isinstance(runtime_ports, list):
            for entry in runtime_ports:
                if not isinstance(entry, dict):
                    continue
                if entry.get("private") == 22 and entry.get("ip") is not None and entry.get("public") is not None:
                    return SshTarget(host=str(entry["ip"]), port=_parse_port_int(entry["public"]), user=user)

    host = pod.get("publicIp")
    port_mappings = pod.get("portMappings") or {}
    port = port_mappings.get("22") or port_mappings.get(22)
    if host is not None and port is not None:
        return SshTarget(host=str(host), port=_parse_port_int(port), user=user)
    return None


def wait_for_ssh_target(
    client: RunPodClient,
    pod_id: str,
    user: str,
    *,
    timeout_seconds: int,
    poll_interval_seconds: int,
) -> tuple[dict[str, Any], SshTarget]:
    deadline = time.monotonic() + timeout_seconds
    latest_pod: dict[str, Any] = {}
    while time.monotonic() < deadline:
        latest_pod = client.get_pod(pod_id)
        status = latest_pod.get("status")
        if isinstance(status, str) and status.upper() in {"ERROR", "TERMINATED", "EXITED"}:
            raise RunPodApiError(
                f"RunPod pod {pod_id} entered terminal status {status!r}: {redact_for_manifest(latest_pod)}"
            )
        target = parse_ssh_target(latest_pod, user)
        if target is not None:
            return latest_pod, target
        time.sleep(poll_interval_seconds)
    raise TimeoutError(
        f"Timed out waiting for public SSH mapping on RunPod pod {pod_id}: {redact_for_manifest(latest_pod)}"
    )


# The opt-in provider deliberately does not inherit the legacy client's patch hooks.
from .base import (Instance, SshEndpoint, ProviderError, CapacityUnavailable,
                   InsufficientFunds, AuthError, InvalidRequest)
from cloudpack.security import SecretRegistry, validate_public_key, validate_remote_path
import math


class RunPodProvider:
    name = 'runpod'

    def __init__(self, api_key, api_base=RUNPOD_API_BASE, *, opener=None, redactor=None):
        self.api_base = validate_api_base(api_base)
        self.api_key = api_key
        self.redactor = redactor or SecretRegistry()
        self.redactor.register(api_key)
        self.opener = getattr(opener, 'open', opener) or urllib.request.build_opener(_NoRedirectHandler()).open

    def request(self, method, path, payload=None):
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise AuthError('RUNPOD_API_KEY is required')
        req = urllib.request.Request(self.api_base + path, method=method,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={'Authorization': 'Bearer ' + self.api_key, 'Content-Type': 'application/json',
                     'User-Agent': 'cloudpack/0.1'})
        try:
            with self.opener(req, timeout=60) as response:
                raw = response.read(4 * 1024 * 1024 + 1)
                if len(raw) > 4 * 1024 * 1024:
                    raise ProviderError('provider response too large')
                if not 200 <= response.status < 300:
                    if method == 'DELETE' and response.status == 404:
                        return {}
                    self._error(response.status, raw.decode(errors='replace'))
                data = json.loads(raw) if raw else {}
                if isinstance(data, dict) and data.get('error'):
                    self._error(400, str(data['error']))
                return data
        except urllib.error.HTTPError as error:
            if method == 'DELETE' and error.code == 404:
                return {}
            body = error.read(65536).decode(errors='replace') if error.fp is not None else str(error.reason)
            self._error(error.code, body)
        except (OSError, ValueError) as error:
            raise ProviderError(self.redactor.redact_text(error)) from None

    def _error(self, status, message):
        text = message.lower()
        kind = ProviderError
        if status in (401, 403):
            kind = AuthError
        elif status == 429:
            kind = ProviderError
        elif status == 402:
            kind = InsufficientFunds
        elif any(s in text for s in ('insufficient funds', 'insufficient balance', 'not enough balance')):
            kind = InsufficientFunds
        elif any(s in text for s in ('out of stock', 'out-of-stock', 'unavailable gpu', 'gpu unavailable',
                                    'gpu is not available', 'insufficient supply', 'no available',
                                    'no instances available', 'no longer any instances available')):
            kind = CapacityUnavailable
        elif 400 <= status < 500:
            kind = InvalidRequest
        raise kind(self.redactor.redact_text(message))

    @staticmethod
    def boot_command(ttl_seconds):
        if type(ttl_seconds) is not int or ttl_seconds <= 0:
            raise ValueError('TTL must be positive')
        return ('( f=/run/cloudpack-deadline; echo $(( $(date +%s) + ' + str(ttl_seconds) + ' )) > "$f"; '
                'while :; do d=$(cat "$f" 2>/dev/null) || break; case "$d" in ""|*[!0-9]*) break;; esac; '
                '[ "$(date +%s)" -lt "$d" ] || break; sleep 20; done; '
                'runpodctl remove pod "$RUNPOD_POD_ID" ) & '
                'command -v sshd >/dev/null && command -v rsync >/dev/null || '
                '{ apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y openssh-server rsync; }; '
                'ssh-keygen -A; '
                'mkdir -p /run/sshd /root/.ssh /etc/ssh/sshd_config.d; chmod 700 /root/.ssh; '
                'printf "%s\\n" "$PUBLIC_KEY" > /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys; '
                'printf "%s\\n" "PasswordAuthentication no" "PermitRootLogin prohibit-password" '
                '"KbdInteractiveAuthentication no" "ChallengeResponseAuthentication no" "PubkeyAuthentication yes" '
                '"AllowAgentForwarding no" "AllowTcpForwarding no" "X11Forwarding no" > /etc/ssh/sshd_config.d/00-cloudpack.conf; '
                '/usr/sbin/sshd; sleep infinity')

    def _instance(self, data):
        rate = data.get('costPerHr') if data.get('costPerHr') is not None else data.get('cost')
        if rate is not None and (type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0):
            raise ProviderError('invalid hourly rate')
        instance_id = data.get('id') if data.get('id') is not None else data.get('podId', '')
        status = data.get('desiredStatus') if data.get('desiredStatus') is not None else data.get('status', 'unknown')
        return Instance(instance_id, data.get('name', ''), str(status).lower(), rate,
                        self.redactor.redact_object(data))

    def get_balance(self):
        return None  # No balance field/endpoint verified in preserved REST manifests.

    def quote(self, rung, security_tier):
        return None  # The observed REST rate first appears on the allocated pod.

    @staticmethod
    def build_payload(request):
        """Render the create request for both provisioning and offline previews."""
        r = request.rung
        payload = dict(name=request.name, image=request.image, cloud=request.security_tier,
                       gpu=dict(id=r.gpu_type, count=r.gpu_count), disk=r.container_disk_gb,
                       mounts={'persistent': {'size': r.volume_gb, 'path': '/workspace'}}, ports=['22/tcp'],
                       env={**request.env, 'PUBLIC_KEY': request.ssh_public_key},
                       entrypoint=['bash', '-lc'], cmd=[RunPodProvider.boot_command(request.ttl_seconds)])
        for source, target in (('min_vcpu_per_gpu', 'minVcpuCountPerGpu'), ('min_vcpu_count_per_gpu', 'minVcpuCountPerGpu'),
                               ('min_ram_per_gpu', 'minRamPerGpu'), ('allowed_cuda_versions', 'allowedCudaVersions'),
                               ('min_cuda_version', 'minCudaVersion')):
            if source in r.extra:
                payload['gpu'][target] = r.extra[source]
        if 'data_center_ids' in r.extra:
            payload['dataCenterIds'] = r.extra['data_center_ids']
        payload['mounts']['persistent']['path'] = validate_remote_path(r.extra.get('volume_mount_path', '/workspace'))
        return payload

    def create(self, request):
        validate_public_key(request.ssh_public_key)
        self.redactor.register_env(request.env)
        return self._instance(self.request('POST', '/pods', self.build_payload(request)))

    def get(self, instance_id):
        return self._instance(self.request('GET', '/pods/' + validate_pod_id(instance_id)))

    def destroy(self, instance_id):
        self.request('DELETE', '/pods/' + validate_pod_id(instance_id))

    def list_instances(self, name_prefix=None):
        data = self.request('GET', '/pods')
        rows = data if isinstance(data, list) else data.get('pods', [])
        selected = [row for row in rows if (name_prefix is None or row.get('name', '').startswith(name_prefix))
                    and str(row.get('desiredStatus') if row.get('desiredStatus') is not None
                            else row.get('status', 'unknown')).lower() != 'terminated']
        return [self._instance(row) for row in selected]

    def wait_endpoint(self, instance_id, *, user='root', timeout_s=600, poll_s=5):
        until = time.monotonic() + timeout_s
        while time.monotonic() < until:
            instance = self.get(instance_id)
            if instance.status in {'error', 'terminated', 'exited'}:
                raise ProviderError('instance entered terminal status: ' + instance.status)
            target = parse_ssh_target(dict(instance.raw), user)
            if target:
                return SshEndpoint(target.host, target.port, target.user)
            time.sleep(poll_s)
        raise TimeoutError('SSH endpoint unavailable')
