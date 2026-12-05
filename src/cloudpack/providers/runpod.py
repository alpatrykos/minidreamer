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
