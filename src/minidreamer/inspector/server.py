from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from minidreamer.inspector.engine import DreamInspectorEngine, validate_mask
from minidreamer.inspector.ui import render_inspector_html

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_BODY_BYTES = 65_536


def _parse_bool_query(raw: str, name: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for '{name}': {raw!r}.")


def _parse_int_query(raw: str, name: str, minimum: int, maximum: int) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"Invalid integer value for '{name}': {raw!r}.") from None
    if value < minimum or value > maximum:
        raise ValueError(f"'{name}' must be in [{minimum}, {maximum}], got {value}.")
    return value


def _validate_policy(raw: Any, engine: DreamInspectorEngine) -> str:
    if not isinstance(raw, str) or raw not in engine.VALID_POLICIES:
        raise ValueError(
            f"Invalid policy {raw!r}; expected one of {list(engine.VALID_POLICIES)}."
        )
    if raw == "explorer" and engine.explorer_actor_critic is None:
        raise ValueError("Checkpoint has no decoupled explorer actor.")
    return raw


def _validate_horizon(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1 or raw > 30:
        raise ValueError(f"horizon must be an integer in [1, 30], got {raw!r}.")
    return raw


class InspectorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: DreamInspectorEngine,
        *,
        quiet: bool = False,
    ) -> None:
        self.engine = engine
        self.engine_lock = threading.Lock()
        self.erase_goal = False
        self.mask_target = None
        self.policy = "greedy"
        self.horizon = engine.default_horizon
        self.quiet = quiet
        self._html_bytes = render_inspector_html(mode="live").encode("utf-8")
        super().__init__(server_address, _InspectorRequestHandler)


class _InspectorRequestHandler(BaseHTTPRequestHandler):
    server: InspectorHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message, "status": int(status)})

    def _read_json_body(self) -> tuple[dict[str, Any] | None, tuple[int, str] | None]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return None, (HTTPStatus.BAD_REQUEST, "Missing Content-Length header.")
        try:
            content_length = int(raw_len)
        except ValueError:
            return None, (HTTPStatus.BAD_REQUEST, "Invalid Content-Length header.")
        if content_length < 0:
            return None, (HTTPStatus.BAD_REQUEST, "Negative Content-Length header.")
        if content_length > MAX_BODY_BYTES:
            return None, (
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"Request body exceeds limit of {MAX_BODY_BYTES} bytes.",
            )
        raw_bytes = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, (HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc.msg if hasattr(exc, 'msg') else exc}.")
        if not isinstance(data, dict):
            return None, (HTTPStatus.BAD_REQUEST, "JSON request body must be an object.")
        return data, None

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._send_bytes(HTTPStatus.OK, self.server._html_bytes, "text/html; charset=utf-8")
            return

        if path == "/api/state":
            query = parse_qs(parsed.query, keep_blank_values=True)
            with self.server.engine_lock:
                try:
                    erase_goal = self.server.erase_goal
                    if "erase_goal" in query:
                        erase_goal = _parse_bool_query(query["erase_goal"][-1], "erase_goal")
                    policy = self.server.policy
                    if "policy" in query:
                        policy = _validate_policy(query["policy"][-1], self.server.engine)
                    horizon = self.server.horizon
                    if "horizon" in query:
                        horizon = _parse_int_query(query["horizon"][-1], "horizon", 1, 30)
                    snap = self.server.engine.snapshot(
                        erase_goal=erase_goal,
                        mask_target=query.get("mask", [None if "erase_goal" in query else self.server.mask_target])[-1],
                        policy=policy,
                        horizon=horizon,
                    )
                except ValueError as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                    return
            self._send_json(HTTPStatus.OK, snap)
            return

        if path == "/api/meta":
            with self.server.engine_lock:
                meta = self.server.engine.metadata()
            self._send_json(HTTPStatus.OK, meta)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {path}")

    def do_POST(self) -> None:  # noqa: N802
        origin = self.headers.get("Origin")
        if origin is not None:
            try:
                parsed_origin = urlparse(origin)
                allowed = (
                    parsed_origin.scheme == "http"
                    and parsed_origin.hostname in ("127.0.0.1", "localhost", "::1")
                    and parsed_origin.username is None and parsed_origin.password is None
                    and not parsed_origin.path and not parsed_origin.query and not parsed_origin.fragment
                )
                parsed_origin.port  # Reject malformed ports as well.
            except ValueError:
                allowed = False
            if not allowed:
                self._send_error_json(HTTPStatus.FORBIDDEN, "Origin must be an HTTP loopback origin.")
                return
        parsed = urlparse(self.path)
        path = parsed.path

        if path not in ("/api/reset", "/api/step", "/api/counterfactual", "/api/persistent_rollout"):
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {path}")
            return

        body, err = self._read_json_body()
        if err is not None:
            self._send_error_json(err[0], err[1])
            return
        assert body is not None

        snap: dict[str, Any] | None = None
        err_msg: str | None = None

        with self.server.engine_lock:
            try:
                # Validate all fields into locals before mutating server or engine state.
                next_policy = (
                    _validate_policy(body["policy"], self.server.engine)
                    if "policy" in body
                    else self.server.policy
                )
                next_horizon = (
                    _validate_horizon(body["horizon"])
                    if "horizon" in body
                    else self.server.horizon
                )
                next_mask = validate_mask(body["mask_target"]) if "mask_target" in body else (None if "erase_goal" in body else self.server.mask_target)
                if "erase_goal" in body and not isinstance(body["erase_goal"], bool):
                    raise ValueError("erase_goal must be a boolean.")
                next_erase_goal = self.server.erase_goal
                if "erase_goal" in body and path != "/api/counterfactual":
                    if not isinstance(body["erase_goal"], bool):
                        raise ValueError("erase_goal must be a boolean.")
                    next_erase_goal = body["erase_goal"]

                if path == "/api/persistent_rollout":
                    snap = self.server.engine.rollout_persistent_mask(
                        body.get("seed", self.server.engine.seed),
                        body.get("mask_target", "green"), body.get("max_steps", 80))

                elif path == "/api/reset":
                    seed = body.get("seed", self.server.engine.seed)
                    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > 2**31 - 1:
                        raise ValueError(f"seed must be an integer in [0, {2**31 - 1}], got {seed!r}.")
                    self.server.policy = next_policy
                    self.server.horizon = next_horizon
                    self.server.erase_goal = next_erase_goal
                    self.server.mask_target = next_mask
                    self.server.engine.reset(seed=seed, return_snapshot=False)
                    snap = self.server.engine.snapshot(
                        erase_goal=self.server.erase_goal,
                        mask_target=self.server.mask_target,
                        policy=self.server.policy,
                        horizon=self.server.horizon,
                    )

                elif path == "/api/step":
                    if "action" not in body:
                        raise ValueError("Missing required field 'action'.")
                    action = body["action"]
                    if isinstance(action, bool):
                        raise ValueError("action must be an int action ID or policy string, not bool.")
                    if isinstance(action, int):
                        if action < 0 or action >= self.server.engine.action_dim:
                            raise ValueError(
                                f"action ID {action} out of range [0, {self.server.engine.action_dim - 1}]."
                            )
                    elif isinstance(action, str):
                        if action not in ("agent_greedy", "agent_stoch", "explorer"):
                            raise ValueError(
                                f"Invalid policy action {action!r}; expected 'agent_greedy', 'agent_stoch', or 'explorer'."
                            )
                        if action == "explorer" and self.server.engine.explorer_actor_critic is None:
                            raise ValueError("Checkpoint has no decoupled explorer actor.")
                    else:
                        raise ValueError(f"Invalid action type: {type(action).__name__}.")
                    if self.server.engine.done:
                        raise RuntimeError("Episode is already done; call reset() before stepping again.")

                    self.server.policy = next_policy
                    self.server.horizon = next_horizon
                    self.server.erase_goal = next_erase_goal
                    self.server.mask_target = next_mask
                    snap = self.server.engine.step(
                        action,
                        policy=self.server.policy,
                        erase_goal=self.server.erase_goal,
                        mask_target=self.server.mask_target,
                        horizon=self.server.horizon,
                    )

                elif path == "/api/counterfactual":
                    if "mask_target" not in body and ("erase_goal" not in body or not isinstance(body["erase_goal"], bool)):
                        raise ValueError("Field 'erase_goal' is required and must be a boolean.")
                    next_erase_goal = body.get("erase_goal", next_mask != "none")
                    self.server.policy = next_policy
                    self.server.horizon = next_horizon
                    self.server.erase_goal = next_erase_goal
                    self.server.mask_target = next_mask
                    snap = self.server.engine.snapshot(
                        erase_goal=self.server.erase_goal,
                        mask_target=self.server.mask_target,
                        policy=self.server.policy,
                        horizon=self.server.horizon,
                    )

            except (ValueError, RuntimeError) as exc:
                err_msg = str(exc)

        if err_msg is not None:
            self._send_error_json(HTTPStatus.BAD_REQUEST, err_msg)
            return
        assert snap is not None
        self._send_json(HTTPStatus.OK, snap)

    def do_PUT(self) -> None:  # noqa: N802
        self._send_error_json(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.")

    def do_DELETE(self) -> None:  # noqa: N802
        self._send_error_json(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.")


def create_inspector_server(
    engine: DreamInspectorEngine,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    quiet: bool = False,
) -> InspectorHTTPServer:
    """Create a local Dream Inspector HTTP server bound to host:port (default 127.0.0.1:8765)."""
    if not isinstance(port, int) or isinstance(port, bool) or port < 0 or port > 65535:
        raise ValueError(f"port must be an integer in [0, 65535], got {port!r}.")
    return InspectorHTTPServer((host, port), engine, quiet=quiet)


def run_inspector_server(
    engine: DreamInspectorEngine,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    quiet: bool = False,
) -> None:
    server = create_inspector_server(engine, host=host, port=port, quiet=quiet)
    bound_host, bound_port = server.server_address[:2]
    print(f"MiniDreamer Dream Inspector running at http://{bound_host}:{bound_port}/")
    print(f"Checkpoint: {engine.checkpoint_path}")
    print(f"Architecture: {engine.metadata()['architecture_summary']}")
    print("Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Dream Inspector.")
    finally:
        server.server_close()
