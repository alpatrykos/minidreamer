from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_UI_TEMPLATE_PATH = Path(__file__).with_name("ui.html")
_MODE_PLACEHOLDER = "__MINIDREAMER_MODE__"
_DATA_PLACEHOLDER = "__MINIDREAMER_EMBEDDED_DATA__"


def render_inspector_html(
    *,
    mode: str = "live",
    embedded_data: dict[str, Any] | None = None,
) -> str:
    """Render the self-contained Dream Inspector HTML page for live or standalone replay mode."""
    if mode not in ("live", "replay"):
        raise ValueError(f"Unsupported UI mode {mode!r}; expected 'live' or 'replay'.")
    template = _UI_TEMPLATE_PATH.read_text(encoding="utf-8")
    if mode == "replay":
        if embedded_data is None:
            raise ValueError("embedded_data is required when mode='replay'.")
        # Escape '<', '>', and '&' so embedded JSON can never trigger HTML5 script/comment breakouts.
        serialized = (
            json.dumps(embedded_data, separators=(",", ":"), allow_nan=False)
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
        )
    else:
        serialized = "null"
    return template.replace(_MODE_PLACEHOLDER, mode).replace(_DATA_PLACEHOLDER, serialized)
