from __future__ import annotations

import base64
import json
import math
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from minidreamer.inspector.engine import DreamInspectorEngine, encode_rgb_png_base64
from minidreamer.inspector.exporter import export_standalone_html
from minidreamer.inspector.server import DEFAULT_HOST, MAX_BODY_BYTES, create_inspector_server
from minidreamer.models.actor_critic import DreamerActorCritic
from minidreamer.models.exploration import LatentDisagreementEnsemble
from minidreamer.models.world_model import WorldModel
from minidreamer.serialization import save_dreamer_checkpoint

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_discrete_twohot_checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    config: dict[str, Any] = {
        "project": {"name": "test-discrete-twohot", "seed": 0},
        "env": {
            "id": "MiniGrid-Empty-8x8-v0",
            "resize": [64, 64],
            "normalize_obs": True,
            "rgb_partial_obs": True,
            "image_only": True,
            "action_space": "full",
        },
        "model": {
            "embedding_dim": 64,
            "deter_dim": 64,
            "stoch_type": "categorical",
            "stoch_categories": 32,
            "stoch_classes": 32,
            "unimix_ratio": 0.01,
            "hidden_dim": 64,
            "use_decoder": True,
            "mlp_norm": "rmsnorm",
            "mlp_activation": "silu",
        },
        "actor_critic": {
            "hidden_dim": 64,
            "num_layers": 2,
            "unimix": 0.01,
            "discount": 0.99,
            "lambda_": 0.95,
            "horizon": 15,
            "mlp_norm": "rmsnorm",
            "mlp_activation": "silu",
            "critic_type": "twohot",
            "critic_num_bins": 255,
            "critic_symlog_low": -20.0,
            "critic_symlog_high": 20.0,
        },
        "exploration": {
            "enabled": True,
            "decoupled_actor": True,
            "ensemble_size": 2,
            "hidden_dim": 64,
            "num_layers": 1,
            "mlp_norm": "rmsnorm",
            "mlp_activation": "silu",
        },
    }
    action_dim = 7
    wm = WorldModel.from_config(config, action_dim=action_dim)
    task_ac = DreamerActorCritic.from_config(config, action_dim=action_dim)
    # Perturb zero-initialized two-hot output head slightly so probabilities are non-trivial.
    with torch.no_grad():
        task_ac.critic.net[-1].weight.normal_(0.0, 0.05)
        task_ac.critic.net[-1].bias.normal_(0.0, 0.05)
    exp_ac = DreamerActorCritic.from_config(config, action_dim=action_dim)
    ensemble = LatentDisagreementEnsemble.from_config(config, action_dim=action_dim)

    ckpt_path = tmp_path / "discrete_twohot_best.pt"
    save_dreamer_checkpoint(
        ckpt_path,
        wm,
        task_ac,
        config,
        metadata={"env_steps": 100000, "wm_updates": 20000, "ac_updates": 19500},
        explorer=ensemble,
        explorer_actor_critic=exp_ac,
    )
    return ckpt_path


def _make_gaussian_mse_checkpoint(tmp_path: Path, env_id: str = "MiniGrid-FourRooms-v0") -> Path:
    torch.manual_seed(1)
    config: dict[str, Any] = {
        "project": {"name": "test-gaussian-mse", "seed": 1},
        "env": {
            "id": env_id,
            "resize": [64, 64],
            "normalize_obs": True,
            "rgb_partial_obs": True,
            "image_only": True,
            "action_space": "full",
        },
        "model": {
            "embedding_dim": 64,
            "deter_dim": 64,
            "stoch_type": "gaussian",
            "stoch_dim": 32,
            "hidden_dim": 64,
            "use_decoder": True,
            "mlp_norm": "none",
            "mlp_activation": "elu",
        },
        "actor_critic": {
            "hidden_dim": 64,
            "num_layers": 2,
            "unimix": 0.01,
            "discount": 0.99,
            "lambda_": 0.95,
            "horizon": 15,
            "critic_type": "mse",
        },
        "exploration": {"enabled": False, "decoupled_actor": False},
    }
    action_dim = 7
    wm = WorldModel.from_config(config, action_dim=action_dim)
    task_ac = DreamerActorCritic.from_config(config, action_dim=action_dim)
    ckpt_path = tmp_path / "gaussian_mse_best.pt"
    save_dreamer_checkpoint(
        ckpt_path,
        wm,
        task_ac,
        config,
        metadata={"env_steps": 50000, "wm_updates": 10000, "ac_updates": 9500},
    )
    return ckpt_path


def _assert_valid_png_b64(b64_str: str | None) -> None:
    assert isinstance(b64_str, str) and len(b64_str) > 32
    raw = base64.b64decode(b64_str)
    assert raw.startswith(PNG_MAGIC)


def _http_request(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def test_engine_discrete_twohot_and_15_step_dream(tmp_path: Path) -> None:
    ckpt = _make_discrete_twohot_checkpoint(tmp_path)
    engine = DreamInspectorEngine(ckpt, device="cpu", seed=100, horizon=15)
    try:
        snap = engine.snapshot(erase_goal=False, policy="greedy", horizon=15)
        assert snap["seed"] == 100
        assert snap["step"] == 0
        assert snap["horizon"] == 15
        _assert_valid_png_b64(snap["top_down_png"])

        normal = snap["normal"]
        _assert_valid_png_b64(normal["obs_png"])
        _assert_valid_png_b64(normal["recon_png"])
        assert math.isfinite(normal["v_task"])
        assert normal["v_explorer"] is not None and math.isfinite(normal["v_explorer"])

        # Two-hot 255-bin critic distribution
        dist = normal["critic_dist"]
        assert dist["type"] == "twohot"
        assert dist["num_bins"] == 255
        assert len(dist["probs"]) == 255
        assert len(dist["bins_symlog"]) == 255
        assert len(dist["bins_real"]) == 255
        assert abs(sum(dist["probs"]) - 1.0) < 1e-2

        # Action probabilities for both task and decoupled explorer
        assert len(normal["task_action_probs"]) == 7
        assert abs(sum(normal["task_action_probs"]) - 1.0) < 1e-3
        assert normal["explorer_action_probs"] is not None
        assert len(normal["explorer_action_probs"]) == 7

        # 32x32 categorical latent state
        latent = normal["latent"]
        assert latent["type"] == "categorical"
        assert latent["categories"] == 32
        assert latent["classes"] == 32
        assert len(latent["probs"]) == 32
        assert len(latent["probs"][0]) == 32
        assert len(latent["argmax"]) == 32
        assert math.isfinite(latent["entropy"]) and latent["entropy"] > 0.0

        # 15-step open-loop dream
        dream = normal["dream"]
        assert dream["horizon"] == 15
        assert len(dream["steps"]) == 15
        for idx, dstep in enumerate(dream["steps"], start=1):
            assert dstep["h"] == idx
            assert 0 <= dstep["action"] < 7
            assert math.isfinite(dstep["reward"])
            assert 0.0 <= dstep["done_prob"] <= 1.0
            assert math.isfinite(dstep["v_task"])
            _assert_valid_png_b64(dstep["frame_png"])

        # Step forward with manual action, agent_greedy, and explorer
        snap1 = engine.step(0, policy="greedy")
        assert snap1 is not None and snap1["step"] == 1 and snap1["last_action"] == 0
        snap2 = engine.step("agent_greedy", policy="greedy")
        assert snap2 is not None and snap2["step"] == 2
        snap3 = engine.step("explorer", policy="explorer")
        assert snap3 is not None and snap3["step"] == 3
    finally:
        engine.close()


def test_engine_gaussian_mse_single_actor(tmp_path: Path) -> None:
    ckpt = _make_gaussian_mse_checkpoint(tmp_path)
    engine = DreamInspectorEngine(ckpt, device="cpu", seed=101, horizon=15)
    try:
        meta = engine.metadata()
        assert meta["stoch_type"] == "gaussian"
        assert meta["critic_type"] == "mse"
        assert meta["has_explorer_actor"] is False

        snap = engine.snapshot(erase_goal=False, policy="greedy", horizon=15)
        normal = snap["normal"]
        assert normal["v_explorer"] is None
        assert normal["explorer_action_probs"] is None
        assert normal["critic_dist"]["type"] == "mse"
        assert math.isfinite(normal["critic_dist"]["value"])

        latent = normal["latent"]
        assert latent["type"] == "gaussian"
        assert latent["dim"] == 32
        assert len(latent["mean"]) == 32
        assert len(latent["std"]) == 32
        assert all(s > 0.0 for s in latent["std"])

        with pytest.raises(ValueError, match="explorer"):
            engine.snapshot(policy="explorer")

        snap_next = engine.step("agent_stoch", policy="stoch")
        assert snap_next is not None and snap_next["step"] == 1
    finally:
        engine.close()


def test_green_goal_counterfactual_does_not_mutate_env_state(tmp_path: Path) -> None:
    ckpt = _make_discrete_twohot_checkpoint(tmp_path)
    engine = DreamInspectorEngine(ckpt, device="cpu", seed=100, horizon=5)
    try:
        engine.step(2, return_snapshot=False)
        # Inject a clear synthetic green goal tile into current_obs so counterfactual masking activates deterministically.
        obs_with_green = engine.current_obs.copy()
        obs_with_green[16:32, 16:32, 0] = 0.05
        obs_with_green[16:32, 16:32, 1] = 0.90
        obs_with_green[16:32, 16:32, 2] = 0.05
        engine.current_obs = obs_with_green
        with torch.no_grad():
            engine.state = engine.world_model.posterior_step(
                engine.prev_state, engine.prev_action, engine.current_obs, sample=False
            )

        obs_before = engine.current_obs.copy()
        deter_before = engine.state.deter.clone()
        stoch_before = engine.state.stoch.clone()
        step_before = engine.step_idx
        ret_before = engine.cumulative_return

        snap = engine.snapshot(erase_goal=True, policy="greedy", horizon=5)
        assert snap["goal_visible"] is True
        cf = snap["counterfactual"]
        assert cf is not None
        assert cf["pixels_painted"] >= 16 * 16
        assert cf["branch"]["green_summary"]["green_pixel_count"] == 0
        assert cf["branch"]["green_summary"]["goal_visible"] is False
        assert cf["branch"]["obs_png"] != snap["normal"]["obs_png"]
        assert math.isfinite(cf["delta"]["v_task"])
        assert "peak_dream_reward" in cf["delta"]

        # Verify real engine state is completely untouched by counterfactual evaluation.
        assert np.array_equal(engine.current_obs, obs_before)
        assert torch.equal(engine.state.deter, deter_before)
        assert torch.equal(engine.state.stoch, stoch_before)
        assert engine.step_idx == step_before
        assert engine.cumulative_return == ret_before
    finally:
        engine.close()


def test_http_server_endpoints_and_validation(tmp_path: Path) -> None:
    assert DEFAULT_HOST == "127.0.0.1"
    ckpt = _make_discrete_twohot_checkpoint(tmp_path)
    engine = DreamInspectorEngine(ckpt, device="cpu", seed=100, horizon=5)
    server = create_inspector_server(engine, host=DEFAULT_HOST, port=0, quiet=True)
    host, port = server.server_address[:2]
    assert host == "127.0.0.1"
    base_url = f"http://{host}:{port}"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # GET / returns self-contained HTML without external CDN links
        status, headers, raw_html = _http_request(f"{base_url}/")
        assert status == 200
        html = raw_html.decode("utf-8")
        assert "MiniDreamer" in html
        assert not re.search(r"<(script|link)[^>]+https?://", html, re.IGNORECASE)

        # GET /api/state
        status, _, raw = _http_request(f"{base_url}/api/state?erase_goal=1&policy=greedy")
        assert status == 200
        state_data = json.loads(raw)
        assert state_data["step"] == 0
        assert state_data["erase_goal"] is True
        assert state_data["counterfactual"] is not None

        # POST /api/reset
        reset_body = json.dumps({"seed": 105}).encode("utf-8")
        status, _, raw = _http_request(
            f"{base_url}/api/reset",
            method="POST",
            body=reset_body,
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        reset_data = json.loads(raw)
        assert reset_data["seed"] == 105
        assert reset_data["step"] == 0

        # POST /api/step (agent_greedy & int action)
        status, _, raw = _http_request(
            f"{base_url}/api/step",
            method="POST",
            body=json.dumps({"action": "agent_greedy"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        step_data = json.loads(raw)
        assert step_data["step"] == 1

        # POST /api/counterfactual does not advance real episode step
        status, _, raw = _http_request(
            f"{base_url}/api/counterfactual",
            method="POST",
            body=json.dumps({"erase_goal": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        cf_data = json.loads(raw)
        assert cf_data["step"] == 1
        assert cf_data["erase_goal"] is True
        assert cf_data["counterfactual"] is not None

        # Validation errors: invalid seed, out-of-range action, bad counterfactual type, unknown route, oversized body
        bad_cases = [
            ("/api/reset", {"seed": -5}, 400),
            ("/api/reset", {"seed": True}, 400),
            ("/api/step", {"action": 99}, 400),
            ("/api/step", {"action": -1}, 400),
            ("/api/step", {"action": True}, 400),
            ("/api/step", {"action": "invalid_policy"}, 400),
            ("/api/counterfactual", {"erase_goal": "yes"}, 400),
        ]
        for route, payload, expected_status in bad_cases:
            st, _, err_raw = _http_request(
                f"{base_url}{route}",
                method="POST",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert st == expected_status, f"Expected {expected_status} for {route} {payload}, got {st}"
            assert "error" in json.loads(err_raw)

        # Invalid query parameter
        st, _, err_raw = _http_request(f"{base_url}/api/state?policy=bogus")
        assert st == 400
        assert "error" in json.loads(err_raw)

        # Unknown route & path traversal return 404 JSON
        for bad_path in ("/api/nonexistent", "/../etc/passwd", "/static/foo.js"):
            st, _, err_raw = _http_request(f"{base_url}{bad_path}")
            assert st == 404
            assert "error" in json.loads(err_raw)

        # Oversized POST body rejected cleanly with 413
        oversized = b'{"action": "' + (b"a" * (MAX_BODY_BYTES + 128)) + b'"}'
        st, _, err_raw = _http_request(
            f"{base_url}/api/step",
            method="POST",
            body=oversized,
            headers={"Content-Type": "application/json"},
        )
        assert st == 413
        assert "error" in json.loads(err_raw)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        engine.close()


def test_standalone_html_exporter_self_contained(tmp_path: Path) -> None:
    ckpt = _make_discrete_twohot_checkpoint(tmp_path)
    out_html = tmp_path / "exported_demo.html"
    engine = DreamInspectorEngine(ckpt, device="cpu", seed=100, horizon=5)
    try:
        summary = export_standalone_html(
            engine,
            out_html,
            seeds=[100, 101],
            policy="greedy",
            max_steps=6,
            horizon=5,
            dream_stride=2,
        )
    finally:
        engine.close()

    assert out_html.exists()
    assert summary["size_bytes"] == out_html.stat().st_size
    assert len(summary["episodes"]) == 2

    html = out_html.read_text(encoding="utf-8")
    # Zero external CDN scripts, stylesheets, or fonts
    assert not re.search(r"<(script|link)[^>]+https?://", html, re.IGNORECASE)
    assert "http://" not in html and "https://" not in html

    # Embedded replay JSON parses cleanly and contains expected structure
    match = re.search(
        r'<script id="minidreamer-replay-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None
    bundle = json.loads(match.group(1))
    assert bundle["version"] == 1
    assert bundle["metadata"]["stoch_type"] == "categorical"
    assert bundle["metadata"]["critic_type"] == "twohot"
    assert len(bundle["metadata"]["critic_bins_symlog"]) == 255
    assert len(bundle["episodes"]) == 2

    for ep in bundle["episodes"]:
        assert len(ep["steps"]) >= 2
        step0 = ep["steps"][0]
        _assert_valid_png_b64(step0["normal"]["obs_png"])
        _assert_valid_png_b64(step0["normal"]["recon_png"])
        assert step0["normal"]["dream"] is not None
        assert len(step0["normal"]["dream"]["steps"]) == 5
        # Counterfactual record present on step 0 at minimum
        assert step0["counterfactual"] is not None
        assert ep["counterfactual_step_count"] >= 1


def test_encode_rgb_png_base64_validates_shape() -> None:
    img = np.zeros((16, 16, 3), dtype=np.float32)
    b64 = encode_rgb_png_base64(img)
    _assert_valid_png_b64(b64)
    with pytest.raises(ValueError, match="HxWx3"):
        encode_rgb_png_base64(np.zeros((16, 16), dtype=np.float32))


def test_cli_export_html_gaussian_checkpoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import inspect_dream

    ckpt = _make_gaussian_mse_checkpoint(tmp_path)
    out_html = tmp_path / "cli_gaussian_demo.html"
    rc = inspect_dream.main(
        [
            "--checkpoint",
            str(ckpt),
            "--export-html",
            str(out_html),
            "--seeds",
            "100",
            "--max-steps",
            "4",
            "--horizon",
            "5",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert out_html.exists()
    printed = json.loads(capsys.readouterr().out)
    assert printed["output_path"] == str(out_html)
    assert len(printed["episodes"]) == 1
    html = out_html.read_text(encoding="utf-8")
    assert "Gaussian 32-d RSSM" in html
    assert "http://" not in html and "https://" not in html


def test_render_inspector_html_escapes_script_and_comment_breakouts() -> None:
    from minidreamer.inspector.ui import render_inspector_html

    tricky_payload = {
        "version": 1,
        "metadata": {
            "checkpoint_name": "demo<!--<script>alert(1)</script>&x.pt",
            "honesty_note": "</script><script>evil()</script>",
        },
        "episodes": [],
    }
    html = render_inspector_html(mode="replay", embedded_data=tricky_payload)
    match = re.search(
        r'<script id="minidreamer-replay-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None
    raw_json_block = match.group(1)
    assert "<" not in raw_json_block
    assert ">" not in raw_json_block
    assert "&" not in raw_json_block
    parsed = json.loads(raw_json_block)
    assert parsed["metadata"]["checkpoint_name"] == tricky_payload["metadata"]["checkpoint_name"]
    assert parsed["metadata"]["honesty_note"] == tricky_payload["metadata"]["honesty_note"]


def test_server_post_400_does_not_partially_mutate_state(tmp_path: Path) -> None:
    ckpt = _make_discrete_twohot_checkpoint(tmp_path)
    engine = DreamInspectorEngine(ckpt, device="cpu", seed=100, horizon=5)
    server = create_inspector_server(engine, host=DEFAULT_HOST, port=0, quiet=True)
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert server.policy == "greedy"
        assert server.horizon == 5
        assert server.erase_goal is False

        # Rejected /api/reset must not mutate policy, horizon, or erase_goal.
        st, _, _ = _http_request(
            f"{base_url}/api/reset",
            method="POST",
            body=json.dumps({"policy": "stoch", "horizon": 7, "erase_goal": True, "seed": -1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 400
        assert server.policy == "greedy"
        assert server.horizon == 5
        assert server.erase_goal is False

        # Rejected /api/step must not mutate policy, horizon, or erase_goal.
        st, _, _ = _http_request(
            f"{base_url}/api/step",
            method="POST",
            body=json.dumps({"policy": "stoch", "horizon": 9, "erase_goal": True, "action": 99}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 400
        assert server.policy == "greedy"
        assert server.horizon == 5
        assert server.erase_goal is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        engine.close()


@pytest.mark.parametrize("bad_horizon", [0, -1, 31, 50, True, False])
def test_engine_init_rejects_invalid_horizon(tmp_path: Path, bad_horizon: Any) -> None:
    ckpt = _make_gaussian_mse_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="horizon"):
        DreamInspectorEngine(ckpt, device="cpu", seed=100, horizon=bad_horizon)


def test_cli_parser_rejects_out_of_range_horizon() -> None:
    from minidreamer.inspector.cli import build_arg_parser

    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--checkpoint", "dummy.pt", "--horizon", "50"])


def test_post_origin_guard(tmp_path):
    engine = DreamInspectorEngine(_make_gaussian_mse_checkpoint(tmp_path), horizon=1)
    server = create_inspector_server(engine, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/api/reset"
    try:
        for origin in ("https://evil.example", "null", "http://localhost.evil.example",
                       "http://localhost@evil.example", "https://localhost", "http://[::1]:bad"):
            status, _, body = _http_request(url, method="POST", body=b'{"seed": 108}', headers={"Origin": origin})
            assert status == 403
            assert "error" in json.loads(body)
            assert engine.seed == 100
        for origin in ("http://127.0.0.1", "http://localhost:8765", "http://[::1]", "http://[::1]:8765", None):
            status, _, _ = _http_request(url, method="POST", body=b'{"seed": 108}', headers={"Origin": origin} if origin else {})
            assert status == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        engine.close()


def test_heldout_summary_json_consistency() -> None:
    summary_path = Path(__file__).resolve().parents[1] / "results" / "heldout_summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["provenance"]["huggingface_repo"] == "https://huggingface.co/PatrykT/minidreamer"

    ho = data["heldout_n200"]
    wins = ho["win_rates_pct"]
    # Verify exact Exp 5B-2 best == latest equality and 3-seed means.
    assert wins["latest_greedy"]["exp5b2"] == wins["best_greedy"]["exp5b2"] == [69.0, 71.5, 69.5]
    assert wins["latest_stoch"]["exp5b2"] == wins["best_stoch"]["exp5b2"] == [74.5, 76.0, 71.5]
    assert abs(float(np.mean(wins["latest_greedy"]["exp5b2"])) - 70.0) < 1e-6
    assert abs(float(np.mean(wins["latest_stoch"]["exp5b2"])) - 74.0) < 1e-6

    # Verify per-seed decomposition arithmetic: wins / gvis_episodes == succ_given_gvis_pct.
    for method, rows in ho["decomposition_latest_greedy"].items():
        assert len(rows) == len(ho["training_seeds"][method])
        for row in rows:
            expected_conv = (row["wins"] / row["gvis_episodes"]) * 100.0
            assert abs(row["succ_given_gvis_pct"] - expected_conv) < 1e-3
            expected_win_pct = (row["wins"] / 200.0) * 100.0
            assert abs(wins["latest_greedy"][method][row["seed"]] - expected_win_pct) < 1e-6




def _committed_replay():
    root = Path(__file__).resolve().parents[1]
    html = (root / "docs/index.html").read_text()
    raw = re.search(r'<script id="minidreamer-replay-data" type="application/json">(.*?)</script>', html, re.S)[1]
    bundle = json.loads(raw)
    if bundle.get("encoding") == "gzip-base64":
        import gzip
        bundle = json.loads(gzip.decompress(base64.b64decode(bundle["payload"])))
    return root, html, bundle


@pytest.mark.parametrize("source", ["src/minidreamer/inspector/ui.html", "docs/index.html"])
@pytest.mark.parametrize("search,fragment,expected", [
    ("", "#ep=109&step=3", [3, 3, 1, False]),
    ("?ep=104", "", [5, 0, 1, False]),
    ("?ep=108&step=29&h=8&erase=1", "", [0, 29, 8, True]),
    ("", "#ep=106&step=48&h=999&erase=true", [2, 48, 15, False]),
    ("", "#?ep=100&step=19&h=-8&erase=true", [1, 19, 1, True]),
    ("?ep=1&step=999&h=999", "", [1, 25, 15, False]),
    ("?ep=106&step=-1&h=0", "", [2, 0, 1, False]),
    ("?ep=108&step=1&h=99&erase=1", "", [0, 1, 1, False]),
    ("?ep=bogus&step=NaN&h=Infinity&erase=yes", "", [0, 0, 1, False]),
    ("?ep=999&step=1.5&h=2e2&erase=TRUE", "", [0, 0, 1, False]),
    ("?ep=9007199254740992&step=&h=%3Cscript%3E", "", [0, 0, 1, False]),
    ("?ep=108&step=29", "#ep=106&step=48&h=2&erase=true", [0, 29, 2, True]),
])
def test_deep_link_replay_initialization(source, search, fragment, expected):
    """Execute the actual page initialization with rendering stubbed, without a browser."""
    import shutil
    import subprocess
    from minidreamer.inspector.ui import render_inspector_html

    if not shutil.which("node"):
        pytest.skip("Node is needed to execute inspector JavaScript")
    root, html, bundle = _committed_replay()
    if source.startswith("src/"):
        html = render_inspector_html(mode="replay", embedded_data=bundle)
    script = re.findall(r"<script>(.*?)</script>", html, re.S)[0]
    script = script.replace("// ---------- EVENT WIRING ----------",
                            "renderAll = () => {}; updateReplayControls = () => {};")
    script = script.replace("})();", """globalThis.result = [
      state.epIndex, state.stepIndex, state.dreamH, state.eraseGoal];})();""")
    harness = """
const fs = require('fs'), vm = require('vm');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const elements = new Map();
const element = id => {
  if (!elements.has(id)) elements.set(id, {
    textContent: id === 'minidreamer-replay-data' ? JSON.stringify(input.bundle) : '',
    style: {}, addEventListener() {}, appendChild() {}
  });
  return elements.get(id);
};
const context = { URLSearchParams, console,
  window: {location: {search: input.search, hash: input.fragment}, addEventListener() {}},
  document: {getElementById: element, createElement: () => element(Symbol())}
};
vm.createContext(context);
vm.runInContext(input.script, context);
process.stdout.write(JSON.stringify(context.result));
"""
    result = subprocess.run(["node", "-e", harness], input=json.dumps({
        "script": script, "bundle": bundle, "search": search, "fragment": fragment,
    }), text=True, capture_output=True, check=True)
    assert json.loads(result.stdout) == expected


def test_committed_deep_link_evidence_and_standalone_hygiene(tmp_path):
    import shutil
    import subprocess
    from minidreamer.inspector.ui import render_inspector_html

    _, html, bundle = _committed_replay()
    assert [ep["seed"] for ep in bundle["episodes"]] == [108, 100, 106, 109, 102, 104]
    rendered = render_inspector_html(mode="replay", embedded_data=bundle)
    # Deflate streams can differ across zlib implementations; only the payload
    # bytes may vary. Keep every other byte of the HTML and envelope identical.
    pattern = r'("payload":")(.*?)(")'
    committed_payload = re.search(pattern, html)
    rendered_payload = re.search(pattern, rendered)
    assert committed_payload is not None and rendered_payload is not None
    assert (html[:committed_payload.start(2)] + html[committed_payload.end(2):]).encode() == (
        rendered[:rendered_payload.start(2)] + rendered[rendered_payload.end(2):]).encode()
    import gzip
    assert json.loads(gzip.decompress(base64.b64decode(committed_payload[2]))) == json.loads(
        gzip.decompress(base64.b64decode(rendered_payload[2])))
    assert len(html.encode()) <= 3_000_000
    assert not re.search(r'(?:src|href)\s*=\s*["\']https?://', html, re.I)
    win = bundle["episodes"][0]["steps"][29]
    assert win["step"] == 29 and win["goal_visible"] is True
    assert win["normal"]["v_task"] == pytest.approx(0.93655)
    cf = win["counterfactual"]["branch"]
    assert cf["v_task"] == pytest.approx(0.49643)
    assert win["normal"]["dream"]["peak_reward"] > 0.9
    assert abs(cf["dream"]["peak_reward"]) < 0.001
    miss = bundle["episodes"][2]
    assert not miss["success"] and not any(s["goal_visible"] for s in miss["steps"])
    assert miss["steps"][48]["normal"]["dream"]
    if shutil.which("node"):
        js = tmp_path / "inspector.js"
        js.write_text(re.findall(r"<script>(.*?)</script>", html, re.S)[0])
        subprocess.run(["node", "--check", str(js)], check=True)


@pytest.mark.parametrize("document", ["README.md", "docs/world_model_field_guide.md"])
def test_reader_docs_relative_links_and_anchors(document):
    from urllib.parse import unquote, urlsplit

    root = Path(__file__).resolve().parents[1]
    path = root / document
    content = path.read_text()
    for target in re.findall(r'!?\[[^\]]*\]\(([^\s)]+)\)', content):
        url = urlsplit(target)
        if url.scheme or url.netloc:
            continue
        dest = (path.parent / unquote(url.path)).resolve() if url.path else path
        assert dest.is_file(), (document, target)
        if url.fragment:
            headings = re.findall(r"^#{1,6}\s+(.+)$", dest.read_text(), re.M)
            anchors = {
                re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
                for heading in headings
            }
            anchors.update(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)', dest.read_text()))
            assert unquote(url.fragment) in anchors, (document, target)


@pytest.mark.parametrize("query,reset_seed,erase", [
    ("?ep=108&erase=true&h=999&step=29", 108, True),
    ("?ep=2147483647&erase=1", 2147483647, True),
    ("?ep=2147483648", None, False),
    ("?ep=-1&erase=no", None, False),
    ("?ep=1.5", None, False),
])
def test_live_deep_link_seed_and_erase(query, reset_seed, erase):
    import shutil
    import subprocess
    from minidreamer.inspector.ui import render_inspector_html

    if not shutil.which("node"):
        pytest.skip("Node is needed to execute inspector JavaScript")
    _, _, bundle = _committed_replay()
    snapshot = bundle["episodes"][0]["steps"][29]
    script = re.findall(r"<script>(.*?)</script>", render_inspector_html(), re.S)[0]
    script = script.replace("// ---------- EVENT WIRING ----------", """
      renderAll = () => {};
      apiFetch = async (path, options) => {
        globalThis.request = {path, body: options ? JSON.parse(options.body) : null};
        return {...globalThis.snap, erase_goal: state.eraseGoal};
      };
    """)
    script = script.replace("})();", "globalThis.inspectState = () => state;})();")
    harness = """
const fs = require('fs'), vm = require('vm');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const context = {URLSearchParams, console, snap: input.snapshot,
  window: {location: {search: input.query, hash: ''}, addEventListener() {}},
  document: {
    getElementById: () => ({textContent: 'null', style: {}, addEventListener() {}}),
    querySelectorAll: () => []
  }};
vm.createContext(context);
vm.runInContext(input.script, context);
setImmediate(() => {
  const state = context.inspectState();
  process.stdout.write(JSON.stringify({
    request: context.request, erase: state.eraseGoal, h: state.dreamH
  }));
});
"""
    proc = subprocess.run(["node", "-e", harness], input=json.dumps({
        "snapshot": snapshot, "script": script, "query": query,
    }), text=True, capture_output=True, check=True)
    result = json.loads(proc.stdout)
    if reset_seed is None:
        assert result["request"]["path"].startswith("/api/state?")
    else:
        assert result["request"]["path"] == "/api/reset"
        assert result["request"]["body"]["seed"] == reset_seed
        assert result["request"]["body"]["erase_goal"] == erase
    assert result["erase"] == erase
    assert result["h"] == (15 if "h=999" in query else 1)
@pytest.mark.parametrize("target,pixel", [("green", [0, 1, 0]), ("yellow", [1, 1, 0]),
    ("red", [1, .3, 0]), ("blue", [0, .3, 1]), ("all_chroma", [1, .2, .5])])
def test_colour_masks(target, pixel):
    from minidreamer.inspector.engine import mask_observation
    obs = np.full((64, 64, 3), .2, dtype=np.float32)
    obs[2, 2] = pixel
    obs[62, 32] = [1, 0, 0]
    before = obs.copy()
    masked, count = mask_observation(obs, target)
    assert count > 0 and not np.array_equal(masked[2, 2], obs[2, 2])
    np.testing.assert_array_equal(obs, before)
    if target == "red":
        np.testing.assert_array_equal(masked[62, 32], obs[62, 32])
    if target == "all_chroma":
        np.testing.assert_allclose(masked[..., 0], masked[..., 2])
    unchanged, count = mask_observation(obs, "none")
    np.testing.assert_array_equal(unchanged, obs)
    assert count == 0
    with pytest.raises(ValueError):
        mask_observation(obs, "invalid")


@pytest.mark.parametrize("factory", [_make_discrete_twohot_checkpoint, _make_gaussian_mse_checkpoint])
def test_sampled_branches_and_legacy_mask(tmp_path, factory):
    engine = DreamInspectorEngine(factory(tmp_path), device="cpu", horizon=3)
    try:
        rng = torch.get_rng_state().clone()
        first = engine.snapshot(erase_goal=True)
        second = engine.snapshot(mask_target="green")
        assert first == second
        assert torch.equal(rng, torch.get_rng_state())
        dream = first["normal"]["dream"]
        assert len(dream["sampled_branches"]) == 3
        assert len({b["seed"] for b in dream["sampled_branches"]}) == 3
        assert len(dream["divergence"]) == 3
        for branch in dream["sampled_branches"]:
            assert len(branch["steps"]) == 3
            for step in branch["steps"]:
                _assert_valid_png_b64(step["frame_png"])
        assert any(d["pixel_std"] > 0 for d in dream["divergence"])
        assert all(math.isfinite(d[k]) for d in dream["divergence"]
                   for k in ("pixel_std", "reward_std", "v_task_std"))
        engine.step(0, return_snapshot=False)
        assert engine.snapshot()["normal"]["dream"]["sampled_branches"][0]["seed"] != dream["sampled_branches"][0]["seed"]
    finally:
        engine.close()


def test_mask_http_api(tmp_path):
    engine = DreamInspectorEngine(_make_gaussian_mse_checkpoint(tmp_path), device="cpu", horizon=1)
    server = create_inspector_server(engine, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        status, _, raw = _http_request(base + "/api/state?mask=yellow")
        assert status == 200 and json.loads(raw)["counterfactual"]["mask_target"] == "yellow"
        for target, expected in (("yellow", 200), ("bogus", 400), ([], 400), ("none", 200)):
            status, _, raw = _http_request(base + "/api/counterfactual", method="POST",
                body=json.dumps({"mask_target": target}).encode(), headers={"Content-Type": "application/json"})
            assert status == expected
        assert _http_request(base + "/api/state?mask=bogus")[0] == 400
        status, _, raw = _http_request(base + "/api/state?erase_goal=1")
        assert status == 200 and json.loads(raw)["counterfactual"]["mask_target"] == "green"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        engine.close()
def test_sampled_ui_render_and_mask_deep_link(tmp_path):
    import subprocess
    from minidreamer.inspector.ui import render_inspector_html
    engine = DreamInspectorEngine(_make_gaussian_mse_checkpoint(tmp_path), device="cpu", horizon=2)
    try:
        dream = engine.snapshot()["normal"]["dream"]
    finally:
        engine.close()
    script = re.findall(r"<script>(.*?)</script>", render_inspector_html(), re.S)[0]
    script = script.replace("// ---------- EVENT WIRING ----------", """
      globalThis.draw = renderDreamPanel;
      globalThis.inspectState = state;
      return;
    """)
    harness = """
const vm = require('vm'), fs = require('fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const elements = new Map();
const element = id => {
  if (!elements.has(id)) elements.set(id, {textContent:'null', innerHTML:'', style:{},
    classList:{toggle() {}, add() {}, remove() {}}, removeAttribute() {}, addEventListener() {}, appendChild() {}});
  return elements.get(id);
};
const context = {console, URLSearchParams,
  window:{location:{search:'?mask=yellow', hash:''}},
  document:{getElementById:element, createElement:()=>element(Symbol())}};
vm.createContext(context); vm.runInContext(input.script, context);
if (context.inspectState.maskTarget !== 'yellow') throw Error('mask deep link');
for (let i=-1;i<3;i++) { context.inspectState.dreamMode=i; context.draw(input.dream, null); }
delete input.dream.sampled_branches; delete input.dream.divergence;
context.draw(input.dream, null);
if (!element('branch-strip').textContent.includes('unavailable')) throw Error('legacy fallback');
"""
    subprocess.run(["node", "-e", harness], input=json.dumps({"script": script, "dream": dream}),
                   text=True, capture_output=True, check=True)


def test_doorkey_export_colour_targets(tmp_path):
    from minidreamer.inspector.exporter import record_episode_for_export
    engine = DreamInspectorEngine(_make_gaussian_mse_checkpoint(tmp_path),
        env_id="MiniGrid-DoorKey-6x6-v0", device="cpu", horizon=1)
    try:
        episode = record_episode_for_export(engine, seed=0, max_steps=1, horizon=1)
        targets = [s.get("counterfactuals", {}) for s in episode["steps"]]
        assert any("yellow" in t for t in targets)
        for target in targets:
            for name, cf in target.items():
                assert name in ("green", "yellow") and cf["pixels_painted"] > 0
    finally:
        engine.close()


def test_embedded_gzip_header_is_platform_independent():
    import gzip
    from minidreamer.inspector.ui import render_inspector_html

    bundle = {"text": "x" * 500_001}
    html = render_inspector_html(mode="replay", embedded_data=bundle)
    raw = re.search(
        r'<script id="minidreamer-replay-data" type="application/json">(.*?)</script>',
        html, re.S,
    )[1]
    envelope = json.loads(raw)
    assert envelope["encoding"] == "gzip-base64"
    compressed = base64.b64decode(envelope["payload"])
    assert compressed[9] == 0xff
    assert compressed[4:8] == bytes(4)
    assert gzip.decompress(compressed) == json.dumps(bundle, separators=(",", ":")).encode()
