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


def _make_gaussian_mse_checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(1)
    config: dict[str, Any] = {
        "project": {"name": "test-gaussian-mse", "seed": 1},
        "env": {
            "id": "MiniGrid-FourRooms-v0",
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


