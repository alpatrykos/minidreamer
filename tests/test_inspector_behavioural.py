import json
import threading
from collections import defaultdict

import numpy as np
import pytest
import torch

from test_dream_inspector import _make_gaussian_mse_checkpoint, _http_request
from minidreamer.inspector.engine import DreamInspectorEngine
from minidreamer.inspector.behavioural import (
    CachedPosterior, placebo_mask, rollout, teleport_key, positions, rerender, evaluate,
)
from minidreamer.inspector.exporter import record_episode_for_export
from minidreamer.inspector.server import create_inspector_server


@pytest.fixture
def engine(tmp_path):
    torch.set_num_threads(1)
    e = DreamInspectorEngine(_make_gaussian_mse_checkpoint(tmp_path), env_id="MiniGrid-DoorKey-6x6-v0", horizon=1)
    yield e
    e.close()


def test_placebo_exact_deterministic_and_nonmutating(engine):
    obs = rerender(engine.env)
    before = obs.copy()
    a, n = placebo_mask(obs, 30, engine.env)
    b, _ = placebo_mask(obs, 30, engine.env)
    assert n == np.any(a != obs, axis=-1).sum() == 30
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(obs, before)
    np.testing.assert_array_equal(a[np.ptp(obs, axis=-1) >= .02], obs[np.ptp(obs, axis=-1) >= .02])
    with pytest.raises(ValueError):
        placebo_mask(obs, 100000, engine.env)


def test_cached_posterior_matches_project_path(engine):
    wm = engine.world_model
    obs = engine.current_obs
    with torch.inference_mode():
        prior = wm.initial_state(1)
        cached = CachedPosterior(wm)
        for action in (None, 0, 2):
            a = cached(prior, action, obs)
            b = wm.posterior_step(prior, action, obs, sample=False)
            torch.testing.assert_close(a.features(), b.features(), rtol=0, atol=0)
            prior = a


def test_cpu_process_rollout_parity(engine):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from minidreamer.inspector.behavioural import _worker_rollouts
    job = (str(engine.checkpoint_path), engine.env_id, [100, 101], "memory_hold", 3, 0)
    expected = _worker_rollouts(job)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(_worker_rollouts, job).result(timeout=60) == expected


@pytest.mark.parametrize("mode", ["normal", "persistent_yellow_pre_pickup", "persistent_yellow_post_pickup",
    "persistent_green_whole_episode", "persistent_placebo_whole_episode", "memory_hold", "teleport", "keyless"])
def test_rollouts_repeat_and_do_not_mutate_live_engine(engine, mode):
    before = engine.current_obs.copy()
    a = rollout(engine, 100, mode, 3, frames=True, placebo_pixels=10, sighting_steps=1)
    assert a == rollout(engine, 100, mode, 3, frames=True, placebo_pixels=10, sighting_steps=1)
    assert len(a["frames"]) == a["steps"]+1
    np.testing.assert_array_equal(engine.current_obs, before)
    assert engine.step_idx == 0
    if mode == "keyless":
        assert not a["key_picked"]


def test_teleport_valid_cell_and_key_identity(engine):
    env = engine.env
    env.reset(seed=100)
    old = positions(env, "key")[0]
    key = env.unwrapped.grid.get(*old)
    old2, new = teleport_key(env)
    assert old2 == old and sum(abs(a-b) for a,b in zip(old,new)) >= 2
    assert new[0] < positions(env, "door")[0][0]
    assert env.unwrapped.grid.get(*old) is None
    assert env.unwrapped.grid.get(*new) is key
    assert positions(env, "key") == [new]


def test_memory_and_teleport_activation(engine):
    for seed in range(20):
        engine.env.reset(seed=seed)
        if (engine.env.unwrapped.gen_obs()["image"][...,0] == 5).any():
            break
    for mode in ("memory_hold", "teleport"):
        r = rollout(engine, seed, mode, 1, sighting_steps=1)
        assert r["activated"]
    r = rollout(engine, seed, "memory_hold", 1, sighting_steps=100)
    assert not r["activated"]
    normal = rollout(engine, seed, "normal", 3, frames=True)
    for mode in ("memory_hold", "teleport"):
        delayed = rollout(engine, seed, mode, 3, frames=True, sighting_steps=2)
        assert delayed["frames"][:2] == normal["frames"][:2]


def test_single_step_probe_and_keyless_summary(engine):
    probes = defaultdict(list)
    rollout(engine, 0, max_steps=2, probes=probes)
    assert "yellow_pre_pickup_all" in probes
    assert "placebo_yellow_pre_pickup_all" in probes
    r = rollout(engine, 0, "keyless", 60)
    assert len(r["values"]) == 61
    assert all(np.isfinite(r["values"][i]) for i in (0,10,20,40,60))
    with pytest.raises(ValueError):
        evaluate(engine, [])


def test_persistent_export_and_endpoint(engine):
    ep = record_episode_for_export(engine, seed=100, max_steps=1, horizon=1,
        persistent_targets=("yellow", "green"), persistent_max_steps=2)
    assert set(ep["persistent_rollouts"]) == {"yellow", "green"}
    assert all(len(r["frames"]) == 3 for r in ep["persistent_rollouts"].values())
    server = create_inspector_server(engine, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/api/persistent_rollout"
    try:
        for body, status in [({"mask_target":"yellow", "max_steps":2},200),
            ({"mask_target":"bad"},400), ({"max_steps":False},400), ({"seed":-1},400)]:
            code, _, raw = _http_request(url, method="POST", body=json.dumps(body).encode())
            assert code == status
            if code == 200:
                assert json.loads(raw)["mask_target"] == "yellow"
        assert _http_request(url, method="POST", body=b'{}', headers={"Origin":"https://evil.example"})[0] == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_persistent_ui_controls_and_scrubbing():
    import re
    import subprocess
    from test_dream_inspector import _committed_replay
    _, html, bundle = _committed_replay()
    script = re.findall(r"<script>(.*?)</script>", html, re.S)[0]
    script = script.replace("// ---------- EVENT WIRING ----------", """
      globalThis.probe = {state, loadHeldRollout, renderHeldFrame}; return;
    """)
    harness = """
const vm = require('vm'), fs = require('fs');
const input = JSON.parse(fs.readFileSync(0,'utf8')), elements = new Map();
const element = id => {
  if (!elements.has(id)) elements.set(id, {style:{}, value:'0', checked:false,
    textContent:id==='minidreamer-replay-data'?JSON.stringify(input.bundle):'',
    removeAttribute(){}, addEventListener(){}});
  return elements.get(id);
};
const context={URLSearchParams, console, window:{location:{search:'',hash:''}},
  document:{getElementById:element}};
vm.createContext(context); vm.runInContext(input.script, context);
const p=context.probe; p.state.epIndex=3; p.state.maskTarget='yellow';
element('hold-mask').checked=true; p.loadHeldRollout();
if (!element('hold-outcome').textContent.includes('SOLVED in 22 steps')) throw Error('baseline');
if (!element('hold-outcome').textContent.includes('capped at 80')) throw Error('cap');
element('hold-scrub').value='80'; p.renderHeldFrame();
if (!element('hold-detail').textContent.startsWith('Step 80')) throw Error('scrub');
p.state.maskTarget='red'; p.loadHeldRollout();
if (!element('hold-outcome').textContent.includes('No persistent')) throw Error('missing target');
element('hold-mask').checked=false; p.loadHeldRollout();
if(element('hold-panel').style.display!=='none') throw Error('toggle');
"""
    subprocess.run(["node", "-e", harness], input=json.dumps(dict(script=script, bundle=bundle)),
                   text=True, capture_output=True, check=True)
