"""Cross-check published evidence without downloading weights or replaying the sealed split."""

import importlib.util
import json
from pathlib import Path
import re
import shutil
from statistics import mean, stdev
import subprocess
import sys
import tomllib

import pytest

from minidreamer.inspector.exporter import build_outcome_grid
from test_dream_inspector import _committed_replay

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {"fourrooms": [0, 1, 2], "doorkey_8x8": [3, 4, 5], "doorkey_6x6": [1]}
SUMMARY = ROOT / "results/sealed_eval_summary.json"


def test_reference_bars_and_provenance_match_episode_level_evidence():
    bars = tomllib.loads((ROOT / "results/bars.toml").read_text())
    evidence = json.loads(SUMMARY.read_text())
    assert bars["meta"]["validation_seed_range"] == evidence["protocol"]["splits"]["validation"] == [100, 299]
    assert bars["meta"]["sealed_seed_range"] == evidence["protocol"]["splits"]["sealed"] == [1000, 1199]
    assert bars["meta"]["prices_as_of"] == evidence["prices_as_of"] == "2026-12-08"
    assert bars["meta"]["hf_repo"] == evidence["hf_repo"] == "PatrykT/minidreamer"
    assert re.fullmatch(r"[a-f\d]{40}", bars["meta"]["hf_revision"]) and bars["meta"]["hf_revision"] == evidence["hf_revision"]
    assert evidence["gpu_cost_usd"] == bars["meta"]["gpu_replay_cost_usd"] == 0
    assert evidence["protocol"]["device"] == "cpu" and evidence["protocol"]["torch_seed"] == 0
    assert evidence["environments"].keys() == SEEDS.keys() == bars.keys() - {"meta"}
    recorded = json.loads((ROOT / "results/heldout_summary.json").read_text())["heldout_n200"]["win_rates_pct"]
    notebook = (ROOT / "results.md").read_text()
    amended_rows = re.findall(r"^\| ([345]) \| (greedy|stoch) \| (\d+) \|", notebook, re.M)
    amended = {(int(seed), mode): int(wins) for seed, mode, wins in amended_rows}
    supplementary = re.search(r"^\| 6×6 seed1, supplementary \|[^|]*\|[^|]*\| (\d+)/200 .*?\| (\d+)/200 ",
                              notebook, re.M)
    assert supplementary is not None
    for key, seeds in SEEDS.items():
        spec, env = bars[key], evidence["environments"][key]
        assert spec["training_seeds"] == [r["training_seed"] for r in env["checkpoints"]] == seeds
        assert spec["env_id"] == env["env_id"]
        floor = spec["random_floor"]
        assert floor["win_rate_pct"] == floor["wins"] / 2 and floor["episodes"] == 200
        assert spec["reference_baselines"] and spec["training"]["pack_cost"] > 0
        assert spec["layouts"] < spec["start_states"]
        for ckpt, row in zip(spec["checkpoints"], env["checkpoints"], strict=True):
            assert all(row[field] == value for field, value in ckpt.items())
            assert re.fullmatch(r"[a-f\d]{64}", row["sha256"])
            assert not Path(row["hf_path"]).is_absolute() and row["hf_path"].startswith("artifacts/dreamer/")
            assert f"/seed_{row['training_seed']}/checkpoints/" in row["hf_path"]
            assert row["env_steps"] >= 100_000
            for split in ("sealed", "validation"):
                for mode in ("greedy", "stoch"):
                    result = row[split][mode]
                    assert result["episodes"] == 200 and result["wins"] / 200 == result["win_rate"]
                    if split == "validation":
                        outcomes = result["outcomes"]
                        assert re.fullmatch("[WSU]{200}", outcomes)
                        assert outcomes.count("W") == result["wins"]
        for mode in ("greedy", "stoch"):
            if key == "fourrooms":
                historical_rates = recorded["best_"+mode]["exp5b2"]
            elif key == "doorkey_8x8":
                historical_rates = [amended[seed, mode] / 2 for seed in seeds]
            else:
                historical_rates = [int(supplementary.group(1 if mode == "greedy" else 2)) / 2]
            assert spec["recorded_validation"][mode+"_pct"] == historical_rates == spec["validation"][mode+"_pct"]
            for split in ("validation", "sealed"):
                rates = [row[split][mode]["wins"]/2 for row in env["checkpoints"]]
                metric = env["summary"][split][mode]
                assert rates == spec[split][mode+"_pct"]
                assert spec[split]["n"] == metric["n"] == len(rates)
                assert spec[split][mode+"_mean_pct"] == pytest.approx(mean(rates))
                assert metric["mean"] * 100 == pytest.approx(mean(rates))
                if len(seeds) > 1:
                    assert spec[split][mode+"_sample_sd_pp"] == pytest.approx(stdev(rates))
                    assert metric["sample_sd"] * 100 == pytest.approx(stdev(rates))
                else:
                    assert metric["sample_sd"] is None and mode+"_sample_sd_pp" not in spec[split]
    assert (bars["doorkey_8x8"]["start_states"], bars["doorkey_8x8"]["layouts"]) == (20_400, 300)
    assert (bars["doorkey_6x6"]["start_states"], bars["doorkey_6x6"]["layouts"]) == (816, 36)
    assert (bars["fourrooms"]["start_states"], bars["fourrooms"]["layouts"]) == (8**4*260*259*4, 8**4*260)


def test_published_replay_tables_and_readme_headlines_match_cpu_results():
    envs = json.loads(SUMMARY.read_text())["environments"]
    doc = (ROOT / "docs/replays.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for key, label in (("fourrooms", "FourRooms Exp 5B-2"), ("doorkey_8x8", "DoorKey-8×8"),
                       ("doorkey_6x6", "DoorKey-6×6")):
        env = envs[key]
        for c in env["checkpoints"]:
            validation, sealed = (" / ".join(str(c[split][m]["wins"]) for m in ("greedy", "stoch"))
                                  for split in ("validation", "sealed"))
            assert (f"| {label} · {c['training_seed']} | {validation} | {validation} "
                    f"| Exact win-count match | {sealed} |") in doc
        if len(env["checkpoints"]) > 1:
            cells = []
            for split in ("validation", "sealed"):
                for mode in ("greedy", "stoch"):
                    rates = [100*c[split][mode]["win_rate"] for c in env["checkpoints"]]
                    cells.append(f"{mean(rates):.2f} ± {stdev(rates):.2f}")
            assert "| " + label + " | " + " | ".join(cells) + " |" in doc
    four = envs["fourrooms"]["summary"]
    headline_pages = (readme, doc, (ROOT / "results.md").read_text(), (ROOT / "docs/world_model_field_guide.md").read_text())
    for mode in ("greedy", "stoch"):
        val, sealed = (100*four[split][mode]["mean"] for split in ("validation", "sealed"))
        comparison = f"{val:.1f}% → {sealed:.1f}% (−{val-sealed:.1f} pp)"
        for page in headline_pages:
            assert comparison in page
    door = envs["doorkey_8x8"]["summary"]
    assert " / ".join(f"{100*door['sealed'][mode]['mean']:.1f}%" for mode in ("greedy", "stoch")) in readme
    assert " / ".join(f"{100*door['validation'][m]['mean']:.1f}% ± "
                      f"{100*door['validation'][m]['sample_sd']:.1f} pp {name}"
                      for m, name in (("greedy", "greedy"), ("stoch", "stochastic"))) in readme


@pytest.fixture
def replay_script():
    module_spec = importlib.util.spec_from_file_location("sealed_replay", ROOT / "scripts/eval_sealed_split.py")
    script = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(script)
    return script


def test_sealed_script_fails_before_evaluation_on_wrong_weights(tmp_path, monkeypatch, replay_script):
    bars = tomllib.loads((ROOT / "results/bars.toml").read_text())
    first = tmp_path / bars["fourrooms"]["checkpoints"][0]["hf_path"]
    first.parent.mkdir(parents=True)
    first.write_bytes(b"substitute weights")
    dst = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["replay", "--checkpoint-root", str(tmp_path), "--output", str(dst)])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay_script.main()
    assert not dst.exists()


def test_pack_script_evaluates_both_modes_once_per_split(monkeypatch, replay_script):
    calls = []

    def fake(path, *, seed_start, episodes, device, include_outcomes):
        calls.append((seed_start, episodes, device, include_outcomes))
        return {"metadata": {"env_steps": 100020}, "protocol": {"env_id": "env", "max_steps": 640},
                "metrics": {"greedy": {"win_rate": .25}, "stoch": {"win_rate": .75}}}

    monkeypatch.setattr(replay_script, "evaluate_dreamer_checkpoint", fake)
    row = replay_script.evaluate(("env", {"hf_path": "weights", "training_seed": 3}, "weights"))
    assert calls == [(100, 200, "cpu", True), (1000, 200, "cpu", False)]
    assert row["sealed"] == row["validation"]
    assert row["env_steps"] == 100020 and row["max_steps"] == 640
    assert replay_script.summarize([row], "validation", "greedy") == {"n": 1, "mean": .25, "sample_sd": None}


def test_committed_grid_matches_validation_outcomes_and_exact_checkpoint_replays():
    _, html, bundle = _committed_replay()
    grid = bundle["outcome_grid"]
    summary = json.loads(SUMMARY.read_text())
    assert [len(g["rows"]) for g in grid["groups"]] == [3, 3, 1, 1]
    assert "pilot" in grid["groups"][-1]["title"].lower()
    assert grid["seed_start"] == 100
    assert "All-Episodes Distribution Grid" in html and len(html.encode()) < 3_500_000
    identities = {(g["env_id"], row["training_seed"]): row["outcomes"]
                  for g in grid["groups"] for row in g["rows"]}
    expected_grid = {(env["env_id"], c["training_seed"]): c["validation"]["greedy"]["outcomes"]
                     for env in summary["environments"].values() for c in env["checkpoints"]}
    bars = tomllib.loads((ROOT / "results/bars.toml").read_text())
    pilot = bars["doorkey_8x8"]["pilot"]
    env_id = bars["doorkey_8x8"]["env_id"]
    source = json.loads((ROOT / pilot["evidence"]).read_text())
    reference = source["checkpoints"][env_id]
    assert pilot["sha256"] == reference["sha256"]
    assert pilot["hf_path"] == "artifacts/dreamer/doorkey_8x8_pilot/seed_0/checkpoints/dreamer_latest.pt"
    assert source["metadata"]["seed_start"] == grid["seed_start"]
    native = reference["normal_native"]
    assert native["wins"] == native["n"] == source["metadata"]["episodes"]
    expected_grid[env_id, pilot["training_seed"]] = "W" * native["wins"]
    assert identities == expected_grid
    for ep in bundle["episodes"]:
        meta = ep.get("metadata", bundle["metadata"])
        expected = "W" if ep["success"] else "S" if ep["ever_goal_visible"] else "U"
        assert identities[(meta["env_id"], meta["training_seed"])][ep["seed"]-100] == expected
    assert grid["groups"][0]["both_policy_misses"] == {"unseen": 293, "total": 336}
    with pytest.raises(ValueError, match="Invalid validation outcomes"):
        build_outcome_grid(summary, "W"*199)


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for browser gzip interoperability")
def test_node_decodes_committed_bundle_and_routes_each_ring_to_the_matching_checkpoint():
    # Execute the shipped gzip decoder and grid/event wiring. Stub only the
    # expensive visual frame/canvas rendering and scroll/focus effects.
    js = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert/strict');
const html = fs.readFileSync(process.argv[1], 'utf8');
const embedded = html.match(/id="minidreamer-replay-data" type="application\/json">(.*?)<\/script>/s)[1];
assert.equal(Buffer.from(JSON.parse(embedded).payload,'base64')[9], 255);
const source = html.match(/<script>(.*?)<\/script>/s)[1].replace('// ---------- EVENT WIRING ----------',
  'renderAll = () => {}; updateReplayControls = () => {};')
  .replace('})();', 'globalThis.view = state;})();');
const buttons = [], spans = [], ids = {};
function element(tag) {
  const e = {style:{}, events:{}, focus(){}, scrollIntoView(){}, appendChild(){},
             addEventListener(name, fn){this.events[name]=fn;}};
  if(tag==='button') buttons.push(e);
  if(tag==='span') spans.push(e);
  return e;
}
const el = id => ids[id] ||= element();
el('minidreamer-replay-data').textContent = embedded;
const ctx = {atob, Blob, Response, DecompressionStream, URLSearchParams, console,
             document:{createElement:element, getElementById:el},
             window:{location:{search:'?ep=108&step=29&erase=1',hash:''},addEventListener(){}}};
(async () => {
  await vm.runInNewContext(source,ctx);
  assert.equal(ctx.view.stepIndex,29); assert.equal(ctx.view.eraseGoal,true);
  assert.equal(el('outcome-panel').hidden,false);
  assert.equal(buttons.length,6);
  assert.equal(spans.filter(e=>e.className?.startsWith('outcome-cell')).length,1594);
  const hits=[];
  for(const b of buttons){
    b.events.click();
    assert.equal(ctx.view.stepIndex,0);
    assert.equal(String(ctx.view.epIndex),el('ep-select').value);
    const meta=ctx.view.metadata;
    assert.ok(b.title.includes('train '+meta.training_seed+' · episode '+ctx.view.snapshot.seed+' ·'));
    hits.push(ctx.view.epIndex);
  }
  assert.deepEqual(hits.sort(), [0,1,2,3,4,5]);
})().catch(err=>{console.error(err); process.exitCode=1;});
"""
    subprocess.run(["node", "-e", js, str(ROOT / "docs/index.html")], check=True)
