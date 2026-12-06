"""Offline regression coverage for the legacy launcher hotfixes."""
import io
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import pytest

from minidreamer.remote import runpod
import train_dreamer
import train_world_model


@pytest.fixture
def job_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.yaml").write_text("{}")
    return tmp_path


def job(name="job", seed=0):
    return {"job_name": name, "seed": seed, "config": "train.yaml"}


@pytest.mark.parametrize("name", ["logs", "LOGS", "multi_job_status.json",
    "Remote_Runpod_Job.json", "pack_status.json", ".cloudpack", ".CLOUDPACK"])
def test_reserved_names(job_repo, name):
    with pytest.raises(ValueError):
        runpod.validate_jobs([job(name)], job_repo)


def test_case_colliding_names(job_repo):
    with pytest.raises(ValueError, match="Duplicate"):
        runpod.validate_jobs([job("Seed_0"), job("seed_0")], job_repo)


@pytest.mark.parametrize("seed", [-1, 2**32, 2**32 + 1, True])
def test_invalid_seeds(job_repo, seed):
    with pytest.raises(ValueError):
        runpod.validate_jobs([job(seed=seed)], job_repo)
    with pytest.raises(ValueError):
        runpod.parse_job_seed(str(seed))
    with pytest.raises(ValueError):
        runpod.parse_job_seed(seed)
    with pytest.raises(ValueError):
        train_dreamer.validate_seed(seed)


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_valid_seed_boundaries(job_repo, seed):
    assert runpod.validate_jobs([job(seed=seed)], job_repo)[0]["seed"] == seed
    assert runpod.parse_job_seed(str(seed)) == seed
    assert train_dreamer.validate_seed(seed) == seed


@pytest.mark.parametrize("seed", [-1, 2**32, 2**32 + 1, True, 0, 2**32 - 1])
@pytest.mark.parametrize("source", ["cli", "config"])
def test_dreamer_main_seed_validation(monkeypatch, seed, source):
    monkeypatch.delenv("MINIDREAMER_TORCH_NUM_THREADS", raising=False)
    argv = ["train", "--config", "unused", "--output-dir", "unused"]
    if source == "cli":
        argv += ["--seed", str(seed)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(train_dreamer, "load_config", lambda _: {"project": {"seed": seed if source == "config" else 0}})
    calls = []
    monkeypatch.setattr(train_dreamer, "run_online_dreamer_training", lambda **kw: calls.append(kw))
    if type(seed) is int and 0 <= seed < 2**32:
        train_dreamer.main()
        assert calls[0]["config"]["project"]["seed"] == seed
    else:
        with pytest.raises((ValueError, SystemExit)):
            train_dreamer.main()
        assert not calls


@pytest.mark.parametrize("module,extra", [(runpod, ["--seed", "1"]),
    (runpod, ["--keep"]), (train_dreamer, ["--dev", "cpu"]),
    (train_world_model, ["--dev", "cpu"])])
def test_cli_abbreviations_rejected(module, extra):
    args = ["--config", "unused", "--output-dir", "unused"]
    if module is runpod:
        args += ["--remote-config", "unused"]
    with pytest.raises(SystemExit) as exc:
        module.build_arg_parser().parse_args(args + extra)
    assert exc.value.code == 2


def launcher():
    return runpod.build_multi_job_launcher([job("first"), job("second", 1)], "out",
        train_script="src/train_dreamer.py", threads_per_job=1, python=sys.executable)


def test_heartbeat_binary_bounded_tail(job_repo, monkeypatch, capsys):
    tokens = shlex.split(launcher())
    heartbeat = tokens[tokens.index("-u") + 2]
    payload = b"old line\n" * 2000 + b"\xff\xfe\x80\nfinal\x00 line\n\n"
    (job_repo / "out").mkdir()
    (job_repo / "out/train.log").write_bytes(payload)
    reads = []
    class Log(io.BufferedReader):
        def read(self, size=-1):
            reads.append((self.tell(), size))
            assert size == 4096
            return super().read(size)
    def open_log(path, mode):
        assert mode == "rb"
        return Log(io.FileIO(path, mode))
    def inaccessible(*args):
        raise PermissionError("gone")
    class EndIteration(Exception):
        pass
    def stop(_):
        raise EndIteration
    monkeypatch.setattr(sys, "argv", ["heartbeat", json.dumps([{"job_name": "job", "output_dir": "out"}]), "123"])
    monkeypatch.setattr(os, "kill", inaccessible)
    monkeypatch.setattr(time, "sleep", stop)
    with pytest.raises(EndIteration):
        exec(heartbeat, {"open": open_log})
    assert reads == [(len(payload) - 4096, 4096)]
    assert "job: final  line" in capsys.readouterr().out


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.mark.parametrize("ignore_term", [False, True])
def test_real_launcher_terminates_children(job_repo, ignore_term):
    (job_repo / "src").mkdir()
    (job_repo / "src/train_dreamer.py").write_text(
        "import argparse, os, pathlib, signal, time\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--config'); p.add_argument('--output-dir'); p.add_argument('--seed')\n"
        "a = p.parse_args()\n"
        + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if ignore_term else "")
        + "pathlib.Path(a.output_dir, 'pid').write_text(str(os.getpid()))\n"
        "time.sleep(60)\n")
    proc = subprocess.Popen(["bash", "-c", launcher()], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True)
    pids = []
    try:
        deadline = time.monotonic() + 10
        paths = [job_repo / "out" / name / "pid" for name in ("first", "second")]
        while not all(p.exists() and p.read_text() for p in paths):
            assert proc.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.02)
        pids = [int(p.read_text()) for p in paths]
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=6)
        assert proc.returncode == 143
        assert all(not alive(pid) for pid in pids)
    finally:
        # A failed assertion must not leave the test's subprocesses behind.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate(timeout=5)


@pytest.mark.parametrize("failure", ["exit", "timeout"])
def test_artifact_failure_exits_three_and_tears_down(job_repo, monkeypatch, failure):
    secret = "fake-token-for-redaction"
    monkeypatch.setenv("RUNPOD_API_KEY", secret)
    monkeypatch.setattr(runpod, "load_runpod_config", lambda _: {"provider": "runpod", "pod": {}, "ssh": {}})
    monkeypatch.setattr(runpod, "read_public_key", lambda *a, **k: "ssh-ed25519 AAAA")
    monkeypatch.setattr(runpod, "require_private_key", lambda *a: job_repo / "key")
    deleted = []
    class Client:
        def __init__(self, **kw): pass
        def create_pod(self, payload): return {"id": "test-pod"}
        def delete_pod(self, pod): deleted.append(pod)
    monkeypatch.setattr(runpod, "RunPodClient", Client)
    monkeypatch.setattr(runpod, "wait_for_ssh_target", lambda *a, **k: ({}, runpod.SshTarget("203.0.113.1", 22, "root")))
    monkeypatch.setattr(runpod, "wait_for_ssh_ready", lambda *a, **k: None)
    monkeypatch.setattr(runpod, "create_source_archive", lambda *a: {})
    monkeypatch.setattr(runpod, "rsync_supports_protect_args", lambda: False)
    monkeypatch.setattr(runpod, "stream_command", lambda *a, **k: None)
    def command(cmd, **kw):
        if cmd[0] == "rsync":
            if failure == "timeout":
                raise subprocess.TimeoutExpired(["rsync", secret], 1)
            return subprocess.CompletedProcess(cmd, 23, "", "failed " + secret)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(runpod, "run_command", command)
    monkeypatch.setattr(sys, "argv", ["runpod", "--engine", "legacy", "--remote-config", "unused", "--config", "train.yaml", "--output-dir", "out"])
    with pytest.raises(SystemExit) as exc:
        runpod.main()
    assert exc.value.code == 3
    assert deleted == ["test-pod"]
    manifest = json.loads((job_repo / "out/remote_runpod_job.json").read_text())
    assert manifest["status"] == "artifacts_incomplete"
    assert manifest["artifact_download_error"]
    assert secret not in json.dumps(manifest)
    assert "<redacted>" in manifest["artifact_download_error"]
    assert manifest["cleanup"]["terminated"] is True
