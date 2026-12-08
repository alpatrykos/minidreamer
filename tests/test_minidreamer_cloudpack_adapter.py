from dataclasses import replace
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from cloudpack import security, snapshot
from cloudpack.providers import runpod as provider
from cloudpack.transport import ssh
from minidreamer.remote import app, runpod


def arguments(tmp_path):
    return runpod.build_arg_parser().parse_args(['--remote-config','configs/remote/runpod_dreamer.yaml',
        '--config','configs/dreamer/fourrooms_dreamer.yaml','--output-dir',str(tmp_path),'--run-name','trial'])


def test_adapter_legacy_defaults_and_overrides(tmp_path):
    args=arguments(tmp_path)
    config={'pod':{'gpu_type_ids':['GPU','OTHER'],'volume_gb':40}}
    spec=app.build_run_spec(args,config,Path.cwd())
    assert args.engine=='cloudpack'
    assert spec.artifacts.name=='essential'
    assert len(spec.fallback.expanded_rungs())==1
    args.allow_cross_gpu_fallback=True;args.sync_policy='full';args.max_run_usd=3
    spec=app.build_run_spec(args,config,Path.cwd())
    assert len(spec.fallback.expanded_rungs())==2 and spec.artifacts.name=='full' and spec.budget.max_run_usd==3
    args.seeds=str(2**32)
    with pytest.raises(ValueError): app.build_run_spec(args,config,Path.cwd())


def test_imports_stay_light():
    code = """
import sys
class BlockML:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockML())
import minidreamer.remote.app, minidreamer.remote.runpod
"""
    subprocess.run([sys.executable, '-c', code], check=True)


def test_cloudpack_dry_run_compatibility(tmp_path,capsys,monkeypatch):
    args=arguments(tmp_path);args.dry_run=True;args.assume_balance_usd=100
    monkeypatch.setattr(runpod,'load_runpod_config',lambda _: {'pod':{}})
    assert app.run(args)==0
    report=json.loads(capsys.readouterr().out)
    assert {'ladder','budget_plans','disk_preflight','pack','pod_payload','train_script','jobs','threads_per_job'} <= report.keys()


def test_real_16_step_trainer_artifact_class_drift(tmp_path):
    import train_dreamer
    config=runpod.load_config('configs/dreamer/fourrooms_dreamer.yaml')
    config['env']['id']='MiniGrid-Empty-5x5-v0';config['env']['max_steps']=8
    config['collection'].update(bootstrap_env_steps=16,bootstrap_success_threshold=0,bootstrap_env_step_cap=16,
        total_env_steps=16,initial_wm_warmup_updates=0,initial_joint_updates=0)
    config['evaluation'].update(episodes=1,final_episodes=1)
    config['training']['device']='cpu'
    train_dreamer.run_online_dreamer_training(config=config,output_dir=tmp_path)
    periodic=list(tmp_path.glob('checkpoints/dreamer_env_steps_*.pt'))
    assert periodic
    for path in tmp_path.rglob('*'):
        if path.is_file():
            rel=path.relative_to(tmp_path).as_posix()
            matches=[c.name for c in app.ARTIFACT_CLASSES if any(fnmatchcase(rel,p) for p in c.patterns)]
            assert len(matches)==1,(rel,matches)
            if path in periodic: assert matches==['milestones']


def test_strict_host_key_and_null_config_blocks(tmp_path):
    args=arguments(tmp_path)
    config={k:None for k in ('pod','ssh','training','fallback','budget','artifacts')}
    spec=app.build_run_spec(args,config,Path.cwd())
    assert spec.security.host_key_mode=='tofu_per_run'
    config['ssh']={'strict_host_key_checking':True}
    assert app.build_run_spec(args,config,Path.cwd()).security.host_key_mode=='user_known_hosts'


def test_world_model_seed_rejected_locally(tmp_path):
    args=arguments(tmp_path);args.train_script='src/train_world_model.py';args.seeds='1'
    with pytest.raises(ValueError,match='seeded jobs require'):app.build_run_spec(args,{},Path.cwd())


def test_invalid_engine_environment_is_rejected(monkeypatch,tmp_path):
    monkeypatch.setenv('MINIDREAMER_REMOTE_ENGINE','cloudpak')
    with pytest.raises(SystemExit) as error:arguments(tmp_path)
    assert error.value.code==2
    args=runpod.build_arg_parser().parse_args(['--engine','legacy','--remote-config','unused','--output-dir',str(tmp_path)])
    assert args.engine=='legacy'


@pytest.mark.parametrize("module,names", [
    (security, "scrub_secrets redact_for_manifest validate_run_name validate_remote_path validate_api_base validate_https_url require_private_key read_public_key RESERVED_JOB_NAMES SENSITIVE_KEY_MARKERS BEARER_TOKEN_PATTERN PRIVATE_KEY_BLOCK_PATTERN"),
    (provider, "RunPodClient RunPodApiError SshTarget delete_pod_with_retries extract_pod_id parse_ssh_target wait_for_ssh_target"),
    (ssh, "ssh_options ssh_command scp_upload_command create_known_hosts_file shell_join"),
    (snapshot, "should_include_source_path _normalize_tarinfo"),
])
def test_reexport_identity(module, names):
    for name in names.split():
        assert getattr(runpod, name) is getattr(module, name)


def test_snapshot_facades_bind_runner_at_call_time(monkeypatch, tmp_path):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        output = "file.txt\0" if "ls-files" in command else "commit\n"
        return subprocess.CompletedProcess(command, 0, output, "")
    monkeypatch.setattr(runpod, "run_command", run)
    (tmp_path / "file.txt").write_text("hello")
    assert runpod.git_output(tmp_path, ["rev-parse", "HEAD"]) == "commit"
    assert runpod.list_snapshot_files(tmp_path) == ["file.txt"]
    assert runpod.git_snapshot_metadata(tmp_path)["git_commit"] == "commit"
    assert runpod.create_source_archive(tmp_path, tmp_path / "source.tar.gz")["file_count"] == 1
    assert len(calls) == 7


def test_transport_facades_bind_runner_and_probe_at_call_time(monkeypatch, tmp_path):
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "--protect-args", "")
    monkeypatch.setattr(runpod, "run_command", run)
    cached_probe = runpod.rsync_supports_protect_args
    cached_probe.cache_clear()
    try:
        assert runpod.rsync_supports_protect_args()
        target = provider.SshTarget("example.com", 22, "root")
        runpod.wait_for_ssh_ready(target, tmp_path / "key", strict_host_key_checking=True,
                                 timeout_seconds=1, poll_interval_seconds=0)
        assert [c[0][0] for c in calls] == ["rsync", "ssh"]
        assert all(c[1]["check"] is False for c in calls)
        monkeypatch.setattr(runpod, "rsync_supports_protect_args", lambda: False)
        command = runpod.rsync_download_command(target, tmp_path / "key",
                    strict_host_key_checking=True, remote_dir="/out", local_dir=tmp_path)
        assert "--protect-args" not in command
    finally:
        cached_probe.cache_clear()
