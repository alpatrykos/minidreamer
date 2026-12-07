"""MiniDreamer configuration adapter. Importing it never loads the trainer."""
from dataclasses import asdict
from pathlib import Path
import json
import os
import shlex
import tempfile

from cloudpack.artifacts import builtin_policy
from cloudpack.security import SecurityPolicy, SecretRegistry
from cloudpack.spec import (ArtifactClass, ArtifactSyncPolicy, BudgetPolicy, FallbackPolicy, JobSpec,
                            PackSpec, RemoteLayout, RunSpec, JOB_DIR_TOKEN)

ALLOWED_TRAIN_SCRIPTS = frozenset({'src/train_world_model.py', 'src/train_dreamer.py'})
MAX_SEED = 2**32 - 1
THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'MINIDREAMER_TORCH_NUM_THREADS')
ARTIFACT_CLASSES = (
    ArtifactClass('telemetry', ('train.log', 'logs/*', 'metrics/*', 'resolved_config.yaml')),
    ArtifactClass('final', ('checkpoints/dreamer_latest.pt', 'checkpoints/dreamer_best.pt', 'checkpoints/world_model_latest.pt')),
    ArtifactClass('milestones', ('checkpoints/dreamer_env_steps_*.pt', 'checkpoints/world_model_env_steps_*.pt')),
    ArtifactClass('replay', ('replay/*',)),
)
PY = '.venv/bin/python'
SETUP = (('python3.11', '-m', 'venv', '--system-site-packages', '.venv'),
         (PY, '-m', 'pip', 'install', '-e', '.'),
         (PY, '-c', "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 'CUDA unavailable')"))


def build_run_spec(args, remote_config, repo_root):
    from . import runpod
    remote_config = {k: (v or {}) if k in ('pod', 'ssh', 'training', 'fallback', 'budget', 'artifacts') else v
                     for k, v in remote_config.items()}
    provider_name = getattr(args, 'provider', None) or remote_config.get('provider', 'runpod')
    root = Path(repo_root).resolve()
    pod, ssh = remote_config.get('pod') or {}, remote_config.get('ssh') or {}
    remote = remote_config.get('remote') or {}
    python_bin = remote.get('python_bin', remote.get('python', 'python3' if provider_name == 'colab' else 'python3.11'))
    if not isinstance(python_bin, str) or not python_bin.strip() or '\x00' in python_bin:
        raise ValueError('remote.python_bin must be a nonempty executable name')
    pip_args = remote.get('pip_install_args', ['-e', '.'])
    if isinstance(pip_args, str):
        pip_args = shlex.split(pip_args)
    if not isinstance(pip_args, list) or not all(isinstance(arg, str) and arg and '\x00' not in arg for arg in pip_args):
        raise ValueError('remote.pip_install_args must be a list of strings or shell-style string')
    # Colab provides system pip but lacks the wheels needed by ensurepip.
    venv_setup = ((python_bin, '-m', 'venv', '--system-site-packages', '--without-pip', '.venv')
                  if provider_name == 'colab' else (python_bin, *SETUP[0][1:]))
    setup = (venv_setup, (PY, '-m', 'pip', 'install', *pip_args), SETUP[2])
    script = runpod.resolve_train_script(remote_config, getattr(args, 'train_script', None))
    jobs = runpod.parse_jobs(args, root)
    flat = jobs is None
    jobs = jobs or [{'job_name': 'train', 'config': runpod.repo_relative_path(args.config, root), 'seed': None}]
    packed = []
    for job in jobs:
        seed = job['seed']
        if seed is not None and script != 'src/train_dreamer.py':
            raise ValueError('seeded jobs require src/train_dreamer.py')
        if seed is not None and (type(seed) is not int or not 0 <= seed <= MAX_SEED):
            raise ValueError('seed must be in [0, 2**32)')
        argv = (PY, script, '--config', job['config'], '--output-dir', JOB_DIR_TOKEN, '--device', 'cuda')
        labels = {'config': job['config']}
        if seed is not None:
            argv += ('--seed', str(seed))
            labels['seed'] = seed
        packed.append(JobSpec(job['job_name'], argv, labels=labels))
    fallback = dict(remote_config.get('fallback') or {})
    fallback.setdefault('security_tier', pod.get('cloud_type', 'SECURE'))
    fallback.setdefault('max_hourly_usd', .95)
    fallback['allow_cross_gpu_fallback'] = bool(getattr(args, 'allow_cross_gpu_fallback', False))
    fallback.setdefault('ladder', [dict(gpu_type=gpu, container_disk_gb=pod.get('container_disk_gb', 50),
        volume_gb=pod.get('volume_gb', 80), gpu_count=pod.get('gpu_count', 1),
        extra={k: pod[k] for k in ('min_vcpu_per_gpu', 'min_vcpu_count_per_gpu', 'min_ram_per_gpu',
            'allowed_cuda_versions', 'min_cuda_version', 'data_center_ids', 'volume_mount_path') if k in pod})
        for gpu in ([pod['gpu_type']] if pod.get('gpu_type') else pod.get('gpu_type_ids', ['NVIDIA GeForce RTX 4090']))])
    budget = dict(max_wall_minutes=150, max_run_usd=2.25)
    budget.update(remote_config.get('budget') or {})
    for flag, key in (('max_wall_minutes', 'max_wall_minutes'), ('max_run_usd', 'max_run_usd'), ('assume_balance_usd', 'assumed_balance_usd')):
        if getattr(args, flag, None) is not None:
            budget[key] = getattr(args, flag)
    artifact_options = dict(remote_config.get('artifacts') or {})
    policy = getattr(args, 'sync_policy', None) or artifact_options.pop('policy', 'essential')
    artifact_options.pop('policy', None)
    if artifact_options.get('during_run_every_minutes', 0) > 0:
        artifact_options.setdefault('during_run_classes', ('telemetry',))
    artifacts = ArtifactSyncPolicy.from_mapping({**asdict(builtin_policy(policy, classes=ARTIFACT_CLASSES)), **artifact_options})
    name = args.run_name or runpod.utc_timestamp()
    prefix = pod.get('name_prefix', 'minidreamer')
    mount = pod.get('volume_mount_path', '/content' if provider_name == 'colab' else '/workspace')
    spec = RunSpec(name, prefix, provider_name, {'env': pod.get('env') or {}, **(remote_config.get('colab') or {})}, pod.get('image', runpod.DEFAULT_RUNPOD_IMAGE),
        FallbackPolicy.from_mapping(fallback), BudgetPolicy.from_mapping(budget),
        PackSpec(tuple(packed), setup=setup, threads_per_job=getattr(args, 'threads_per_job', None),
                 thread_env_vars=THREAD_ENV, common_env={'PYTHONUNBUFFERED': '1'}),
        artifacts, SecurityPolicy(host_key_mode='user_known_hosts' if ssh.get('strict_host_key_checking') else 'tofu_per_run'),
        RemoteLayout(mount, f'{mount}/{prefix}-runs/{name}', flatten_single_job=flat),
        root, Path(args.output_dir).resolve(), ssh_user=ssh.get('user', 'root'),
        ssh_private_key=Path(ssh.get('private_key_path', '~/.ssh/id_ed25519')).expanduser(),
        ssh_public_key=Path(ssh.get('public_key_path', '~/.ssh/id_ed25519.pub')).expanduser(),
        keep_instance_minutes=10 if getattr(args, 'keep_pod', False) else 0)
    spec.validate()
    if provider_name == 'colab' and ssh.get('private_key_path'):
        spec.provider_options['ssh_private_key'] = str(spec.ssh_private_key)
    return spec


def run(args):
    from . import runpod
    from cloudpack.lifecycle import RunController
    from cloudpack.providers.runpod import RunPodProvider
    from cloudpack.providers.base import InstanceRequest
    config = runpod.load_runpod_config(args.remote_config)
    config = {k: v or {} for k, v in config.items()}
    spec = build_run_spec(args, config, Path.cwd())
    secrets = SecretRegistry([os.environ.get(args.api_key_env, '')])
    if spec.provider == 'colab':
        from cloudpack.providers.colab import ColabProvider
        options = config.get('colab') or {}
        provider = ColabProvider(colab_bin=options.get('colab_bin', 'colab'), auth_mode=options.get('auth_mode'),
            allocation_timeout_s=options.get('allocation_timeout_seconds'),
            config_path=options.get('config_path'), ssh_private_key=spec.provider_options.get('ssh_private_key'), redactor=secrets)
    else:
        provider = RunPodProvider(os.environ.get(args.api_key_env, ''), args.api_base, redactor=secrets)
    controller = RunController(spec, provider, redactor=secrets)
    if args.dry_run:
        with tempfile.TemporaryDirectory() as directory:
            _, _, report = controller.preflight(directory, offline=True)
        rung = spec.fallback.expanded_rungs(minimum_volume_gb=spec.pack.remote_disk_estimate_gb)[0]
        ttl_seconds = max(1, int(report['budget_plans'][0]['ttl_minutes'] * 60))
        request = InstanceRequest(f'{spec.name_prefix}-{spec.run_name}', rung,
            spec.fallback.security_tier, spec.image, spec.provider_options.get('env', {}), '', ttl_seconds)
        report.update(provider=spec.provider, **({'colab_create_argv': provider.build_create_argv(request)} if spec.provider == 'colab' else {'pod_payload': provider.build_payload(request)}),
                      train_script=runpod.resolve_train_script(config, args.train_script),
                      jobs=[dict(job_name=j.name, **j.labels) for j in spec.pack.jobs], threads_per_job=spec.pack.threads_per_job)
        print(json.dumps(secrets.redact_object(report), indent=2))
        return 0
    return controller.run().exit_code
