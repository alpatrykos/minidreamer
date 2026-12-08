"""Translate the supervisor protocol into operations inside a local fake runtime."""
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

from .base import CommandResult
from .local import LocalTransport
from ..manifest import atomic_write_json


class FakeTransport(LocalTransport):
    def __init__(self, root, remote_root):
        super().__init__(root)
        self.remote = PurePosixPath(remote_root)
        self.work = self.root / 'work'

    def _local(self, value):
        relative = PurePosixPath(value).relative_to(self.remote)
        return self._path(self.work / relative)

    def run(self, argv, *, timeout_s=30, input_text=None):
        if argv[:3] == ['python3', '-I', '-c'] and argv[4:5] == ['inventory']:
            trusted = Path(__file__).resolve().parents[1] / 'remote/supervisor.py'
            if argv[3] != trusted.read_text():
                raise ValueError('unsupported fake inventory command')
            argv = ['python3', str(self.remote / 'supervisor.py'), *argv[4:]]
        if argv[0] == 'nvidia-smi':
            return CommandResult(0, 'Cloudpack Test GPU, 1024, simulated\n', '')
        if argv[:2] == ['mkdir', '-p']:
            self._local(argv[2]).mkdir(mode=0o700, parents=True, exist_ok=True)
        elif argv[:2] == ['chmod', '600']:
            self._local(argv[2]).chmod(0o600)
        elif argv[:2] == ['python3', str(self.remote / 'supervisor.py')]:
            command, flag, path, *options = argv[2:]
            if (command, flag) not in {('start', '--pack'), ('status', '--run-dir'), ('stop', '--run-dir'),
                    ('inventory', '--run-dir'), ('prune', '--run-dir'), ('set-deadline', '--run-dir')}:
                raise ValueError('unsupported fake supervisor command')
            # Run the installed supervisor synchronously. A fake run owns no detached processes.
            supervisor = Path(__file__).resolve().parents[1] / 'remote/supervisor.py'
            args = [sys.executable, '-I', '-B', str(supervisor), command, flag, str(self._local(path)), *options]
            if command == 'start':
                args.append('--foreground')
            result = subprocess.run(args, cwd=self.work, env={'PATH': os.defpath, 'HOME': str(self.work),
                                    'TMPDIR': str(self.work)}, capture_output=True, text=True, timeout=timeout_s,
                                    input=input_text)
            # The foreground supervisor returns 1 for a finished, unsuccessful
            # workload. Starting it succeeded; status reports the job outcome.
            if command == 'start' and result.returncode == 1 and json.loads(result.stdout)['phase'] in ('finished', 'setup_failed'):
                return CommandResult(0, result.stdout, result.stderr)
            return CommandResult(result.returncode, result.stdout, result.stderr)
        else:
            raise ValueError('unsupported fake transport command')
        return CommandResult(0, '', '')

    def upload(self, local, remote_path, *, timeout_s=120):
        target = self._local(remote_path)
        if target != self.work / 'pack.json':
            return super().upload(local, target, timeout_s=timeout_s)
        pack = json.loads(Path(local).read_text())
        if pack['common_env'] or pack['thread_env_vars'] or any(j['env'] for j in pack['jobs']):
            raise ValueError('fake workload does not accept environment overrides')
        executable = [sys.executable, '-I', '-B', 'smoke_job.py']
        if any(command != ['smoke-setup'] for command in pack['setup']):
            raise ValueError('fake setup requires smoke-setup')
        pack['setup'] = [executable for _ in pack['setup']]
        for job in pack['jobs']:
            if job['argv'] != ['smoke-job', '{job_dir}']:
                raise ValueError('fake jobs require smoke-job {job_dir}')
            job.update(argv=[*executable, '{job_dir}'], job_dir=str(self._local(job['job_dir'])))
        pack.update(run_dir=str(self.work), snapshot_path=str(self.work / 'snapshot.tar.gz'), simulated_hardware=True)
        atomic_write_json(target, pack)

    def download(self, remote_root, local_root, **kwargs):
        return super().download(self._local(remote_root), local_root, **kwargs)
