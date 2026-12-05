"""Standalone Python 3.10+ pack supervisor. This file is uploaded on its own.

pack.json contains PackSpec fields plus run_dir, optional per-job job_dir,
artifacts (classes/remote_retention/remote_min_free_gb), snapshot_path,
deadline_epoch, and poll_interval_seconds. All commands emit one JSON object.
"""
import argparse
import fnmatch
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

RESERVED = {'logs', 'multi_job_status.json', 'remote_runpod_job.json', 'pack_status.json', '.cloudpack'}


def atomic(path, data):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read(path):
    return json.loads(path.read_text())


def safe_relative(name):
    if (not isinstance(name, str) or not name or '\\' in name
            or any(ord(c) < 32 or ord(c) == 127 for c in name)
            or any(p in ('', '.', '..') for p in name.split('/'))):
        raise ValueError('unsafe relative path')
    return name


def contained(path, root):
    if '..' in path.parts or not path.is_relative_to(root):
        raise ValueError('path outside run directory')
    for item in (path, *path.parents):
        if item.is_symlink():
            raise ValueError('symlink path forbidden')
        if item == root:
            break
    return path


def config(path):
    data = read(path)
    root = Path(data.get('run_dir', str(path.parent))).absolute()
    if root.is_symlink():
        raise ValueError('symlink run directory')
    data['run_dir'] = str(root)
    jobs = data['jobs']
    if not 1 <= len(jobs) <= 8:
        raise ValueError('invalid job count')
    seen = set()
    for job in jobs:
        name = job['name']
        if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', name)
                or name.casefold() in RESERVED | seen):
            raise ValueError('invalid or duplicate job name')
        seen.add(name.casefold())
        argv_check(job['argv'])
        job['job_dir'] = str(contained(Path(job.get('job_dir', root / name)).absolute(), root))
        if job.get('timeout_minutes') is not None and job['timeout_minutes'] <= 0:
            raise ValueError('invalid timeout')
    for job in jobs:
        relative = Path(job['job_dir']).relative_to(root)
        if not relative.parts and len(jobs) != 1:
            raise ValueError('only a single job may use flat layout')
        if any(part.casefold() in RESERVED for part in relative.parts):
            raise ValueError('reserved job directory')
    dirs = [j['job_dir'] for j in jobs]
    if len({d.casefold() for d in dirs}) != len(dirs):
        raise ValueError('duplicate job directory')
    for command in data.get('setup', []):
        argv_check(command)
    safe_relative(data.get('job_log_name', 'train.log'))
    for field in ('max_parallel', 'threads_per_job', 'poll_interval_seconds'):
        if data.get(field) is not None and data[field] <= 0:
            raise ValueError('invalid ' + field)
    for field in ('deadline_epoch', 'disk_free_override_gb', 'stop_grace_seconds', 'poll_interval_seconds'):
        value = data.get(field)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError('invalid ' + field)
    if data.get('stop_grace_seconds', 30) < 0:
        raise ValueError('invalid stop grace')
    return data


def argv_check(argv):
    if not isinstance(argv, list) or not argv or not argv[0] or any(not isinstance(a, str) or '\0' in a for a in argv):
        raise ValueError('invalid argv')


def extract(snapshot, destination):
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(snapshot) as archive:
        members = archive.getmembers()
        for member in members:
            name = member.name.rstrip('/')
            safe_relative(name)
            if not (member.isfile() or member.isdir()):
                raise ValueError('archive links and special files forbidden')
            contained(destination / name, destination)
        if sys.version_info >= (3, 12):
            archive.extractall(destination, members=members, filter='data')
        else:
            archive.extractall(destination, members=members)


def scan(data):
    root = Path(data['run_dir'])
    classes = data.get('artifacts', {}).get('classes', [])
    for job in data['jobs']:
        directory = contained(Path(job['job_dir']), root)
        if not directory.exists():
            continue
        for base, dirs, files in os.walk(directory, followlinks=False):
            dirs[:] = [d for d in dirs if not (Path(base) / d).is_symlink()]
            for name in sorted(files):
                path = Path(base) / name
                if path.is_symlink() or not path.is_file():
                    continue
                relative = path.relative_to(directory).as_posix()
                safe_relative(relative)
                kind = next((c['name'] for c in classes
                             if any(fnmatch.fnmatchcase(relative, p) for p in c['patterns'])), None)
                stat = path.stat()
                yield dict(path=path.relative_to(root).as_posix(), size_bytes=stat.st_size,
                           job=job['name'], artifact_class=kind, mtime=stat.st_mtime, relpath=relative)


def select(entries, rule, exit_codes):
    groups = {}
    for entry in entries:
        if rule.get('only_unfinished_jobs') and exit_codes.get(entry['job']) == 0:
            continue
        if '*' not in rule['classes'] and entry['artifact_class'] not in rule['classes']:
            continue
        groups.setdefault((entry['job'], entry['artifact_class']), []).append(entry)
    result = []
    for values in groups.values():
        values.sort(key=lambda e: (e['mtime'], e['relpath']), reverse=True)
        keep = rule.get('keep_newest')
        if keep is not None and (type(keep) is not int or keep < 0):
            raise ValueError('invalid retention count')
        result.extend(values if keep is None else values[:keep])
    return sorted(result, key=lambda e: e['path'])


def prune(data):
    removed = 0
    entries = list(scan(data))
    for rule in data.get('artifacts', {}).get('remote_retention', []):
        matching = [e for e in entries if e['artifact_class'] == rule['artifact_class']]
        kept = {e['path'] for e in select(matching, {'classes': [rule['artifact_class']],
                                                   'keep_newest': rule['keep_newest']}, {})}
        for entry in matching:
            if entry['path'] not in kept:
                path = contained(Path(data['run_dir']) / entry['path'], Path(data['run_dir']))
                try:
                    path.unlink()
                    removed += 1
                except FileNotFoundError:
                    pass
    return removed


def tail(path):
    try:
        with path.open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 4096))
            lines = stream.read().decode('utf-8', errors='replace').splitlines()
        return ''.join(c for c in (lines[-1] if lines else '') if c.isprintable())[-300:]
    except OSError:
        return ''


def group_signal(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        # macOS returns EPERM for a group containing only reparented zombies.
        # A live direct child must still be signalable; do not hide that failure.
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def supervise(data):
    root = Path(data['run_dir'])
    interval = data.get('poll_interval_seconds', 2)
    grace = data.get('stop_grace_seconds', 30)
    active, groups, handles = {}, set(), []
    reason = [None]
    stopping_at = None
    status = dict(schema=1, phase='starting', jobs=[], heartbeat_at=time.time(), stop_reason=None,
                  disk_free_gb=0, gpu_util_percent=[], pruned_files=0)
    for job in data['jobs']:
        status['jobs'].append(dict(name=job['name'], state='pending', exit_code=None,
                                  started_at=None, finished_at=None, last_line=''))
    def handler(signum, frame):
        reason[0] = reason[0] or 'signal:' + signal.Signals(signum).name.removeprefix('SIG')
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, handler)
    atomic(root / 'supervisor.pid', {'pid': os.getpid()})
    def publish():
        status['heartbeat_at'] = time.time()
        status['stop_reason'] = reason[0]
        for job, state in zip(data['jobs'], status['jobs']):
            state['last_line'] = tail(Path(job['job_dir']) / data.get('job_log_name', 'train.log'))
        atomic(root / 'pack_status.json', status)
    def guard():
        status['pruned_files'] += prune(data)
        status['disk_free_gb'] = data.get('disk_free_override_gb', shutil.disk_usage(root).free / 1e9)
        if status['disk_free_gb'] < data.get('artifacts', {}).get('remote_min_free_gb', data.get('remote_min_free_gb', 0)):
            reason[0] = reason[0] or 'low_disk'
        deadline_path = root / 'deadline.json'
        deadline = read(deadline_path)['deadline_epoch'] if deadline_path.exists() else data.get('deadline_epoch')
        if deadline is not None and time.time() >= deadline:
            reason[0] = reason[0] or 'deadline'
    try:
        publish()
        cwd = root
        if data.get('snapshot_path'):
            extract(data['snapshot_path'], root / 'src')
            cwd = root / 'src'
        common_env = {**os.environ, **data.get('common_env', {})}
        status['phase'] = 'setup'
        contained(root / 'logs', root).mkdir(exist_ok=True)
        with contained(root / 'logs' / 'setup.log', root).open('ab') as log:
            for argv in data.get('setup', []):
                guard()
                if reason[0]:
                    break
                process = subprocess.Popen(argv, cwd=cwd, env=common_env, stdout=log, stderr=log, start_new_session=True)
                groups.add(process.pid)
                while process.poll() is None:
                    guard()
                    publish()
                    if reason[0]:
                        group_signal(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=grace)
                        except subprocess.TimeoutExpired:
                            pass
                        group_signal(process.pid, signal.SIGKILL)
                        process.wait()
                        break
                    time.sleep(interval)
                group_signal(process.pid, signal.SIGKILL)
                groups.discard(process.pid)
                if process.returncode != 0 and not reason[0]:
                    status['phase'] = 'setup_failed'
                    publish()
                    return status
        status['phase'] = 'running'
        parallel = data.get('max_parallel') or len(data['jobs'])
        threads = data.get('threads_per_job') or max(1, min(4, (os.cpu_count() or 1) // parallel))
        pending = list(range(len(data['jobs'])))
        while pending or active:
            guard()
            now = time.time()
            if reason[0] and stopping_at is None:
                stopping_at = now
                status['phase'] = 'stopping'
                for pid in groups:
                    group_signal(pid, signal.SIGTERM)
                for index in pending:
                    status['jobs'][index].update(state='killed', finished_at=now)
                pending.clear()
            for index, (process, stop_at) in list(active.items()):
                state, job = status['jobs'][index], data['jobs'][index]
                timeout = job.get('timeout_minutes')
                if timeout and now - state['started_at'] >= timeout * 60 and stop_at is None:
                    state['state'] = 'timed_out'
                    stop_at = now
                    active[index] = (process, stop_at)
                    group_signal(process.pid, signal.SIGTERM)
                kill_at = stopping_at if stopping_at is not None else stop_at
                if kill_at is not None and now - kill_at >= grace:
                    group_signal(process.pid, signal.SIGKILL)
                code = process.poll()
                if code is not None:
                    # Even a successfully exited leader may leave descendants behind.
                    group_signal(process.pid, signal.SIGKILL)
                    groups.discard(process.pid)
                    state.update(exit_code=code, finished_at=now)
                    if state['state'] != 'timed_out':
                        state['state'] = 'killed' if reason[0] else ('succeeded' if code == 0 else 'failed')
                    del active[index]
                    if code != 0 and data.get('fail_fast'):
                        reason[0] = reason[0] or 'fail_fast'
            while pending and len(active) < parallel and not reason[0]:
                index = pending.pop(0)
                job = data['jobs'][index]
                directory = contained(Path(job['job_dir']), root)
                directory.mkdir(parents=True, exist_ok=True)
                log_path = contained(directory / data.get('job_log_name', 'train.log'), root)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log = log_path.open('ab')
                handles.append(log)
                env = {**common_env, **job.get('env', {}), **{v: str(threads) for v in data.get('thread_env_vars', [])}}
                argv = [arg.replace('{job_dir}', str(directory)) for arg in job['argv']]
                process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log, stderr=log, start_new_session=True)
                groups.add(process.pid)
                active[index] = (process, None)
                status['jobs'][index].update(state='running', started_at=time.time())
            publish()
            if pending or active:
                time.sleep(interval)
        status['pruned_files'] += prune(data)
        status['phase'] = 'finished'
        publish()
        return status
    except Exception:
        reason[0] = reason[0] or 'supervisor_error'
        status['phase'] = 'finished'
        for state in status['jobs']:
            if state['state'] in ('pending', 'running'):
                state.update(state='failed', finished_at=time.time())
        publish()
        raise
    finally:
        for pid in groups:
            group_signal(pid, signal.SIGKILL)
        for process, _ in active.values():
            process.wait()
        for handle in handles:
            handle.close()


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    start = sub.add_parser('start', allow_abbrev=False)
    start.add_argument('--pack', required=True)
    start.add_argument('--foreground', action='store_true')
    for name in ('status', 'stop', 'inventory', 'prune', 'set-deadline'):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument('--run-dir', required=True)
        if name == 'stop':
            p.add_argument('--grace-seconds', type=float, default=30)
        elif name == 'inventory':
            p.add_argument('--pass-json', required=True)
        elif name == 'set-deadline':
            p.add_argument('--epoch', type=int, required=True)
    args = parser.parse_args()
    if args.command == 'start':
        data = config(Path(args.pack).absolute())
        root = Path(data['run_dir'])
        root.mkdir(parents=True, exist_ok=True)
        canonical = root / '.cloudpack-pack.json'
        if not args.foreground:
            if (root / 'supervisor.pid').exists():
                raise ValueError('run directory has already been started')
            atomic(canonical, data)
            with (root / 'supervisor.log').open('ab') as log:
                process = subprocess.Popen([sys.executable, str(Path(__file__).absolute()), 'start', '--pack', str(canonical), '--foreground'],
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                           start_new_session=True, close_fds=True)
            atomic(root / 'supervisor.pid', {'pid': process.pid})
            return {'started': True, 'pid': process.pid}
        atomic(canonical, data)
        return supervise(data)
    root = Path(args.run_dir).absolute()
    if args.command == 'status':
        return read(root / 'pack_status.json')
    data = config(root / '.cloudpack-pack.json')
    if args.command == 'prune':
        return {'pruned_files': prune(data)}
    if args.command == 'inventory':
        status = read(root / 'pack_status.json')
        codes = {j['name']: j['exit_code'] for j in status['jobs']}
        return {'entries': select(list(scan(data)), json.loads(args.pass_json), codes)}
    if args.command == 'set-deadline':
        path = root / 'deadline.json'
        # flock serializes competing earlier-only updates on POSIX pods.
        import fcntl
        with (root / '.deadline.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            previous = read(path)['deadline_epoch'] if path.exists() else data.get('deadline_epoch')
            epoch = min(previous, args.epoch) if previous is not None else args.epoch
            atomic(path, {'deadline_epoch': epoch})
        return {'deadline_epoch': epoch}
    if args.command == 'stop':
        pid = read(root / 'supervisor.pid')['pid']
        status_path = root / 'pack_status.json'
        status = read(status_path) if status_path.exists() else {}
        if status.get('phase') not in ('finished', 'setup_failed'):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        until = time.monotonic() + args.grace_seconds + data.get('stop_grace_seconds', 30) + 2
        while time.monotonic() < until:
            if status_path.exists():
                status = read(status_path)
                if status.get('phase') in ('finished', 'setup_failed'):
                    return status
            time.sleep(0.02)
        raise TimeoutError('supervisor did not finish stopping')


if __name__ == '__main__':
    try:
        result = main()
        print(json.dumps(result), flush=True)
        if result.get('phase') == 'setup_failed' or (result.get('phase') == 'finished' and
                any(j['exit_code'] != 0 for j in result['jobs'])):
            sys.exit(1)
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(json.dumps({'error': str(error)}), flush=True)
        sys.exit(2)
