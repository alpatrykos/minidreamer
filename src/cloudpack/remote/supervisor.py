"""Standalone Python 3.10+ pack supervisor. This file is uploaded on its own.

pack.json contains PackSpec fields plus run_dir, optional per-job job_dir,
artifacts (classes/remote_retention/remote_min_free_gb), snapshot_path,
deadline_epoch, and poll_interval_seconds. All commands emit one JSON object.
"""
import argparse
import fcntl
import stat
import fnmatch
import hashlib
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

CONTROL = {'.cloudpack-pack.json', 'supervisor.pid', 'supervisor.log', 'pack_status.json',
           'deadline.json', '.deadline.lock', '.stop.json', 'src', 'snapshot.tar.gz', 'supervisor.py', 'pack.json'}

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
    data.setdefault('source_pack_path', str(path.absolute()))
    env_check(data.get('common_env', {}))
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
        env_check(job.get('env', {}))
        if job.get('timeout_minutes') is not None:
            number(job['timeout_minutes'], positive=True)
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
    for field in ('max_parallel', 'threads_per_job'):
        if data.get(field) is not None:
            if type(data[field]) is not int or data[field] <= 0:
                raise ValueError('invalid ' + field)
    for field in ('disk_free_override_gb', 'stop_grace_seconds', 'remote_min_free_gb'):
        if field in data:
            number(data[field])
    if 'deadline_epoch' in data:
        number(data['deadline_epoch'])
    if 'setup_deadline_epoch' in data or 'execution_budget_seconds' in data:
        number(data['setup_deadline_epoch'])
        number(data['execution_budget_seconds'], positive=True)
        if data['setup_deadline_epoch'] >= data['deadline_epoch']:
            raise ValueError('setup must leave time for execution')
    if 'poll_interval_seconds' in data:
        number(data['poll_interval_seconds'], positive=True)
    env_check({k: '1' for k in data.get('thread_env_vars', [])})
    artifacts = data.get('artifacts', {})
    if not isinstance(artifacts, dict):
        raise ValueError('invalid artifacts')
    if 'remote_min_free_gb' in artifacts:
        number(artifacts['remote_min_free_gb'])
    steps = artifacts.get('replay_sync_milestones', [])
    if (not isinstance(steps, list) or len(steps) > 64 or any(type(n) is not int or n <= 0 for n in steps)
            or len(set(steps)) != len(steps)):
        raise ValueError('invalid replay milestones')
    classes = artifacts.get('classes', [])
    if not isinstance(classes, list):
        raise ValueError('invalid classes')
    for item in classes:
        if (not isinstance(item, dict) or not isinstance(item.get('name'), str)
                or not isinstance(item.get('patterns'), list)
                or not all(isinstance(v, str) for v in item['patterns'])):
            raise ValueError('invalid artifact class')
    rules = artifacts.get('remote_retention', [])
    if not isinstance(rules, list):
        raise ValueError('invalid retention rules')
    for rule in rules:
        if (not isinstance(rule, dict) or rule.get('artifact_class') not in [c['name'] for c in classes]
                or type(rule.get('keep_newest')) is not int or rule['keep_newest'] < 0):
            raise ValueError('invalid retention rule')
    return data


def number(value, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError('expected finite nonnegative number')
    return value


def env_check(env):
    if not isinstance(env, dict) or any(not isinstance(k, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', k)
                                      or not isinstance(v, str) or '\0' in v for k, v in env.items()):
        raise ValueError('invalid environment')


def argv_check(argv):
    if not isinstance(argv, list) or not argv or not argv[0] or any(not isinstance(a, str) or '\0' in a for a in argv):
        raise ValueError('invalid argv')


def extract(snapshot, destination):
    destination.mkdir(parents=True, exist_ok=False)
    destination.chmod(0o700)
    with tarfile.open(snapshot) as archive:
        members = archive.getmembers()
        for member in members:
            name = member.name.rstrip('/')
            safe_relative(name)
            if not (member.isfile() or member.isdir()):
                raise ValueError('archive links and special files forbidden')
            contained(destination / name, destination)
            member.mode = (member.mode & 0o777) | (0o700 if member.isdir() else 0o600)
        # Create even implicit parents with owner access, independent of umask.
        directories = set()
        for member in members:
            path = destination / member.name.rstrip('/')
            if member.isdir():
                directories.add(path)
            directories.update(parent for parent in path.parents
                               if parent != destination and parent.is_relative_to(destination))
        for directory in sorted(directories, key=lambda path: len(path.parts)):
            directory.mkdir(exist_ok=True)
            directory.chmod(0o700)
        if sys.version_info >= (3, 12):
            archive.extractall(destination, members=members, filter='data')
        else:
            archive.extractall(destination, members=members)
        # The data filter discards directory modes and changes file modes.
        # Apply our scrubbed policy explicitly on every Python version.
        for member in members:
            (destination / member.name.rstrip('/')).chmod(member.mode)


def subtree_requested(prefix, classes, requested):
    """Conservatively prune only subtrees that cannot contain requested files.

    fnmatch wildcards can cross slashes. Use literal prefixes to disprove a
    match, and respect first-match classification before a catch-all class.
    """
    for item in classes:
        if item['name'] in requested:
            for pattern in item['patterns']:
                literal = re.split(r'[*?\[]', pattern, maxsplit=1)[0]
                if literal.startswith(prefix) or prefix.startswith(literal):
                    return True
        elif any(pattern.endswith('*') and not any(c in pattern[:-1] for c in '*?[')
                 and prefix.startswith(pattern[:-1]) for pattern in item['patterns']):
            return False
    return False


def scan(data, requested=None):
    root = Path(data['run_dir'])
    classes = data.get('artifacts', {}).get('classes', [])
    requested = None if requested is None or '*' in requested else set(requested)
    setup_log = root / 'logs/setup.log'
    setup_class = next((c['name'] for c in classes
                        if any(fnmatch.fnmatchcase('logs/setup.log', p) for p in c['patterns'])), None)
    if (requested is None or setup_class in requested) and data.get('setup') and all(Path(j['job_dir']) != root for j in data['jobs']) and setup_log.is_file() and not setup_log.is_symlink():
        contained(setup_log, root)
        metadata = setup_log.stat()
        yield dict(path='logs/setup.log', size_bytes=metadata.st_size, job=data['jobs'][0]['name'],
                   artifact_class=setup_class, mtime=metadata.st_mtime, relpath='logs/setup.log')
    for job in data['jobs']:
        directory = contained(Path(job['job_dir']), root)
        if not directory.exists():
            continue
        def allowed(path):
            relative = path.relative_to(root)
            if any(part.casefold() in RESERVED - {'logs'} for part in relative.parts):
                return False
            if relative.parts[0].casefold() in CONTROL:
                return False
            # Exclude atomic control-file temporaries and the original input config.
            if path.parent == root and any(path.name.startswith('.' + name) for name in CONTROL):
                return False
            if str(path) == data.get('source_pack_path'):
                return False
            return True
        for base, dirs, files in os.walk(directory, followlinks=False):
            dirs[:] = [d for d in dirs if allowed(Path(base) / d) and not (Path(base) / d).is_symlink()
                       and (requested is None or subtree_requested(
                           (Path(base) / d).relative_to(directory).as_posix() + '/', classes, requested))]
            for name in sorted(files):
                path = Path(base) / name
                if not allowed(path):
                    continue
                relative = path.relative_to(directory).as_posix()
                try:
                    safe_relative(relative)
                    metadata = os.lstat(path)
                except (ValueError, OSError):
                    continue
                if not stat.S_ISREG(metadata.st_mode):
                    continue
                kind = next((c['name'] for c in classes
                             if any(fnmatch.fnmatchcase(relative, pattern) for pattern in c['patterns'])), None)
                if requested is not None and kind not in requested:
                    continue
                yield dict(path=path.relative_to(root).as_posix(), size_bytes=metadata.st_size,
                           job=job['name'], artifact_class=kind, mtime=metadata.st_mtime, relpath=relative)


def select(entries, rule, exit_codes):
    if not isinstance(rule, dict) or not isinstance(rule.get('classes'), list):
        raise ValueError('pass must be an object with a classes list')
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


def digest(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError('checksum requires a regular file')
        value = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
        return value.hexdigest()


def inventory_entries(data, rule, codes):
    entries = select(scan(data, rule['classes']), rule, codes)
    hash_classes = set(rule.get('checksum_classes', ()))
    if not hash_classes:
        return entries
    candidates = entries
    if 'passes' in rule:
        # Match the controller's ordered first-claim plan, including per-job
        # retention. Only selected entries can incur a remote file read.
        remaining = {e['path']: e for e in entries}
        candidates = []
        for sync_pass in rule['passes']:
            selected = select(remaining.values(), sync_pass, rule['exit_codes'])
            if not rule.get('required_only') or sync_pass.get('required', True):
                candidates.extend(selected)
            for entry in selected:
                del remaining[entry['path']]
    exclude_paths = set(rule.get('exclude_paths', ()))
    exclude_relpaths = set(rule.get('exclude_relpaths', ()))
    root = Path(data['run_dir'])
    for entry in candidates:
        if (entry['artifact_class'] in hash_classes and entry['path'] not in exclude_paths
                and entry['relpath'] not in exclude_relpaths):
            entry['sha256'] = digest(contained(root / entry['path'], root))
    return entries


def bundle_stopped_replay(job_dir, reserve_bytes):
    replay = contained(job_dir / 'replay', job_dir)
    if not replay.is_dir():
        raise ValueError('missing stopped replay directory')
    target = contained(replay / 'wall-stop.tar', job_dir)
    with tempfile.TemporaryDirectory(dir=job_dir) as temporary:
        # Stage outside replay so the archive cannot include itself.
        staged = Path(temporary) / 'wall-stop.tar'
        with tarfile.open(staged, mode='w|') as archive:
            for base, directories, files in os.walk(replay, onerror=raise_walk_error):
                for name in directories:
                    contained(Path(base) / name, job_dir)
                for name in files:
                    path = contained(Path(base) / name, job_dir)
                    if path == target:
                        continue
                    relative = safe_relative(path.relative_to(replay).as_posix())
                    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
                        info = os.fstat(stream.fileno())
                        if not stat.S_ISREG(info.st_mode):
                            raise ValueError('replay contains a special file')
                        if shutil.disk_usage(job_dir).free < reserve_bytes + info.st_size + tarfile.RECORDSIZE * 2:
                            raise OSError('insufficient remote disk to stage replay')
                        member = tarfile.TarInfo(relative)
                        member.size, member.mode = info.st_size, 0o600
                        archive.addfile(member, stream)
                        archive.members.clear()  # A large replay must not build an in-memory tar index.
        staged.chmod(0o600)
        os.replace(staged, target)


def raise_walk_error(error):
    raise error


def replay_inventory(data, steps, wall_stop=False, *, ready_only=False, delivered=()):
    """Immutable checkpoint + replay bundles. Direct lookup costs O(jobs * steps)."""
    if (not isinstance(steps, list) or not (steps or wall_stop) or len(steps) > 64
            or any(type(n) is not int or n <= 0 for n in steps) or len(set(steps)) != len(steps)):
        raise ValueError('invalid replay milestones')
    root = Path(data['run_dir'])
    entries = []
    for job in data['jobs']:
        directory = contained(Path(job['job_dir']), root)
        relatives = [f'replay/step-{step}.tar' for step in steps]
        if wall_stop:
            reserve = data.get('artifacts', {}).get('remote_min_free_gb', 0)
            bundle_stopped_replay(directory, reserve * 1e9)
            relatives.append('replay/wall-stop.tar')
        for relative in relatives:
            path = contained(directory / relative, root)
            name = path.relative_to(root).as_posix()
            if ready_only and name in delivered:
                continue
            try:
                metadata = path.stat()
            except FileNotFoundError:
                if ready_only:
                    continue
                raise ValueError(f'missing replay bundle: {name}') from None
            entries.append(dict(path=name, job=job['name'], relpath=relative,
                                size_bytes=metadata.st_size, mtime=metadata.st_mtime,
                                artifact_class='replay', sha256=digest(path)))
    return entries


def prune(data):
    removed = 0
    rules = data.get('artifacts', {}).get('remote_retention', [])
    if not rules:
        return 0
    entries = list(scan(data, {rule['artifact_class'] for rule in rules}))
    for rule in rules:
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


def supervise(data, pid_fd):
    root = Path(data['run_dir'])
    interval = data.get('poll_interval_seconds', 2)
    grace = data.get('stop_grace_seconds', 30)
    active, groups, started = {}, set(), {}
    min_deadline = data.get('deadline_epoch')
    deadline_seen = False
    reason = [None]
    stopping_at = None
    setup_start = time.monotonic()
    execution_start = None
    status = dict(schema=1, phase='starting', jobs=[], heartbeat_at=time.time(), stop_reason=None,
                  disk_free_gb=0, gpu_util_percent=[], pruned_files=0,
                  execution_started_at=None, execute_seconds=0.0)
    for job in data['jobs']:
        status['jobs'].append(dict(name=job['name'], state='pending', exit_code=None,
                                  started_at=None, finished_at=None, last_line=''))
    def handler(signum, frame):
        reason[0] = reason[0] or 'signal:' + signal.Signals(signum).name.removeprefix('SIG')
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, handler)
    os.write(pid_fd, json.dumps({'pid': os.getpid()}).encode())
    os.fsync(pid_fd)
    replay_paths = [Path(j['job_dir']) / 'replay' / f'step-{step}.tar' for j in data['jobs']
                    for step in data.get('artifacts', {}).get('replay_sync_milestones', [])]
    def publish():
        status['heartbeat_at'] = time.time()
        status['setup_seconds'] = (execution_start or time.monotonic()) - setup_start
        if execution_start is not None:
            status['execute_seconds'] = time.monotonic() - execution_start
        if not data.get('simulated_hardware'):
            status['gpu_util_percent'] = gpu_utilization()
        status['stop_reason'] = reason[0]
        if replay_paths:
            status['ready_replay'] = [p.relative_to(root).as_posix() for p in replay_paths
                                      if not p.parent.is_symlink() and not p.is_symlink() and p.is_file()]
        for job, state in zip(data['jobs'], status['jobs']):
            state['last_line'] = tail(Path(job['job_dir']) / data.get('job_log_name', 'train.log'))
        atomic(root / 'pack_status.json', status)
    def guard():
        nonlocal min_deadline, deadline_seen, grace
        status['pruned_files'] += prune(data)
        status['disk_free_gb'] = data.get('disk_free_override_gb', shutil.disk_usage(root).free / 1e9)
        if status['disk_free_gb'] < data.get('artifacts', {}).get('remote_min_free_gb', data.get('remote_min_free_gb', 0)):
            reason[0] = reason[0] or 'low_disk'
        if (execution_start is None and data.get('setup_deadline_epoch') is not None
                and time.time() >= data['setup_deadline_epoch']):
            reason[0] = reason[0] or 'setup_budget_exceeded'
        try:
            deadline_path = contained(root / 'deadline.json', root)
            if deadline_path.exists():
                deadline_seen = True
                deadline = number(read(deadline_path)['deadline_epoch'])
                min_deadline = deadline if min_deadline is None else min(min_deadline, deadline)
            elif deadline_seen:
                reason[0] = reason[0] or 'deadline'
            if min_deadline is not None and time.time() >= min_deadline:
                reason[0] = reason[0] or 'deadline'
        except (OSError, ValueError, KeyError, TypeError):
            reason[0] = reason[0] or 'deadline'
        if reason[0] and (root / '.stop.json').exists():
            try:
                grace = min(grace, number(read(contained(root / '.stop.json', root))['grace_seconds']))
            except (OSError, ValueError, KeyError, TypeError):
                pass
    def pause():
        until = time.monotonic() + interval
        while time.monotonic() < until:
            if reason[0] or any(stop_at is not None for _, stop_at in active.values()):
                time.sleep(min(.02, interval))
                return
            time.sleep(min(.1, max(0, until - time.monotonic())))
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
                    pause()
                group_signal(process.pid, signal.SIGKILL)
                groups.discard(process.pid)
                if process.returncode != 0 and not reason[0]:
                    status['phase'] = 'setup_failed'
                    publish()
                    return status
        guard()
        if not reason[0]:
            execution_start = time.monotonic()
            status['execution_started_at'] = time.time()
            if data.get('execution_budget_seconds') is not None:
                min_deadline = min(min_deadline, status['execution_started_at'] + data['execution_budget_seconds'])
        status['phase'] = 'running'
        parallel = min(data.get('max_parallel') or len(data['jobs']), len(data['jobs']))
        threads = data.get('threads_per_job') or max(1, min(4, (os.cpu_count() or 1) // parallel))
        pending = list(range(len(data['jobs'])))
        while pending or active:
            guard()
            now = time.monotonic()
            if reason[0] and stopping_at is None:
                stopping_at = now
                status['phase'] = 'stopping'
                for pid in groups:
                    group_signal(pid, signal.SIGTERM)
                for index in pending:
                    status['jobs'][index].update(state='killed', finished_at=time.time())
                pending.clear()
            for index, (process, stop_at) in list(active.items()):
                state, job = status['jobs'][index], data['jobs'][index]
                timeout = job.get('timeout_minutes')
                if timeout and now - started[index] >= timeout * 60 and stop_at is None:
                    state['state'] = 'timed_out'
                    stop_at = now
                    active[index] = (process, stop_at)
                    group_signal(process.pid, signal.SIGTERM)
                stops = [t for t in (stopping_at, stop_at) if t is not None]
                kill_at = min(stops) if stops else None
                if kill_at is not None and now - kill_at >= grace:
                    group_signal(process.pid, signal.SIGKILL)
                code = process.poll()
                if code is not None:
                    # Even a successfully exited leader may leave descendants behind.
                    group_signal(process.pid, signal.SIGKILL)
                    groups.discard(process.pid)
                    state.update(exit_code=code, finished_at=time.time())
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
                env = {**common_env, **job.get('env', {}), **{v: str(threads) for v in data.get('thread_env_vars', [])}}
                argv = [arg.replace('{job_dir}', str(directory)) for arg in job['argv']]
                try:
                    process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log, stderr=log, start_new_session=True)
                except OSError:
                    status['jobs'][index].update(state='failed', exit_code=127, finished_at=time.time())
                    if data.get('fail_fast'):
                        reason[0] = reason[0] or 'fail_fast'
                    continue
                finally:
                    log.close()
                groups.add(process.pid)
                active[index] = (process, None)
                started[index] = time.monotonic()
                status['jobs'][index].update(state='running', started_at=time.time())
            publish()
            if pending or active:
                pause()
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


def gpu_utilization():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=1)
        values = [float(v) for v in result.stdout[:4096].splitlines()]
        return values if result.returncode == 0 and all(math.isfinite(v) and 0 <= v <= 100 for v in values) else []
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    start = sub.add_parser('start', allow_abbrev=False)
    start.add_argument('--pack', required=True)
    start.add_argument('--foreground', action='store_true')
    start.add_argument('--lock-fd', type=int, help=argparse.SUPPRESS)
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
        if args.lock_fd is None:
            pid_fd = os.open(contained(root / 'supervisor.pid', root), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            fcntl.flock(pid_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (root / 'pack_status.json').unlink(missing_ok=True)
        else:
            if not args.foreground:
                raise ValueError('lock fd is for the detached child only')
            pid_fd = args.lock_fd
            os.fstat(pid_fd)
        try:
            if not args.foreground:
                atomic(canonical, data)
                with contained(root / 'supervisor.log', root).open('ab') as log:
                    process = subprocess.Popen([sys.executable, str(Path(__file__).absolute()), 'start', '--pack', str(canonical), '--foreground', '--lock-fd', str(pid_fd)],
                                               stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                               start_new_session=True, close_fds=True, pass_fds=(pid_fd,))
                until = time.monotonic() + 5
                while time.monotonic() < until:
                    if (root / 'pack_status.json').exists():
                        return {'started': True, 'pid': process.pid}
                    if process.poll() is not None:
                        raise RuntimeError('supervisor exited before publishing status')
                    time.sleep(.01)
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise TimeoutError('supervisor did not become ready')
            atomic(canonical, data)
            return supervise(data, pid_fd)
        finally:
            os.close(pid_fd)
    root = Path(args.run_dir).absolute()
    if args.command == 'status':
        return read(root / 'pack_status.json')
    data = config(root / '.cloudpack-pack.json')
    if args.command == 'prune':
        return {'pruned_files': prune(data)}
    if args.command == 'inventory':
        status = read(root / 'pack_status.json')
        codes = {j['name']: j['exit_code'] for j in status['jobs']}
        rule = json.load(sys.stdin) if args.pass_json == '-' else json.loads(args.pass_json)
        # Validate before walking; select also validates the pass for prune callers.
        select((), rule, codes)
        if 'replay_steps' in rule:
            wall_stop = rule.get('wall_stop', False)
            if wall_stop and status.get('phase') != 'finished':
                raise ValueError('wall-stop replay requires a stopped supervisor')
            return {'entries': replay_inventory(data, rule['replay_steps'], wall_stop,
                              ready_only=rule.get('ready_only', False), delivered=set(rule.get('delivered', [])))}
        return {'entries': inventory_entries(data, rule, codes)}
    if args.command == 'set-deadline':
        path = contained(root / 'deadline.json', root)
        # flock serializes competing earlier-only updates on POSIX pods.
        with contained(root / '.deadline.lock', root).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            previous = number(read(path)['deadline_epoch']) if path.exists() else data.get('deadline_epoch')
            epoch = min(previous, args.epoch) if previous is not None else args.epoch
            atomic(path, {'deadline_epoch': epoch})
            # Tighten the independent boot watchdog, never extend it.
            boot = Path('/run/cloudpack-deadline')
            try:
                if data.get('simulated_hardware'):
                    return {'deadline_epoch': epoch}
                previous_boot = int(boot.read_text())
                # A JSON integer is also the plain digits the boot shell reads.
                # The job deadline may be earlier to reserve time for syncing.
                atomic(boot, int(min(previous_boot, args.epoch)))
            except (OSError, ValueError):
                pass
        return {'deadline_epoch': epoch}
    if args.command == 'stop':
        number(args.grace_seconds)
        pid = read(root / 'supervisor.pid')['pid']
        status_path = root / 'pack_status.json'
        status = read(status_path) if status_path.exists() else {}
        if status.get('phase') not in ('finished', 'setup_failed'):
            try:
                os.kill(pid, 0)
                atomic(contained(root / '.stop.json', root), {'grace_seconds': args.grace_seconds})
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                return status
        until = time.monotonic() + min(args.grace_seconds, data.get('stop_grace_seconds', 30)) + 2
        while time.monotonic() < until:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return read(status_path) if status_path.exists() else status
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
        if sys.argv[1] == 'start' and '--foreground' in sys.argv and (
                result.get('phase') == 'setup_failed' or (result.get('phase') == 'finished' and
                any(j['exit_code'] != 0 for j in result['jobs']))):
            sys.exit(1)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps({'error': str(error)}), flush=True)
        sys.exit(2)
