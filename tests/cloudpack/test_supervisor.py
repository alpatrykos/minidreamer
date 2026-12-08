"""Exercise the uploaded program as a separate interpreter, never by mocking Popen."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import io
import tarfile
import pytest
from cloudpack.telemetry import parse_telemetry_status

SUPERVISOR = Path(__file__).resolve().parents[2] / 'src/cloudpack/remote/supervisor.py'


def command(*args):
    result = subprocess.run([sys.executable, str(SUPERVISOR), *map(str, args)], capture_output=True, timeout=10)
    if args[0] in ('status', 'stop', 'inventory', 'prune', 'set-deadline'):
        assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout, result.stderr
    return json.loads(result.stdout)


def wait_for(predicate, timeout=5):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        value = predicate()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError('condition did not become true')


def job(name, code, **kwargs):
    return dict(name=name, argv=[sys.executable, '-c', code, '{job_dir}'], **kwargs)


@pytest.fixture
def launch(tmp_path):
    running = []
    def start(jobs, **options):
        root = tmp_path / str(len(running)); root.mkdir()
        data = dict(run_dir=str(root), jobs=jobs, poll_interval_seconds=.02, stop_grace_seconds=.1)
        data.update(options)
        pack = root / 'input.json'; pack.write_text(json.dumps(data))
        result = command('start', '--pack', pack)
        assert result.get('started'), result
        running.append((root, result['pid']))
        return root
    yield start
    for root, pid in running:
        try:
            command('stop', '--run-dir', root, '--grace-seconds', 1)
        except Exception:
            try: os.kill(pid, signal.SIGKILL)
            except ProcessLookupError: pass


def status(root):
    try: return json.loads((root / 'pack_status.json').read_text())
    except FileNotFoundError: return {}


def finished(root):
    return wait_for(lambda: (value if (value := status(root)).get('phase') in ('finished', 'setup_failed') else None))


def test_parallel_exit_codes_and_binary_tail(launch):
    root = launch([job('ok', "import os,time; os.write(1,b'x'*13000+b'\\xff\\xfe'); time.sleep(.2)"),
                   job('bad', 'import time; time.sleep(.2); raise SystemExit(1)')], fail_fast=False)
    result = finished(root)
    assert [j['exit_code'] for j in result['jobs']] == [0, 1]
    assert max(j['started_at'] for j in result['jobs']) < min(j['finished_at'] for j in result['jobs'])
    assert len(result['jobs'][0]['last_line']) == 300
    assert '\ufffd' in result['jobs'][0]['last_line']
    parse_telemetry_status(json.dumps(result))


def test_execution_clock_starts_after_setup(launch):
    root = launch([job('slow', 'import time; time.sleep(20)')],
                  setup=[[sys.executable, '-c', 'import time; time.sleep(.3)']],
                  setup_deadline_epoch=time.time() + 10, deadline_epoch=time.time() + 30,
                  execution_budget_seconds=.2)
    result = finished(root)
    assert result['stop_reason'] == 'deadline'
    assert result['setup_seconds'] >= .3
    assert result['execute_seconds'] >= .2
    assert result['jobs'][0]['started_at'] is not None


@pytest.mark.parametrize('parallel', [1, 2])
def test_queue_limits(launch, parallel):
    root = launch([job(f'job{i}', 'import time; time.sleep(.15)') for i in range(5)], max_parallel=parallel)
    result = finished(root)
    events = sorted((t, delta) for j in result['jobs'] for t, delta in ((j['started_at'], 1), (j['finished_at'], -1)))
    count = peak = 0
    for _, delta in events:
        count += delta; peak = max(peak, count)
    assert peak == parallel


def alive(pid):
    result = subprocess.run(['ps', '-p', str(pid), '-o', 'stat='], capture_output=True, text=True)
    return bool(result.stdout.strip()) and not result.stdout.strip().startswith('Z')


@pytest.mark.parametrize('sig', [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_signal_kills_child_groups_and_grandchildren(launch, sig):
    code = """import subprocess,sys,os,time,signal
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])
Path(sys.argv[1], 'pids').write_text(str(os.getpid()) + ' ' + str(child.pid))
time.sleep(60)
"""
    root = launch([job('a', code), job('b', code)])
    wait_for(lambda: all((root / n / 'pids').exists() for n in ('a', 'b')))
    pids = [int(p) for n in ('a', 'b') for p in (root / n / 'pids').read_text().split()]
    os.kill(json.loads((root / 'supervisor.pid').read_text())['pid'], sig)
    result = finished(root)
    assert result['stop_reason'] == 'signal:' + signal.Signals(sig).name[3:]
    wait_for(lambda: not any(alive(pid) for pid in pids))
    assert all(j['state'] == 'killed' for j in result['jobs'])


def test_setup_failure(launch):
    root = launch([job('unused', "raise Exception('must not launch')")],
                  setup=[[sys.executable, '-c', "print('setup broke'); raise SystemExit(3)"]])
    result = finished(root)
    assert result['phase'] == 'setup_failed'
    assert all(j['started_at'] is None for j in result['jobs'])
    assert 'setup broke' in (root / 'logs/setup.log').read_text()


CLASSES = [dict(name='telemetry', patterns=['*.log']), dict(name='final', patterns=['latest.pt']),
           dict(name='milestones', patterns=['dreamer_env_steps_*.pt'])]
WRITE = """from pathlib import Path
import sys,os,time
p=Path(sys.argv[1])
for i in range(3):
 f=p/f'dreamer_env_steps_{i}.pt'; f.write_bytes(b'1234'); os.utime(f,(100+i,100+i))
(p/'latest.pt').write_bytes(b'123')
print('done', flush=True)
time.sleep(.1)
"""


def test_retention_and_prune(launch):
    root = launch([job('a', WRITE)], artifacts=dict(classes=CLASSES,
                  remote_retention=[dict(artifact_class='milestones', keep_newest=1)]))
    result = finished(root)
    assert result['pruned_files'] == 2
    assert [p.name for p in (root / 'a').glob('dreamer*')] == ['dreamer_env_steps_2.pt']
    assert command('prune', '--run-dir', root) == {'pruned_files': 0}


def test_deadline_earlier_only(launch):
    root = launch([job('a', 'import time; time.sleep(60)')], deadline_epoch=time.time()+60)
    wait_for(lambda: status(root).get('phase') == 'running')
    epoch = int(time.time())
    assert command('set-deadline', '--run-dir', root, '--epoch', epoch)['deadline_epoch'] == epoch
    assert command('set-deadline', '--run-dir', root, '--epoch', epoch+100)['deadline_epoch'] == epoch
    assert finished(root)['stop_reason'] == 'deadline'


def test_disk_prune_before_stop(tmp_path):
    root = tmp_path
    directory = root / 'a'; directory.mkdir()
    for i in range(3): (directory / f'dreamer_env_steps_{i}.pt').write_bytes(b'data')
    pack = root / 'input.json'
    pack.write_text(json.dumps(dict(run_dir=str(root), jobs=[job('a', 'import time; time.sleep(60)')],
        disk_free_override_gb=0, stop_grace_seconds=.1, poll_interval_seconds=.02,
        artifacts=dict(classes=CLASSES, remote_min_free_gb=1,
                       remote_retention=[dict(artifact_class='milestones', keep_newest=1)]))))
    result = command('start', '--pack', pack, '--foreground')
    assert result['stop_reason'] == 'low_disk'
    assert result['pruned_files'] == 2
    assert len(list(directory.glob('dreamer*'))) == 1


def test_inventory_passes(launch):
    root = launch([job('ok', WRITE), job('bad', WRITE + '\nraise SystemExit(1)')], artifacts=dict(classes=CLASSES))
    finished(root)
    (root / 'bad/link.pt').symlink_to(root / 'bad/latest.pt')
    first = command('inventory', '--run-dir', root, '--pass-json', json.dumps(dict(classes=['telemetry', 'final'])))
    assert {e['path'] for e in first['entries']} == {'ok/train.log', 'bad/train.log', 'ok/latest.pt', 'bad/latest.pt'}
    assert all(e['size_bytes'] == (root / e['path']).stat().st_size for e in first['entries'])
    second = command('inventory', '--run-dir', root, '--pass-json', json.dumps(dict(classes=['milestones'], only_unfinished_jobs=True, keep_newest=1)))
    assert [(e['path'], e['size_bytes']) for e in second['entries']] == [('bad/dreamer_env_steps_2.pt', 4)]
    all_files = command('inventory', '--run-dir', root, '--pass-json', '{"classes":["*"]}')
    assert not any('link' in e['path'] for e in all_files['entries'])


def test_timeout_and_fail_fast(launch):
    root = launch([job('a', 'import time; time.sleep(60)', timeout_minutes=.002),
                   job('b', 'import time; time.sleep(60)')], max_parallel=1, fail_fast=True)
    result = finished(root)
    assert result['stop_reason'] == 'fail_fast'
    assert result['jobs'][0]['state'] == 'timed_out'
    assert result['jobs'][1]['started_at'] is None


@pytest.mark.parametrize('names', [('logs',), ('Seed', 'seed')])
def test_bad_names(tmp_path, names):
    pack = tmp_path / 'pack.json'; pack.write_text(json.dumps(dict(jobs=[job(n, 'pass') for n in names])))
    assert 'error' in command('start', '--pack', pack)


@pytest.mark.parametrize('member_type', ['traversal', 'symlink', 'hardlink', 'device'])
def test_snapshot_rejects_unsafe_members(tmp_path, member_type):
    snapshot = tmp_path / 'snapshot.tar'
    with tarfile.open(snapshot, 'w') as archive:
        member = tarfile.TarInfo('../escaped' if member_type == 'traversal' else 'unsafe')
        if member_type == 'symlink': member.type = tarfile.SYMTYPE; member.linkname = '/tmp'
        if member_type == 'hardlink': member.type = tarfile.LNKTYPE; member.linkname = '/tmp/file'
        if member_type == 'device': member.type = tarfile.CHRTYPE
        archive.addfile(member, io.BytesIO())
    pack = tmp_path / 'pack.json'
    pack.write_text(json.dumps(dict(run_dir=str(tmp_path / 'run'), snapshot_path=str(snapshot), jobs=[job('a', 'pass')])))
    assert 'error' in command('start', '--pack', pack, '--foreground')
    assert not (tmp_path / 'escaped').exists()


def test_stop_command(launch):
    root = launch([job('a', 'import time; time.sleep(60)')])
    wait_for(lambda: status(root).get('phase') == 'running')
    result = command('stop', '--run-dir', root, '--grace-seconds', 1)
    assert result['phase'] == 'finished'
    assert result['stop_reason'] == 'signal:TERM'


def test_missing_program_publishes_failure(launch):
    root = launch([dict(name='missing', argv=['/definitely/nonexistent/cloudpack-test-command'])])
    result = finished(root)
    assert result['stop_reason'] is None
    assert result['jobs'][0]['state'] == 'failed'


def load_supervisor():
    import importlib.util
    spec = importlib.util.spec_from_file_location('standalone_supervisor', SUPERVISOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_flat_layout_excludes_control_files_and_pruning(tmp_path):
    from cloudpack.artifacts import Inventory
    pack = tmp_path / 'pack.json'
    flat = job('flat', "from pathlib import Path; import sys; Path(sys.argv[1], 'output.txt').write_text('ok')")
    flat['job_dir'] = str(tmp_path)
    pack.write_text(json.dumps(dict(run_dir=str(tmp_path), jobs=[flat], poll_interval_seconds=.02,
        common_env={'API_KEY': 'secret'}, artifacts={'classes': [{'name': 'all', 'patterns': ['*']}]})))
    command('start', '--pack', pack, '--foreground')
    for name in ('deadline.json', '.deadline.lock', 'remote_runpod_job.json', 'multi_job_status.json'):
        (tmp_path / name).write_text('{}')
    (tmp_path / 'src').mkdir(); (tmp_path / 'src/source').write_text('source')
    (tmp_path / '.cloudpack').mkdir(); (tmp_path / '.cloudpack/secret').write_text('secret')
    raw = command('inventory', '--run-dir', tmp_path, '--pass-json', '{"classes":["*"]}')
    inventory = Inventory.from_mapping(raw)
    assert {e.path for e in inventory.entries} == {'output.txt', 'train.log', 'logs/setup.log'}
    canonical = tmp_path / '.cloudpack-pack.json'
    data = json.loads(canonical.read_text())
    data['artifacts']['remote_retention'] = [{'artifact_class': 'all', 'keep_newest': 0}]
    canonical.write_text(json.dumps(data))
    command('prune', '--run-dir', tmp_path)
    assert canonical.exists() and (tmp_path / 'supervisor.pid').exists() and (tmp_path / 'pack_status.json').exists()
    assert (tmp_path / 'src/source').exists()


def test_scan_tolerates_vanished_and_invalid_files(tmp_path, monkeypatch):
    module = load_supervisor()
    directory = tmp_path / 'job'; directory.mkdir()
    for name in ('keep', 'vanished', 'denied', 'bad\nname'): (directory / name).write_text('data')
    original = module.os.lstat
    def lstat(path, *args, **kwargs):
        if Path(path).name == 'vanished': raise FileNotFoundError(path)
        if Path(path).name == 'denied': raise PermissionError(path)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(module.os, 'lstat', lstat)
    data = dict(run_dir=str(tmp_path), jobs=[dict(name='job', job_dir=str(directory))])
    assert [e['path'] for e in module.scan(data)] == ['job/keep']
    assert module.prune(data) == 0


def test_running_job_with_temporary_and_control_filenames(launch):
    code = """from pathlib import Path
import sys,time
p=Path(sys.argv[1]); (p/'bad\\nname').write_text('data')
for i in range(400):
 f=p/'temporary'; f.write_text('x'); f.unlink(); time.sleep(.001)
"""
    result = finished(launch([job('a', code)]))
    assert result['jobs'][0]['exit_code'] == 0 and result['stop_reason'] is None


def test_immediate_status_stop_and_long_poll(launch):
    root = launch([job('a', 'import time; time.sleep(60)')], poll_interval_seconds=10.0)
    assert command('status', '--run-dir', root)['phase'] in ('starting', 'setup', 'running')
    started = time.monotonic()
    assert command('stop', '--run-dir', root, '--grace-seconds', .1)['phase'] == 'finished'
    assert time.monotonic() - started < 1.2


def test_stop_dead_supervisor_is_prompt(tmp_path):
    module = load_supervisor()
    root = tmp_path
    dead = subprocess.Popen([sys.executable, '-c', 'pass']); dead.wait()
    (root / 'supervisor.pid').write_text(json.dumps({'pid': dead.pid}))
    (root / '.cloudpack-pack.json').write_text(json.dumps(dict(run_dir=str(root), jobs=[job('a', 'pass')])))
    (root / 'pack_status.json').write_text(json.dumps({'phase': 'running'}))
    start = time.monotonic()
    assert command('stop', '--run-dir', root)['phase'] == 'running'
    assert time.monotonic() - start < 1


@pytest.mark.parametrize('damage', ['delete', 'null', 'corrupt', 'symlink'])
def test_deadline_damage_stops_gracefully(launch, damage, tmp_path):
    code = """import signal,time,sys
from pathlib import Path
def stop(signum, frame):
 Path(sys.argv[1], 'term_seen').write_text('yes')
 raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
Path(sys.argv[1], 'ready').touch()
time.sleep(60)
"""
    root = launch([job('a', code)])
    wait_for(lambda: (root / 'a/ready').exists())
    command('set-deadline', '--run-dir', root, '--epoch', int(time.time())+60)
    # A publish already in flight may follow a guard that ran before the
    # deadline was set. Two distinct publications guarantee a full guard tick.
    for _ in range(2):
        heartbeat = status(root)['heartbeat_at']
        wait_for(lambda: status(root).get('heartbeat_at', 0) > heartbeat)
    deadline = root / 'deadline.json'
    if damage == 'delete': deadline.unlink()
    elif damage == 'null': deadline.write_text('{"deadline_epoch":null}')
    elif damage == 'corrupt': deadline.write_text('{')
    else:
        deadline.unlink(); deadline.symlink_to(tmp_path / 'outside.json')
    result = finished(root)
    assert result['stop_reason'] == 'deadline'
    assert (root / 'a/term_seen').exists()


@pytest.mark.parametrize('payload', ['null', 'true', '"later"', 'NaN'])
def test_set_deadline_rejects_corrupt_previous(launch, payload):
    root = launch([job('a', 'pass')]); finished(root)
    (root / 'deadline.json').write_text('{"deadline_epoch":' + payload + '}')
    result = subprocess.run([sys.executable, str(SUPERVISOR), 'set-deadline', '--run-dir', str(root), '--epoch', '9999999999'], capture_output=True)
    assert result.returncode == 2 and 'error' in json.loads(result.stdout)


def test_tar_modes_scrubbed(tmp_path):
    module = load_supervisor()
    archive_path = tmp_path / 'archive.tar'
    with tarfile.open(archive_path, 'w') as archive:
        directory = tarfile.TarInfo('directory'); directory.type = tarfile.DIRTYPE; directory.mode = 0o7000
        archive.addfile(directory)
        member = tarfile.TarInfo('directory/file'); member.mode = 0o7000; member.size = 1
        archive.addfile(member, io.BytesIO(b'x'))
    module.extract(archive_path, tmp_path / 'out')
    assert (tmp_path / 'out/directory').stat().st_mode & 0o7777 == 0o700
    assert (tmp_path / 'out/directory/file').stat().st_mode & 0o7777 == 0o600


@pytest.mark.parametrize('field,value', [('max_parallel', True), ('threads_per_job', float('nan')),
    ('timeout_minutes', float('inf')), ('timeout_minutes', True), ('common_env', {'A': 1}),
    ('remote_retention', [{'artifact_class': 'bad', 'keep_newest': True}])])
def test_invalid_remote_config(tmp_path, field, value):
    module = load_supervisor()
    data = dict(jobs=[job('a', 'pass')])
    if field == 'timeout_minutes': data['jobs'][0][field] = value
    elif field == 'remote_retention': data['artifacts'] = {field: value}
    else: data[field] = value
    path = tmp_path / 'pack.json'; path.write_text(json.dumps(data))
    with pytest.raises(ValueError): module.config(path)


def test_missing_program_does_not_kill_sibling(launch):
    root = launch([job('ok', 'import time; time.sleep(.2)'), dict(name='missing', argv=['/does/not/exist'])])
    result = finished(root)
    assert [j['exit_code'] for j in result['jobs']] == [0, 127]
    assert command('status', '--run-dir', root)['phase'] == 'finished'


def test_non_object_pass_returns_json_error(launch):
    root = launch([job('a', 'pass')]); finished(root)
    result = subprocess.run([sys.executable, str(SUPERVISOR), 'inventory', '--run-dir', str(root), '--pass-json', '[]'], capture_output=True)
    assert result.returncode == 2 and 'error' in json.loads(result.stdout)


def test_concurrent_start_has_one_winner(tmp_path):
    pack = tmp_path / 'input.json'
    pack.write_text(json.dumps(dict(run_dir=str(tmp_path), jobs=[job('a', 'import time; time.sleep(60)')],
                                   poll_interval_seconds=.02, stop_grace_seconds=.1)))
    argv = [sys.executable, str(SUPERVISOR), 'start', '--pack', str(pack)]
    starters = [subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    try:
        outputs = [json.loads(p.communicate(timeout=5)[0]) for p in starters]
        assert sum(output.get('started', False) for output in outputs) == 1
        assert sorted(p.returncode for p in starters) == [0, 2]
    finally:
        command('stop', '--run-dir', tmp_path, '--grace-seconds', .1)


@pytest.mark.parametrize('grace', ['nan', 'inf', '-1'])
def test_invalid_stop_grace(launch, grace):
    root = launch([job('a', 'pass')]); finished(root)
    result = subprocess.run([sys.executable, str(SUPERVISOR), 'stop', '--run-dir', str(root), '--grace-seconds', grace], capture_output=True)
    assert result.returncode == 2 and 'error' in json.loads(result.stdout)


def test_stop_grace_overrides_long_configured_grace(launch):
    root = launch([job('a', "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)")],
                  stop_grace_seconds=30, poll_interval_seconds=.02)
    wait_for(lambda: status(root).get('jobs', [{}])[0].get('last_line') == 'ready')
    start = time.monotonic()
    result = command('stop', '--run-dir', root, '--grace-seconds', .1)
    assert time.monotonic() - start < 1
    assert result['phase'] == 'finished'


def test_thread_count_uses_actual_job_count(launch):
    root = launch([job('a', "import os; print(os.environ['TEST_THREADS'])")], max_parallel=100000,
                  thread_env_vars=['TEST_THREADS'])
    result = finished(root)
    assert result['jobs'][0]['last_line'] == str(max(1, min(4, os.cpu_count() or 1)))


def test_deadline_cannot_be_extended_by_external_rewrite(launch):
    root = launch([job('a', 'import time; time.sleep(60)')])
    deadline = time.time() + .5
    (root / 'deadline.json').write_text(json.dumps({'deadline_epoch': deadline}))
    heartbeat = status(root)['heartbeat_at']
    wait_for(lambda: status(root).get('heartbeat_at', 0) > heartbeat + .05)
    (root / 'deadline.json').write_text(json.dumps({'deadline_epoch': deadline + 60}))
    assert finished(root)['stop_reason'] == 'deadline'


def test_global_stop_does_not_extend_job_timeout_grace(launch):
    root = launch([job('a', "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
                       timeout_minutes=.002)], stop_grace_seconds=.4)
    wait_for(lambda: status(root).get('jobs', [{}])[0].get('state') == 'timed_out')
    time.sleep(.25)
    start = time.monotonic()
    command('stop', '--run-dir', root, '--grace-seconds', .4)
    assert time.monotonic() - start < .35
