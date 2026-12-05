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
        data = dict(run_dir=str(root), jobs=jobs, poll_interval_seconds=.02, stop_grace_seconds=.1, **options)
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
    assert result['stop_reason'] == 'supervisor_error'
    assert result['jobs'][0]['state'] == 'failed'
