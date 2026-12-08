"""PR 3 offline integration: real detached supervisor, fake billing API."""
from dataclasses import asdict, replace
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
import urllib.error

import pytest
from cloudpack.artifacts import builtin_policy
from cloudpack.cli import main
from cloudpack.lifecycle import RunController, SupervisorClient, json_value
from cloudpack.manifest import RunLedger
from cloudpack.providers.base import *
from cloudpack.providers.fake import FakeProvider
from cloudpack.providers.runpod import RunPodProvider
from cloudpack.security import SecurityPolicy, SecretRegistry
from cloudpack.spec import *
from cloudpack.transport.local import LocalTransport
from cloudpack.transport.ssh import OpenSshTransport


@pytest.fixture
def rig(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    (repo / 'hello.txt').write_text('snapshot')
    subprocess.run(['git', '-C', str(repo), 'add', 'hello.txt'], check=True)
    key = tmp_path / 'key.pub'
    key.write_text('ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA')
    remote = tmp_path / 'remote'
    transport = LocalTransport(remote)
    artifacts = replace(builtin_policy('essential', classes=(ArtifactClass('telemetry', ('train.log', 'logs/*')),
        ArtifactClass('final', ('final.txt',)), ArtifactClass('milestones', ('step*',)))), local_min_free_gb=0, remote_min_free_gb=0)
    spec = RunSpec('trial', 'test', 'fake', {}, 'image', FallbackPolicy('SECURE', 1, (ResourceRung('GPU'),)),
        BudgetPolicy(20, 1, sync_reserve_minutes=1), PackSpec((JobSpec('one', (sys.executable, '-c', 'print("hello")')),), stop_grace_seconds=.1),
        artifacts, SecurityPolicy(), RemoteLayout(str(remote), str(remote / 'run')), repo, tmp_path / 'out', ssh_public_key=key)
    ledger = RunLedger(tmp_path / 'ledger.jsonl')
    return spec, FakeProvider(), transport, ledger


def controller(rig, **kw):
    s, p, t, l = rig
    return RunController(s, p, t, ledger=l, poll_interval=.02, console=lambda _: None, **kw)


@pytest.mark.parametrize('mode,status,code', [('ok','succeeded',0), ('partial','partial',1), ('setup','setup_failed',3), ('fail','failed',1)])
def test_real_supervisor_lifecycle(rig, mode, status, code):
    s,p,t,l = rig
    if mode == 'partial':
        s = replace(s, pack=replace(s.pack, jobs=(*s.pack.jobs, JobSpec('two',(sys.executable,'-c','raise SystemExit(7)')))))
    if mode == 'fail':
        s = replace(s, pack=replace(s.pack, jobs=(JobSpec('one',(sys.executable,'-c','raise SystemExit(7)')),)))
    if mode == 'setup':
        s = replace(s, pack=replace(s.pack, setup=((sys.executable,'-c','raise SystemExit(9)'),)))
    result = controller((s,p,t,l)).run()
    assert (result.status,result.exit_code) == (status,code), result.manifest
    assert result.manifest['teardown_verified'] is True
    assert (Path(s.layout.run_dir) / 'pack.json').stat().st_mode & 0o777 == 0o600
    assert not p.list_instances() and not l.open_entries()
    assert (s.local_output_dir / ('logs/setup.log' if mode == 'setup' else 'one/train.log')).exists()


@pytest.mark.parametrize('when,damage', [
    ('status', 'empty'), ('status', 'invalid'), ('status', 'list'), ('status', 'bad-events'),
    ('status', 'encoding'), ('status', 'unreadable'), ('status', 'deleted'), ('start', 'invalid'),
])
def test_mid_run_manifest_damage_recovers_and_tears_down(rig, when, damage):
    spec, provider, transport, ledger = rig
    job = JobSpec('one', (sys.executable, '-c', 'import time; print("hi"); time.sleep(.3)'))
    spec = replace(spec, pack=replace(spec.pack, jobs=(job,)))
    path = spec.local_output_dir / 'remote_runpod_job.json'
    run = transport.run
    damaged = False

    def observe(argv, **kwargs):
        nonlocal damaged
        response = run(argv, **kwargs)
        if when in argv and not damaged:
            assert provider.list_instances(spec.name_prefix) and ledger.open_entries()
            damaged = True
            if damage == 'unreadable':
                path.chmod(0)
            elif damage == 'deleted':
                path.unlink()
            else:
                path.write_bytes({'empty': b'', 'invalid': path.read_bytes() + b'\n# note to self',
                                  'list': b'[]', 'bad-events': b'{"events":null}', 'encoding': b'\xff'}[damage])
        return response

    transport.run = observe
    result = controller((spec, provider, transport, ledger)).run()
    assert damaged and (result.status, result.exit_code) == ('succeeded', 0)
    persisted = json.loads(path.read_text())
    assert persisted == result.manifest
    assert persisted['spec']['run_name'] == spec.run_name and persisted['instance']['id']
    assert persisted['events'][0]['state'] == 'PLAN' and persisted['events'][-1]['state'] == 'AUDIT'
    assert persisted['sync_checksum_verified'] and persisted['teardown_verified']
    assert persisted['audit']['active_count'] == len(provider.list_instances(spec.name_prefix)) == 0
    assert len(ledger.open_entries()) == 0


def test_persistent_manifest_errors_still_stop_sync_destroy_and_audit(rig, monkeypatch):
    spec, provider, transport, ledger = rig
    job = JobSpec('one', (sys.executable, '-c', 'import time; print("running", flush=True); time.sleep(60)'))
    spec = replace(spec, pack=replace(spec.pack, jobs=(job,)))
    c = controller((spec, provider, transport, ledger))
    run = transport.run
    commands = []

    def fail(*args, **kwargs):
        raise RuntimeError('injected manifest failure')

    def observe(argv, **kwargs):
        response = run(argv, **kwargs)
        if 'status' in argv and json.loads(response.stdout)['phase'] == 'running':
            monkeypatch.setattr(c.manifest, 'event', fail)
            monkeypatch.setattr(c.manifest, 'update', fail)
            c.stop_at = 0
        commands.append(argv)
        return response

    transport.run = observe
    result = c.run()
    assert (result.status, result.exit_code) == ('budget_stopped', 1)
    assert any('stop' in argv for argv in commands)
    assert (spec.local_output_dir / 'one/train.log').is_file()
    assert c.state == 'AUDIT' and not provider.list_instances() and not ledger.open_entries()


@pytest.mark.parametrize('kind', ['balance', 'disk', 'snapshot', 'active', 'volume'])
def test_refusals_create_nothing(rig, monkeypatch, kind):
    s,p,t,l = rig
    if kind == 'balance': p.balance_usd = 0
    if kind == 'disk': monkeypatch.setattr('cloudpack.lifecycle.check_local_disk_preflight', lambda *a, **k: False)
    if kind == 'snapshot': monkeypatch.setattr('cloudpack.lifecycle.create_source_archive', lambda *a, **k: (_ for _ in ()).throw(ValueError('bad snapshot')))
    if kind == 'active': p.instances['other'] = Instance('other', 'test-other', 'running', 1, {})
    if kind == 'volume': s = replace(s, pack=replace(s.pack, remote_disk_estimate_gb=999))
    result = controller((s,p,t,l)).run()
    assert result.exit_code == 2
    assert not any(c[0] == 'create' for c in p.calls)
    assert not l.open_entries()


@pytest.mark.parametrize('error', [CapacityUnavailable, PriceCeilingExceeded, InsufficientFunds, AuthError, InvalidRequest])
def test_provision_errors(rig, error):
    s,p,t,l=rig
    p.errors['GPU'] = __import__('collections').deque([error('secret123')])
    redactor = SecretRegistry(['secret123'])
    result=controller(rig,redactor=redactor).run()
    assert result.exit_code == 3
    assert not l.open_entries()
    assert 'secret123' not in json.dumps(result.manifest)


def test_ladder_capacity_then_success(rig):
    s,p,t,l=rig
    s=replace(s,fallback=replace(s.fallback,ladder=(ResourceRung('GPU',volume_gb=80),ResourceRung('GPU'))))
    p.errors[('GPU',80)]=__import__('collections').deque([CapacityUnavailable('stock')])
    assert controller((s,p,t,l)).run().exit_code == 0
    assert len([c for c in p.calls if c[0]=='create'])==2


@pytest.mark.parametrize('failure', ['connect','sync','destroy','malicious','transient','lost'])
def test_infrastructure_failures(rig, failure):
    s,p,t,l=rig
    if failure=='destroy': p.destroy_errors.extend([ProviderError('fail')]*8)
    original=t.run
    count=[0]
    def run(argv,**kw):
        if 'status' in argv:
            count[0]+=1
            if failure=='lost' or (failure=='transient' and count[0]==1): raise OSError('ssh disconnected')
        if 'inventory' in argv and failure=='malicious':
            from cloudpack.transport.base import CommandResult
            return CommandResult(0,json.dumps({'entries':[{'path':'../escape','job':'one','size_bytes':1}]}),'')
        return original(argv,**kw)
    t.run=run
    def hook(op):
        if (failure=='connect' and op=='wait_ready') or (failure=='sync' and op=='download'): raise OSError('injected')
    t.failure_hook=hook
    c=controller(rig,ssh_unreachable_grace=.03)
    if failure=='destroy': c.sleep=lambda _: None
    result=c.run()
    assert result.exit_code == (0 if failure=='transient' else 4 if failure=='destroy' else 3), result.manifest
    assert bool(l.open_entries()) == (failure=='destroy')
    if failure=='destroy': p.destroy_errors.clear(); p.destroy(c.instance.id)
    if failure=='lost':
        # The real local subprocess cannot be terminated by FakeProvider's simulated API.
        c.supervisor.stop(grace_seconds=.1)


@pytest.mark.parametrize('sig', [signal.SIGINT,signal.SIGTERM,signal.SIGHUP])
def test_operator_signal_stops_real_child(rig,sig):
    s,p,t,l=rig
    s=replace(s,pack=replace(s.pack,jobs=(JobSpec('one',(sys.executable,'-c','import time; time.sleep(60)')),)))
    c=controller((s,p,t,l))
    original=t.run
    def run(argv,**kw):
        result=original(argv,**kw)
        if 'status' in argv and not c.signals: c._signal(sig)
        return result
    t.run=run
    result=c.run()
    assert (result.status,result.exit_code)==('interrupted',130)
    assert not l.open_entries()


def test_http_errors_and_verified_cost():
    for status,body,kind in [(401,'denied',AuthError),(403,'denied',AuthError),(400,'out of stock',CapacityUnavailable),
                            (400,'insufficient funds',InsufficientFunds),(400,'bad field',InvalidRequest),(500,'broken',ProviderError)]:
        def opener(req,timeout): raise urllib.error.HTTPError(req.full_url,status,'reason',{},io.BytesIO(body.encode()))
        with pytest.raises(kind): RunPodProvider('secret',opener=opener).list_instances()
    class Response(io.BytesIO): status=200
    p=RunPodProvider('secret',opener=lambda *a,**k:Response(b'[{"id":"pod1","name":"test","cost":0.89}]'))
    assert p.list_instances()[0].hourly_usd==.89
    assert p.get_balance() is None
    boot=p.boot_command(120)
    assert '/run/cloudpack-deadline' in boot and 'runpodctl remove pod' in boot and '*[!0-9]*' in boot


def test_ssh_argv_and_permissions(tmp_path):
    key=tmp_path/'key';key.write_text('private');key.chmod(0o600)
    calls=[]
    def runner(argv,**kw):
        calls.append(argv)
        if argv[0] == 'rsync' and '--files-from=' in ' '.join(argv):
            (Path(argv[-1]) / 'one.txt').write_text('ok')
        return SimpleNamespace(returncode=0,stdout='openrsync',stderr='')
    t=OpenSshTransport(SshEndpoint('127.0.0.1'),key,run_dir=tmp_path,runner=runner)
    assert (tmp_path/'known_hosts').stat().st_mode & 0o777==0o600
    t.run(['printf','a; touch /tmp/unsafe'],timeout_s=2)
    assert "'a; touch /tmp/unsafe'" in calls[-1][-1]
    (tmp_path/'one.txt').write_text('ok')
    t.download('/workspace/run',tmp_path,files=['one.txt'],timeout_s=7)
    cmd=calls[-1]
    assert '--partial' in cmd and '--no-links' in cmd and '--timeout=7' in cmd
    assert any(v.startswith('--files-from=') for v in cmd)


def test_cli_plan_audit_reap(rig,capsys):
    s,p,t,l=rig
    spec=json_value(asdict(replace(s,budget=replace(s.budget,assumed_balance_usd=100))))
    assert main(['plan','--spec',json.dumps(spec)],provider=p,ledger=l)==0
    assert not p.calls
    p.instances['ours']=Instance('ours','test-trial','running',1,{})
    p.instances['outside']=Instance('outside','different','running',1,{})
    args=['--provider','runpod','--prefix','test']
    assert main(['audit',*args],provider=p,ledger=l)==1
    assert main(['reap',*args],provider=p,ledger=l)!=0
    assert main(['reap',*args,'--yes'],provider=p,ledger=l)==0
    assert p.get('ours').status=='running'
    l.intent('trial','runpod','test-trial',20);l.created('trial','ours',1)
    assert main(['reap',*args,'--yes'],provider=p,ledger=l)==0
    assert main(['audit',*args],provider=p,ledger=l)==0
    assert p.get('outside').status=='running'


def test_overpriced_created_instance_destroyed_before_next(rig):
    s,p,t,l=rig
    s=replace(s,fallback=replace(s.fallback,ladder=(ResourceRung('GPU',volume_gb=80),ResourceRung('GPU'))))
    original=p.create
    count=[0]
    def create(req):
        value=original(req);count[0]+=1
        return replace(value,hourly_usd=2) if count[0]==1 else value
    p.create=create
    result=controller((s,p,t,l)).run()
    assert result.exit_code==0 and count[0]==2
    assert [c[0] for c in p.calls if c[0] in ('create','destroy')]==['create','destroy','create','destroy']
    assert not l.open_entries()


def test_missing_create_id_reconciles_and_destroys(rig):
    s,p,t,l=rig
    original=p.create
    p.create=lambda req:replace(original(req),id='')
    result=controller(rig).run()
    assert result.exit_code==3 and result.manifest['teardown_verified']
    assert not p.list_instances() and not l.open_entries()


def test_retry_ladder_with_injected_clock(rig):
    s,p,t,l=rig
    s=replace(s,fallback=replace(s.fallback,on_exhausted='retry',retry_interval_seconds=1,retry_budget_minutes=.02))
    p.errors['GPU']=__import__('collections').deque([CapacityUnavailable('stock'),CapacityUnavailable('stock')])
    now=[time.time()]
    c=controller((s,p,t,l),clock=lambda:now[0],sleep=lambda seconds:now.__setitem__(0,now[0]+seconds))
    result=c.run()
    assert result.exit_code==3
    assert len([c for c in p.calls if c[0]=='create'])==2


@pytest.mark.parametrize('mode', ['budget','low_disk','second_signal','teardown_signal','sync_disk','optional_disk'])
def test_remaining_failure_matrix(rig,monkeypatch,mode):
    s,p,t,l=rig
    if mode=='budget':
        s=replace(s,pack=replace(s.pack,jobs=(JobSpec('one',(sys.executable,'-c','import time; time.sleep(60)')),)))
    if mode=='low_disk': s=replace(s,artifacts=replace(s.artifacts,remote_min_free_gb=1e12))
    if mode=='optional_disk': s=replace(s,artifacts=replace(s.artifacts,passes=(SyncPass(('telemetry',),required=False),)))
    c=controller((s,p,t,l))
    if mode in ('sync_disk','optional_disk'): monkeypatch.setattr('cloudpack.lifecycle.check_disk_fit',lambda *a,**k:False)
    original=t.run
    def run(argv,**kw):
        result=original(argv,**kw)
        if 'status' in argv and mode=='budget': c.stop_at=0
        return result
    t.run=run
    download=t.download
    def transfer(*args,**kw):
        if mode=='second_signal':
            c._signal(signal.SIGINT);c._signal(signal.SIGINT)
        return download(*args,**kw)
    t.download=transfer
    destroy=p.destroy
    def remove(i):
        if mode=='teardown_signal':c._signal(signal.SIGTERM)
        destroy(i)
    p.destroy=remove
    result=c.run()
    expected={'budget':('budget_stopped',1),'low_disk':('failed',1),'second_signal':('interrupted',130),
              'teardown_signal':('interrupted',130),'sync_disk':('sync_failed',3),'optional_disk':('succeeded',0)}
    assert (result.status,result.exit_code)==expected[mode],result.manifest
    assert not l.open_entries()


def test_supervisor_json_cap_and_exit_validation(rig):
    from cloudpack.transport.base import CommandResult
    s,p,t,l=rig
    client=SupervisorClient(t,'/supervisor.py','/run',security=replace(s.security,max_status_bytes=8))
    t.run=lambda *a,**k:CommandResult(0,'{"large":true}','')
    with pytest.raises(ValueError,match='size cap'):client.status()
    t.run=lambda *a,**k:CommandResult(1,'{}','private-secret')
    client.redactor.register('private-secret')
    with pytest.raises(RuntimeError,match='redacted'):client.status()


def test_gpu_query_is_bounded_and_optional(monkeypatch):
    from cloudpack.remote import supervisor
    def run(argv,**kw):
        assert kw['timeout']==1
        return SimpleNamespace(returncode=0,stdout='25\n80\n')
    monkeypatch.setattr(supervisor.subprocess,'run',run)
    assert supervisor.gpu_utilization()==[25,80]
    monkeypatch.setattr(supervisor.subprocess,'run',lambda *a,**k:(_ for _ in ()).throw(FileNotFoundError()))
    assert supervisor.gpu_utilization()==[]


def test_signal_after_remote_create_before_response_reconciles(rig):
    s,p,t,l=rig
    c=controller(rig)
    create=p.create
    def interrupted(req):
        create(req)
        c._signal(signal.SIGHUP)
    p.create=interrupted
    result=c.run()
    assert result.exit_code==130 and result.manifest['teardown_verified']
    assert not p.list_instances() and not l.open_entries()


def test_provider_create_payload_uses_rest_v2_and_ttl(rig):
    s,p,t,l=rig
    calls=[]
    class Response(io.BytesIO):status=201
    def opener(req,timeout):
        calls.append(json.loads(req.data))
        return Response(b'{"id":"pod1","name":"test-trial","cost":0.89}')
    provider=RunPodProvider('secret',opener=opener)
    request=InstanceRequest('test-trial',s.fallback.ladder[0],'SECURE','image',{},s.ssh_public_key.read_text(),120)
    assert provider.create(request).hourly_usd==.89
    payload=calls[0]
    assert payload['cloud']=='SECURE' and payload['gpu']['id']=='GPU'
    assert '120' in payload['cmd'][0] and 'sleep infinity' in payload['cmd'][0]
    assert '00-cloudpack.conf' in payload['cmd'][0]


def test_unledgered_reap_and_audit_reconciliation(rig):
    s,p,t,l=rig
    l.intent('absent','runpod','test-absent',10);l.created('absent','gone',1)
    assert main(['audit','--prefix','test'],provider=p,ledger=l)==0
    assert not l.open_entries()
    p.instances['new']=Instance('new','test-new','running',1,{})
    assert main(['reap','--prefix','test','--include-unledgered','--yes'],provider=p,ledger=l)==0
    assert not p.list_instances()


def test_boot_deadline_atomic_replacement(tmp_path, monkeypatch):
    from cloudpack.remote import supervisor
    root = tmp_path / 'run'; root.mkdir()
    pack = dict(run_dir=str(root), jobs=[dict(name='one', argv=['true'], job_dir=str(root/'one'))], deadline_epoch=100)
    (root/'.cloudpack-pack.json').write_text(json.dumps(pack))
    boot = tmp_path/'boot-deadline'; boot.write_text('500')
    real_path = Path
    monkeypatch.setattr(supervisor, 'Path', lambda value: boot if value == '/run/cloudpack-deadline' else real_path(value))
    real_replace, real_fsync = os.replace, os.fsync
    operations = []
    def fsync(fd):
        operations.append('fsync'); real_fsync(fd)
    def replace_file(source, destination):
        if destination == boot:
            assert boot.read_text() == '500'
            assert Path(source).parent == boot.parent
            assert Path(source).read_text() == '200'
            assert operations[-1] == 'fsync'
            operations.append('boot-replace')
        real_replace(source, destination)
    monkeypatch.setattr(supervisor.os, 'replace', replace_file)
    monkeypatch.setattr(supervisor.os, 'fsync', fsync)
    monkeypatch.setattr(sys, 'argv', ['supervisor', 'set-deadline', '--run-dir', str(root), '--epoch', '200'])
    assert supervisor.main()['deadline_epoch'] == 100
    assert boot.read_text() == '200' and 'boot-replace' in operations


def test_nullable_provider_fields_and_zero_cost_list():
    p = RunPodProvider('key')
    rows = [dict(id='other',name='unrelated',status='EXITED',cost=0),
            dict(id=None,podId='p1',name='test-a',desiredStatus=None,status='RUNNING',costPerHr=None,cost=.89),
            dict(id='gone',name='test-gone',status='TERMINATED',cost=-1),
            dict(id='zero',name='test-zero',status='EXITED',cost=0)]
    p.request = lambda *a: rows
    result = p.list_instances('test')
    assert [(i.id,i.status,i.hourly_usd) for i in result] == [('p1','running',.89),('zero','exited',0)]
    assert len(p.list_instances()) == 3
    for bad in (-1, float('nan'), float('inf'), '0.89', True):
        with pytest.raises(ProviderError): p._instance(dict(cost=bad))


@pytest.mark.parametrize('status,kind', [(402,InsufficientFunds),(429,ProviderError),(401,AuthError)])
def test_provider_headers_bodyless_http_and_status_classes(status,kind):
    def opener(req,timeout):
        assert req.get_header('User-agent') == 'cloudpack/0.1'
        raise urllib.error.HTTPError(req.full_url,status,'bodyless',{},None)
    with pytest.raises(kind) as caught: RunPodProvider('key',opener=opener).list_instances()
    assert type(caught.value) is kind


def test_boot_install_and_hardening_order():
    command = RunPodProvider.boot_command(120)
    assert command.index('cloudpack-deadline') < command.index('apt-get')
    assert 'command -v sshd' in command and 'command -v rsync' in command
    assert 'openssh-server rsync' in command and 'ssh-keygen -A' in command
    assert command.index('ssh-keygen -A') < command.index('/usr/sbin/sshd')
    assert 'X11Forwarding no' in command
    subprocess.run(['bash','-n','-c',command],check=True)


@pytest.mark.parametrize('key', ['', '  ', '\t'])
def test_blank_api_key_never_opens_http(key):
    def opener(*a,**k): pytest.fail('network attempted')
    with pytest.raises(AuthError): RunPodProvider(key,opener=opener).list_instances()


def test_delete_404_and_terminal_endpoint(monkeypatch):
    def opener(req,timeout): raise urllib.error.HTTPError(req.full_url,404,'gone',{},None)
    RunPodProvider('key',opener=opener).destroy('gone')
    p = RunPodProvider('key')
    monkeypatch.setattr('cloudpack.providers.runpod.time.sleep',lambda _:pytest.fail('terminal status polled'))
    for state in ('error','terminated','exited'):
        p.get = lambda _, state=state: Instance('pod','name',state,.5,{})
        with pytest.raises(ProviderError,match='terminal'): p.wait_endpoint('pod')


def prepared_controller(rig):
    from cloudpack.manifest import JsonManifestStore
    c = controller(rig)
    c.spec.local_output_dir.mkdir(parents=True,exist_ok=True)
    c.manifest = JsonManifestStore(c.spec.local_output_dir/'remote_runpod_job.json')
    c.status,c.code = 'running',0
    c.ttl_at = c.clock()+600
    return c


def test_periodic_refresh_growing_logs_and_interrupt(rig):
    from cloudpack.artifacts import Inventory, InventoryEntry
    c = prepared_controller(rig)
    policy = replace(c.spec.artifacts,passes=(SyncPass(('telemetry',),required=False),),on_required_sync_failure='hold')
    c.supervisor = SimpleNamespace(inventory=lambda **kwargs:Inventory((InventoryEntry('one/train.log',1,'one',relpath='train.log'),)))
    sizes = iter((2,4)); downloads=[]
    def download(*a,**k):
        downloads.append(k['files'])
        path=Path(a[1])/'one/train.log';path.parent.mkdir(exist_ok=True)
        path.write_text('x'*next(sizes))
    c.transport.download=download
    c.sleep=lambda _:pytest.fail('periodic sync entered hold')
    for size in (2,4):
        c._sync(policy,during_run=True)
        assert (c.spec.local_output_dir/'one/train.log').stat().st_size==size
        assert (c.state,c.status,c.code)==('EXECUTE','running',0)
    assert downloads==[['one/train.log']]*2
    c.supervisor.inventory=lambda sync_pass=None:(_ for _ in ()).throw(OSError('temporary'))
    c._sync(policy,during_run=True)
    assert (c.state,c.status,c.code)==('EXECUTE','running',0)
    from cloudpack.lifecycle import RunInterrupted
    with pytest.raises(RunInterrupted):c._signal(signal.SIGINT)


@pytest.mark.parametrize('where', ['entry','error','hold'])
def test_second_signal_all_sync_windows(rig,where):
    c=prepared_controller(rig); c.signals=[signal.SIGINT]
    c.supervisor=SimpleNamespace(inventory=lambda:(_ for _ in ()).throw(OSError('offline')))
    original=c.event
    def event(state,**kw):
        original(state,**kw)
        if (where=='entry' and 'error' not in kw) or (where=='error' and 'error' in kw):c._signal(signal.SIGINT)
    c.event=event
    if where=='hold':
        c.signals=[]
        def sleep(_):
            c._signal(signal.SIGINT);c._signal(signal.SIGINT)
        c.sleep=sleep
    c._sync(replace(c.spec.artifacts,on_required_sync_failure='hold'))
    assert (c.status,c.code)==('interrupted',130)


@pytest.mark.parametrize('interrupted', [False,True])
def test_failed_inventory_holds_once_or_not_at_all(rig,interrupted):
    c=prepared_controller(rig)
    c.supervisor=SimpleNamespace(inventory=lambda:(_ for _ in ()).throw(OSError('offline')))
    sleeps=[];c.sleep=sleeps.append
    if interrupted:c.signals=[signal.SIGINT]
    c._sync(replace(c.spec.artifacts,on_required_sync_failure='hold',hold_minutes=2))
    assert sleeps==([] if interrupted else [120])
    assert c.code==3


@pytest.mark.parametrize('bad_key', ['public','missing_private','permissive_private'])
def test_ssh_key_preflight_refusal_before_create(rig,bad_key):
    s,p,t,l=rig
    if bad_key=='public':s.ssh_public_key.write_text('invalid')
    else:
        private=s.repo_root.parent/'private'
        if bad_key=='permissive_private':private.write_text('key');private.chmod(0o644)
        s=replace(s,ssh_private_key=private)
        t=None
    result=controller((s,p,t,l)).run()
    assert result.exit_code==2 and not any(call[0]=='create' for call in p.calls)


def test_quote_and_actual_budget_tightening(rig,tmp_path,monkeypatch):
    s,p,t,l=rig
    s=replace(s,budget=BudgetPolicy(120,1,sync_reserve_minutes=1),
              fallback=replace(s.fallback,ladder=(ResourceRung('GPU',declared_hourly_usd=.2),)))
    p.quote=lambda *a:.5
    c=prepared_controller((s,p,t,l));c.clock=lambda:100
    directory=tmp_path/'stage';directory.mkdir()
    archive,runnable,report=c.preflight(directory)
    assert report['budget_plans'][0]['hourly_usd']==.5
    p.hourly_usd=.9
    rung=c._provision(runnable)
    from datetime import datetime, timezone
    actual = c.manifest.snapshot()['budget_plan']
    assert actual['price_source'] == 'observed' and actual['prices_as_of'] == datetime.now(timezone.utc).date().isoformat()
    assert c.ttl_at==pytest.approx(100+1/.9*3600)
    assert c.stop_at==pytest.approx(c.ttl_at-60)
    deadlines=[]
    monkeypatch.setattr('cloudpack.lifecycle.SupervisorClient',lambda *a,**k:SimpleNamespace(
        start=lambda _:None,set_deadline=deadlines.append))
    c.poll_interval=30
    c._upload(archive,directory,rung)
    assert deadlines==[c.ttl_at]
    pack=json.loads((directory/'pack.json').read_text())
    assert pack['poll_interval_seconds']==5
    assert pack['jobs'][0]['job_dir']==s.layout.run_dir+'/one'
    c._destroy(c.instance)


def test_actual_budget_refusal_destroys_created_instance(rig,tmp_path):
    s,p,t,l=rig
    s=replace(s,budget=BudgetPolicy(120,1,sync_reserve_minutes=1),pack=replace(s.pack,expected_minutes=90))
    p.quote=lambda *a:.5
    p.hourly_usd=.9
    result=controller((s,p,t,l)).run()
    assert result.exit_code==3 and not p.list_instances() and not l.open_entries()


@pytest.mark.parametrize('unverified', [False,True])
def test_final_manifest_enospc_returns_result(rig,monkeypatch,unverified):
    from cloudpack.manifest import JsonManifestStore
    original=JsonManifestStore.update
    def update(self,**kw):
        if 'exit_code' in kw:raise OSError('ENOSPC')
        return original(self,**kw)
    monkeypatch.setattr(JsonManifestStore,'update',update)
    s,p,t,l=rig
    t.failure_hook=lambda op:(_ for _ in ()).throw(OSError('connect')) if op=='wait_ready' else None
    if unverified:p.destroy_errors.extend([ProviderError('fail')]*8)
    c=controller(rig);c.sleep=lambda _:None
    result=c.run()
    assert result.exit_code==(4 if unverified else 3)
    p.destroy_errors.clear()
    if c.instance:p.destroy(c.instance.id)


def test_supervisor_stdout_error_is_preserved_and_redacted(rig):
    from cloudpack.transport.base import CommandResult
    s,p,t,l=rig
    t.run=lambda *a,**k:CommandResult(2,'{"error":"secret-value missing file"}','')
    client=SupervisorClient(t,'supervisor.py','/run',redactor=SecretRegistry(['secret-value']))
    with pytest.raises(RuntimeError,match='missing file') as error:client.status()
    assert str(error.value) == '<redacted> missing file'


@pytest.mark.parametrize('prior_signal',[False,True])
def test_keep_hold_is_skipped_or_interruptible(rig,prior_signal):
    s,p,t,l=rig;s=replace(s,keep_instance_minutes=10)
    c=controller((s,p,t,l));original=c._execute
    def execute():
        original()
        if prior_signal:c.signals=[signal.SIGINT]
    c._execute=execute
    holds=[];sleep=c.sleep
    def wait(seconds):
        if c.state=='HOLD':
            holds.append(seconds);c._signal(signal.SIGINT)
        else:sleep(seconds)
    c.sleep=wait
    result=c.run()
    assert result.exit_code==130 and not l.open_entries()
    assert bool(holds)==(not prior_signal)


def test_reap_retries_and_skips_malformed_timestamps(rig,monkeypatch):
    s,p,t,l=rig
    for i,created in enumerate(('nonsense','2020-01-01T00:00:00',3)):
        p.instances[str(i)]=Instance(str(i),'test-bad'+str(i),'running',1,{'createdAt':created})
    p.instances['good']=Instance('good','test-good','running',1,{'createdAt':'2020-01-01T00:00:00Z'})
    removed=[];destroy=p.destroy
    def slow_destroy(i):
        removed.append(i)
        if len(removed)>1:destroy(i)
    p.destroy=slow_destroy
    sleeps=[];monkeypatch.setattr('cloudpack.cli.time.sleep',sleeps.append)
    assert main(['reap','--prefix','test','--include-unledgered','--yes','--older-than','1'],provider=p,ledger=l)==0
    assert removed==['good','good'] and sleeps==[1]
    assert len(p.list_instances())==3


def test_ssh_empty_comment_guard_mode_and_probe_cache(tmp_path):
    key=tmp_path/'key';key.write_text('private');key.chmod(0o600)
    calls=[]
    def runner(argv, **kwargs):
        calls.append(argv)
        if any(arg.startswith('--files-from=') for arg in argv):
            (Path(argv[-1]) / 'file').write_text('data')
        return SimpleNamespace(returncode=0,stdout='--protect-args',stderr='')
    with pytest.raises(ValueError,match='host_key_mode'):
        OpenSshTransport(SshEndpoint('127.0.0.1'),key,run_dir=tmp_path,host_key_mode='typo',runner=runner)
    transport=OpenSshTransport(SshEndpoint('127.0.0.1'),key,run_dir=tmp_path,runner=runner)
    assert transport.download('/remote',tmp_path,files=[]).files==() and calls==[]
    for name in ('#comment',';comment'):
        with pytest.raises(ValueError):transport.download('/remote',tmp_path,files=[name])
    (tmp_path/'file').write_text('data')
    for _ in range(2):transport.download('/remote',tmp_path,files=['file'])
    assert sum('--help' in call for call in calls)==1


def test_manifest_symlink_refused_without_reading(rig,tmp_path):
    s,p,t,l=rig;s.local_output_dir.mkdir()
    target=tmp_path/'invalid';target.write_text('not json')
    (s.local_output_dir/'remote_runpod_job.json').symlink_to(target)
    assert controller(rig).run().exit_code==2 and target.read_text()=='not json'


def test_no_telemetry_fallback_and_empty_sync(rig):
    from cloudpack.artifacts import Inventory
    c=prepared_controller(rig)
    c.supervisor=SimpleNamespace(inventory=lambda **kwargs:Inventory(()))
    c.transport.download=lambda *a,**k:pytest.fail('empty transfer')
    c._sync();assert c.code==0
    calls=[]
    def inventory(**kwargs):calls.append(1);raise OSError('offline')
    c.supervisor.inventory=inventory
    c._sync(replace(c.spec.artifacts,classes=(ArtifactClass('final',('final.txt',)),),
                    passes=(SyncPass(('final',)),),remote_retention=()))
    assert c.code==3 and calls==[1]


def test_remote_deadline_maps_to_budget_stop(rig):
    from cloudpack.telemetry import TelemetryStatus
    c=prepared_controller(rig);c.stop_at=c.clock()+60
    status=TelemetryStatus(1,'finished',(),c.clock(),'deadline',10,(),0)
    c.supervisor=SimpleNamespace(status=lambda:status,set_deadline=lambda _:None)
    c._execute()
    assert (c.status,c.code)==('budget_stopped',1)


@pytest.mark.parametrize('manual', [False, True])
def test_wall_stop_recovers_rolling_replay_after_jobs_stop(rig, manual):
    import hashlib
    import tarfile
    spec, provider, transport, ledger = rig
    program = """from pathlib import Path
import sys, time
job = Path(sys.argv[1])
replay = job / 'replay'
replay.mkdir()
for i in range(120):
    (replay / str(i)).write_text(str(i))
(job / 'final.txt').write_text('checkpoint')
time.sleep(60)
"""
    spec = replace(spec, pack=replace(spec.pack, jobs=(JobSpec('one', (sys.executable, '-c', program, '{job_dir}')),)),
                   artifacts=replace(spec.artifacts, replay_sync_on_wall_stop=not manual),
                   keep_instance_minutes=1 if manual else 0,
                   security=replace(spec.security, max_inventory_entries=4))
    c = controller((spec, provider, transport, ledger))
    run = transport.run
    def observe(argv, **kwargs):
        result = run(argv, **kwargs)
        if 'status' in argv and (Path(spec.layout.run_dir) / 'one/final.txt').exists():
            c.stop_at = 0
        return result
    transport.run = observe
    recovered = []
    sleep = c.sleep
    def hold(seconds):
        if c.state != 'HOLD':
            return sleep(seconds)
        path = spec.local_output_dir / 'remote_runpod_job.json'
        assert json.loads(path.read_text())['execution_status'] == 'budget_stopped'
        assert not (spec.local_output_dir / 'one/replay/wall-stop.tar').exists()
        provider.make_transport = lambda *a: transport
        recovered.append(main(['sync', '--manifest', str(path), '--sync-replay-on-wall-stop'], provider=provider))
    c.sleep = hold
    result = c.run()
    assert recovered == ([0] if manual else [])
    assert result.status == 'budget_stopped' and result.manifest['sync_checksum_verified']
    relative = 'one/replay/wall-stop.tar'
    archive = spec.local_output_dir / relative
    assert result.manifest['sync_sha256'][relative] == hashlib.sha256(archive.read_bytes()).hexdigest()
    with tarfile.open(archive) as bundle:
        assert len(bundle.getmembers()) == 120
        assert bundle.extractfile('119').read() == b'119'
    assert result.manifest['teardown_verified']


@pytest.mark.parametrize('local_change', [None, 'corrupt', 'delete'])
def test_requested_bundle_arrives_while_job_is_running(rig, local_change):
    spec, provider, transport, ledger = rig
    program = """from pathlib import Path
import sys, time
job = Path(sys.argv[1])
(job / 'replay').mkdir()
while not (job / 'publish').exists():
    time.sleep(.01)
temporary = job / 'bundle.tmp'
temporary.write_bytes(b'published snapshot')
temporary.replace(job / 'replay/step-4.tar')
time.sleep(60)
"""
    spec = replace(spec, pack=replace(spec.pack, jobs=(JobSpec('one', (sys.executable, '-c', program, '{job_dir}')),)),
                   artifacts=replace(spec.artifacts, replay_sync_milestones=(4,)))
    if local_change == 'corrupt':
        spec = replace(spec, artifacts=replace(spec.artifacts, passes=(SyncPass(('*',)),)))
    c = controller((spec, provider, transport, ledger))
    sleep, run, download = c.sleep, transport.run, transport.download
    job = Path(spec.layout.run_dir) / 'one'
    polls = []
    replay_downloads = []
    def observe_command(args, **kw):
        response = run(args, **kw)
        if 'status' in args and json.loads(response.stdout)['phase'] == 'running':
            polls.append(1)
            if len(polls) >= 3:
                (job / 'publish').touch()
        if 'inventory' in args:
            assert (job / 'replay/step-4.tar').exists(), 'unnecessary inventory before publication'
        return response
    def observe_download(*args, files, **kw):
        replay_downloads.extend(name for name in files if name.endswith('.tar'))
        return download(*args, files=files, **kw)
    transport.run, transport.download = observe_command, observe_download
    def observe(seconds):
        if c.state == 'EXECUTE' and c.delivered_replay:
            copy = spec.local_output_dir / 'one/replay/step-4.tar'
            assert copy.read_bytes() == b'published snapshot'
            if local_change == 'corrupt':
                copy.write_bytes(b'X' * copy.stat().st_size)
            elif local_change == 'delete':
                copy.unlink()
            c.stop_at = 0
        sleep(seconds)
    c.sleep = observe
    result = c.run()
    assert result.status == 'budget_stopped' and result.manifest['sync_checksum_verified']
    assert c.delivered_replay == {'one/replay/step-4.tar'}
    assert len(polls) >= 3
    assert replay_downloads == ['one/replay/step-4.tar'] * (2 if local_change else 1)
    assert (spec.local_output_dir / 'one/replay/step-4.tar').read_bytes() == b'published snapshot'


def test_cli_sync_growing_job_then_verify_finished_files(rig, monkeypatch):
    import hashlib
    s, p, t, ledger = rig
    program = """from pathlib import Path
import sys, time
d = Path(sys.argv[1])
(d / 'final.txt').write_text('checkpoint')
while not (d / 'finish').exists():
    print('training', flush=True)
    time.sleep(.01)
"""
    s = replace(s, pack=replace(s.pack, jobs=(JobSpec('one', (sys.executable, '-c', program, '{job_dir}')),)))
    c = controller((s, p, t, ledger))
    monkeypatch.setattr(p, 'make_transport', lambda *args: t, raising=False)
    job = Path(s.layout.run_dir) / 'one'
    manifest_path = s.local_output_dir / 'remote_runpod_job.json'
    run, download = t.run, t.download
    rescued = []
    def transfer(*args, files, **kwargs):
        if not (job / 'finish').exists() and 'one/train.log' in files:
            with (job / 'train.log').open('a') as log:
                log.write('written after inventory\n')
        return download(*args, files=files, **kwargs)
    def poll(args, **kwargs):
        response = run(args, **kwargs)
        if 'status' in args and (job / 'final.txt').exists() and not rescued:
            rescued.append(True)
            try:
                assert main(['sync', '--manifest', str(manifest_path)], provider=p) == 0
                state = json.loads(manifest_path.read_text())
                assert state['sync_status'] == 'provisional' and not state['sync_checksum_verified']
                assert (s.local_output_dir / 'one/final.txt').read_text() == 'checkpoint'
                assert 'written after inventory' in (s.local_output_dir / 'one/train.log').read_text()
                rescued.append('published')
            finally:
                (job / 'finish').touch()
        return response
    t.run, t.download = poll, transfer
    result = c.run()
    assert rescued == [True, 'published'] and result.exit_code == 0, result.manifest
    assert result.manifest['sync_status'] == 'succeeded'
    assert result.manifest['sync_checksum_verified'] and result.manifest['teardown_verified']
    assert result.manifest['sync_sha256'] == {f'one/{p.name}': hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (job / 'final.txt', job / 'train.log')}


@pytest.mark.parametrize('milestones_from_spec', [True, False])
def test_live_cli_sync_reports_unpublished_replay_as_pending(rig, capsys, milestones_from_spec):
    spec, provider, transport, ledger = rig
    job = Path(spec.layout.run_dir) / 'one'
    program = """from pathlib import Path
import sys, time
d = Path(sys.argv[1])
(d / 'replay').mkdir()
(d / 'replay/step-2.tar').write_bytes(b'published')
(d / 'final.txt').write_text('checkpoint')
while not (d / 'finish').exists():
    time.sleep(.01)
"""
    spec = replace(spec, pack=replace(spec.pack, jobs=(JobSpec('one', (sys.executable, '-c', program, '{job_dir}')),)))
    args = ['sync', '--manifest', str(spec.local_output_dir / 'remote_runpod_job.json')]
    if milestones_from_spec:
        spec = replace(spec, artifacts=replace(spec.artifacts, replay_sync_milestones=(2, 4)))
    else:
        args += ['--sync-replay-at-step', '2', '--sync-replay-at-step', '4']
    c = controller((spec, provider, transport, ledger))
    provider.make_transport = lambda *a: transport
    run = transport.run
    reports = []

    def observe(argv, **kwargs):
        response = run(argv, **kwargs)
        if 'status' in argv and (job / 'final.txt').exists() and not reports:
            reports.append(None)  # The rescue command also polls status.
            try:
                code = main(args, provider=provider)
                assert (spec.local_output_dir / 'one/replay/step-2.tar').read_bytes() == b'published'
                assert (spec.local_output_dir / 'one/final.txt').read_text() == 'checkpoint'
                state = json.loads(Path(args[2]).read_text())
                assert state['sync_pending_replay'] == {'one': [4]} and not state['sync_checksum_verified']
                reports[0] = (code, json.loads(capsys.readouterr().out))
            finally:
                (job / 'finish').touch()
        return response

    transport.run = observe
    result = c.run()
    assert reports == [(0, {'status': 'provisional', 'verified_file_count': 1,
                            'error': None, 'pending_replay': {'one': [4]}})]
    assert result.manifest['sync_pending_replay'] == {}
    if milestones_from_spec:
        assert (result.status, result.exit_code) == ('sync_failed', 3)
        assert result.manifest['sync_error'] == 'missing replay bundle: one/replay/step-4.tar'
    else:
        assert (result.status, result.exit_code) == ('succeeded', 0)
    assert result.manifest['teardown_verified']


@pytest.mark.parametrize('legacy', [False, True])
def test_large_inventory_exclusions_travel_outside_ssh_argv(rig, legacy):
    import shlex
    spec, _, transport, _ = rig
    c = controller(rig)
    assert c.run().exit_code == 0
    client = SupervisorClient(transport, c.supervisor.path, spec.layout.run_dir, legacy_inventory=legacy)
    excluded = [f"one/path-with-quote'-{'x' * 40}-{index}" for index in range(3000)]
    excluded.append('one/train.log')
    run = transport.run
    request_sizes = []

    def observe(argv, *, timeout_s, input_text):
        request_sizes.append(len(input_text.encode()))
        assert len(shlex.join(argv).encode()) < 131072
        assert json.loads(input_text)['exclude_paths'] == excluded
        return run(argv, timeout_s=timeout_s, input_text=input_text)

    transport.run = observe
    entries = client.inventory(SyncPass(('telemetry',)), checksum_classes=('telemetry',),
                               selection={'exclude_paths': excluded}).entries
    assert request_sizes[0] > 131072
    assert [(e.path, e.sha256) for e in entries] == [('one/train.log', None)]


def test_cli_legacy_supervisor_recovers_verified_files(rig, monkeypatch):
    s, p, t, ledger = rig
    c = controller(rig)
    assert c.run().exit_code == 0
    manifest_path = s.local_output_dir / 'remote_runpod_job.json'
    manifest = json.loads(manifest_path.read_text())
    del manifest['inventory_protocol']
    manifest_path.write_text(json.dumps(manifest))
    # The generation before checksums supported the same on-disk config
    # and status, but its inventory records only had size and mtime.
    script = Path(s.layout.run_dir) / 'supervisor.py'
    legacy = """import json, sys
from pathlib import Path
root = Path(sys.argv[3])
if sys.argv[1] == 'status':
    print((root / 'pack_status.json').read_text())
else:
    print(json.dumps({'entries': [{'path': 'one/train.log', 'job': 'one', 'size_bytes': 6}]}))
"""
    script.write_text(legacy)
    target = s.local_output_dir / 'one/train.log'
    target.unlink()
    monkeypatch.setattr(p, 'make_transport', lambda *args: t, raising=False)
    assert main(['sync', '--manifest', str(manifest_path)], provider=p) == 0
    state = json.loads(manifest_path.read_text())
    assert state['sync_checksum_verified'] and len(state['sync_sha256']['one/train.log']) == 64
    assert target.read_text() == 'hello\n' and script.read_text() == legacy
    # Older manifests lacked the controller outcome during HOLD. A finished
    # supervisor can independently attest that its deadline stopped the job.
    root = Path(s.layout.run_dir)
    status_path = root / 'pack_status.json'
    status = json.loads(status_path.read_text())
    status_path.write_text(json.dumps({**status, 'stop_reason': 'deadline'}))
    replay = root / 'one/replay'
    replay.mkdir()
    (replay / 'frame').write_bytes(b'saved state')
    manifest = json.loads(manifest_path.read_text())
    manifest.pop('execution_status', None)
    manifest.pop('status', None)
    manifest_path.write_text(json.dumps(manifest))
    assert main(['sync', '--manifest', str(manifest_path), '--sync-replay-on-wall-stop'], provider=p) == 0
    assert (s.local_output_dir / 'one/replay/wall-stop.tar').is_file()


def test_audit_does_not_match_another_provider(rig,capsys):
    s,p,t,l=rig
    p.instances['same']=Instance('same','test-same','running',1,{})
    l.intent('same','other','test-same',10);l.created('same','same',1)
    assert main(['audit','--prefix','test'],provider=p,ledger=l)==1
    assert json.loads(capsys.readouterr().out)['instances'][0]['ledgered'] is False


def test_cli_sync_preserves_host_key_mode(rig,monkeypatch):
    s,p,t,l=rig
    s=replace(s,security=replace(s.security,host_key_mode='user_known_hosts'))
    result=controller((s,p,t,l)).run();assert result.exit_code==0
    modes=[]
    def transport(*a,**kw):modes.append(kw['host_key_mode']);return t
    monkeypatch.setattr('cloudpack.transport.ssh.OpenSshTransport',transport)
    p.wait_endpoint=lambda *a,**kw:SshEndpoint('127.0.0.1')
    assert main(['sync','--manifest',str(s.local_output_dir/'remote_runpod_job.json')],provider=p,ledger=l)==0
    assert modes==['user_known_hosts']


def test_run_catches_sync_interrupted_even_outside_sync_wrapper(rig):
    from cloudpack.lifecycle import SyncInterrupted
    c=controller(rig)
    def sync(*a,**k):c.signals=[signal.SIGINT]*2;raise SyncInterrupted()
    c._sync=sync
    result=c.run()
    assert result.exit_code==130 and not rig[3].open_entries()


def test_execute_two_periodic_ticks_then_ctrl_c_returns_result(rig):
    from cloudpack.artifacts import Inventory, InventoryEntry
    from cloudpack.telemetry import TelemetryStatus
    s,p,t,l=rig
    s=replace(s,artifacts=replace(s.artifacts,during_run_classes=('telemetry',),during_run_every_minutes=.001))
    now=[time.time()];ticks=[]
    c=controller((s,p,t,l),clock=lambda:now[0])
    running=TelemetryStatus(1,'running',(),now[0],None,10,(),0)
    def upload(*args):
        c.supervisor=SimpleNamespace(status=lambda:running,stop=lambda **kw:replace(running,phase='finished'),
            inventory=lambda **kwargs:Inventory((InventoryEntry('one/train.log',1,'one',relpath='train.log',
                sha256='2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881'),)))
    c._upload=upload
    def download(*a,**kw):
        target=Path(a[1])/'one/train.log';target.parent.mkdir(exist_ok=True)
        if c.state=='EXECUTE':ticks.append(1)
        target.write_text('x'*(len(ticks)+1 if c.state=='EXECUTE' else 1))
    t.download=download
    def sleep(_):
        now[0]+=1
        if len(ticks)==2:c._signal(signal.SIGINT)
    c.sleep=sleep
    result=c.run()
    assert len(ticks)==2 and result.exit_code==130 and not l.open_entries()
