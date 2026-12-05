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
