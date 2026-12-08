"""JSON-only cloudpack operator commands. Unknown balance needs --assume-balance-usd in the adapter."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from .artifacts import builtin_policy
from .lifecycle import RunController
from .manifest import RunLedger
from .providers.runpod import RunPodProvider
from .security import SecretRegistry, local_path
from .spec import RunSpec

PROVIDERS = ('runpod', 'colab', 'fake')


def artifact_options(policy, args):
    if args.sync_policy:
        selected = builtin_policy(args.sync_policy, classes=policy.classes)
        policy = replace(policy, name=selected.name, passes=selected.passes, remote_retention=selected.remote_retention)
    if args.sync_replay_at_step is not None:
        policy = replace(policy, replay_sync_milestones=tuple(args.sync_replay_at_step))
    if args.sync_replay_on_wall_stop:
        policy = replace(policy, replay_sync_on_wall_stop=True)
    policy.validate()
    return policy


def load_spec(value):
    data = value if isinstance(value, dict) else json.loads(value if value.lstrip().startswith('{') else Path(value).read_text())
    return RunSpec.from_mapping(data)


def run_outcome(result):
    events = result.manifest.get('events', [])
    details = [event['error'] for event in events if 'error' in event]
    if result.status == 'refused':
        for event in events:
            details.extend(p['refusal'] for p in event.get('budget_plans', []) if p['refusal'])
            if event.get('disk_preflight') is False:
                details.append('insufficient local disk')
            if event.get('active_count'):
                details.append('active instances found')
            if event.get('ladder') == []:
                details.append('no eligible resource rung')
    return dict(status=result.status, exit_code=result.exit_code,
                error=result.manifest.get('error') or '; '.join(dict.fromkeys(details)) or result.status)


def main(argv=None, *, provider=None, ledger=None):
    parser = argparse.ArgumentParser(prog='cloudpack', allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('plan', 'run'):
        p = commands.add_parser(name, allow_abbrev=False)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument('--spec')
        source.add_argument('--smoke', action='store_true')
        p.add_argument('--provider', choices=PROVIDERS)
        p.add_argument('--output-dir', type=Path)
        p.add_argument('--worst-case-wall-time-factor', type=float)
        p.add_argument('--setup-budget-minutes', type=float)
        p.add_argument('--strict-gpu-attestation', action='store_true', default=None)
        p.add_argument('--sync-policy', choices=('minimal', 'essential', 'full'))
        p.add_argument('--sync-replay-at-step', type=int, action='append')
        p.add_argument('--sync-replay-on-wall-stop', action='store_true')
    p = commands.add_parser('status', allow_abbrev=False)
    p.add_argument('--provider', choices=PROVIDERS)
    p.add_argument('--run-dir', required=True, type=Path)
    p = commands.add_parser('sync', allow_abbrev=False)
    p.add_argument('--colab-auth', choices=('oauth2', 'adc'))
    p.add_argument('--colab-config')
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--provider', choices=PROVIDERS)
    p.add_argument('--policy', '--sync-policy', dest='sync_policy', choices=('minimal', 'essential', 'full'))
    p.add_argument('--sync-replay-at-step', type=int, action='append')
    p.add_argument('--sync-replay-on-wall-stop', action='store_true')
    for name in ('audit', 'reap'):
        p = commands.add_parser(name, allow_abbrev=False)
        p.add_argument('--provider', choices=PROVIDERS, default='runpod')
        p.add_argument('--output-dir', type=Path, help='fake account directory')
        p.add_argument('--colab-auth', choices=('oauth2', 'adc'))
        p.add_argument('--colab-config')
        p.add_argument('--prefix', required=True)
        if name == 'audit':
            p.add_argument('--account-wide', action='store_true')
            p.add_argument('--json', action='store_true')
        else:
            p.add_argument('--older-than', type=float, default=0)
            p.add_argument('--include-unledgered', action='store_true')
            p.add_argument('--yes', action='store_true')
    args = parser.parse_args(argv)
    redactor = SecretRegistry([os.environ.get('RUNPOD_API_KEY', '')])
    def output(value):
        print(json.dumps(redactor.redact_object(value), indent=2))
    try:
        fake_output = local_path(getattr(args, 'output_dir', None) or '/tmp/cloudpack_smoke')
        if args.command == 'status':
            manifest = json.loads((args.run_dir / 'remote_runpod_job.json').read_text())
            if args.provider and args.provider != manifest['spec']['provider']:
                raise ValueError('provider does not match manifest')
            output(manifest)
            return 0
        provider_name, options = args.provider, {}
        if args.command in ('plan', 'run'):
            from .smoke import smoke_spec
            spec = smoke_spec(fake_output) if args.smoke else load_spec(args.spec)
            if args.provider and args.provider != spec.provider:
                raise ValueError('provider does not match spec')
            provider_name, options = spec.provider, spec.provider_options
            target = local_path(args.output_dir or spec.local_output_dir)
            budget = {k: getattr(args, k) for k in ('worst_case_wall_time_factor', 'setup_budget_minutes')
                      if getattr(args, k) is not None}
            spec = replace(spec, local_output_dir=target, budget=replace(spec.budget, **budget),
                           artifacts=artifact_options(spec.artifacts, args),
                           strict_gpu_attestation=spec.strict_gpu_attestation or bool(args.strict_gpu_attestation))
            fake_output = target
        if args.command == 'sync':
            manifest = json.loads(args.manifest.read_text())
            saved = manifest['spec']
            if args.provider and args.provider != saved['provider']:
                raise ValueError('provider does not match manifest')
            provider_name = saved['provider']
            fake_output = local_path(args.manifest.parent)
            options = dict(saved.get('provider_options', {}))
            if options.get('auth_mode') == '<redacted>':
                options['auth_mode'] = None
            if options.get('ssh_private_key') == '<redacted>':
                options['ssh_private_key'] = manifest.get('identity_file')
        if provider is None:
            if provider_name == 'fake':
                from .providers.fake import LocalFakeProvider
                provider = LocalFakeProvider(fake_output)
            elif provider_name == 'colab':
                from .providers.colab import ColabProvider
                provider = ColabProvider(colab_bin=options.get('colab_bin', 'colab'),
                    auth_mode=getattr(args, 'colab_auth', None) or options.get('auth_mode'),
                    config_path=getattr(args, 'colab_config', None) or options.get('config_path'),
                    ssh_private_key=options.get('ssh_private_key'), redactor=redactor)
            elif provider_name == 'runpod':
                provider = RunPodProvider(os.environ.get('RUNPOD_API_KEY', ''), redactor=redactor)
            else:
                raise ValueError('unknown provider')
        if ledger is None:
            ledger = (RunLedger(fake_output / '.cloudpack/ledger.jsonl', redactor=redactor)
                      if provider_name == 'fake' else RunLedger(redactor=redactor))
        if args.command in ('plan', 'run'):
            controller = RunController(spec, provider, ledger=ledger, redactor=redactor,
                                       console=lambda line: print(line, file=sys.stderr),
                                       poll_interval=0.05 if provider_name == 'fake' else 30)
            if args.command == 'run':
                result = controller.run()
                if result.exit_code:
                    output(run_outcome(result))
                return result.exit_code
            with tempfile.TemporaryDirectory() as directory:
                _, runnable, report = controller.preflight(directory, offline=True)
            output(report)
            return 0 if runnable else 2
        if args.command == 'sync':
            from .manifest import JsonManifestStore
            from .lifecycle import SupervisorClient
            from .transport.ssh import OpenSshTransport
            spec_data = dict(manifest['spec'])
            spec_data['ssh_private_key'] = manifest['identity_file']
            spec = RunSpec.from_mapping(spec_data)
            if provider_name == 'fake':
                spec = replace(spec, local_output_dir=fake_output)
            instance_id = manifest['instance']['id']
            with tempfile.TemporaryDirectory(dir=getattr(provider, 'staging_dir', None)) as directory:
                if hasattr(provider, 'make_transport'):
                    from .providers.base import Instance
                    transport = provider.make_transport(Instance(**manifest['instance']), spec, directory)
                else:
                    endpoint = provider.wait_endpoint(instance_id, user=spec.ssh_user, timeout_s=60, poll_s=5)
                    transport = OpenSshTransport(endpoint, spec.ssh_private_key, run_dir=directory,
                                                 host_key_mode=spec.security.host_key_mode)
                controller = RunController(spec, provider, transport, redactor=redactor)
                controller.manifest = JsonManifestStore(args.manifest, redactor=redactor)
                controller.supervisor = SupervisorClient(transport, spec.layout.run_dir + '/supervisor.py',
                    spec.layout.run_dir, security=spec.security, redactor=redactor,
                    legacy_inventory='inventory_protocol' not in manifest)
                controller.telemetry = controller.supervisor.status()
                wall_stop = (controller.telemetry.phase == 'finished' and
                             (controller.telemetry.stop_reason == 'deadline' or
                              manifest.get('execution_status', manifest.get('status')) == 'budget_stopped'))
                if args.sync_replay_on_wall_stop and not wall_stop:
                    error = 'wall-stop replay requires a finished pack stopped by its wall budget'
                    output(dict(status='refused', error=error))
                    return 2
                controller.status, controller.code = ('budget_stopped' if wall_stop else 'succeeded'), 0
                controller.ttl_at = controller.clock()
                controller._sync(artifact_options(spec.artifacts, args), allow_pending_replay=controller._live_sync())
                result = controller.manifest.snapshot()
                report = dict(status=result['sync_status'], verified_file_count=len(controller.verified_files),
                              error=result.get('sync_error'))
                if result['sync_status'] == 'provisional':
                    report['pending_replay'] = result['sync_pending_replay']
                output(report)
                return controller.code
        if not args.prefix or not args.prefix.strip():
            raise ValueError('nonempty prefix required')
        if args.command == 'reap' and (not args.yes or not math.isfinite(args.older_than) or args.older_than < 0):
            raise ValueError('reap requires --yes and a nonnegative age')
        instances = provider.list_instances(None if getattr(args, 'account_wide', False) else args.prefix)
        entries = ledger.open_entries()
        if args.command == 'audit':
            for entry in entries:
                in_scope = entry.provider == args.provider and entry.instance_name and (args.account_wide or entry.instance_name.startswith(args.prefix))
                if in_scope and not any(i.id == entry.instance_id or i.name == entry.instance_name for i in instances):
                    ledger.terminated(entry.run_id, entry.instance_id, verified=True)
            entries = ledger.open_entries()
            report = {'active_count': len(instances), 'instances': [dict(id=i.id, name=i.name,
                ledgered=any(e.provider == args.provider and (e.instance_id == i.id or e.instance_name == i.name) for e in entries)) for i in instances],
                'open_ledger_count': len(entries)}
            usage = None
            if hasattr(provider, 'get_usage'):
                try:
                    usage = provider.get_usage()
                except Exception:
                    pass  # Usage telemetry is optional; inventory remains authoritative.
                report['usage'] = usage
            output(report)
            active_assignments = usage.get('active_assignments', 0) if isinstance(usage, dict) else 0
            return 1 if instances or (isinstance(active_assignments, (int, float)) and active_assignments > 0) else 0
        for instance in instances:
            if not instance.name.startswith(args.prefix):
                continue
            matches = [e for e in entries if e.provider == args.provider and (e.instance_id == instance.id or e.instance_name == instance.name)]
            if not matches and not args.include_unledgered:
                continue
            if args.older_than:
                created = instance.raw.get('createdAt')
                if not created:
                    continue
                try:
                    if not isinstance(created, str):
                        raise TypeError('createdAt must be text')
                    dt = datetime.fromisoformat(created.replace('Z', '+00:00'))
                    if dt.tzinfo is None:
                        continue
                    age = (datetime.now(timezone.utc) - dt).total_seconds() / 60
                except (ValueError, TypeError):
                    continue
                if age < args.older_than:
                    continue
            verified = False
            for attempt in range(4):
                try:
                    provider.destroy(instance.id)
                except Exception as error:
                    output({'destroy_error': str(error), 'instance_id': instance.id})
                try:
                    verified = not any(i.id == instance.id for i in provider.list_instances(args.prefix))
                except Exception as error:
                    output({'verification_error': str(error), 'instance_id': instance.id})
                if verified:
                    break
                if attempt < 3:
                    time.sleep(2 ** attempt)
            for entry in matches:
                ledger.terminated(entry.run_id, entry.instance_id, verified=verified)
            if not verified:
                return 4
        return 0
    except Exception as error:
        output({'error': str(error)})
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
