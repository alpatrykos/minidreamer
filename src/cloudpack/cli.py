"""JSON-only cloudpack operator commands. Unknown balance needs --assume-balance-usd in the adapter."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import time

from .lifecycle import RunController
from .manifest import RunLedger
from .providers.runpod import RunPodProvider
from .security import SecretRegistry
from .spec import RunSpec


def load_spec(value):
    data = value if isinstance(value, dict) else json.loads(value if value.lstrip().startswith('{') else Path(value).read_text())
    return RunSpec.from_mapping(data)


def main(argv=None, *, provider=None, ledger=None):
    parser = argparse.ArgumentParser(prog='cloudpack', allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('plan', 'run'):
        p = commands.add_parser(name, allow_abbrev=False)
        p.add_argument('--spec', required=True)
    p = commands.add_parser('status', allow_abbrev=False)
    p.add_argument('--run-dir', required=True, type=Path)
    p = commands.add_parser('sync', allow_abbrev=False)
    p.add_argument('--colab-auth', choices=('oauth2', 'adc'))
    p.add_argument('--colab-config')
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--policy', choices=('minimal', 'essential', 'full'))
    for name in ('audit', 'reap'):
        p = commands.add_parser(name, allow_abbrev=False)
        p.add_argument('--provider', choices=('runpod', 'colab'), default='runpod')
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
        ledger = ledger or RunLedger(redactor=redactor)
        if args.command in ('plan', 'run'):
            spec = load_spec(args.spec)
        if args.command == 'sync':
            manifest = json.loads(args.manifest.read_text())
        if provider is None:
            provider_name = getattr(args, 'provider', 'runpod')
            options = {}
            if args.command in ('plan', 'run'):
                provider_name, options = spec.provider, spec.provider_options
            if args.command == 'sync':
                saved = manifest['spec']
                provider_name = saved['provider']
                options = dict(saved.get('provider_options', {}))
                # Manifests redact sensitive option names, including these
                # non-credential settings. Never pass the placeholder to CLI.
                if options.get('auth_mode') == '<redacted>':
                    options['auth_mode'] = None
                if options.get('ssh_private_key') == '<redacted>':
                    options['ssh_private_key'] = manifest.get('identity_file')
            if provider_name == 'colab':
                from .providers.colab import ColabProvider
                provider = ColabProvider(colab_bin=options.get('colab_bin', 'colab'),
                    auth_mode=getattr(args, 'colab_auth', None) or options.get('auth_mode'),
                    config_path=getattr(args, 'colab_config', None) or options.get('config_path'),
                    ssh_private_key=options.get('ssh_private_key'), redactor=redactor)
            else:
                provider = RunPodProvider(os.environ.get('RUNPOD_API_KEY', ''), redactor=redactor)
        if args.command == 'status':
            output(json.loads((args.run_dir / 'remote_runpod_job.json').read_text()))
            return 0
        if args.command in ('plan', 'run'):
            controller = RunController(spec, provider, ledger=ledger, redactor=redactor)
            if args.command == 'run':
                return controller.run().exit_code
            with tempfile.TemporaryDirectory() as directory:
                _, runnable, report = controller.preflight(directory, offline=True)
            output(report)
            return 0 if runnable else 2
        if args.command == 'sync':
            from .artifacts import builtin_policy
            from .manifest import JsonManifestStore
            from .lifecycle import SupervisorClient
            from .transport.ssh import OpenSshTransport
            spec_data = dict(manifest['spec'])
            spec_data['ssh_private_key'] = manifest['identity_file']
            spec = RunSpec.from_mapping(spec_data)
            instance_id = manifest['instance']['id']
            with tempfile.TemporaryDirectory() as directory:
                if hasattr(provider, 'make_transport'):
                    from .providers.base import Instance
                    transport = provider.make_transport(Instance(**manifest['instance']), spec, directory)
                else:
                    endpoint = provider.wait_endpoint(instance_id, user=spec.ssh_user, timeout_s=60, poll_s=5)
                    transport = OpenSshTransport(endpoint, spec.ssh_private_key, run_dir=directory,
                                                 host_key_mode=spec.security.host_key_mode)
                controller = RunController(spec, provider, transport, redactor=redactor)
                controller.manifest = JsonManifestStore(args.manifest, redactor=redactor)
                controller.supervisor = SupervisorClient(transport, spec.layout.run_dir + '/supervisor.py', spec.layout.run_dir, security=spec.security, redactor=redactor)
                controller.telemetry = controller.supervisor.status()
                controller.status, controller.code = 'succeeded', 0
                controller.ttl_at = controller.clock()
                controller._sync(builtin_policy(args.policy, classes=spec.artifacts.classes) if args.policy else None)
                controller.manifest.update(sync_status=controller.status)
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
