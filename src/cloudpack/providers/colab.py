"""Google Colab CLI provider. All subprocesses are explicit argv, never shells."""
import math
import os
import re
import shutil
import subprocess
import time

from .base import AuthError, CapacityUnavailable, Instance, InvalidRequest, ProviderError, SshEndpoint
from ..security import SecretRegistry

INSTALL_HINT = 'Install Colab CLI with: uv tool install google-colab-cli'


def session_name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', value):
        raise InvalidRequest('invalid Colab session name')
    return value


def command_prefix(colab_bin, auth_mode, config_path):
    if not isinstance(colab_bin, str) or not colab_bin.strip() or '\0' in colab_bin:
        raise InvalidRequest('invalid colab_bin')
    if auth_mode not in (None, 'oauth2', 'adc'):
        raise InvalidRequest('invalid Colab auth_mode')
    result = [colab_bin]
    if auth_mode is not None:
        result += ['--auth', auth_mode]
    if config_path is not None:
        if not str(config_path) or '\0' in str(config_path) or str(config_path).startswith('-'):
            raise InvalidRequest('invalid Colab config_path')
        result += ['--config', str(config_path)]
    return result


class ColabProvider:
    name = 'colab'

    def __init__(self, *, colab_bin='colab', auth_mode=None, config_path=None,
                 ssh_private_key=None, redactor=None, runner=None, allocation_timeout_s: float | None = None):
        if allocation_timeout_s is not None:
            try:
                valid = (not isinstance(allocation_timeout_s, bool)
                         and isinstance(allocation_timeout_s, (int, float))
                         and math.isfinite(allocation_timeout_s) and allocation_timeout_s > 0)
            except OverflowError:
                valid = False
            if not valid:
                raise InvalidRequest('allocation_timeout_s must be a positive finite number')
        self.allocation_timeout_s = allocation_timeout_s
        self.prefix = command_prefix(colab_bin, auth_mode, config_path)
        self.colab_bin, self.auth_mode, self.config_path = colab_bin, auth_mode, config_path
        self.ssh_private_key = ssh_private_key
        self.redactor = redactor or SecretRegistry()
        self.runner = runner or subprocess.run
        self.default_runner = runner is None

    def preflight_check(self):
        if self.default_runner and shutil.which(self.colab_bin) is None:
            raise ProviderError(INSTALL_HINT)

    def _call(self, args, *, allocation=False):
        options = dict(shell=False, capture_output=True, text=True, timeout=600)
        if allocation:
            # Round up so fractional positive limits remain valid for the CLI.
            seconds = math.ceil(self.allocation_timeout_s if self.allocation_timeout_s is not None else 600)
            options.update(env={**os.environ, 'COLAB_CLI_REQUEST_TIMEOUT': str(seconds),
                                'COLAB_CLI_ASSIGN_RETRIES': '0'},
                           timeout=seconds + 60)
        try:
            result = self.runner(self.prefix + args, **options)
        except FileNotFoundError as error:
            raise ProviderError(INSTALL_HINT) from error
        except (OSError, subprocess.SubprocessError) as error:
            raise ProviderError(self.redactor.redact_text(str(error))) from error
        if result.returncode:
            message = self.redactor.redact_text((result.stderr or '') + '\n' + (result.stdout or ''))
            lower = message.lower()
            if any(term in lower for term in ('401', '403', 'auth', 'credential', 'login')):
                raise AuthError(message)
            if 'timed out' in lower or 'timeout' in lower:
                raise ProviderError(message)
            for kind, terms in ((CapacityUnavailable, ('quota', 'too many', 'unavailable', 'capacity', 'busy', 'exhausted')),
                                (InvalidRequest, ('unsupported', 'invalid', 'bad parameter'))):
                if any(term in lower for term in terms):
                    raise kind(message)
            raise ProviderError(message)
        return result.stdout or ''

    def build_create_argv(self, request):
        name = session_name(request.name)
        gpu = re.sub(r'^NVIDIA\s+', '', request.rung.gpu_type.strip(), flags=re.I).upper()
        if gpu not in ('CPU', 'T4', 'L4', 'G4', 'A100', 'H100'):
            raise InvalidRequest('unsupported Colab GPU: ' + gpu)
        if request.rung.gpu_count != 1:
            raise InvalidRequest('Colab does not support a custom GPU count')
        tpu = request.rung.extra.get('tpu')
        if tpu is not None and (tpu not in ('v5e1', 'v6e1') or gpu != 'CPU'):
            raise InvalidRequest('TPU requires CPU gpu_type and v5e1 or v6e1')
        args = self.prefix + ['new', '-s', name]
        if tpu:
            args += ['--tpu', tpu]
        elif gpu != 'CPU':
            args += ['--gpu', gpu]
        high_mem = request.rung.extra.get('high_mem', False)
        if type(high_mem) is not bool:
            raise InvalidRequest('high_mem must be boolean')
        if high_mem:
            args += ['--high-mem']
        return args

    def create(self, request):
        args = self.build_create_argv(request)[len(self.prefix):]
        before = self.list_instances(None)
        before_ids = {i.id for i in before}
        before_endpoints = {i.raw.get('endpoint') or i.id for i in before}
        try:
            output = self._call(args, allocation=True)
        except AuthError:
            raise
        except ProviderError as error:
            message = str(error).lower()
            if not (isinstance(error.__cause__, subprocess.TimeoutExpired)
                    or 'timed out' in message or 'timeout' in message):
                raise
            # A request timeout does not imply server-side allocation failed.
            # Do not advance the ladder unless any matching runtime is removed.
            try:
                instances = self.list_instances(None)
                for instance in instances:
                    new_unnamed = (instance.name == '?' and instance.id not in before_ids
                                   and (instance.raw.get('endpoint') or instance.id) not in before_endpoints)
                    if (instance.name == request.name or new_unnamed) and instance.status not in ('exited', 'terminated'):
                        self.destroy(instance.id)
            except AuthError:
                raise
            except ProviderError as cleanup_error:
                raise ProviderError('Colab allocation timeout cleanup failed: ' + str(cleanup_error)) from cleanup_error
            raise CapacityUnavailable(str(error)) from error
        return Instance(request.name, request.name, 'running', request.rung.declared_hourly_usd,
                        {'output': self.redactor.redact_text(output)})

    def _parse(self, output):
        instances = []
        for line in output.splitlines():
            if not line.strip() or 'no active sessions' in line.lower():
                continue
            match = re.fullmatch(r'\[([^]]+)\]\s+(.+?)\s*\| Hardware: (.*?)\s*\| Shape: (.*?)\s*\| Variant: (.*?)(?:\s*\| Status: (.*))?', line.strip())
            if not match:
                raise ProviderError('Unrecognized Colab session output')
            name, endpoint, hardware, shape, variant, status = match.groups()
            if name != '?':
                session_name(name)
            status = (status or 'running').lower()
            status = status if status in ('pending', 'running', 'exited', 'terminated') else 'unknown'
            instances.append(Instance(endpoint if name == '?' else name, name, status, None, dict(endpoint=endpoint,
                hardware=hardware, shape=shape, variant=variant)))
        return instances

    def get(self, instance_id):
        instances = self._parse(self._call(['status', '-s', session_name(instance_id)]))
        return next((i for i in instances if i.id == instance_id),
                    Instance(instance_id, instance_id, 'terminated', None, {}))

    def list_instances(self, name_prefix=None):
        return [i for i in self._parse(self._call(['sessions']))
                if name_prefix is None or i.name == '?' or i.name.startswith(name_prefix)]

    def get_usage(self):
        try:
            output = self._call(['usage'])
            balance = re.search(r'Current balance:\s*([\d.]+) compute units', output)
            rate = re.search(r'Usage rate:\s*([\d.]+)/hr', output)
            active = re.search(r'Active assignments:\s*(\d+)', output)
            return dict(balance_compute_units=float(balance[1]), usage_rate_per_hr=float(rate[1]),
                        active_assignments=int(active[1]))
        except (ProviderError, TypeError, ValueError):
            return None

    def get_balance(self):
        return None

    def quote(self, rung, security_tier):
        return float(rung.declared_hourly_usd) if rung.declared_hourly_usd is not None else 0.0

    def destroy(self, instance_id):
        try:
            self._call(['stop', '-s', session_name(instance_id)])
        except ProviderError as error:
            if isinstance(error, AuthError) or not any(term in str(error).lower() for term in ('not found', 'no such session', 'no active session')):
                raise

    def wait_endpoint(self, instance_id, *, user, timeout_s, poll_s):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.get(instance_id).status == 'running':
                return SshEndpoint('127.0.0.1', 22, user)
            time.sleep(min(poll_s, max(0, deadline - time.monotonic())))
        raise ProviderError('Colab session did not become ready')

    def make_transport(self, instance, spec, run_dir):
        from ..transport.colab import ColabTransport
        return ColabTransport(instance.id, colab_bin=self.colab_bin, auth_mode=self.auth_mode,
            config_path=self.config_path, ssh_private_key=self.ssh_private_key, runner=self.runner)
