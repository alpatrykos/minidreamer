"""Compare the allocation with independently observed hardware."""
import csv
from datetime import datetime, timezone
import re
import subprocess


def _model(name):
    return ' '.join(word for word in re.findall(r'[a-z0-9]+', name.lower())
                    if word not in {'nvidia', 'geforce', 'tesla'})


def _matches(requested, observed):
    want, got = _model(requested), _model(observed)
    if want == got:
        return True
    # Colab offers these families without a form factor or memory size.
    return want in {'a100', 'h100'} and got.startswith(want + ' ')


def _probe(transport):
    result = transport.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                            '--format=csv,noheader,nounits'], timeout_s=15)
    if result.returncode or len(result.stdout) > 8192:
        return []
    cards = []
    for row in csv.reader(result.stdout.splitlines()):
        name, memory, driver = (cell.strip() for cell in row)
        if not name or not driver or not memory.isdecimal():
            return []
        cards.append(dict(name=name, memory_mb=int(memory), driver=driver))
    return cards


def attest(provider, transport, instance_id, rung, *, strict):
    try:
        cards = _probe(transport)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, csv.Error):
        cards = []
    source = ('simulated' if provider.name == 'fake' else 'nvidia-smi') if cards else 'unavailable'
    if not cards:
        try:
            raw = provider.get(instance_id).raw
            names = [gpu['displayName'] for gpu in raw.get('runtime', {}).get('gpus', [])]
            if provider.name == 'colab' and raw.get('hardware'):
                names = [raw['hardware']]
            if names and all(isinstance(n, str) and n.strip() for n in names):
                cards = [dict(name=n, memory_mb=None, driver=None) for n in names]
                source = 'provider'
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
            pass
    matched = len(cards) == rung.gpu_count and all(_matches(rung.gpu_type, card['name']) for card in cards)
    return dict(requested_gpu=rung.gpu_type, observed_gpus=cards, matched=matched, strict=strict,
                source=source, checked_at=datetime.now(timezone.utc).isoformat())
