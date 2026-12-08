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
    if not want or not got:
        return False
    if want == got:
        return True
    # G4 is the Colab machine family for the Blackwell server GPU.
    if want == 'g4' and got == 'rtx pro 6000 blackwell server edition':
        return True
    return want in {'a100', 'h100', 'v100', 'g4'} and got.startswith(want + ' ')


def _probe(transport, *, simulated):
    result = transport.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                            '--format=csv,noheader,nounits'], timeout_s=15)
    if result.returncode or not isinstance(result.stdout, str) or len(result.stdout) > 8192:
        return []
    cards = []
    for line in result.stdout.splitlines():
        if not line.strip() or line.lstrip().lower().startswith(('warning:', 'warning ')):
            continue
        name, memory, driver = (cell.strip() for cell in next(csv.reader([line])))
        valid_driver = re.fullmatch(r'\d+(?:\.\d+)*', driver) or (simulated and driver == 'simulated')
        if not _model(name) or not valid_driver or not memory.isdecimal():
            return []
        cards.append(dict(name=name, memory_mb=int(memory), driver=driver))
    return cards


def attest(provider, transport, instance_id, rung, *, strict):
    cards = []
    cpu = rung.gpu_type.strip().upper() == 'CPU'
    if not cpu:
        try:
            cards = _probe(transport, simulated=provider.name == 'fake')
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, csv.Error):
            pass
    source = ('simulated' if provider.name == 'fake' else 'nvidia-smi') if cards else 'unavailable'
    if cpu:
        source = 'not_applicable'
    elif not cards and not strict:
        try:
            raw = provider.get(instance_id).raw
            if provider.name == 'colab':
                names = [raw['hardware']]
            else:
                gpu = raw.get('gpu') or {}
                name = gpu.get('displayName') or gpu.get('id')
                count = gpu.get('count', 1)
                if name and type(count) is int and 1 <= count <= 64:
                    names = [name] * count
                else:
                    names = [card.get('displayName') for card in raw.get('runtime', {}).get('gpus', [])]
            if names and all(isinstance(n, str) and n.strip() for n in names):
                cards = [dict(name=n, memory_mb=None, driver=None) for n in names]
                source = 'provider_unverified'
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
            pass
    matched = (source in ('nvidia-smi', 'simulated') and len(cards) == rung.gpu_count
               and all(_matches(rung.gpu_type, card['name']) for card in cards))
    return dict(requested_gpu=rung.gpu_type, observed_gpus=cards, matched=matched, strict=strict,
                source=source, checked_at=datetime.now(timezone.utc).isoformat())
