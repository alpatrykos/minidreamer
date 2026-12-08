"""Small deterministic CPU workload included in the fake provider snapshot."""
import io
import json
from pathlib import Path
import sys
import tarfile


def main(output):
    # Each stage can be resumed from its checkpoint and the example observations.
    observations = []
    for step in (1, 2):
        observations.append(sum(i * i for i in range(step * 100)))
        result = json.dumps(dict(job=output.name, step=step, total=sum(observations))).encode()
        (output / 'result.json').write_bytes(result)
        replay = output / 'replay'
        replay.mkdir(exist_ok=True)
        with tarfile.open(replay / f'step-{step}.tar', 'w') as bundle:
            for name, content in [('checkpoint.json', result), ('replay.json', json.dumps(observations).encode())]:
                info = tarfile.TarInfo(name)
                info.size = len(content)
                bundle.addfile(info, io.BytesIO(content))
    print(f'{output.name} completed {len(observations)} steps')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        print('smoke workload ready')
    else:
        main(Path(sys.argv[1]))
