"""Build or verify the 168 frozen v2 predictors. Requires only the standard library."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path('Physical-JEPA-Transfer-Frozen')
README = """Physical-JEPA / predictor update study, 17 December 2026

Use the repository's December 17 transfer study with the matching requirements.
https://github.com/CLMNTGQ/Physical-JEPA
The internal test design was frozen at 4eb35c376fc88993aa2a8187a806c260714be883.

Extract next to README.md at the repository root, then run
    bash experiments/replay_transfer.sh
This verifies SHA-256 checksums before loading weights, regenerates simulation
inputs, fits readouts and compares the new scores to the versioned tables.
Use an unchanged checkout. Do not load checkpoints from untrusted sources.

width/ contains 120 checkpoints (two domains, five configurations, 12 seeds).
transfer/ contains 48 checkpoints (three settings, 16 seeds). Each checkpoint
contains the original and updated predictor in a fixed embedding space.
Simulation results, candidate rankings, and readouts are recomputed by the
repository. The original paper's checkpoint archive is separate. This replay
excludes the original scalar archive and the separately trained direct bound.
A replay on one machine does not constitute independent replication.
"""


def entries():
    for task in ('grasp', 'walk'):
        for tag in ('k1', 'k8', 'k32', 'time8', 'mask8'):
            for seed in range(12):
                yield 'width', f'{task}-{tag}-{seed}.pt'
    for task in ('push', 'spring', 'pixels'):
        for seed in range(16):
            yield 'transfer', f'{task}-{seed}.pt'


def export(args):
    with ZipFile(args.output, 'x') as out:
        lines = []
        def add(name, payload):
            info = ZipInfo((ROOT/name).as_posix(), date_time=(2026, 12, 17, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            out.writestr(info, payload, compress_type=ZIP_DEFLATED, compresslevel=6)
        for folder, filename in entries():
            data = (getattr(args, folder)/filename).read_bytes()
            key = f'{folder}/{filename}'
            lines.append(f'{hashlib.sha256(data).hexdigest()}  {key}\n')
            add(key, data)
        add('README.txt', README.encode())
        add('SHA256SUMS', ''.join(lines).encode())
    with ZipFile(args.output) as z:
        if z.testzip() is not None or len(z.namelist()) != 170:
            raise ValueError('bad archive')


def verify(root):
    lines = (root/'SHA256SUMS').read_text().splitlines()
    expected = []
    for folder, name in entries():
        digest = hashlib.sha256((root/folder/name).read_bytes()).hexdigest()
        expected.append(f'{digest}  {folder}/{name}')
    if lines != expected:
        raise ValueError('checkpoint checksum mismatch')
    print(f'Verified {len(lines)} checkpoints.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--width', type=Path, default=Path('.physical-jepa-cache/width'))
    cli.add_argument('--transfer', type=Path, default=Path('.physical-jepa-cache/transfer'))
    cli.add_argument('--output', type=Path, default=ROOT.with_suffix('.zip'))
    cli.add_argument('--verify', type=Path)
    opt = cli.parse_args()
    verify(opt.verify) if opt.verify else export(opt)
