"""Package an optional frozen replay. No source files or test outcomes are archived."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

NAME = 'Physical-JEPA-Memory-Frozen'
NOTE = """Physical-JEPA / physical memory. Research snapshot, 17 December 2026.

This archive belongs with the composition study, including the test design at
b954b0f1869fcba8eafd765d78c97f9c3419252a and later relocation checks.
Repository https://github.com/CLMNTGQ/Physical-JEPA
Use the accompanying release including experiments/composition/replay.sh.

Extract next to README.md at the repository root and run
    bash experiments/composition/replay.sh

The 180 CPU state dictionaries cover 2 domains x 6 models x 15 initializations.
Indices 0 to 2 are pilot fits and 3 to 14 are the evaluation fits.
Two training files include the fitted target projections. Scoring regenerates
the simulations and outputs in a temporary directory. SHA-256 checksums detect
accidental changes. Use only a trusted archive and trusted code.
"""


def names():
    for d in ('platform','spring'):
        yield d+'-train.npz'
        for method in ('matrix','add','learned','outer','noalign','trace'):
            for seed in range(15):
                yield f'{d}-{method}-{seed}.pt'


def export(folder, path):
    with ZipFile(path,'x') as out:
        def add(f, data):
            info = ZipInfo(NAME+'/'+f, (2026,12,17,0,0,0))
            info.external_attr = 0o100644 << 16
            out.writestr(info, data, compress_type=ZIP_DEFLATED)
        lines = []
        for f in names():
            b = (folder/f).read_bytes()
            lines.append(f'{sha256(b).hexdigest()}  {f}\n')
            add(f,b)
        add('SHA256SUMS', ''.join(lines).encode())
        add('README.txt', NOTE.encode())
    with ZipFile(path) as out:
        assert len(out.namelist()) == 184 and out.testzip() is None


def verify(folder):
    expected = [f'{sha256((folder/name).read_bytes()).hexdigest()}  {name}' for name in names()]
    if expected != (folder/'SHA256SUMS').read_text().splitlines():
        raise ValueError('checksum mismatch')
    print('Verified 180 model states and two training files.')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--cache', type=Path, default=Path('.physical-jepa-cache/composition'))
    cli.add_argument('--output', type=Path, default=Path(NAME+'.zip'))
    cli.add_argument('--verify', type=Path)
    opt = cli.parse_args()
    verify(opt.verify) if opt.verify else export(opt.cache, opt.output)
