"""Package and check CPU state dictionaries only. No inputs or outcomes are included."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from evidence_net import MODES, DEV, TEST, INITS, DOMAINS

NAME = 'Physical-JEPA-Evidence-Frozen'
NOTE = """Physical-JEPA / independent physical evidence, 18 December 2026.

Use with https://github.com/CLMNTGQ/Physical-JEPA and the study locked at
431ef52afda50f950ff587e2f3dfced9e9db3a80. Extract at the root of a checkout
with experiments/evidence/replay.sh and run

    bash experiments/evidence/replay.sh

There are 320 CPU model state dictionaries. Each of two domains uses eight
models, ten data populations (0 and 1 for development) and two initializations.
The script regenerates training inputs for the count control and the query
families from the locked specifications. Check the SHA256SUMS file before replay.
"""


def names():
    for d in DOMAINS:
        for p in (*DEV, *TEST):
            for mode in MODES:
                for i in INITS:
                    yield f'{d}-{mode}-{p}-{i}.pt'


def export(folder, path):
    with ZipFile(path, 'x') as out:
        def add(f, data):
            info = ZipInfo(NAME+'/'+f, (2026, 12, 18, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            out.writestr(info, data, compress_type=ZIP_DEFLATED)
        lines = []
        for f in names():
            b = (folder/f).read_bytes()
            lines.append(f'{sha256(b).hexdigest()}  {f}\n')
            add(f, b)
        add('SHA256SUMS', ''.join(lines).encode())
        add('README.txt', NOTE.encode())
    with ZipFile(path) as out:
        assert len(out.namelist()) == 322 and out.testzip() is None


def verify(folder):
    expected = [f'{sha256((folder/name).read_bytes()).hexdigest()}  {name}' for name in names()]
    if expected != (folder/'SHA256SUMS').read_text().splitlines():
        raise ValueError('checksum mismatch')
    print('Verified 320 states.')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--cache', type=Path, default=Path('.physical-jepa-cache/evidence'))
    cli.add_argument('--output', type=Path, default=Path(NAME+'.zip'))
    cli.add_argument('--verify', type=Path)
    opt = cli.parse_args()
    verify(opt.verify) if opt.verify else export(opt.cache, opt.output)
