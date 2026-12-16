"""Export reproducible mechanical inputs, or score a frozen external cost model.

The policy receives one (2, 220) float32 array per call and returns two costs.
The scorer regenerates query costs only after reading an immutable forecast array.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('grasp', 'walk')
SPLITS = ('dev', 'test')


def sizes(split):
    with open(ROOT/'results'/('groups_'+split+'.csv'), newline='') as source:
        return {r['domain']: int(r['n']) for r in csv.DictReader(source)}


def permutation(domain, split):
    """Fixed public permutation. This avoids grouping adjacent queries in a batch."""
    seed = 7243 + 2*DOMAINS.index(domain) + SPLITS.index(split)
    return np.random.default_rng(seed).permutation(sizes(split)[domain]*4)


def apply_policy(observations, policy):
    """The callable must be stateless across independent records. Lower scores win."""
    x = np.load(observations, allow_pickle=False, mmap_mode='r')
    if x.ndim != 3 or x.shape[1:] != (2, 220) or x.dtype != np.float32:
        raise ValueError('Expected float32 observations of shape (queries, 2, 220)')
    out = np.empty(x.shape[:2], dtype=np.float64)
    for i, record in enumerate(x):
        row = np.asarray(policy(record.copy()), dtype=float)
        if row.shape != (2,) or not np.isfinite(row).all():
            raise ValueError('Return two finite values per decision')
        out[i] = row
    return out


def restore(pred, domain, split):
    ix = permutation(domain, split)
    pred = np.asarray(pred)
    if pred.shape != (len(ix), 2) or pred.dtype.kind not in 'fiu' or not np.isfinite(pred).all():
        raise ValueError(f'Provide {len(ix)} rows of two finite real forecasts')
    return pred[np.argsort(ix)].reshape(-1, 2, 2, 2)


def assess(forecasts, domain, split):
    from records import outcomes
    pred = restore(forecasts, domain, split)
    print('Frozen scores SHA-256', sha256(pred.astype('<f8').tobytes()).hexdigest(), flush=True)
    _, costs, _ = outcomes(domain, split, len(pred))
    choices = pred.argmin(-1)
    oracle = costs.argmin(-1)
    correct = choices == oracle[:, None]
    reversal = oracle[:, 0] != oracle[:, 1]
    penalties = np.abs(costs[..., 0]-costs[..., 1])[:, None]*(~correct)
    return dict(groups=len(pred), regret=float(penalties.mean()), accuracy=float(correct.mean()),
                both_on_reversal=float(correct[reversal].all(-1).mean()),
                false_switch=float((choices[..., 0] != choices[..., 1])[~reversal].mean()),
                nuisance_flip=float((choices[:, 0] != choices[:, 1]).mean()))


def package(cache, path):
    import torch
    from learn import METHODS, NSEED
    from records import support
    torch.set_num_threads(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sums = []

    def store(name, payload):
        entry = ZipInfo('Physical-JEPA-Frozen/'+name)
        entry.compress_type = ZIP_DEFLATED
        entry.external_attr = 0o100644 << 16
        archive.writestr(entry, payload)
        sums.append(sha256(payload).hexdigest()+'  '+name)

    with ZipFile(path, 'w') as archive:
        store('README.txt', (ROOT/'experiments'/'bundle.txt').read_bytes())
        for domain in DOMAINS:
            store('cache/'+domain+'.npz', (cache/(domain+'.npz')).read_bytes())
            for method in METHODS:
                for seed in range(NSEED):
                    name = f'{domain}-{method}-{seed}.pt'
                    checkpoint = torch.load(cache/name, map_location='cpu', weights_only=True)
                    if method == 'labels128':
                        # Direct costs get a positive affine recalibration on the same labels.
                        assert checkpoint['heads'][0][0].item() > 0
                    store('cache/'+name, (cache/name).read_bytes())
            for split in SPLITS:
                x = support(domain, split, sizes(split)[domain]).features
                ix = permutation(domain, split)
                queries = x.reshape(-1, 2, 220)[ix]
                assert np.array_equal(queries[:, 0, :-1], queries[:, 1, :-1])
                assert (queries[..., -1] == np.array([-1., 1.])).all()
                assert np.array_equal(queries[np.argsort(ix)].reshape(x.shape), x)
                buffer = BytesIO()
                np.save(buffer, queries, allow_pickle=False)
                store('inputs/'+domain+'-'+split+'.npy', buffer.getvalue())
        store('SHA256SUMS', ('\n'.join(sums)+'\n').encode())
    with ZipFile(path) as a:
        assert a.testzip() is None
        print(len(a.namelist()), 'entries checked.', sha256(path.read_bytes()).hexdigest(), path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_subparsers(dest='operation', required=True)
    pack = mode.add_parser('export')
    pack.add_argument('--cache', type=Path, default=Path('.physical-jepa-cache'))
    pack.add_argument('--output', type=Path, default=Path('Physical-JEPA-Frozen.zip'))
    score = mode.add_parser('score')
    score.add_argument('--domain', choices=DOMAINS, required=True)
    score.add_argument('--split', choices=SPLITS, required=True)
    score.add_argument('--forecasts', type=Path, required=True)
    args = parser.parse_args()
    if args.operation == 'export':
        package(args.cache, args.output)
    else:
        print(assess(np.load(args.forecasts, allow_pickle=False), args.domain, args.split))
