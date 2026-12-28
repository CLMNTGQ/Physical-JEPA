"""Fixed sensor-only comparators on exposed MicroDuck rigid-body references."""
import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

from common import save


DIGESTS = {
    'body.csv': '0c0294d51b3d2999ac2ef271a7e37074831e75b4c1d1e1515a7a01a49acb8c81',
    'body_start.csv': '3578a126ff469546b09e5d3d4a02750e58395de5e7b4fadb4cdf7aa48bac4dcc',
    'body_meta.csv': '124bc6cbe381186c906415f0c5b48ba09656a5ae767b59a966319e6a0b7b492d',
}
SEEDS = (20261222, 62027101, 62027102)
LOADS = (0, 35, 95)
ACTIONS = (5, 2)
STEPS = (2.5, 1.25)
TIMES = (20, 100, 200, 400, 2400)
VIEWS = ('joints', 'last', 'change', 'gyro', 'accel')
SPLITS = ('other_seed_other_step', 'other_seed_same_step', 'same_seed_other_step')


def read(file):
    if hashlib.sha256(file.read_bytes()).hexdigest() != DIGESTS[file.name]:
        raise ValueError(f'Unexpected evaluator input {file.name}')
    with file.open() as f:
        for r in csv.DictReader(f):
            yield (int(r['seed']), int(r['payload_g']), int(r['command']), float(r['dt_ms'])), r


def load(folder):
    expected = set(product(SEEDS, LOADS, ACTIONS, STEPS))
    times = {}
    for key, r in read(folder/'body_meta.csv'):
        if key in times:
            raise ValueError('Duplicate metadata')
        touched = [float(r[k]) for k in ('first_touch_ms', 'fast_touch_ms') if r[k]]
        if any(not 0 <= t < 2400 for t in touched):
            raise ValueError('Invalid touch time')
        stop = min(touched, default=np.inf)
        if (int(r['checked_ticks']) != sum(20*i < stop for i in range(1,121))
                or any(float(r[k]) != 0 for k in ('mismatch_ticks','start_delta_max','prefix_delta_max'))):
            raise ValueError('Pre-contact check failed')
        times[key] = stop
    if set(times) != expected or min(times.values()) <= 200:
        raise ValueError('Missing cases or primary window reaches contact')
    traces = {key: np.full((121,20), np.nan) for key in expected}
    for file, ticks in [('body_start.csv', range(1)), ('body.csv', range(1,121))]:
        for key, r in read(folder/file):
            t = int(r['tick'])
            row = [float(r[f's{i}']) for i in range(20)]
            if (t not in ticks or key not in traces or not np.isfinite(row).all()
                    or np.isfinite(traces[key][t]).any()):
                raise ValueError('Invalid sensor row')
            traces[key][t] = row
    if not np.isfinite(list(traces.values())).all():
        raise ValueError('Incomplete series')
    for s, m, h in product(SEEDS, LOADS, STEPS):
        np.testing.assert_array_equal(traces[s,m,5,h][0], traces[s,m,2,h][0])
    return traces, times


def view(trace, ms, group):
    if group == 'settled' and ms == 0:
        return trace[0,6:]
    if ms not in TIMES:
        raise ValueError('Unknown cutoff')
    x = trace[1:ms//20+1]
    if group == 'joints':
        return x[:,6:]
    if group == 'last':
        return x[-1,6:]
    if group == 'change':
        return x[:,6:]-x[0,6:]
    if group == 'gyro':
        return x[:,:3]
    if group == 'accel':
        return x[:,3:6]
    raise ValueError('Unknown sensor group')


def estimate(query, references):
    """No contact, seed, integration step, query load or target data."""
    dist = np.square(references-query).reshape(3,-1).sum(axis=1)
    closest = dist == dist.min()
    direction = references[2]-references[0]
    norm2 = np.sum(direction**2)
    fraction = np.sum((query-references[0])*direction)/norm2 if norm2 else .5
    return closest/closest.sum(), 95*fraction, int(norm2 == 0)


def pairs(split):
    for ref, query, src, dst in product(SEEDS, SEEDS, STEPS, STEPS):
        if ((ref == query) == (split == 'same_seed_other_step')
                and (src == dst) == (split == 'other_seed_same_step')):
            yield ref, query, src, dst


def score(traces, action, split, ms, group):
    for ref, query, src, dst in pairs(split):
        refs = np.stack([view(traces[ref,m,action,src], ms, group) for m in LOADS])
        for i,m in enumerate(LOADS):
            sample = view(traces[query,m,action,dst], ms, group)
            probs, projected, collapsed = estimate(sample, refs)
            yield dict(ref_seed=ref, query_seed=query, source_ms=src, query_ms=dst,
                       payload_g=m, credit=probs[i], tie=int(np.count_nonzero(probs)>1),
                       estimate_g=projected, collapsed=collapsed)


def summary(rows):
    def accuracy(key=None, value=None):
        return 100*np.mean([r['credit'] for r in rows if key is None or r[key] == value])
    def rmse(label=None):
        return np.sqrt(np.mean([(r['estimate_g']-r['payload_g'])**2 for r in rows
                                if label is None or r['payload_g']==label]))
    return dict(n=len(rows), ties=sum(r['tie'] for r in rows), accuracy_pct=accuracy(),
                load0_pct=accuracy('payload_g',0), load35_pct=accuracy('payload_g',35),
                load95_pct=accuracy('payload_g',95),
                worst_seed_pct=min(accuracy('query_seed',s) for s in SEEDS),
                query_coarse_pct=accuracy('query_ms',2.5), query_fine_pct=accuracy('query_ms',1.25),
                collapsed=sum(r['collapsed'] for r in rows), rmse_g=rmse(), middle_rmse_g=rmse(35))


def run(folder, out):
    traces, times = load(folder)
    summaries, cases = [], []
    windows = [(0,'settled'), *product(TIMES,VIEWS)]
    for action, split, (ms, group) in product(ACTIONS, SPLITS, windows):
        n = sum(t <= ms for k,t in times.items() if k[2]==action)
        header = dict(command=action, split=split, ms=ms, group=group, touched_of_18=n)
        rows = list(score(traces, action, split, ms, group))
        summaries.append(dict(**header, **summary(rows)))
        if ms in (0,200) and split == SPLITS[0]:
            cases.extend(dict(**header, **r) for r in rows)
    out.mkdir(parents=True, exist_ok=True)
    save(out/'summary.csv', summaries)
    save(out/'cases.csv', cases)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    run(args.folder, args.out)
