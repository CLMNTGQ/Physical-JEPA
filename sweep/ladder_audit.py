"""Read-only, evaluator-side check on reduced engineering fixtures."""
import argparse
import csv
import hashlib
from itertools import product, permutations
from pathlib import Path

import numpy as np

from common import save

DIGESTS = {
    'samples.csv':'5819b6ed64118ec6075aba302047309e8f71ac207263db3a7831a9f082612ad9',
    'runs.csv':'5baf3844d287b673927fa531179b0d306b3308fb4bd6228910bf43245c4d0c41',
}
LOADS = (0,35,95)
STEPS = (2.5,1.25,.625)
RESTS = (100,1000)
TIMES = (0,20,60,120,600)
CELLS = tuple(product((1,2),('memory','elastic'),('off','on'),(0,4)))


def read(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGESTS[path.name]:
        raise ValueError(f'Unexpected evaluator input {path.name}')
    with path.open() as f:
        for r in csv.DictReader(f):
            cell = int(r['level']),r['material'],r['gap'],int(r['pulse_N'])
            yield (*cell,int(r['payload_g']),int(r['rest_ms']),float(r['dt_ms'])),r


def load(folder):
    expected = {(*c,m,r,h) for c,m,r,h in product(CELLS,LOADS,RESTS,STEPS)}
    times = {}
    for key,r in read(folder/'runs.csv'):
        if key in times:
            raise ValueError('Duplicate trace')
        times[key]=float(r['first_contact_ms'])
    if times.keys()!=expected or not np.isfinite(list(times.values())).all():
        raise ValueError('Unexpected runs')
    signals = {k:np.full(31,np.nan) for k in expected}
    for key,r in read(folder/'samples.csv'):
        ms,y = int(r['ms']),float(r['travel_mm'])
        if (ms not in range(0,601,20) or key not in signals or
                not np.isnan(signals[key][ms//20]) or not np.isfinite(y)):
            raise ValueError('Malformed sample')
        signals[key][ms//20]=y
    if not np.isfinite(list(signals.values())).all():
        raise ValueError('Incomplete series')
    for cell,m,h in product(CELLS,LOADS,STEPS):
        a,b=[(*cell,m,r,h) for r in RESTS]
        n=int(min(times[a],times[b])//20)+1
        np.testing.assert_array_equal(signals[a][:n],signals[b][:n])
        if cell[1]=='elastic':
            np.testing.assert_array_equal(signals[a],signals[b])
    return signals,times


def compare(twins):
    delta = twins[0]-twins[1]
    spread = np.ptp(twins,axis=1).max()
    smallest = abs(delta).min()
    sign = np.all(delta>0) or np.all(delta<0)
    return dict(min_effect_mm=smallest,max_spread_mm=spread,
                resolved=int(sign and smallest>spread))


def credit(clip, prototypes, label):
    # No condition metadata or companion clip reaches the distance calculation.
    dist = np.square(prototypes-clip).sum(1)
    winners = dist==dist.min()
    return winners[label]/winners.sum()


def analyse(signals,times):
    effects,results = [],[]
    for cell,m,t in product(CELLS,LOADS,TIMES):
        level,material,gap,pulse = cell
        key = dict(level=level,material=material,gap=gap,pulse_N=pulse,held_g=m,ms=t)
        twins = np.array([[signals[*cell,m,r,h][t//20] for h in STEPS] for r in RESTS])
        pre = sum(t<=times[*cell,m,r,h] for r,h in product(RESTS,STEPS))
        effects.append(dict(**key,pre_count=pre,**compare(twins)))
        for src,dst in permutations(STEPS,2):
            def view(mass,rest,step):
                return signals[*cell,mass,rest,step][:1+t//20]
            prototypes = np.array([np.mean([view(b,r,src) for b in LOADS if b!=m],axis=0)
                                   for r in RESTS])
            acc = [credit(view(m,r,dst),prototypes,j) for j,r in enumerate(RESTS)]
            results.append(dict(**key,reference_ms=src,test_ms=dst,accuracy_pct=50*sum(acc)))
    return effects,results


def summarize(effects,results):
    for level,material,t in product((1,2),('memory','elastic'),TIMES):
        def include(x):
            return (x['level'],x['material'],x['ms'])==(level,material,t)
        group = [x for x in effects if include(x)]
        scores = [x for x in results if include(x)]
        by_load = [np.mean([x['accuracy_pct'] for x in scores if x['held_g']==m]) for m in LOADS]
        yield dict(level=level,material=material,ms=t,cells=len(group),
                   pre_count=sum(x['pre_count'] for x in group),
                   resolved=sum(x['resolved'] for x in group),
                   comparisons=2*len(scores),accuracy_pct=np.mean(by_load),worst_load_pct=min(by_load),
                   load0_pct=by_load[0],load35_pct=by_load[1],load95_pct=by_load[2])


def run(folder,out):
    effects,results = analyse(*load(folder))
    out.mkdir(exist_ok=True,parents=True)
    save(out/'ladder_pairs.csv',effects)
    save(out/'ladder_scores.csv',results)
    save(out/'ladder_summary.csv',summarize(effects,results))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    run(args.folder,args.out)
