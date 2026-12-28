"""Diagnostic conditioning on a separate pre-contact body measurement."""
import argparse
from itertools import permutations, product
from pathlib import Path

import numpy as np

from common import save
from ladder_audit import LOADS, STEPS, TIMES, RESTS, credit, load, read

METHODS = ('mean', 'speed', 'mass')


def fraction(a, b, q):
    if not np.isfinite([a,b,q]).all() or a==b:
        raise ValueError('Unusable reference')
    return (q-a)/(b-a)


def speed_table(folder):
    values = {}
    for key, row in read(folder/'samples.csv'):
        level,law,gap,pulse,m,r,h = key
        if row['ms']=='20' and pulse==4:
            values[key] = float(row['speed_mm_s'])
    speeds = {}
    for level,m,h in product((1,2),LOADS,STEPS):
        v = values[level,'elastic','off',4,m,100,h]
        if any(values[level,law,gap,4,m,r,h]!=v for law,gap,r in
               product(('memory','elastic'),('off','on'),RESTS)):
            raise ValueError('Body reading depends on plate')
        speeds[level,m,h] = v
    return speeds


def predict(source_a, source_b, w):
    # No target trajectory, preparation or score enters the forecast.
    return (1-w)*source_a + w*source_b


def evaluate(folder):
    paths, times = load(folder)
    if min(times.values())<=20:
        raise ValueError('Body reading overlaps contact')
    speeds = speed_table(folder)
    for level, law, m, method in product((1,2),('memory','elastic'),LOADS,METHODS):
        a,b = [u for u in LOADS if u!=m]
        scores = {t:[] for t in TIMES}
        weights = []
        for src,dst in permutations(STEPS,2):
            w = .5
            if method=='speed':
                w = fraction(speeds[level,a,src],speeds[level,b,src],speeds[level,m,dst])
            if method=='mass':
                w = fraction(a,b,m)
            weights.append(w)
            for gap,pulse in product(('on','off'),(0,4)):
                def twins(mass,step):
                    return np.stack([paths[level,law,gap,pulse,mass,r,step] for r in RESTS])
                estimates = predict(twins(a,src),twins(b,src),w)
                mixture = estimates.mean(axis=0)
                for label,actual in enumerate(twins(m,dst)):
                    for t in TIMES:
                        i=t//20
                        scores[t].append((credit(actual[:i+1],estimates[:,:i+1],label),
                                         (estimates[label,i]-actual[i])**2,
                                         (mixture[i]-actual[i])**2))
        for t,rows in scores.items():
            acc,linked,independent = np.mean(rows,axis=0)
            yield dict(level=level,material=law,held_g=m,method=method,ms=t,
                       n=len(rows),accuracy_pct=100*acc,linked_rmse_mm=np.sqrt(linked),
                       mixture_rmse_mm=np.sqrt(independent),min_weight=min(weights),max_weight=max(weights))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    save(args.output,evaluate(args.folder))
