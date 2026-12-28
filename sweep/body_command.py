"""Cross-command diagnostic with a disjoint third seed for the unloaded offset."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from body_sensors import (ACTIONS, LOADS, SEEDS, STEPS, SPLITS, estimate, load, pairs,
                          score, summary, view)
from common import save


WINDOWS = ((0,'settled'), (200,'joints'), (200,'last'))
MODES = ('matched','raw','translated')


def offset_seed(ref, query):
    only, = set(SEEDS)-{ref,query}
    return only


def transfer(traces, source, target, ms, group, mode):
    if mode=='matched':
        return list(score(traces,target,SPLITS[0],ms,group))
    if mode not in MODES:
        raise ValueError('Unknown mode')
    rows = []
    for ref, query, src, dst in pairs(SPLITS[0]):
        anchors = np.stack([view(traces[ref,m,source,src],ms,group) for m in LOADS])
        if mode=='translated':
            k = offset_seed(ref,query)
            diff = view(traces[k,0,target,src],ms,group)-view(traces[k,0,source,src],ms,group)
            anchors = anchors+diff
        for i,m in enumerate(LOADS):
            sample = view(traces[query,m,target,dst],ms,group)
            probs, projected, collapsed = estimate(sample,anchors)
            rows.append(dict(ref_seed=ref, query_seed=query, source_ms=src, query_ms=dst,
                             payload_g=m, credit=probs[i], tie=int(np.count_nonzero(probs)>1),
                             estimate_g=projected, collapsed=collapsed))
    return rows


def alignment(traces, ms, group):
    for k,h in product(SEEDS,STEPS):
        a,b = [view(traces[k,95,c,h],ms,group)-view(traces[k,0,c,h],ms,group) for c in ACTIONS]
        scale = np.linalg.norm(a)*np.linalg.norm(b)
        yield dict(seed=k, dt_ms=h, ms=ms, group=group, degenerate=int(scale==0),
                   cosine=np.sum(a*b)/scale if scale else None)


def run(folder, out):
    traces,_ = load(folder)
    summaries, axes = [], []
    for ms, group in WINDOWS:
        axes.extend(alignment(traces,ms,group))
        for source,target in ((5,2),(2,5)):
            scores = [transfer(traces,source,target,ms,group,m) for m in MODES]
            if ms==0 and not scores[0]==scores[1]==scores[2]:
                raise ValueError('Control depends on unassigned command')
            for mode,rows in zip(MODES,scores,strict=True):
                summaries.append(dict(source=target if mode=='matched' else source, target=target,
                                      ms=ms, group=group, mode=mode, **summary(rows)))
    out.mkdir(parents=True,exist_ok=True)
    save(out/'command.csv',summaries)
    save(out/'axes.csv',axes)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    run(args.folder,args.out)
