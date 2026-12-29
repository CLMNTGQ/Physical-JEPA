"""Produce source-only predictions before loading any evaluation launch."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from models import NAMES,SEEDS,fit,simple
from paired import observations
from panels import public,outcomes,PANELS


def write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def probes(source):
    swapped=source.copy()
    swapped[:,0]=np.roll(source[:,0],3,0)
    return np.concatenate([source,swapped])


def forecast(out,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True,parents=True)
    x,_=public('fit')
    y=outcomes('fit')
    draws={panel:probes(public(panel)[0]) for panel in PANELS}
    combined=np.concatenate(list(draws.values()))
    paired=observations()
    if seed==SEEDS[0]:
        baseline=simple(x,y)
        np.savez(out/'simple.npz',**baseline(combined))
        np.savez(out/'pairs_simple.npz',**baseline(paired))
    log=[]
    results={}
    pairs={}
    for name in NAMES:
        fn,trace=fit(x,y,name,seed)
        pred=fn(combined)
        if not np.isfinite(pred).all():
            raise ValueError(name)
        altered=combined[:8].copy()
        altered[:,2]=0
        np.testing.assert_allclose(fn(altered)[:,0],pred[:8,0],atol=1e-4,rtol=0.)
        results[name]=pred
        pairs[name]=fn(paired)
        log.extend(trace)
        print(seed,name,trace[-1]['loss'],flush=True)
    np.savez(out/f'pairs_{seed}.npz',**pairs)
    write(out/f'train_{seed}.csv',log)
    np.savez(out/f'predictions_{seed}.npz',**results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    args=p.parse_args()
    forecast(args.out,args.seed)
