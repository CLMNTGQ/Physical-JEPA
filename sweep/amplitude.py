"""Optimistic distances to fixed forecast directions. No predictor leaves this evaluator."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from action_contrasts import archive, capture, components
from command_routing import FULL
from common import ROOT,save
from infer import Forecast
from readout import representations,verified
from source_audit import inputs
from teacher_replay import SEEDS

TARGETS = ('effect','action_gap','load_gap')
BLOCKS = {'both':slice(None),'320':slice(0,16),'336':slice(16,32)}


def distance(target,*directions):
    """Minimum squared error over the span, including collinear and zero columns."""
    y = target.reshape(-1)
    x = np.stack([np.broadcast_to(z,target.shape).reshape(-1) for z in directions],1)
    coeff,_,_,_ = np.linalg.lstsq(x,y,rcond=None)
    residual = y-x@coeff
    np.testing.assert_allclose(x.T@residual/y.size,0.,atol=1e-9)
    return np.mean(residual**2)


def split(z,vector):
    # family x payload x tile x launch x command x coordinate
    d = z[:,:,:1]-z
    mean = d.mean(-2,keepdims=True)
    b = (mean*vector).sum(-1)
    c = ((d-mean)*vector).sum(-1)
    np.testing.assert_allclose(b+c,(d*vector).sum(-1),atol=1e-10)
    return b,c


def errors(y,b,c,t,u,direct):
    mse = lambda p: np.mean((p-y)**2)
    losses = dict(zero=mse(0.),direct_xy=mse(direct),intact=mse(b+c),mean_only=mse(b),
                  scale_all=distance(y,b+c),scale_centered=distance(y-b,c),
                  scale_both=distance(y,b,c))
    assert losses['scale_all']<=losses['intact']+1e-9
    assert losses['scale_centered']<=min(losses['intact'],losses['mean_only'])+1e-9
    assert losses['scale_both']<=min(losses['zero'],losses['scale_all'],losses['scale_centered'])+1e-9
    for name,part in [('centered',b+u),('whole',t+u)]:
        losses[name+'_same'] = mse(part)
        losses[name+'_other'] = mse(part[...,::-1,:])
    return losses


def compute(cache):
    torch.set_num_threads(1)
    h = inputs()
    saved = {}
    for seed in SEEDS:
        model = Forecast(ROOT/'weights'/f'paired-{seed}.npz')
        z = capture(model,h)[0].astype(float)
        vector = model.reader[...,0].astype(float)*model.scale[0]*1000.
        saved[seed] = split(z,vector),vector
    truth,forecasts = archive()
    for name,seed,z,_ in representations(verified(cache,None,1)):
        if name!='teacher':
            continue
        i = SEEDS.index(seed)
        (b,c),vector = saved[seed]
        np.testing.assert_allclose(b+c,forecasts[FULL][i],rtol=0,atol=1e-4)
        t,u = split(z.swapaxes(2,3),vector)
        terms = [components(a) for a in (truth,b,c,t,u,forecasts['direct_xy'][i])]
        for target in TARGETS:
            for block,sl in BLOCKS.items():
                scores = errors(*(a[target][sl] for a in terms))
                for method,value in scores.items():
                    yield dict(seed=seed,target=target,block=block,method=method,mse_mm2=value)


def run(cache,out):
    rows = list(compute(cache))
    summary = []
    with (ROOT/'routing/summary.csv').open() as f:
        reference = {(r['target'],r['model']):float(r['rmse_mm']) for r in csv.DictReader(f)}
    for t,b,m in dict.fromkeys((r['target'],r['block'],r['method']) for r in rows):
        a = [r['mse_mm2'] for r in rows if (r['target'],r['block'],r['method'])==(t,b,m)]
        assert len(a)==5
        rmse = np.sqrt(a).mean()
        key = {'intact':FULL,'mean_only':'mean_predictor'}.get(m,m)
        if b=='both' and (t,key) in reference:
            np.testing.assert_allclose(rmse,reference[t,key],rtol=0,atol=1e-5)
        summary.append(dict(target=t,block=b,method=m,rmse_mm=rmse,mse_mm2=np.mean(a)))
    out.mkdir(exist_ok=True,parents=True)
    save(out/'summary.csv',summary)
    save(out/'fits.csv',rows)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.cache,args.out)
