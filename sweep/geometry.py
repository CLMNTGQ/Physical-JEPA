"""Frozen diagnostics. Future clips and all paired worlds are evaluator-only."""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import ROOT, save
from infer import Forecast
from interaction import frozen
from readout import verified
from source_audit import inputs
from teacher_replay import SEEDS


def measure(values, grouped=True):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim < 2 or not x.size or not np.isfinite(x).all():
        raise ValueError('Expected finite features')
    if grouped and x.shape[-2] != 8:
        raise ValueError('Expected eight commands')
    flat = x.reshape(-1, x.shape[-1])
    centred = flat - flat.mean(0)
    total = np.square(flat).sum()
    energy = np.square(centred).sum()
    rank = share = 0.
    if np.all(flat == flat[0]):
        energy = 0.
    if energy > 0:
        eig = np.linalg.eigvalsh(centred.T @ centred)
        p = eig[eig > 0] / eig[eig > 0].sum()
        rank = np.exp(-p @ np.log(p))
        singular = np.linalg.svd(centred, compute_uv=False)**2
        q = singular[singular>0]/singular.sum()
        np.testing.assert_allclose(rank, np.exp(-q @ np.log(q)), rtol=1e-8)
        if grouped:
            groups = flat.reshape(-1, 8, x.shape[-1])
            share = np.square(groups - groups.mean(0)).sum()/energy
    return dict(clips=len(flat), variation=energy / total if total else 0.,
                effective_rank=rank, within_command=share if grouped else None)


def match(x):
    if x.shape[0]!=32 or x.shape[-2]!=8 or not np.isfinite(x).all():
        raise ValueError('Expected complete families and commands')
    y = x - x.mean(-2, keepdims=True)
    norm = np.linalg.norm(y,axis=-1,keepdims=True)
    unit = y / np.where(norm==0,1,norm)
    sim = unit @ np.roll(unit,16,axis=0).swapaxes(-1,-2)
    ties = sim == sim.max(-1,keepdims=True)
    weights = ties / ties.sum(-1,keepdims=True)
    by_label = np.array([np.roll(weights,k,axis=-1).diagonal(axis1=-2,axis2=-1)
                         .reshape(32,-1).mean(1) for k in range(8)])
    np.testing.assert_allclose(by_label.mean(0),.125,atol=1e-12,rtol=0)
    return 100*by_label[0]


def views(x):
    if x.shape[:5]!=(32,3,2,12,8):
        raise ValueError('Wrong archive')
    cells = x[:,(0,2)].astype(float)
    cells[16:] = cells[16:,:,::-1].copy()
    base = np.broadcast_to(cells[:,:,:,:1],cells[:,:,:,1:].shape)
    other = cells[:,:,:,1:]
    delta = base-other
    return {'motion':np.stack((base,other),axis=4),'interaction':delta[:,1]-delta[:,0]}


@torch.no_grad()
def run(cache,out):
    torch.set_num_threads(1)
    traces = verified(cache,None,1)
    h = inputs()
    rows,results = [],[]
    for seed in SEEDS:
        model = Forecast(ROOT/'weights'/f'paired-{seed}.npz')
        raw = ((traces-model.mean)/model.std).reshape(32,3,2,12,8,160)
        source = ((h-model.mean)/model.std).reshape(-1,2,160)
        for label,net,x,grouped in [('source',model.net.encoder,source,False),
                                    ('future',model.net.teacher,raw.reshape(-1,8,160),True)]:
            pre = net[0](torch.from_numpy(x))
            post = net[1](pre).numpy()
            for stage,z in [('pre',pre.numpy()),('post',post)]:
                rows.append(dict(seed=seed,stage=label+'_'+stage,**measure(z,grouped)))
        code = post.reshape(*raw.shape[:-1],32)
        rows.append(dict(seed=seed,stage='launch_mean',**measure(code.astype(float).mean(2))))
        z = next(frozen(seed,h))
        np.testing.assert_array_equal(z[:,:,0], z[:,:,1])
        rows.append(dict(seed=seed,stage='forecast',**measure(z[:,:,0])))
        projection = np.random.default_rng(seed).standard_normal((160,32))/np.sqrt(160)
        for name,val in [('standardized',raw),('projection',raw@projection),('teacher',code)]:
            for view,values in views(val).items():
                acc = match(values)
                results.append(dict(seed=seed,input=name,view=view,accuracy_pct=acc.mean(),
                                    first_block_pct=acc[:16].mean(),second_block_pct=acc[16:].mean()))
    save(out/'geometry.csv',rows)
    save(out/'retrieval.csv',results)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    run(args.cache,args.out)
