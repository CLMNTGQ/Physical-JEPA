"""Exploratory coupling grid with frozen predictor identities and original source draws."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from forecast import write
from models import SEEDS,fit,simple
from panels import ACTIONS,SOURCE,design,public,outcomes
from score import effect


GRID=tuple(product((.30,.45,.60),(70.,95.,120.)))
CENTER=GRID.index((.45,95.))
LEARNERS=('jepa','interventions','direct_both')


def integrate(m,k,tau,speed,secondary,link,dt=.002):
    m,k,tau,speed=np.broadcast_arrays(m,k,tau,speed)
    z=np.zeros((5,)+m.shape)
    z[1]=speed
    def derivative(state):
        x,v,r,y,w=state
        f=link*(x-y)+(v-w)
        return np.stack((v,(-k*x-3*v-80*(x-r)-260*np.maximum(0.,x-.010)-f)/m,
                         (x-r)/tau,w,(f-140*y-1.2*w)/secondary))
    path=[]
    for _ in range(25):
        for _ in range(round(.020/dt)):
            a=derivative(z)
            b=derivative(z+.5*dt*a)
            c=derivative(z+.5*dt*b)
            d=derivative(z+dt*c)
            z=z+(dt/6)*(a+2*b+2*c+d)
        path.append(z[0]*1000.)
    return np.stack(path,axis=-1)


def sources(q):
    m,k,tau,_,noise=design('coupled')
    body=integrate(m[:,None],200.,.16,SOURCE,*q)
    plates=integrate(1.,k[...,None],tau[...,None],SOURCE,*q)
    return np.concatenate([body[:,None],plates],axis=1)+noise


def target(q,dt=.002):
    m,k,tau,_,_=design('coupled')
    return integrate(m[:,None,None],k[...,None],tau[...,None],ACTIONS,*q,dt)


def generate(path,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,_=public('fit')
    y=outcomes('fit')
    obs=[sources(q) for q in GRID]
    np.testing.assert_array_equal(obs[CENTER],public('coupled')[0])
    pred={}
    if seed==SEEDS[0]:
        base=simple(x,y)
        pred['kernel']=np.stack([base(s)['kernel'] for s in obs])
    for name in LEARNERS:
        fn,_=fit(x,y,name,seed)
        pred[name]=np.stack([fn(s) for s in obs])
    np.savez(path/f'grid_{seed}.npz',**pred)


def summarize(path,out):
    predictions={}
    for seed in SEEDS:
        with np.load(path/f'grid_{seed}.npz',allow_pickle=False) as data:
            for name,a in data.items():
                predictions.setdefault(name,[]).append(a)
    results,checks=[],[]
    for name,forecasts in predictions.items():
        for j,f in enumerate(forecasts):
            s=SEEDS[j] if name!='kernel' else None
            filename='simple' if s is None else ('factorial_' if name=='direct_both' else 'predictions_')+str(s)
            with np.load(path/(filename+'.npz'),allow_pickle=False) as data:
                center=data[name][768:960]
            np.testing.assert_allclose(f[CENTER],center,atol=.0001,rtol=0.)
            checks.append(dict(model=name,seed=s,max_prediction_drift_mm=np.max(abs(f[CENTER]-center))))
    predictions['zero']=[np.zeros_like(predictions['kernel'][0])]
    for i,q in enumerate(GRID):
        truth=target(q)
        if i==CENTER:
            np.testing.assert_array_equal(truth,outcomes('coupled'))
        y=effect(truth)
        drift=np.max(abs(y[...,9]-effect(target(q,.001))[...,9]))
        if drift>=.01:
            raise RuntimeError(f'Unresolved numerical drift {q}')
        for name,f in predictions.items():
            error=effect(np.stack(f)[:,i])-y
            for j in range(-1,len(f) if len(f)>1 else 0):
                e=error if j<0 else error[j]
                results.append(dict(mass_kg=q[0],link_N_m=q[1],model=name,seed='all' if j<0 else SEEDS[j],
                                signed_mm=np.sqrt(np.mean(e[...,9]**2)),
                                window_mm=np.sqrt(np.mean(e[...,7:12]**2)),
                                full_mm=np.sqrt(np.mean(e**2)),
                                action_mm=np.sqrt(np.mean((e[...,2,9]-e[...,0,9])**2)),
                                drift_mm=drift))
    write(out/'coupling.csv',results)
    write(out/'coupling_check.csv',checks)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('forecasts',type=Path)
    opt=cli.add_mutually_exclusive_group(required=True)
    opt.add_argument('--seed',type=int,choices=SEEDS)
    opt.add_argument('--score',type=Path)
    args=cli.parse_args()
    if args.seed:
        generate(args.forecasts,args.seed)
    else:
        summarize(args.forecasts,args.score)
