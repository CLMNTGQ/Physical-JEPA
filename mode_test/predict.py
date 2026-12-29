"""Generate and freeze all predictions before invoking the evaluator."""
import argparse
from pathlib import Path
import numpy as np
import torch

from experiment import source,training,CASES,BLOCK,integrate
from models import features,squared,ridge,scaled
from learner import SEEDS,METHODS,load_model
from ident_inverse import local,MASS,STIFFNESS,RELAXATION
from panels import ACTIONS,SOURCE


def inverse(s,mode,b):
    # Privileged mechanical family, independently estimate the two surfaces.
    if mode=='mixed':
        from ident_inverse import predict
        return predict(s,np.arange(len(s))%3)
    body=integrate(MASS[:,None],200.,.16,SOURCE,mode,b)
    plate=integrate(1.,STIFFNESS[:,None,None],RELAXATION[:,None],SOURCE,mode,b)
    m=local(body,s[:,0],[MASS])[0]
    kt=local(plate,s[:,1:].reshape(-1,2,25),[STIFFNESS,RELAXATION])[0]
    k,tau=kt.reshape(len(s),2,2).T.swapaxes(1,2)
    return integrate(m[:,:,None],k[...,None],tau[...,None],ACTIONS,mode,b)


def kernels():
    train,y=training()
    u=features(train)
    z=y.reshape(-1,75)
    d=squared(u,u)
    bandwidth=2*np.median(d)
    K=np.exp(-d/bandwidth)
    lin=ridge(u,z)
    beta=np.linalg.solve(K+.01*np.eye(len(K)),z-z.mean(0))
    def diff(a):
        return a[:,::2]-a[:,1::2]
    Gram=diff(K)[::2]-diff(K)[1::2]
    pair=np.linalg.solve(Gram+.01*np.eye(len(Gram)),z[::2]-z[1::2])
    def forecast(s):
        x=features(s)
        k=np.exp(-squared(x,u)/bandwidth)
        return {name:p.reshape(-1,2,3,25) for name,p in
                [('kernel',k@beta+z.mean(0)),('signed_kernel',diff(k)@pair),('linear',lin(x))]}
    return forecast


def rotate(x):
    y=x.reshape(2,BLOCK,3,2,25).copy()
    y[:,:,0]=np.roll(y[:,:,0],3,axis=1)
    return y.reshape(x.shape)


def run(folder):
    torch.set_num_threads(1)
    raw=[source(*c) for c in CASES]
    expanded=[np.concatenate((x,rotate(x))) for x in raw]
    kfn=kernels()
    k=[kfn(x) for x in expanded]
    predictions={n:np.stack([r[n] for r in k])[None] for n in k[0]}
    predictions['physics']=np.stack([inverse(x,*c) for x,c in zip(raw,CASES)])[None]
    for name in METHODS:
        fits=[]
        for seed in SEEDS:
            net,reader=load_model(folder,name,seed)
            def apply(x):
                return reader(net(scaled(x))[0].numpy().astype(float))
            altered=expanded[0].copy()
            altered[:,2]=0
            f=np.stack([apply(x) for x in expanded])
            np.testing.assert_array_equal(apply(altered)[:,0],f[0,:,0])
            fits.append(f)
        predictions[name]=np.stack(fits)
    np.savez(folder/'predictions.npz',**predictions)
    print('Saved all source-only and privileged structural predictions.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    run(p.parse_args().folder)
