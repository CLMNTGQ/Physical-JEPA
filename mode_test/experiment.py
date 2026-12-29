"""Fresh controlled draws with matched nuisance variables across mechanical modes."""
from functools import lru_cache
from pathlib import Path
import sys
import csv
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'fixtures'))
from dynamics import simulate
from panels import ACTIONS,SOURCE,NOISE

KY={'plain':0,'locked':0,'low':35,'mobile':140,'high':560}
PANEL=tuple(KY)
CASES=(('mixed',0),)+tuple((m,t) for m in PANEL for t in (0,1))
BLOCK=192
TRAIN_SEED=271801
EVAL_SEEDS=(271802,271803)


def save(path,rows):
    data=list(rows)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        for row in data:
            writer.writerow({k:format(v,'.11g') if isinstance(v,(float,np.floating)) else v
                             for k,v in row.items()})


def draw(seed,fit=False):
    rng=np.random.default_rng(seed)
    n=1152 if fit else BLOCK
    q=rng.integers(0,3,n) if fit else np.full(n,3)
    mass=np.where(q>=2,1.15,.55)+.30*rng.random(n)
    upper=(q%2==1)[:,None]
    k=np.where(upper,220.,100.)+np.where(upper,120.,80.)*rng.random((n,2))
    tau=.04+.24*rng.random((n,2))
    noise=rng.normal(0.,NOISE,(n,3,2,25))
    return mass,k,tau,noise


@lru_cache(maxsize=1)
def design():
    arrays=tuple(np.concatenate(parts) for parts in zip(*(draw(seed) for seed in EVAL_SEEDS)))
    for a in arrays:
        a.setflags(write=False)
    return arrays


def integrate(m,k,tau,speed,mode,threshold,dt=.002):
    if mode not in KY or threshold not in (0,1) or dt<=0 or abs(round(.02/dt)*dt-.02)>1e-12:
        raise ValueError('Invalid conditions')
    if mode=='plain':
        return simulate(m,k,tau,speed,1+threshold,dt)
    m,k,tau,speed=np.broadcast_arrays(m,k,tau,speed)
    ky=KY[mode]
    z=np.zeros((5,)+m.shape)
    z[1]=speed
    def derivative(state):
        x,v,r,y,w=state
        f=95*(x-y)+(v-w)
        restoring=k*x+3*v+80*(x-r)+260*threshold*np.maximum(0.,x-.010)
        dw=(f-ky*y-1.2*w)/.45 if ky else np.zeros_like(w)
        return np.stack((v,(-restoring-f)/m,(x-r)/tau,w,dw))
    trace=[]
    for _ in range(25):
        for _ in range(round(.020/dt)):
            a=derivative(z)
            b=derivative(z+.5*dt*a)
            c=derivative(z+.5*dt*b)
            d=derivative(z+dt*c)
            z=z+(dt/6)*(a+2*b+2*c+d)
        trace.append(z[0]*1000.)
    return np.stack(trace,-1)


def histories(data,mode,threshold):
    m,k,tau,noise=data
    levels=(np.arange(len(m))%3)
    if mode=='mixed':
        body=simulate(m[:,None],200.,.16,SOURCE,levels[:,None])
        plate=simulate(1.,k[...,None],tau[...,None],SOURCE,levels[:,None,None])
    else:
        body=integrate(m[:,None],200.,.16,SOURCE,mode,threshold)
        plate=integrate(1.,k[...,None],tau[...,None],SOURCE,mode,threshold)
    x=np.concatenate([body[:,None],plate],axis=1)+noise
    x.setflags(write=False)
    return x


@lru_cache(maxsize=1)
def training():
    data=draw(TRAIN_SEED,True)
    m,k,tau,_=data
    y=simulate(m[:,None,None],k[...,None],tau[...,None],ACTIONS,
               (np.arange(len(m))%3)[:,None,None])
    y.setflags(write=False)
    return histories(data,'mixed',0),y


@lru_cache(maxsize=12)
def source(mode,threshold):
    return histories(design(),mode,threshold)


@lru_cache(maxsize=12)
def outcomes(mode,threshold,dt=.002):
    m,k,tau,_=design()
    args=(m[:,None,None],k[...,None],tau[...,None],ACTIONS)
    if mode=='mixed':
        y=simulate(*args,(np.arange(len(m))%3)[:,None,None],dt)
    else:
        y=integrate(*args,mode,threshold,dt)
    y.setflags(write=False)
    return y
