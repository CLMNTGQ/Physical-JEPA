"""Disjoint development draws. Only source observations go to the learned predictors."""
from functools import lru_cache

import numpy as np
from dynamics import simulate

SOURCE=np.array([.15,.50])
ACTIONS=np.array([.24,.42,.60])
PANELS=('iid','cross','coupled')
SEEDS={'fit':271501,'iid':271502,'cross':271503,'coupled':271503}
NOISE=.05


def design(panel):
    rng=np.random.default_rng(SEEDS[panel])
    n=1152 if panel=='fit' else 192
    # Draw all fields in identical order to couple the two transfer panels.
    quadrant=rng.integers(0,3,n)
    if panel in ('cross','coupled'):
        quadrant[:]=3
    mass=np.where(quadrant>=2,1.15,.55)+.30*rng.random(n)
    upper=(quadrant%2==1)[:,None]
    k=np.where(upper,220.,100.)+np.where(upper,120.,80.)*rng.random((n,2))
    tau=.04+.24*rng.random((n,2))
    level=np.arange(n)%3
    if panel=='coupled':
        level[:]=3
    noise=rng.normal(0.,NOISE,(n,3,2,25))
    return mass,k,tau,level,noise


@lru_cache(maxsize=4)
def public(panel):
    m,k,tau,level,noise=design(panel)
    body=simulate(m[:,None],200.,.16,SOURCE,level[:,None])
    material=simulate(1.,k[...,None],tau[...,None],SOURCE,level[:,None,None])
    source=np.concatenate([body[:,None],material],axis=1)+noise
    source.setflags(write=False)
    level.setflags(write=False)
    return source,level


def outcomes(panel,dt=.002):
    m,k,tau,level,_=design(panel)
    return simulate(m[:,None,None],k[...,None],tau[...,None],ACTIONS,level[:,None,None],dt)
