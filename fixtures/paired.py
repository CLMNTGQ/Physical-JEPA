"""Generate each counterfactual with identical nuisance draws and without a law channel."""
import numpy as np
from dynamics import simulate
from panels import ACTIONS,SOURCE,design


def observations():
    m,k,tau,_,noise=design('cross')
    laws=np.array([1,2])[:,None,None,None]
    body=simulate(m[:,None,None],200.,.16,SOURCE,laws)
    plates=simulate(1.,k[...,None],tau[...,None],SOURCE,laws)
    x=np.concatenate((body,plates),axis=2)+noise
    np.testing.assert_array_equal(x[0,:,:,0],x[1,:,:,0])
    return x.reshape(-1,3,2,25)


def targets():
    m,k,tau,_,_=design('cross')
    laws=np.array([1,2])[:,None,None,None]
    return simulate(m[:,None,None],k[...,None],tau[...,None],ACTIONS,laws)
