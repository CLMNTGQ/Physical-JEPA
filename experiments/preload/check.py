"""Independent validation of dynamics, endpoints, quadrature and selected scores."""
from argparse import ArgumentParser
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import linprog
from scipy.special import softmax
import torch

from plant import (Families, T, M, H, L, Q, N, SIGMA, RESULTS, ARMS, MM, SEEDS, Support,
                   motion, embed)
from inverse import raw_bounds, feasible, posterior
from learn import particles
from witness import shim, grazing


def ode():
    # Integrate absolute displacement from the loaded equilibrium, SI units.
    error = 0.
    for load, stop, u in product([1., 1.77, 3.], [4., 4.81, 6.], [.55,L,M,H,*Q]):
        def force(t, x):
            return (load+u-100*x-300*np.maximum(0.,x-stop/100))/35.
        sol = solve_ivp(force, (0.,1.), [load/100], t_eval=T, method='DOP853',
                        max_step=.01, rtol=2.e-12, atol=1.e-14)
        assert sol.success
        error = max(error, np.abs(100*sol.y[0]-load-motion(stop-load,u)).max())
    assert error < 1.e-7
    print('Max discrepancy against ODE, N:', error)


def lp_check(f, full):
    # Inequality matrix on the eight physical settings; no graph closure.
    A = np.zeros((9,8))
    for j in range(3):
        A[3*j:3*j+3,4+j+1] = [1.,1.,0.]
        A[3*j:3*j+3,4] = [0.,0.,1.]
        A[3*j:3*j+3,0] = [-1.,0.,0.]
        A[3*j:3*j+3,1+j] = [0.,-1.,-1.]
    c = np.eye(8)[4]-np.eye(8)[0]
    bounds = [(1.,3.)]*4+[(4.,6.)]*4
    worst, count = 0., 0
    for arm in ARMS:
        s = f.history(arm,False)
        lo, hi, _ = raw_bounds(s)
        span = feasible(lo,hi)[0]
        for j in range(N if full else 32):
            limits = np.r_[hi[j].ravel(), -lo[j].ravel()]
            for i, sign in enumerate([1.,-1.]):
                result = linprog(c*sign,A_ub=np.vstack([A,-A]),b_ub=limits,bounds=bounds,
                                 method='highs',options={'primal_feasibility_tolerance':1.e-9})
                assert result.success
                worst = max(worst, abs(result.fun*sign-span[j,i]))
                count += 1
    assert worst < 2.e-8
    print(count, 'independent LP extrema, largest difference, N:', worst)


def brute_force(f):
    # Exact summation of a small discrete prior on all eight parameters.
    b = 4
    ix = np.indices((b,)*8).reshape(8,-1).T
    g = 3+(ix[:,4]-ix[:,0])*2./b
    worst = 0.
    for arm in ARMS:
        a = f.history(arm)
        one = Support(*(v[:1] for v in a))
        _,p = posterior(one, b)
        log = np.zeros(len(ix))
        for r in range(1,4):
            for e,(i,j) in enumerate([(0,r),(r,r),(r,0)]):
                grid = motion(3+np.arange(1-b,b)*2./b, one.u[0,r-1,e,1])
                y = grid[ix[:,4+j]-ix[:,i]+b-1]
                log -= .5*np.square((one.z[0,r-1,e,1]-y)/SIGMA).sum(1)
        prob = np.array([softmax(log)[g==value].sum() for value in np.unique(g)])
        worst = max(worst, abs(prob-p[0]).max())
    assert worst < 1.e-9
    print('Max difference from enumeration of 4^8 parameter settings:', worst)


def scores(f, cache, out):
    e = pd.read_csv(out/'effects.csv')
    chk = e[(e.model=='posterior')&(e.metric=='raw')].set_index('subtracted')
    assert chk.loc['strong','relative'] >= .10 and chk.loc['strong','low'] > 0
    assert chk.loc['placebo','mean'] < .5*chk.loc['strong','mean']
    assert pd.read_csv(out/'quadrature.csv').rel_change.max() < .02
    fits = pd.read_csv(out/'fits.csv')
    y = f.targets()
    for arm in ['weak','strong']:
        mem = f.history(arm)
        xx, zz = particles(cache,'adaptive',SEEDS[0],mem)
        sel = fits[(fits.model=='adaptive')&(fits.seed==SEEDS[0])&(fits.layout==arm)].iloc[0]
        mse = np.mean(((xx.mean(1)-y)*MM)**2)
        assert np.isclose(mse,sel.raw,rtol=1.e-9)
        z = embed(y)
        delta = (zz[:,:,1:]-zz[:,:,:1]).reshape(len(zz),32,14)
        truth = (z[:,1:]-z[:,:1]).reshape(len(zz),1,14)
        obs = np.sqrt(np.square(delta-truth).mean(-1)).mean()
        term = sum(np.sqrt(np.square(delta[:,i]-delta[:,j]).mean(-1)).mean()
                   for i in range(32) for j in range(i))
        assert np.isclose(obs-term/(32*31),sel.energy,rtol=1.e-9)
        # Reordering paths cannot alter the physical conditional mean.
        other = Support(*(v[:, [1,2,0]] for v in mem))
        _,p = posterior(mem,24)
        _,pr = posterior(other,24)
        np.testing.assert_allclose(p,pr,rtol=1.e-10,atol=1.e-12)
    print('Checked pilot decision, raw predictions, latent energy and route order.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    arg = ArgumentParser()
    arg.add_argument('--cache',type=Path,required=True)
    arg.add_argument('--out',type=Path,default=RESULTS)
    arg.add_argument('--full',action='store_true',help='check both extrema of all 4 x 1024 intervals')
    a = arg.parse_args()
    torch.set_num_threads(1)
    f = Families()
    ode()
    brute_force(f)
    lp_check(f, a.full)
    scores(f,a.cache,a.out)
    shim()
    grazing()
