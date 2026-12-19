"""Score the fixed development comparisons under paired interventions."""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
import hashlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch
from plant import (Families, ARMS, EVAL, N, SEEDS, Q, MM, SIGMA, RESULTS, fixed,
                   free, forecast, embed)
from inverse import raw_bounds, feasible, render_extremes, posterior, single_route
from learn import particles, METHODS


def digest(*values):
    return hashlib.sha256(b''.join(np.ascontiguousarray(v).tobytes() for v in values)).hexdigest()


def contrast(z):
    return (z[..., 1:, :]-z[..., :1, :]).reshape(*z.shape[:-2], -1)/np.sqrt(14.)


def finish(raw, lat, e, ends, act, y, z, goal):
    loss = np.square((raw-y)*MM)
    dist = np.square(y[:, :, -1]*MM-goal[:, None])
    cost = dist[np.arange(len(y)),act]-dist.min(1)
    lo, hi = ends
    ans = dict(raw=loss.mean((1,2)), latent=np.square(lat-z).mean((1,2)),
               energy=e, regret=cost, coverage=((y[:, -1,-1] >= lo)&(y[:, -1,-1] <= hi)).astype(float),
               width=(hi-lo)*MM)
    for i in range(len(Q)):
        ans[f'a{i}'] = loss[:, i].mean(1)
    assert all(np.isfinite(v).all() for v in ans.values())
    return ans


def discrete(grid, p, y, z, goal):
    # Exact moments and energy of the quadrature distribution, whose support
    # is ordered by the missing gap. Each row is a joint law across actions.
    latent = embed(grid)
    a, b = contrast(latent), contrast(z)
    energy = ((cdist(b,a)-.5*(p @ cdist(a,a)))*p).sum(1)
    raw = (p@grid.reshape(len(grid),-1)).reshape(y.shape)
    lat = (p@latent.reshape(len(grid),-1)).reshape(z.shape)
    cdf = p.cumsum(1)
    ends = [grid[(cdf >= q).argmax(1), -1, -1] for q in (.05,.95)]
    x = grid[:, :, -1]*MM
    act = (p@(x*x)-2*goal[:,None]*(p@x)).argmin(1)
    return finish(raw, lat, energy, ends, act, y, z, goal)


def sample(raw, lat, y, z, goal):
    a = contrast(lat)
    score = np.linalg.norm(a-contrast(z)[:, None], axis=-1).mean(1)
    m = a.shape[1]
    if m > 1:
        score -= .5*np.array([cdist(row,row).sum() for row in a])/(m*(m-1))
    ends = np.quantile(raw[:, :, -1, -1], [.05,.95], axis=1)
    act = ((raw[..., -1]*MM-goal[:,None,None])**2).mean(1).argmin(1)
    return finish(raw.mean(1), lat.mean(1), score, ends, act, y, z, goal)


def interval(x):
    delta = 1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=x.mean(), low=x.mean()-delta, high=x.mean()+delta)


def report_struct(f, arm, m, clean, out):
    lo, hi, active = raw_bounds(clean)
    span, worlds = feasible(lo, hi)
    verify = render_extremes(clean, worlds)
    err = np.abs(verify-clean.z[:, None]).max()
    assert err < 1.e-9
    assert np.allclose(worlds[:, :, 4]-worlds[:, :, 0], span)
    assert np.all(f.gap() >= span[:,0]-1.e-9) and np.all(f.gap() <= span[:,1]+1.e-9)
    assert worlds[..., :4].min() >= 1.-1.e-10 and worlds[..., :4].max() <= 3.+1.e-10
    assert worlds[..., 4:].min() >= 4.-1.e-10 and worlds[..., 4:].max() <= 6.+1.e-10
    dx = np.diff(span).ravel()
    connected = active.all(2).any(1)
    assert np.array_equal(dx < 1.e-9, connected)
    pair = forecast(span)
    width = np.maximum(0., pair[:, 1]-pair[:, 0])*MM
    action_id = connected[:, None] | (free(Q) <= span[:, :1])
    assert np.all(width[action_id] < 1.e-8)
    counts = active.sum((1,2))
    out['structure'].append(dict(layout=arm,n=f.n,engaged=counts.mean(),connected=connected.sum(),
          identified_max=action_id[:, -1].sum(),gap_width_N=dx.mean(),max_replay_error_N=err,
          worst_case_bound_mm2=(width**2).mean()/4,
          target_hash=digest(f.targets()),tags_hash=digest(m.ids),noise_hash=digest(f.eps)))
    for i,u in enumerate(Q):
        out['actions'].append(dict(layout=arm,action=i,u_N=u,n=f.n,identified=action_id[:,i].sum(),
             mean_terminal_range_mm=width[:,i,-1].mean(),worst_case_bound_mm2=(width[:,i]**2).mean()/4))
    return counts, connected


def write(out, tables):
    out.mkdir(exist_ok=True, parents=True)
    for name, items in tables.items():
        frame = pd.DataFrame(items)
        assert not frame.isna().any().any()
        frame.to_csv(out/(name+'.csv'), index=False, float_format='%.11g')


def run(cache, out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    torch.set_num_threads(1)
    tables, by = defaultdict(list), {}
    f = Families()
    y, goal = f.targets(), f.goal
    z = embed(y)
    v, on = {}, {}
    netlist = ('prior', 'path', 'posterior', 'refined', *METHODS)
    for arm in ARMS:
        m = f.history(arm)
        clean = f.history(arm, False)
        np.testing.assert_array_equal(np.sort(m.u.reshape(N, -1)),
                                      np.sort(f.history('weak').u.reshape(N, -1)))
        np.testing.assert_array_equal(m.z, clean.z+SIGMA*f.eps[f.perm])
        v[arm], on[arm] = report_struct(f, arm, m, clean, tables)
        for method in netlist:
            rows = []
            seeds = SEEDS if method in METHODS else [0]
            for seed in seeds:
                if method == 'prior':
                    grid = 3+np.arange(-95,96)*2./96
                    mass = 2-abs(grid-3)
                    val = discrete(forecast(grid),np.broadcast_to(mass/mass.sum(), (N,len(grid))),y,z,goal)
                elif method == 'path':
                    r = single_route(m)[:, None]
                    val = sample(r, embed(r), y,z,goal)
                elif method in ('posterior', 'refined'):
                    val = discrete(*posterior(m, 48 if method=='posterior' else 96),y,z,goal)
                else:
                    val = sample(*particles(cache,method,seed,m), y,z,goal)
                rows.append(val)
                tables['fits'].append(dict(layout=arm,model=method,seed=seed,
                     **{k: value.mean() for k,value in val.items()}))
            data = {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}
            by[method,arm] = data
            tables['scores'].append(dict(layout=arm,model=method,n=N,
                **{k: value.mean() for k,value in data.items()}))
            if arm == 'intermediate':
                for state in (False, True):
                    sel = (on[arm] == state)
                    tables['intermediate'].append(dict(model=method,connected=state,n=sel.sum(),
                          **{k: data[k][sel].mean() for k in ('raw','latent','energy','coverage','width','a7')}))
        print('scored', arm, flush=True)
    assert not on['weak'].any() and not on['placebo'].any() and on['strong'].all()
    assert 0 < on['intermediate'].sum() < N
    np.testing.assert_array_equal(v['weak'],v['strong'])
    for method in netlist:
        for alt in ARMS[1:]:
            for key in ('raw','latent','energy','regret','a7'):
                a,b = by[method,'weak'][key], by[method,alt][key]
                tables['effects'].append(dict(model=method,subtracted=alt,metric=key,
                                  relative=(a.mean()-b.mean())/a.mean(),**interval(a-b)))
    for arm in ARMS:
        coarse, fine = [by[k,arm]['raw'].mean() for k in ('posterior','refined')]
        tables['quadrature'].append(dict(layout=arm,coarse=coarse,fine=fine,rel_change=abs(coarse/fine-1)))
    write(out, tables)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, default=RESULTS)
    cfg = p.parse_args()
    run(cfg.cache, cfg.out)
