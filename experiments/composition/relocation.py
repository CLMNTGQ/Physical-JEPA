"""Fresh paired worlds. Move a single informative history, preserving the target."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from model import inference, METHODS
from worlds import commands, platform, spring, rotation, DOMAINS
from score import cost, regret, PREFIX, TEST_SEEDS
from finite import write_csv

POS = tuple(range(1,6))
SIGNS = (-1, 1)


def experiment(d, n, seed, amplitude=.30):
    rng = np.random.default_rng(seed)
    i = [0, 1, 1, 2, 2, 3, 3]
    j = [1, 1, 2, 2, 3, 3, 0]
    assert (0, 0) not in zip(i,j)
    if d == 'platform':
        b = rotation(rng.uniform(-1.35, 1.35, (n,4)))
        b *= np.exp(rng.uniform(-.14,.14,(n,4,1,2)))
        q = rotation(rng.uniform(-np.pi/2,np.pi/2,(n,4)))
        e = (q*np.exp(rng.uniform(-.29,.29,(n,4,1,2))))@q.swapaxes(-2,-1)
        theta = rng.uniform(-np.pi, np.pi, (n,1))
        goal = platform(np.broadcast_to(np.eye(2),(n,2,2)),
                        np.stack((np.cos(theta),np.sin(theta)), -1))[:,0]

        def simulate(cut, sign, query=False):
            body, env = b.copy(), e.copy()
            scale = np.exp(amplitude*sign)
            body[:, :1+cut//2] *= scale
            env[:, 1:1+(cut+1)//2] /= scale
            if query:
                return platform(env[:,0]@body[:,0], commands(d))
            return platform(env[:,j]@body[:,i], commands(d, True), True)
    else:
        m = rng.uniform(.89, 1.10, (n,4))
        k = rng.uniform(50., 96., (n,4))
        s = rng.uniform(.65, 1.45, (n,4))
        goal = spring(rng.uniform(45.,110.,n),np.ones(n), commands(d))
        goal = goal[np.arange(n), rng.integers(8, size=n)]

        def simulate(cut, sign, query=False):
            mass, stiffness = m.copy(), k.copy()
            scale = np.exp(amplitude*sign)
            mass[:, :1+cut//2] *= scale
            stiffness[:, 1:1+(cut+1)//2] *= scale
            if query:
                return spring(stiffness[:,0]/mass[:,0],s[:,0],commands(d))
            return spring(stiffness[:,j]/mass[:,i],s[:,i],commands(d, True),True)

    base = simulate(1,0).reshape(n,7,32)
    histories = []
    for cut in POS:
        h = np.stack([simulate(cut,b) for b in SIGNS]).reshape(2,n,7,32)
        keep = np.arange(7) != cut
        for obs in h:
            np.testing.assert_allclose(obs[:,keep], base[:,keep], rtol=0, atol=1e-10)
            obs[:,keep] = base[:,keep]
        diff = np.any(h[0]!=h[1], axis=-1)
        assert np.all(diff[:,cut]) and not np.any(diff[:,keep])
        histories.append(h)

    def reveal():
        truth = np.stack([simulate(1,z,True) for z in SIGNS])
        for cut in POS[1:]:
            for index, z in enumerate(SIGNS):
                np.testing.assert_array_equal(truth[index], simulate(cut,z,True))
        return truth
    return np.stack(histories), goal, reveal


def interval(x):
    rng = np.random.default_rng(85531)
    ns, n = x.shape
    samples = []
    for rep in range(100):
        a = rng.integers(ns, size=(100,ns))
        b = rng.integers(n, size=(100,n))
        samples.extend(np.take_along_axis(x[a].mean(1), b, axis=1).mean(1))
    return np.quantile(samples,[.00625,.99375])


def evaluate(d, h, g, reveal, folder):
    n = len(g)
    data = dict(np.load(folder/f'{d}-train.npz', allow_pickle=False))
    flat = h.reshape(-1,7,32)
    preds, seal = {}, hashlib.sha256()
    for mode in METHODS:
        for idx in TEST_SEEDS:
            z = inference(folder,d,mode,idx,flat,data)[0].reshape(len(POS),2,n,8,2)
            if mode == 'outer':
                assert np.all(z == z[0,0])
            preds[mode,idx] = z
            seal.update(z.astype('<f8').tobytes())
    print(d, 'locked', seal.hexdigest(), flush=True)
    truth = reveal()
    target = (truth-data['mu'])@data['w']
    c = np.stack([cost(y,g) for y in truth])
    switch = c[0].argmin(1) != c[1].argmin(1)
    bounds = {'latent': ((target[0]-target[1])**2).mean((1,2))/4,
              'regret': c.mean(0).min(1)-c.min(2).mean(0)}
    assert (bounds['regret'] >= -1e-12).all()
    rows, by_pos, cache = [], [], {}
    for mode in METHODS:
        result = {'latent': [], 'regret': []}
        for idx in TEST_SEEDS:
            p = preds[mode,idx]
            err = ((p-target)**2).mean((1,3,4))
            diff = (p+(data['mu'][None]-g[:,None])@data['w'])
            ix = (diff**2).sum(-1).argmin(-1)
            lr = np.stack([np.mean([regret(arms,world) for arms,world in zip(pair,c)],0)
                           for pair in ix])
            result['latent'].append(err)
            result['regret'].append(lr)
            # Verify the exact two-point squared-error identity at each location.
            mean_part = ((p.mean(1)-target.mean(0))**2).mean((2,3))
            gap_part = ((p[:,1]-p[:,0]-target[1]+target[0])**2).mean((2,3))/4
            np.testing.assert_allclose(err, mean_part+gap_part, rtol=1e-8, atol=1e-10)
        for key in ('latent','regret'):
            losses = np.stack(result[key])
            worst = losses.max(1)
            delta = bounds[key]-worst
            if mode=='outer':
                assert delta.max() < 1e-9
            lo, hi = interval(delta)
            cache[mode+'_'+key] = losses
            cache['bound_'+key] = bounds[key]
            rows.append(dict(domain=d, method=mode, metric=key, n=n, seeds=len(TEST_SEEDS),
                             primary=int(mode=='matrix'), switch=switch.mean(), blind=bounds[key].mean(),
                             worst=worst.mean(), gap=delta.mean(), lo9875=lo, hi9875=hi,
                             positive_seeds=int((delta.mean(1)>0).sum()), sha256=seal.hexdigest()))
            for pos in POS:
                by_pos.append(dict(domain=d,method=mode,metric=key,edge=pos+1,
                                   value=losses[:,pos-1].mean()))
    np.savez(folder/f'{d}-relocation.npz', **cache)
    return rows, by_pos


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    opt = cli.parse_args()
    torch.set_num_threads(1)
    rows, detail = [], []
    for i, d in enumerate(DOMAINS):
        a, b = evaluate(d, *experiment(d,1024,79970+i), opt.cache)
        rows.extend(a)
        detail.extend(b)
    write_csv(PREFIX+'relocation.csv', rows)
    write_csv(PREFIX+'relocation_edges.csv', detail)
    print(pd.DataFrame(rows).drop(columns=['sha256','primary','n','seeds']).round(8).to_string(index=False))
