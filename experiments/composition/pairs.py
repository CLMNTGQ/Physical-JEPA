"""Coherent two-world intervention on an interior edge of a seven-edge chain."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from model import inference, METHODS, NDEV
from worlds import commands, platform, spring, rotation, DOMAINS, fold, identify
from score import cost, regret, PREFIX, PILOT, TEST_SEEDS, bootstrap
from finite import write_csv


def twins(d, n, seed):
    """The first outer pair is unchanged. Only the next history is informative."""
    rng = np.random.default_rng(seed)
    i = [0, 1, 1, 2, 2, 3, 3]
    j = [1, 1, 2, 2, 3, 3, 0]
    assert (0, 0) not in zip(i, j)
    if d == 'platform':
        angle = rng.uniform(-1.35, 1.35, (n, 4))
        scales = rng.uniform(-.45, .45, (n, 4, 2))
        scales[:, 0] = rng.uniform(-.11, .11, (n, 2))
        axis = rng.uniform(-np.pi/2, np.pi/2, (n, 4))
        axis[:, 1] = angle[:, 0]
        r = rotation(axis)
        surface = rng.uniform(-.60, .60, (n, 4, 2))
        surface[:, 1] = rng.uniform(-.25, .25, (n, 2))
        t = rng.uniform(-np.pi, np.pi, (n, 1))
        goal = platform(np.broadcast_to(np.eye(2),(n,2,2)),
                        np.stack((np.cos(t), np.sin(t)), -1))[:, 0]

        def simulate(sign, query):
            b, e = scales.copy(), surface.copy()
            shift = sign*np.array([.33, -.33])
            b[:, 0] += shift
            e[:, 1] -= shift
            B = rotation(angle)*np.exp(b[:, :, None])
            E = (r*np.exp(e[:, :, None]))@r.swapaxes(-2, -1)
            assert abs(e).max() <= .6 and abs(b).max() <= .45
            if query:
                return platform(E[:, 0]@B[:, 0], commands(d))
            G = E[:, j]@B[:, i]
            np.testing.assert_allclose(fold(G), E[:, 0]@B[:, 0], atol=1e-10)
            return platform(G, commands(d, True), True)
    else:
        mass = rng.uniform(.65, 1.5, (n, 4))
        mass[:, 0] = rng.uniform(.89, 1.10, n)
        s = rng.uniform(.65, 1.45, (n, 4))
        spring_k = rng.uniform(34., 135., (n, 4))
        spring_k[:, 1] = rng.uniform(50., 96., n)
        goal = spring(rng.uniform(45., 110., n), np.ones(n), commands(d))
        goal = goal[np.arange(n), rng.integers(8, size=n)]

        def simulate(sign, query):
            m, k = mass.copy(), spring_k.copy()
            m[:, 0] *= np.exp(sign*.30)
            k[:, 1] *= np.exp(sign*.30)
            assert .65 <= m.min() <= m.max() <= 1.5 and 34. <= k.min() <= k.max() <= 135.
            if query:
                return spring(k[:, 0]/m[:, 0], s[:, 0], commands(d))
            return spring(k[:, j]/m[:, i], s[:, i], commands(d, True), True)

    h = np.stack([simulate(sign, False) for sign in (-1, 1)]).reshape(2, n, 7, 32)
    fixed = [0, 2, 3, 4, 5, 6]
    np.testing.assert_allclose(h[0][:, fixed], h[1][:, fixed], atol=1e-10)
    # Force exact bitwise equality after checking for roundoff in the integration.
    h[1][:, fixed] = h[0][:, fixed]
    assert (np.linalg.norm(h[0, :, 1]-h[1, :, 1], axis=-1)>1e-7).all()
    return h, goal, lambda: np.stack([simulate(sign, True) for sign in (-1, 1)])


def run(folder, d, n, seeds, seed, split):
    h, g, reveal = twins(d, n, seed)
    flat = h.reshape(2*n, 7, 32)
    data = dict(np.load(folder/f'{d}-train.npz', allow_pickle=False))
    preds = {}
    physics = (identify(d, flat)-data['mu'])@data['w']
    for method in (*METHODS, 'physics'):
        for index in seeds:
            p = physics if method == 'physics' else inference(folder, d, method, index, flat, data)[0]
            preds[method, index] = p.reshape(2, n, 8, 2)
            if method == 'outer':
                np.testing.assert_array_equal(preds[method,index][0], preds[method,index][1])
    path = folder/f'{d}-{split}-pairs.npz'
    np.savez(path, **{f'{m}_{j}':p for (m,j),p in preds.items()})
    digest = hashlib.sha256()
    for key in sorted(preds):
        digest.update(str(key).encode())
        digest.update(preds[key].astype('<f8').tobytes())
    print(d, 'sealed paired forecasts', digest.hexdigest(), flush=True)
    y = reveal()
    delta = (y[1]-y[0])@data['w']
    energy = np.mean(delta**2)
    c = np.stack([cost(a,g) for a in y])
    opt = c.argmin(2)
    switch = opt[1] != opt[0]
    assert energy > 0 and 0 < switch.sum() < n
    rows, errors = [], {}
    for (m, j), p in preds.items():
        err = ((p[1]-p[0]-delta)**2).mean((1,2))
        errors.setdefault(m, []).append(err)
        ix = np.stack([cost(a+data['mu']@data['w'], g@data['w']).argmin(1) for a in p])
        right = (ix==opt).all(0)
        changed = ix[0] != ix[1]
        r = np.mean([regret(v,l) for v,l in zip(ix,c)])
        rows.append(dict(domain=d, method=m, seed=j, n=n, switch_n=int(switch.sum()),
                         effect_mse=err.mean(), effect_energy=energy, relative_error=err.mean()/energy,
                         both_correct_on_switch=right[switch].mean(), false_switch=changed[~switch].mean(),
                         regret=r, sha256=digest.hexdigest()))
    if split == 'test':
        comparator = 'trace' if d=='platform' else 'learned'
        paired = np.array(errors[comparator])-np.array(errors['matrix'])
        write_csv(PREFIX+'test_pair_effect_'+d+'.csv',
                  [dict(domain=d, reference=comparator, **bootstrap(paired))])
    return rows


def main(folder, split, n, seeds, base_seed):
    torch.set_num_threads(1)
    rows = []
    for i, d in enumerate(DOMAINS):
        rows += run(folder, d, n, seeds, base_seed+i, split)
    write_csv(PREFIX+split+'_pairs.csv', rows)
    print(pd.DataFrame(rows).drop(columns=['sha256','seed']).groupby(['domain','method']).mean()
          .round(6).to_string())


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--split', choices=['dev','test'], default='dev')
    args = cli.parse_args()
    if args.split == 'dev':
        main(args.cache, args.split, NDEV, PILOT, 79330)
    else:
        main(args.cache, args.split, 768, TEST_SEEDS, 79660)
