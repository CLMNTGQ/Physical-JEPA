"""Predict without target access, then score the frozen distribution and first plan."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmark import (Families, DOMAINS, DESIGNS, RESULT, reference, embed, decode, costs,
                       regret, contrasts, NOISE)
from evidence_net import ADAPTIVE, MODES, DEV, TEST, INITS, normalize, load_net, tensor
from physics import physical

S = 20
METRICS = ['energy', 'contrast_mse', 'variance', 'coverage', 'width', 'latent_mse',
           'regret', 'direct', 'twin_coverage', 'twin_regret']
PHYSICS = ('law', 'point', 'switch')
METHODS = (*MODES, 'independent', 'count', 'exchange', *PHYSICS)


def trials(split):
    lengths = (7,) if split != 'test' else (7, 5)
    kinds = ('distinct', 'repeat') if split != 'test' else DESIGNS
    return list(product(lengths, (0, 1), kinds))


def randoms(d, split, length):
    n = 384 if split != 'test' else 1024
    seed = (410000 if split != 'test' else 420000)+DOMAINS.index(d)
    f = Families(d, n, seed)
    rng = np.random.default_rng([seed, length, 21])
    return f, rng.standard_normal((n, S, 2, length, 2), dtype=np.float32)


def create_cache(path, d, split):
    ref = reference(d)
    conditions = trials(split)
    for length, amp in sorted({p[:2] for p in conditions}):
        f, eps = randoms(d, split, length)
        designs = [m for l, a, m in conditions if (l, a) == (length, amp)]
        for kind, x, eq in f.evidence(length, amp, NOISE*ref['unit'], designs):
            assert not ((kind == 'distinct') and eq.any())
            if kind == 'copy':
                np.testing.assert_array_equal(x[:, 0], x[:, 1])
            np.savez(path/f'{split}-{d}-{length}-{amp}-{kind}.npz', x=x, eq=eq)
        np.save(path/f'{split}-{d}-{length}.npy', eps)
        # Scoring-only information stored separately. No query outcomes in model inputs.
        y = f.target(amp)
        twin = np.stack([f.target(amp, hidden=np.full(f.n, sign)) for sign in (-1, 1)], 1)
        np.savez(path/f'truth-{split}-{d}-{amp}.npz', y=y, g=f.goals(), twin=twin)


def energy(draws, actual):
    """U-statistic. Normalize the Euclidean distances by sqrt(14)."""
    x = draws.reshape(*draws.shape[:2], -1)
    target = actual.reshape(len(x), 1, -1)
    s = x.shape[1]
    obs = np.linalg.norm(x-target, axis=-1).mean(1)
    if s == 1:
        return obs/np.sqrt(x.shape[-1])
    v = np.sum(x*x, axis=-1, keepdims=True)
    dist2 = (v+v.swapaxes(-1, -2))-2*(x @ x.swapaxes(-1, -2))
    i = np.arange(s)
    dist2[:, i, i] = 0
    pair = np.sqrt(np.maximum(dist2, 0)).sum((1, 2))/(s*(s-1))
    return (obs-.5*pair)/np.sqrt(x.shape[-1])


def choose(samples, g):
    return np.mean((samples-g[:, None, None])**2, axis=(1, 3)).argmin(1)


def metrics(ref, truth, z, raw=None):
    assert np.isfinite(z).all()
    g, y, twins = truth
    target = embed(y, ref)
    t = contrasts(target)
    w = contrasts(z)
    lo, hi = w.min(1), w.max(1)
    cover = ((lo <= t) & (hi >= t)).mean((-1, -2))
    twin = contrasts(embed(twins, ref))
    tcov = ((lo[:, None] <= twin) & (hi[:, None] >= twin)).mean((1, 2, 3))
    c = costs(y, g)
    a = choose(decode(z, ref), g)
    tr = np.mean([regret(costs(one, g), a) for one in twins.transpose(1, 0, 2, 3)], 0)
    out = [energy(w, t), ((w.mean(1)-t)**2).mean((1, 2)),
           w.var(1, ddof=int(w.shape[1] > 1)).mean((1, 2)), cover, (hi-lo).mean((1, 2)),
           ((z.mean(1)-target)**2).mean((1, 2)), regret(c, a),
           regret(c, choose(raw, g)) if raw is not None else np.full(len(a), np.nan),
           tcov, tr]
    return np.stack(out, -1)


@torch.no_grad()
def particles(net, x, eq, eps, exchange=None):
    xx, ee, zz = tensor(x), torch.from_numpy(eq), tensor(eps)
    pieces = []
    for i in range(0, len(x), 128):
        sl = slice(i, i+128)
        pieces.append(net(xx[sl], ee[sl], zz[sl], None if exchange is None else tensor(exchange[sl])).numpy())
    return np.concatenate(pieces, 0).astype(float)


def error_banks(path, d, pop, init, net):
    """Count-only uncertainty uses training residuals in two empirical buckets."""
    rng = np.random.default_rng([501410, pop, init, DOMAINS.index(d)])
    with np.load(path/f'{d}-{pop}.npz') as raw:
        x, eq, z = raw['x'], raw['eq'], raw['z']
    eps = rng.standard_normal((len(x), 8, 2, 3, 2), dtype=np.float32)
    error = z-particles(net, x, eq, eps).mean(1)
    banks = []
    for sel in (eq[:, 0], ~eq[:, 0]):
        e = error[sel]
        banks.append(e-e.mean(0))
    return banks


def controls(z, banks, eq, seed):
    rng = np.random.default_rng(seed)
    n, s = z.shape[:2]
    # Preserve the finite marginals exactly by independent action permutations.
    idx = rng.random((n, s, 8, 1)).argsort(axis=1)
    yield 'independent', np.take_along_axis(z, idx, axis=1)
    l = eq.shape[1]
    repeat, distinct = (b[rng.integers(len(b), size=(n, s))] for b in banks)
    same = rng.random((n, s, 1, 1)) < eq.mean(1)[:, None, None, None]
    e = np.where(same, repeat, distinct)*np.sqrt(l/3)
    yield 'count', z.mean(1, keepdims=True)+e


def evaluate(job):
    path, d, split, mode, pop, init = job
    torch.set_num_threads(1)
    with np.load(path/f'{d}-ref.npz') as data:
        ref = dict(data)
    initial = split == 'initial_dev'
    control_mode = 'coupled' if initial else 'adaptive'
    if mode != 'physics':
        net = load_net(path, d, mode, pop, init)
        if mode == control_mode:
            banks = error_banks(path, d, pop, init, net)
    records = {}
    for length, amp, kind in trials(split):
        prefix = f'{split}-{d}-{length}-{amp}-{kind}'
        seed = [511000, DOMAINS.index(d), length, int(split == 'test')]
        with np.load(path/f'{prefix}.npz') as data:
            x, eq = data['x'], data['eq']
        forecasts = {}
        if mode == 'physics':
            for key, raw in physical(d, x, eq, ref, S, seed).items():
                forecasts[key] = (embed(raw, ref), raw)
        else:
            eps = np.load(path/f'{split}-{d}-{length}.npy')
            z = particles(net, normalize(x, ref), eq, eps)
            if mode in ('trace', 'raw_gate'):
                raw = z*ref['scale']+ref['mu']
                forecasts[mode] = (embed(raw, ref), raw)
            else:
                forecasts[mode] = (z, None)
            if mode == control_mode:
                if not initial:
                    # Counterfactual scale swap. Never a deployable forecast.
                    with np.load(path/f'{split}-{d}-{length}-{1-amp}-{kind}.npz') as alt:
                        np.testing.assert_array_equal(alt['eq'], eq)
                        changed = normalize(alt['x'], ref)
                    forecasts['exchange'] = (particles(net, normalize(x, ref), eq, eps, changed), None)
                for key, alternative in controls(z, banks, eq, seed):
                    forecasts[key] = (alternative, None)
        with np.load(path/f'truth-{split}-{d}-{amp}.npz') as a:
            truth = a['g'], a['y'], a['twin']
        for key, (z, raw) in forecasts.items():
            if key not in records:
                records[key] = []
            records[key].append(metrics(ref, truth, z, raw))
    for key, a in records.items():
        np.save(path/f'measures-{split}-{d}-{key}-{pop}-{init}.npy', np.array(a))
    return d, mode, pop, init


def read_scores(path, d, split, method):
    pops = DEV if split != 'test' else TEST
    if method in PHYSICS:
        val = np.load(path/f'measures-{split}-{d}-{method}-0-0.npy')
        return np.broadcast_to(val, (len(pops), len(INITS), *val.shape))
    return np.array([[np.load(path/f'measures-{split}-{d}-{method}-{p}-{i}.npy')
                      for i in INITS] for p in pops])


def report(path, split):
    rows, fits = [], []
    methods = METHODS
    if split == 'initial_dev':
        methods = [m for m in METHODS if m not in (*ADAPTIVE, 'exchange', 'switch')]
    for d, mode in product(DOMAINS, methods):
        all_scores = read_scores(path, d, split, mode)
        assert np.isfinite(all_scores[..., [i for i in range(len(METRICS)) if i != 7]]).all()
        scores = all_scores.mean((0, 1, 3))
        for j, (length, amp, kind) in enumerate(trials(split)):
            keys = dict(domain=d, method=mode, length=length, effect=amp, design=kind)
            rows.append({**keys, **dict(zip(METRICS, scores[j]))})
            if mode in PHYSICS or (split == 'test' and kind != 'partial'):
                continue
            for i, pop in enumerate(DEV if split != 'test' else TEST):
                for init in INITS:
                    a = all_scores[i, init, j].mean(0)
                    fits.append(dict(**keys, population=pop, init=init, energy=a[0],
                                     regret=a[6], coverage=a[3]))
    for tag, data in [('scores', rows), ('fits', fits)]:
        pd.DataFrame(data).to_csv(RESULT/f'{split}_{tag}.csv', index=False, float_format='%.10g')
    df = pd.DataFrame(rows)
    print(df.query("length==7").groupby(['domain','method','effect']).energy.mean().unstack())


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--split', choices=['initial_dev', 'dev', 'test'], required=True)
    cli.add_argument('--jobs', type=int, default=5)
    args = cli.parse_args()
    torch.set_num_threads(1)
    jobs = []
    for domain in DOMAINS:
        np.savez(args.cache/f'{domain}-ref.npz', **reference(domain, ridge=0. if args.split == 'initial_dev' else .01))
        create_cache(args.cache, domain, args.split)
        jobs.append((args.cache, domain, args.split, 'physics', 0, 0))
        modes = [m for m in MODES if args.split != 'initial_dev' or m not in ADAPTIVE]
        jobs.extend(product([args.cache], [domain], [args.split], modes,
                            DEV if args.split != 'test' else TEST, INITS))
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, row in enumerate(pool.map(evaluate, jobs)):
            print(i, row, flush=True)
    report(args.cache, args.split)
