"""Seal deployable scores before generating fresh test outcomes."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import cdist

from decoders import Head, groupstats
from finite import ROOT, write_csv
from transfer_model import SYSTEMS, domain, input_data, output_data, encode_outcomes, forward
from transfer_worlds import DT, WORLDS, HORIZONS, FAMILIES, prepare, futures, objectives

GOALS = ('distance', 'pose', 'peak')
METHODS = ('base', 'updated', 'average', 'margin', 'direct', 'trace', 'recalibrated',
           'transport', 'raw', 'constant')


def raw_cost(x, y, labels):
    """Direct nonlinear regression from each path to all 24 physical costs."""
    x, y = [u.numpy().astype(float).reshape(len(u)*2, -1) for u in (x, y)]
    m, s = x.mean(0), x.std(0).clip(1e-5)
    centers = ((x-m)/s)[np.random.default_rng(430).choice(len(x), 96, replace=False)]
    def lift(v):
        return np.exp(-cdist((v-m)/s, centers, 'sqeuclidean')/(2*1.5**2*x.shape[1]))
    z = lift(x)
    center, sd = z.mean(0), z.std(0).clip(1e-5)
    z = (z-center)/sd
    c = labels.repeat(2, 0).reshape(len(x), -1)
    w = np.linalg.solve(z.T@z/len(x)+.0001*np.eye(z.shape[1]), z.T@(c-c.mean(0))/len(x))
    pred = (lift(y)-center)/sd@w+c.mean(0)
    return pred.reshape(-1, 2, 2, 4, 3).mean(1)


def transport(a, b):
    """Ridge map from updated forecasts to original ones, using no outcome labels."""
    u, v = (a[k].reshape(-1, a[k].shape[-1]) for k in ('updated', 'base'))
    m, s = u.mean(0), u.std(0).clip(1e-5)
    z = (u-m)/s
    w = np.linalg.solve(z.T@z/len(z)+.001*np.eye(z.shape[1]), z.T@(v-v.mean(0))/len(z))
    return ((b['updated']-m)/s)@w+v.mean(0)


def frozen(cache, system, seed):
    return torch.load(cache/f'{system}-{seed}.pt', map_location='cpu', weights_only=True)


def decode(state, read, costs, queries, direct):
    a, b = forward(state, read), forward(state, queries)
    n = len(queries)
    result = {k: np.empty((n, 2, 4, 3)) for k in ('base', 'updated', 'recalibrated', 'transport')}
    result['raw'] = direct
    result['constant'] = np.broadcast_to(costs.mean(0), direct.shape)
    b['transport'] = transport(a, b)
    for h in range(2):
        for g in range(3):
            y = costs[:, h, :, g]
            old = Head(a['base'][:, :, h], y, 'rbf', 1.5, .0001)
            new = Head(a['updated'][:, :, h], y, 'rbf', 1.5, .0001)
            for k, net, name in [('base', old, 'base'), ('updated', old, 'updated'), ('transport', old, 'transport'),
                                 ('recalibrated', new, 'updated')]:
                # Two paths see the same missing body-environment pair.
                result[k][:, h, :, g] = net(b[name][:, :, h]).mean(1)
    if 'trace' in b:
        result['direct'] = b['direct'].mean(1)
        trace = b['trace'].reshape(n, 2, 2, 4, 8, 4)
        result['trace'] = objectives(state['system'], trace).mean(1)
    result['average'] = .5*(result['base']+result['updated'])
    def gap(v):
        order = np.sort(v, axis=2)
        return order[:, :, 1]-order[:, :, 0]
    pick = gap(result['updated']) > gap(result['base'])
    result['margin'] = np.where(pick[:, :, None], result['updated'], result['base'])
    result.update(initial_latent=b['base'], updated_latent=b['updated'])
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def seal(cache, system, split, seeds):
    d = domain(system)
    read = input_data(cache, system, 'read')
    queries = input_data(cache, system, split)
    with np.load(cache/f'{d}-read-out.npz') as data:
        labels = objectives(d, data['trace'], data['peak'])
    direct = raw_cost(read, queries, labels)
    for j in range(seeds):
        result = decode(frozen(cache, system, j), read, labels, queries, direct)
        np.savez(cache/f'choices-{split}-{system}-{j}.npz', **result)


def digest(cache, split, system, seeds):
    h = hashlib.sha256()
    for j in range(seeds):
        with np.load(cache/f'choices-{split}-{system}-{j}.npz') as scores:
            for name in sorted(scores.files):
                h.update(name.encode())
                h.update(scores[name].astype('<f8').tobytes())
    return h.hexdigest()


def measure(scores, c):
    ix = scores.argmin(2)
    values = np.take_along_axis(c, ix[:, :, None, :], axis=2)[:, :, 0]
    return values-c.min(2)


def evaluate(cache, system, split, seeds):
    d = domain(system)
    with np.load(cache/f'{d}-{split}-out.npz') as f:
        c = objectives(d, f['trace'], f['peak'])
    ground = output_data(cache, system, split)
    labels = range(2 if split == 'dev' else 3)
    measures, perf, loss = [], [], {}
    for j in range(seeds):
        state = frozen(cache, system, j)
        target = encode_outcomes(state, ground)
        with np.load(cache/f'choices-{split}-{system}-{j}.npz') as data:
            # One risk vector per family. Horizons and observations are nested.
            for k in METHODS:
                if k not in data:
                    assert system == 'pixels' and k in ('trace', 'direct')
                    continue
                values = data[k]
                delta = measure(values, c)
                assert delta.min() >= 0
                loss.setdefault(k, []).append(delta[:, :, :len(labels)])
                for h, duration in enumerate(HORIZONS):
                    for g in labels:
                        measures.append(dict(system=system, seed=j, method=k, seconds=duration,
                                             goal=GOALS[g], regret=delta[:, h, g].mean(),
                                             accuracy=(delta[:, h, g] == 0).mean()))
            info = {k: state[k] for k in ('target_rank','target_var','train_params','active_params')}
            for key in ('initial_latent','updated_latent'):
                info[key] = ((data[key]-target[:, None])**2).mean()
            perf.append(dict(system=system, seed=j, **info))
    random = (c.mean(2)-c.min(2))[:, :, :len(labels)]
    return measures, perf, {k: np.stack(v) for k, v in loss.items()}, random


def pilot(cache, system, losses, random):
    # Development uses the two familiar goals only.
    risk = {k: z.mean((2, 3)) for k, z in losses.items()}
    primary = [k for k in risk if k not in ('recalibrated', 'constant', 'raw', 'transport')]
    comparator = min(primary, key=lambda k: risk[k].mean())
    strongest = min((k for k in risk if k != 'recalibrated'), key=lambda k: risk[k].mean())
    margin = .05*random.mean()
    # Planning approximation. Target half-width <= margin using development
    # standard deviations, allowing for both dominant variance components.
    def size(delta):
        return [int(np.ceil(2*(2.5*d.std(ddof=1)/margin)**2)) for d in (delta.mean(0), delta.mean(1))]
    a = size(risk[comparator]-risk['recalibrated'])
    b = size(risk['updated']-risk['recalibrated'])
    return dict(system=system, comparator=comparator, strongest=strongest, margin=margin,
                n_raw=max(a[0], b[0]), seeds_raw=max(a[1], b[1]))


def report(args):
    import pandas as pd
    cache, split = args.cache, args.split
    torch.set_num_threads(1)
    if split == 'dev':
        seeds = 6
        counts = {d: FAMILIES['dev'] for d in WORLDS}
    else:
        lock = pd.read_csv(ROOT/'results/v2/transfer_design.csv').set_index('system')
        seeds = int(lock.seeds.iloc[0])
        assert (lock.seeds == seeds).all()
        counts = {d: int(lock.loc[d, 'n']) for d in WORLDS}
        assert int(lock.loc['pixels','n']) == counts['push']
        for d in WORLDS:
            prepare(cache, d, split, counts[d])
    hashes = []
    for system in SYSTEMS:
        seal(cache, system, split, seeds)
        sig = digest(cache, split, system, seeds)
        hashes.append(dict(system=system, n=counts[domain(system)], seeds=seeds, sha256=sig))
        print(system, 'scores locked', sig, flush=True)
    write_csv('v2/transfer_'+split+'_hashes.csv', hashes)
    if split == 'test':
        checks = []
        for d in WORLDS:
            y, peak = futures(d, split, counts[d])
            np.savez(cache/f'{d}-test-out.npz', trace=y, peak=peak)
            alt, extra = futures(d, split, counts[d], dt=DT/2)
            gg, gg2 = [objectives(d, *p) for p in ((y, peak), (alt, extra))]
            for g, label in enumerate(GOALS):
                checks.append(dict(domain=d, goal=label,
                                   half_step_agreement=(gg.argmin(2)[..., g] == gg2.argmin(2)[..., g]).mean(),
                                   random=(gg.mean(2)[..., g]-gg.min(2)[..., g]).mean(),
                                   constant=min(gg[:, :, i, g].mean() for i in range(4))-gg.min(2)[..., g].mean()))
        write_csv('v2/transfer_numerics.csv', checks)
    rows, models, settings, effects = [], [], [], []
    for system in SYSTEMS:
        m, p, loss, random = evaluate(cache, system, split, seeds)
        rows.extend(m)
        models.extend(p)
        if split == 'dev':
            settings.append(pilot(cache, system, loss, random))
        else:
            c = lock.loc[system, 'comparator']
            for title, k in [('head_repair', 'updated'), ('system_gain', c), ('original', 'base'),
                             ('extended', lock.loc[system, 'strongest']), ('unlabeled', 'transport')]:
                delta = (loss[k]-loss['recalibrated'])[:, :, :, 2].mean(2)
                stat = groupstats(delta)
                effects.append(dict(system=system, comparison=title, reference=k,
                                    margin=lock.loc[system, 'margin'], **stat))
            np.savez_compressed(cache/f'paired-{system}.npz', **loss)
        print(system, {k: round(v[..., -1].mean(), 6) for k, v in loss.items()}, flush=True)
    write_csv('v2/transfer_'+split+'_scores.csv', rows)
    write_csv('v2/transfer_'+split+'_models.csv', models)
    if split == 'dev':
        nseed = int(np.clip(max(r['seeds_raw'] for r in settings), 12, 24))
        counts = {r['system']: int(np.clip(r['n_raw'], 384, 1024)) for r in settings}
        # Visual results are secondary. Use the same push families across modalities.
        counts['pixels'] = counts['push']
        for r in settings:
            r.update(n=counts[r['system']], seeds=nseed)
        write_csv('v2/transfer_design.csv', settings)
        print(pd.DataFrame(settings).to_string(index=False))
    else:
        write_csv('v2/transfer_effects.csv', effects)
        print(pd.DataFrame(effects).to_string(index=False))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--split', choices=['dev', 'test'], required=True)
    report(p.parse_args())
