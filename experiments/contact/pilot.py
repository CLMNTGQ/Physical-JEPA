"""Matched, four-cell P1b evaluation. Run after learn.py."""
import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from contact_data import (Contact, N, TRAIN, EVAL_SEED, SEEDS, PROBS, NOISE, RESULTS,
                          fixed, embed, neural_input, routes)
from residual import estimates, fit_slope, weights
from learn import MODES, draw, load, S
from metrics import cell_scores, integrate, bound, floor


def digest(*values):
    return hashlib.sha256(b''.join(np.ascontiguousarray(v).tobytes() for v in values)).hexdigest()


def inspect(batch, m, clean):
    # The control enumerates exactly the same two input tensors for either R.
    for i, (a, b) in enumerate(zip(*m)):
        if i != 2:
            np.testing.assert_array_equal(a, b)
    difference = (m[0].positions != m[1].positions).any(-1)
    assert np.array_equal(difference, m[0].commands[..., 1].astype(bool)
                          & (np.arange(3)[None, None, :, None] == 0))
    assert np.all(difference.sum((1, 2, 3)) == 2)
    for a, raw in zip(m, clean):
        np.testing.assert_array_equal(a.positions, raw.positions+batch.eps*NOISE)
        order = [1, 2, 0]
        changed = a._replace(tags=17-2*a.tags[:, order], commands=a.commands[:, order],
                             positions=a.positions[:, order])
        np.testing.assert_array_equal(routes(a), routes(changed))
    # Rebuild the null from the other target's perspective. The order of
    # match/mismatch swaps. Compare at the same physical H after that swap.
    by_r = []
    for r in (0, 1):
        rebuilt = Contact(batch.n, batch.seed, batch.sub)
        actual = rebuilt.targets()[:, r]
        pairs = [(r, rebuilt.support(r)), (1-r, rebuilt.support(1-r))]
        ordered = [v for _, v in sorted(pairs)]
        for i in range(2):
            for x, y in zip(ordered[i], m[i]):
                np.testing.assert_array_equal(x, y)
        by_r.append((digest(*ordered[0], *ordered[1]), digest(actual)))
    assert by_r[0][0] == by_r[1][0] and by_r[0][1] != by_r[1][1]
    return dict(n=batch.n, fastA=digest(*m[0]), fastC=digest(*m[1]),
                controls_given_A=by_r[0][0], controls_given_C=by_r[1][0],
                goals=digest(batch.goals), targets=digest(batch.targets()),
                noise=digest(batch.eps), changed_slots_per_family=2)


def mean_fits(v):
    return {k: np.mean([item[k] for item in v], axis=0) for k in v[0]}


def summary(v, D):
    out = {k: x.mean() for k, x in v.items() if k != 'mass_error_sq'}
    out['mass_rmse'] = np.sqrt(v['mass_error_sq'].mean())
    for k in D:
        out[k+'_fraction'] = out[k]/D[k].mean()
    return out


def interval(x, divisor):
    # Paired ratios of means. Influence-function interval conditions on the fits.
    m = x.mean()/divisor.mean()
    w = 1.96*(x-m*divisor).std(ddof=1)/np.sqrt(len(x))/divisor.mean()
    return dict(mean=m, low=m-w, high=m+w)


def physical_scores(guesses, slope, y, goals):
    return [cell_scores(g, embed(g, fixed()), weights(w, slope), y, goals) for g, w in guesses]


def save_tables(out, tables):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out/(name+'.csv')).open('w', newline='') as h:
            writer = csv.DictWriter(h, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            for item in rows:
                assert all(not isinstance(v, (float, np.floating)) or np.isfinite(v) for v in item.values())
                writer.writerow({k: format(v, '.12g') if isinstance(v, (float, np.floating)) else v
                                 for k, v in item.items()})


def run(cache, out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    torch.set_num_threads(1)
    fixed()
    tables = defaultdict(list)
    slopes = {}
    for seed in SEEDS:
        train = Contact(TRAIN, seed)
        for q in PROBS:
            m, y = train.sampled(q)
            slope = fit_slope(estimates(m), y)
            slopes[seed, q] = slope
            tables['training'].append(dict(seed=seed, n=TRAIN, train_q=q, slope=slope,
                                           targets=digest(y), inputs=digest(neural_input(m))))
    grouped = defaultdict(list)
    for sub in (1, 2):
        test = Contact(N, EVAL_SEED, sub)
        y = test.targets()
        D = floor(y)
        clean = [test.support(h, False) for h in range(2)]
        noisy = [test.support(h) for h in range(2)]
        tables['inputs'].append(dict(dt=.01/sub, **inspect(test, noisy, clean)))
        for arm, obs, sigma in [('clean', clean, 0.), ('noisy', noisy, NOISE)]:
            candidates = [estimates(m) for m in obs]
            oracles = {}
            for q in PROBS:
                lower, check = bound(obs, clean, y, q, sigma)
                oracles[q] = lower
                tables['bounds'].append(dict(dt=.01/sub, arm=arm, q=q,
                    D_raw=D['raw'].mean(), D_latent=D['latent'].mean(),
                    raw=lower['raw'].mean(), latent=lower['latent'].mean(), **check))
            for q in PROBS:
                oracle = oracles[q]
                fitted = [integrate(physical_scores(candidates, slopes[seed, q], y, test.goals), q)
                          for seed in SEEDS]
                value = mean_fits(fitted)
                tables['sensitivity'].append(dict(dt=.01/sub, arm=arm, q=q, **summary(value, D),
                    excess_raw=(value['raw']-oracle['raw']).mean()/D['raw'].mean(),
                    excess_latent=(value['latent']-oracle['latent']).mean()/D['latent'].mean()))
            if sub != 1 or arm != 'noisy':
                continue
            main_floor = D
            main_bound = oracles
            for seed in SEEDS:
                for q in PROBS:
                    for method in ('graph', 'residual', *MODES):
                        if method in MODES:
                            net = load(cache, method, seed, q)
                            record = []
                            for m in obs:
                                raw, z = draw(net, method, m, seed)
                                record.append(cell_scores(raw, z, np.full((N, S), 1./S), y, test.goals))
                        else:
                            slope = slopes[seed, q] if method == 'residual' else 0.
                            record = physical_scores(candidates, slope, y, test.goals)
                        for evaluation in PROBS if q == .75 else (q,):
                            values = integrate(record, evaluation)
                            grouped[method, q, evaluation].append(values)
                            tables['fits'].append(dict(method=method, seed=seed, train_q=q,
                                eval_q=evaluation, **summary(values, D)))
                    print('scored', seed, q, flush=True)
    D = main_floor
    averages = {k: mean_fits(v) for k, v in grouped.items()}
    for (method, q, evaluation), item in averages.items():
        tables['summary'].append(dict(method=method, train_q=q, eval_q=evaluation,
                                      n=N, **summary(item, D)))
    for q in PROBS:
        base = averages['residual', q, q]
        control = averages['graph', q, q]
        for k in D:
            effects = dict(cue_gain=control[k]-base[k], excess=base[k]-main_bound[q][k],
                          frozen_shift=averages['residual', .75, q][k]-base[k])
            for method in MODES:
                effects['gain_'+method] = base[k]-averages[method, q, q][k]
            for label, x in effects.items():
                tables['effects'].append(dict(q=q, space=k, effect=label, **interval(x, D[k])))
    for k in D:
        z = averages['residual', .75, .5][k]-averages['residual', .75, .75][k]
        tables['effects'].append(dict(q=.75, space=k, effect='break_link', **interval(z, D[k])))
    # Secondary, added after initial inspection. Same frozen predictor, different
    # H,R association. No change to pairing, optimizer or primary decisions.
    for model in ('graph', 'residual', *MODES):
        for k in ('raw', 'latent', 'energy', 'regret'):
            a, b = [averages[model, .75, q][k] for q in (.5, .75)]
            divisor = D[k] if k in D else np.ones(N)
            tables['shift'].append(dict(method=model, metric=k, independent=a.mean(),
                                        associated=b.mean(), **interval(a-b, divisor)))
    save_tables(out, tables)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, default=RESULTS)
    args = p.parse_args()
    run(args.cache, args.out)
