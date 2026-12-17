"""Seal per-command predictions before scoring future accuracy and decisions."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from model import inference, METHODS, NDEV
from worlds import families, DOMAINS, LENGTHS, identify
from finite import ROOT, write_csv

PREFIX = 'composition/'
OUT = ROOT/'results'/PREFIX
PILOT = [0, 1, 2]
TEST_SEEDS = list(range(3, 15))


def loss(pred, y):
    return ((pred-y)**2).mean((1, 2))


def cost(y, g):
    return ((y-g[:, None])**2).mean(-1)


def regret(choices, costs):
    return costs[np.arange(len(choices)), choices]-costs.min(1)


def seal(cache, d, k, h, data, seeds, noise_seed):
    sealed = {}
    stats = {}
    for j in seeds:
        for method in METHODS:
            z, pars = inference(cache, d, method, j, h, data)
            sealed[method, j] = z
            stats[method] = pars
    if k == 7:
        rng = np.random.default_rng(noise_seed)
        x = h.copy()
        x[:, 1] = np.roll(x[:, 1], 1, axis=0)
        noise = h + rng.normal(size=h.shape)*.02*data['sd']
        reverse = h[:, ::-1].copy()
        for name, mode, evidence in [('wrong_link', 'matrix', x), ('wrong_order', 'matrix', reverse),
                                     ('matrix_noise', 'matrix', noise), ('add_noise', 'add', noise),
                                     ('learned_noise', 'learned', noise), ('trace_noise', 'trace', noise)]:
            for j in seeds:
                sealed[name, j], stats[name] = inference(cache, d, mode, j, evidence, data)
    physical = identify(d, h)
    for j in seeds:
        sealed['physics', j] = (physical-data['mu'])@data['w']
    stats['physics'] = 0
    return sealed, stats, physical


def bootstrap(diff, reps=10000):
    """Same re-drawn families across all seeds. One family value per comparison."""
    rng = np.random.default_rng(85531)
    nseed, n = diff.shape
    samples = []
    for _ in range(reps//100):
        i = rng.integers(nseed, size=(100, nseed))
        j = rng.integers(n, size=(100, n))
        samples.append(np.take_along_axis(diff[i].mean(1), j, axis=1).mean(1))
    a, b = np.quantile(np.concatenate(samples), [.0125, .9875])
    return dict(mean=diff.mean(), lo975=a, hi975=b, wins=int((diff.mean(1) > 0).sum()))


def evaluate(folder, d, split, n, seeds, seed):
    data = dict(np.load(folder/f'{d}-train.npz', allow_pickle=False))
    h, g, outcomes, _ = families(d, n, seed)
    rows, logs, paired = [], [], {}
    predictions = {}
    for k in LENGTHS:
        predictions[k] = seal(folder, d, k, h[k], data, seeds, seed+22)
        p, _, _ = predictions[k]
        blob = {f'{name}_{s}': z for (name, s), z in p.items()}
        digest = hashlib.sha256()
        for name in sorted(blob):
            digest.update(name.encode())
            digest.update(blob[name].astype('<f8').tobytes())
        logs.append(dict(domain=d, edges=k, n=n, seeds=len(seeds), sha256=digest.hexdigest()))
        np.savez(folder/f'{d}-{split}-{k}.npz', **blob)
    print(split, d, 'forecasts written', logs[-1]['sha256'], flush=True)
    y = outcomes()
    c = cost(y, g)
    z = (y-data['mu'])@data['w']
    mu_proj, goal = data['mu']@data['w'], g@data['w']
    floor = regret(cost(y@data['w'], goal).argmin(1), c)
    alternatives = np.stack([cost(outcomes(hidden=a), g) for a in (-1, 1)])
    bound = alternatives.mean(0).min(1)-alternatives.min(2).mean(0)
    conflict = np.ptp(alternatives.argmin(2), axis=0) != 0
    assert (bound >= -1e-10).all() and (bound[conflict] > 0).all()
    half = cost(outcomes(substeps=2), g)
    diag = dict(domain=d, n=n, latent_energy=loss(0., z).mean(), random_regret=(c.mean(1)-c.min(1)).mean(),
                exact_embedding_regret=floor.mean(), hidden_conflict=conflict.mean(), hidden_bound=bound.mean(),
                half_step_agreement=(c.argmin(1)==half.argmin(1)).mean())
    for k in LENGTHS:
        forecasts, sizes, physical = predictions[k]
        diag[f'id_raw_regret_{k}'] = regret(cost(physical, g).argmin(1), c).mean()
        for (method, j), pred in forecasts.items():
            mse = loss(pred, z)
            ix = cost(pred+mu_proj, goal).argmin(1)
            r = regret(ix, c)
            rh = regret(ix, half)
            hreg = np.mean([regret(ix, cc) for cc in alternatives], axis=0)
            assert np.all(hreg >= bound-1e-10)
            assert np.isfinite(mse).all()
            rows.append(dict(domain=d, edges=k, method=method, seed=j, parameters=sizes[method],
                             mse=mse.mean(), regret=r.mean(), accuracy=(r==0).mean(),
                             hidden_regret=hreg.mean(), finer_regret=rh.mean()))
            if k == 7:
                for key, value in [('mse', mse), ('regret', r)]:
                    paired.setdefault((method,key), []).append(value)
    np.savez(folder/f'{d}-{split}-loss.npz',
             **{a+'_'+b: np.stack(v) for (a,b),v in paired.items()})
    return rows, logs, diag, paired


def summarize(cache, split, n, seeds, base_seed):
    torch.set_num_threads(1)
    results, logs, diagnostics, comparisons = [], [], [], []
    for i, d in enumerate(DOMAINS):
        rows, hashes, diag, paired = evaluate(cache, d, split, n, seeds, base_seed+i)
        results += rows
        logs += hashes
        diagnostics.append(diag)
        if split == 'test':
            pilot = pd.read_csv(OUT/'dev_scores.csv')
            eligible = pilot[(pilot.domain == d) & (pilot.edges == 7) &
                             pilot.method.isin(['add','learned','trace','outer'])]
            selected = eligible.groupby('method').mse.mean().idxmin()
            assert selected == ('trace' if d == 'platform' else 'learned')
            for (method, metric), values in paired.items():
                target = 'matrix_noise' if method.endswith('_noise') else 'matrix'
                if method == target:
                    continue
                diff = np.array(values)-np.array(paired[target, metric])
                stat = bootstrap(diff)
                rel = np.array(values).mean()
                if method==selected and metric=='mse':
                    margin_check = bootstrap(.95*np.array(values)-np.array(paired[target, metric]))
                    print(d, 'primary lower bound over 5% relative gain', margin_check['lo975'])
                    write_csv(PREFIX+'test_margin_'+d+'.csv',
                              [dict(domain=d, reference=selected, **margin_check)])
                comparisons.append(dict(relative_gain=stat['mean']/rel if rel>1e-12 else '',
                                        domain=d, metric=metric, reference=method, target=target,
                                        primary=int(method==selected and metric=='mse'), **stat))
    for label, rows in [('scores', results), ('diagnostics', diagnostics), ('forecasts', logs),
                        ('comparisons', comparisons)]:
        if rows:
            write_csv(PREFIX+split+'_'+label+'.csv', rows)
    print(pd.DataFrame(results).groupby(['domain','method','edges'])[['mse','regret']].mean()
          .unstack().round(7).to_string())
    print(pd.DataFrame(diagnostics).round(8).to_string())
    if comparisons:
        print(pd.DataFrame(comparisons).query('primary==1').to_string())


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--split', choices=['dev','test'], default='dev')
    args = cli.parse_args()
    if args.split == 'dev':
        summarize(args.cache, args.split, NDEV, PILOT, 79220)
    else:
        summarize(args.cache, args.split, 1024, TEST_SEEDS, 79550)
