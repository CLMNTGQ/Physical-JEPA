"""Compare refitted, fixed and deployable readouts under the decoder protocol."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import torch

from decoders import HEADS, Checkpoint, choose, costs, groupstats
from width_train import DOMAINS, CONFIGS, N
from finite import ROOT, write_csv


def details(base, trial, y):
    signs = y.argmin(-1)[:, None]
    before, after = base.argmin(-1) == signs, trial.argmin(-1) == signs
    gap = abs(y[..., 0]-y[..., 1])[:, None]
    fixed, broken = (~before) & after, before & (~after)
    saved, lost = (gap*fixed).mean(), (gap*broken).mean()
    assert abs((costs(trial, y)-costs(base, y)).mean()+saved-lost) < 1e-10
    return dict(corrected=fixed.mean(), broken=broken.mean(), saved=saved, lost=lost)


def load(path, domain, name):
    with np.load(path/f'{domain}-{name}.npz') as raw:
        return raw['x'], raw['obs'], raw['cost']


def score(job):
    path, source, d, tag, j, split = job
    old = tag == 'archive'
    model = Checkpoint(source, d, tag, j)
    start = '' if old else 'v2_'
    (xr, yr, cr), (xd, yd, cd) = [load(path, d, start+s) for s in ('read', 'dev')]
    pr, qr = model.deploy(xr)
    pdv, qdv = model.deploy(xd)
    mr, md = model.exact(xr, yr), model.exact(xd, yd)
    heads = {k: (choose(k, pr, cr, pdv, cd), choose(k, mr, cr, md, cd)) for k in HEADS}
    calibrated = {} if old else {k: choose(k, qr, cr, qdv, cd) for k in HEADS}
    file = path/f'{d}-{start}{split}.npz'
    with np.load(file) as raw:
        x = raw['x']
        p, q = model.deploy(x)
        plans = {k: (h(p), None if old else h(q)) for k, (h, _) in heads.items()}
        reloaded = {k: h(q) for k, h in calibrated.items()}
        # No model or readout changes beyond this point.
        c = raw['cost']
        mean = model.exact(x, raw['obs'])
    dct = dict(domain=d, config=tag, seed=j, mse=((p-mean)**2).mean(), **model.budget)
    if not old:
        dct['refined_mse'] = ((q-mean)**2).mean()
    results = []
    for k, (learn, refitted) in heads.items():
        pred, improved = plans[k]
        seen, exact = learn(mean), refitted(mean)
        base = costs(pred, c)
        info = dict(**dct, head=k, learned=base.mean(), fixed=costs(seen, c).mean(),
                    refit=costs(exact, c).mean(), learned_scale=learn.scale,
                    learned_penalty=learn.penalty, refit_scale=refitted.scale,
                    refit_penalty=refitted.penalty, **details(pred, exact, c))
        diff = dict(fixed=costs(seen, c)-base, refit=costs(exact, c)-base)
        if not old:
            delta = costs(improved, c)-base
            diff['refined'] = delta
            diff['recalibrated'] = costs(reloaded[k], c)-base
            info['recalibrated'] = costs(reloaded[k], c).mean()
            info['recal_scale'] = calibrated[k].scale
            info['recal_penalty'] = calibrated[k].penalty
            info.update(refined=delta.mean()+base.mean(),
                        static_ceiling=min(base.mean(), costs(improved, c).mean())-
                        np.minimum(base, costs(improved, c)).mean(),
                        random=abs(c[..., 0]-c[..., 1]).mean()/2)
        results.append((info, {n: v.mean((1, 2)) for n, v in diff.items()}))
    return results


def main(args):
    torch.set_num_threads(1)
    old = args.stage == 'archive'
    split = 'dev' if args.stage == 'dev' else 'test'
    source = args.archive if old else args.cache
    assert source
    jobs = product([args.cache], [source], DOMAINS, ['archive'] if old else CONFIGS,
                   range(5 if old else N), [split])
    rows, diffs = [], {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, fit in enumerate(pool.map(score, jobs)):
            for row, cond in fit:
                rows.append(row)
                for rule, val in cond.items():
                    key = (row['domain'], row['config'], row['head'], rule)
                    diffs.setdefault(key, []).append(val)
            if (i+1) % (5 if old else N) == 0:
                print(i+1, row['domain'], row['config'], flush=True)
    table = pd.DataFrame(rows)
    if old:
        base = pd.read_csv(ROOT/'results'/'substitution.csv')
        base = base[base.method == 'cross']
        z = table[table['head'] == 'linear'].merge(base, on=['domain', 'seed'], validate='one_to_one')
        assert len(z) == 10
        for a, b in [('learned', 'regret'), ('fixed', 'exact'), ('refit_x', 'refit_y')]:
            np.testing.assert_allclose(z[a], z[b], atol=1e-8, rtol=0)
        print('All original affine controls reproduced.')
    slug = 'v2/'+args.stage
    write_csv(slug+'_fits.csv', rows)
    stats, arrays = [], {}
    for (d, tag, k, rule), values in diffs.items():
        delta = np.stack(values)
        arrays['_'.join((d, tag, k, rule))] = delta
        stats.append(dict(domain=d, config=tag, head=k, rule=rule, **groupstats(delta)))
    write_csv(slug+'_effects.csv', stats)
    np.savez_compressed(args.cache/(args.stage+'_paired.npz'), **arrays)
    cols = ['learned', 'fixed', 'refit', 'mse']
    if not old:
        cols.extend(['refined', 'refined_mse', 'static_ceiling', 'random', 'target_rank', 'pred_rank'])
    print(table.groupby(['domain', 'config', 'head'])[cols].mean().round(6).to_string())


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['archive', 'dev', 'test'])
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--archive', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    main(p.parse_args())
