"""Post-test falsification. No new fits of either predictor or encoder.

Cross both predictors with both cost decoders. Compare against a stronger
decoder that could simply help either predictor, regardless of compatibility.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from decoders import Head, groupstats
from finite import ROOT, write_csv
from transfer_model import SYSTEMS, domain, input_data, forward
from transfer_score import frozen, digest, measure
from transfer_worlds import DT, objectives, futures


def costs_from_archive(cache, d, split):
    with np.load(cache/f'{d}-{split}-out.npz') as data:
        return objectives(d, data['trace'], data['peak'])


def matrix(train, labels, retained, kind):
    result = {}
    for j, k in enumerate(('base', 'updated')):
        for h in range(2):
            readout = Head(train[k][:, :, h], labels[:, h, :, 2], kind,
                           1.5, .0001 if kind == 'rbf' else .001)
            for i, name in enumerate(('initial_latent', 'updated_latent')):
                result.setdefault(str(i)+str(j), []).append(
                    readout(retained[name][:, :, h]).mean(1))
    return {key: np.stack(rows, 1) for key, rows in result.items()}


def risks(table, costs):
    peak = costs[..., 2:3]
    losses = {key: measure(z[..., None], peak).mean((1, 2)) for key, z in table.items()}
    losses['repair'] = losses['10']-losses['11']
    losses['reverse'] = losses['01']-losses['00']
    losses['interaction'] = losses['repair']+losses['reverse']
    return losses


def run(cache):
    torch.set_num_threads(1)
    original = pd.read_csv(ROOT/'results/v2/transfer_test_hashes.csv').set_index('system')
    locked = pd.read_csv(ROOT/'results/v2/transfer_effects.csv')
    rows, summary = [], []
    for system in SYSTEMS:
        d = domain(system)
        n, seeds = int(original.loc[system, 'n']), int(original.loc[system, 'seeds'])
        assert digest(cache, 'test', system, seeds) == original.loc[system, 'sha256']
        read = input_data(cache, system, 'read')
        rc = costs_from_archive(cache, d, 'read')
        standard = costs_from_archive(cache, d, 'test')
        alternate = objectives(d, *futures(d, 'test', n, dt=DT/2))
        paired = {}
        for j in range(seeds):
            a = forward(frozen(cache, system, j), read)
            with np.load(cache/f'choices-test-{system}-{j}.npz') as raw:
                f = dict(raw)
            for kind in ('linear', 'quadratic', 'rbf'):
                table = matrix(a, rc, f, kind)
                if kind == 'rbf':
                    for ij, key in [('00','base'), ('10','updated'), ('11','recalibrated')]:
                        np.testing.assert_allclose(table[ij], f[key][..., 2], rtol=0, atol=1e-10)
                r = risks(table, standard)
                r['half_step_repair'] = risks(table, alternate)['repair']
                rows.append(dict(system=system, seed=j, head=kind,
                                 **{key: v.mean() for key, v in r.items()}))
                for k, v in r.items():
                    if len(k) > 2:
                        paired.setdefault((kind, k), []).append(v)
        for (kind, k), delta in paired.items():
            stat = groupstats(np.stack(delta))
            if kind == 'rbf' and k == 'repair':
                ref = locked[(locked.system == system) & (locked.comparison == 'head_repair')].iloc[0]
                for col, value in stat.items():
                    assert abs(value-ref[col]) < 1e-8
            summary.append(dict(system=system, head=kind, comparison=k, **stat))
    write_csv('v2/swaps.csv', rows)
    write_csv('v2/swap_effects.csv', summary)
    print(pd.DataFrame(rows).drop(columns=['seed']).groupby(['system','head']).mean().round(6).to_string())


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--cache', type=Path, required=True)
    run(args.parse_args().cache)
