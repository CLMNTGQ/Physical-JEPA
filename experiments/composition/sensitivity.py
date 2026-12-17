"""Exploratory amplitude sweep after the relocation experiment.

Reuse the same families. Each prediction is made on one chain. No training.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from model import METHODS, Memory, tensor
from relocation import DOMAINS, TEST_SEEDS, experiment, PREFIX, write_csv

AMPLITUDES = (.015, .03, .06, .12, .30)


def stats(p, z, method, space):
    # p has dimensions seed, position, sign, family, action, coordinate.
    diff = z[1]-z[0]
    b = (diff**2).mean((1,2))/4
    losses = ((p-z)**2).mean((2,4,5))
    worst = losses.max(1)
    good = worst < b
    # Whenever W < B, the predicted contrast must point into the true half-space.
    gap = p[:,:,1]-p[:,:,0]
    dot = (gap*diff).mean((-1,-2))
    assert np.all(dot.min(1)[good] > 0)
    if method=='outer':
        assert not good.any()
    return dict(method=method, space=space, certified=good.mean(), minimum_seed=good.mean(1).min(),
                all_seeds=good.all(0).mean(), bound=b.mean(), worst=worst.mean(),
                ratio=worst.mean()/b.mean())


@torch.no_grad()
def one(job):
    folder, d, amplitude = job
    torch.set_num_threads(1)
    h, g, reveal = experiment(d, 1024, 79970+DOMAINS.index(d), amplitude)
    data = dict(np.load(folder/f'{d}-train.npz', allow_pickle=False))
    h = tensor((h.reshape(-1,7,32)-data['center'])/data['sd'])
    preds = {}
    raw = []
    for mode in METHODS:
        outputs = []
        model = Memory(mode)
        for j in TEST_SEEDS:
            model.load_state_dict(torch.load(folder/f'{d}-{mode}-{j}.pt',
                                  map_location='cpu', weights_only=True))
            model.eval()
            full = model.forecast(model.compose(model.encode(h)),tensor(data['action']))
            p = full.double().numpy().reshape(5,2,1024,8,-1)
            if mode=='trace':
                values = p*data['scale']
                raw.append(values+data['mu'])
                p = values@data['w']
            outputs.append(p)
        preds[mode] = np.stack(outputs)
    y = reveal()
    z = (y-data['mu'])@data['w']
    rows = []
    for mode, pred in preds.items():
        item = stats(pred,z,mode,'latent')
        if amplitude==.30:
            with np.load(folder/f'{d}-relocation.npz') as check:
                np.testing.assert_allclose(item['worst'], check[mode+'_latent'].max(1).mean(),
                                           rtol=1e-8, atol=1e-10)
        rows.append(item)
    rows.append(stats(np.stack(raw), y,'trace','physical'))
    # Unprojected direct trajectory and exact embeddings use the same test goal.
    def risk(p, goal):
        chosen = ((p-goal[:,None,:])**2).sum(-1).argmin(-1)
        c = ((y-g[:,None])**2).mean(-1)
        return np.take_along_axis(np.broadcast_to(c, chosen.shape+(8,)), chosen[...,None], -1)[...,0]-c.min(-1)
    raw_r = np.stack([risk(a, g) for a in raw]).mean(2).max(1).mean()
    z_r = risk(y@data['w'], g@data['w']).mean()
    mat_r = risk(preds['matrix']+data['mu']@data['w'],g@data['w']).mean(2).max(1).mean()
    return ([dict(domain=d, log_shift=amplitude, **row) for row in rows],
            dict(domain=d, log_shift=amplitude, trace_raw=raw_r, exact_embedding=z_r,
                 matrix_embedding=mat_r))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(1)
    table, diag = [], []
    with ProcessPoolExecutor(args.jobs) as pool:
        for rows, check in pool.map(one, product([args.cache], DOMAINS, AMPLITUDES)):
            table.extend(rows)
            diag.append(check)
            print(check, flush=True)
    write_csv(PREFIX+'resolution.csv',table)
    write_csv(PREFIX+'resolution_decisions.csv',diag)
    print(pd.DataFrame(table).pivot(index=['domain','space','method'],columns='log_shift',
                                   values='certified').round(5).to_string())
