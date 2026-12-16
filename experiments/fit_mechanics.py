"""Fit from the training and readout groups only. Scratch checkpoints never contain test data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from records import support, outcomes, PLANS
from learn import fit, features, ridge, METHODS, NSEED, NTRAIN, NREAD

CACHE = {}


def prepare(domain, path):
    train = support(domain, 'train', NTRAIN).features
    obs, cost, _ = outcomes(domain, 'train', NTRAIN)
    read = support(domain, 'read', NREAD).features
    _, rc, peaks = outcomes(domain, 'read', NREAD)
    np.savez(path/f'{domain}.npz', train=train, obs=obs, cost=cost, read=read, rc=rc, peaks=peaks)


def one(job):
    path, domain, method, seed = job
    torch.set_num_threads(1)
    if domain not in CACHE:
        with np.load(path/f'{domain}.npz') as source:
            CACHE[domain] = dict(source)
    d = CACHE[domain]
    if method == 'labels128':
        # The direct control gets exactly the same 128 groups of cost labels
        # as the frozen JEPA readout. No future embedding is used in this fit.
        model, state, nt, nd = fit(d['read'], np.zeros((NREAD, 2, 2, 2, 39), np.float32), d['rc'], method, seed)
    else:
        model, state, nt, nd = fit(d['train'], d['obs'], d['cost'], method, seed)
    z = features(model, state, d['read'], method)
    coefficients = [ridge(z, d['rc'])]
    for count in (16, 64):
        coefficients.append(ridge(z[:count], d['peaks'][:count]))
    # Post-development readout checks. No change to training, ranking
    # or the frozen linear cost forecasts in the primary comparison.
    if 'target' in state:
        from learn import cost_forecast
        from scipy.optimize import minimize_scalar
        pair = np.concatenate([z, z**2], axis=-1)
        w, b = ridge(pair, d['rc'])
        state['quadratic'] = (torch.tensor(w), float(b))
        gt = np.sign(d['rc'][:, None, :, 0]-d['rc'][:, None, :, 1])
        logit = cost_forecast(z, state, method, domain, coefficients[0])
        signed = gt*(logit[..., 0]-logit[..., 1])
        cal = minimize_scalar(lambda a: np.logaddexp(0., -a*signed).mean(),
                              bounds=(0, 1000), method='bounded')
        state['beta'] = float(cal.x)
    state['model'] = model.state_dict()
    state['heads'] = [(torch.tensor(w), float(b)) for w, b in coefficients]
    state['train_params'], state['deploy_params'] = nt, nd
    torch.save(state, path/f'{domain}-{method}-{seed}.pt')
    return domain, method, seed


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=4)
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    for domain in PLANS:
        prepare(domain, args.cache)
        print(domain, 'training and readout groups ready', flush=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = product([args.cache], PLANS, METHODS, range(NSEED))
        for i, done in enumerate(pool.map(one, jobs)):
            if (i+1) % NSEED == 0:
                print(i+1, *done[:2], flush=True)
