"""Independent replicas of the mechanical pilots. See research/decoder-protocol.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import records
from learn import mlp, standard, latent_loss

SIZES = dict(train=512, read=128, dev=192, test=768)
CONFIGS = ('k1', 'k8', 'k32', 'time8', 'mask8')
DOMAINS = ('grasp', 'walk')
N = 12


def prepare(job):
    path, domain, split, old = job
    if old:
        assert split in ('dev', 'read', 'test')
        n = 128 if split != 'test' else (416 if domain == 'grasp' else 1024)
        name = split
    else:
        n = SIZES[split]
        name = 'v2_'+split
        records.SEEDS[name] = 72001+list(SIZES).index(split)
    x = records.support(domain, name, n).features
    obs, cost, peak = records.outcomes(domain, name, n)
    assert x.shape == (n, 2, 2, 2, 220) and obs.shape == (n, 2, 2, 2, 39)
    assert np.array_equal(x[:, 0, ..., :216], x[:, 1, ..., :216])
    assert np.array_equal(x[:, :, 0, ..., :144], x[:, :, 1, ..., :144])
    assert np.array_equal(obs[:, 0, ..., :36], obs[:, 1, ..., :36])
    fname = path/f'{domain}-{name}.npz'
    np.savez(fname, x=x, obs=obs, cost=cost, peak=peak)
    return fname.name


class Temporal(nn.Module):
    """Use shared temporal filters over the six support trajectories."""
    def __init__(self, k):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(3, 8, 3, padding=1), nn.Tanh(), nn.AvgPool1d(3))
        self.head = mlp(6*8*4+4, k)

    def forward(self, x):
        y = x[..., :216].reshape(-1, 12, 3).transpose(1, 2)
        return self.head(torch.cat((self.conv(y).reshape(*x.shape[:-1], 192), x[..., -4:]), -1))


def width(tag):
    return int(tag[1:]) if tag.startswith('k') else 8


def predictor(tag):
    return Temporal(8) if tag == 'time8' else mlp(220, width(tag))


def whiten(y):
    raw = y.reshape(-1, y.shape[-1])
    center, sd = standard(raw, 1e-6)
    u = (raw-center)/sd
    k = u.shape[1]
    eye = torch.eye(k, dtype=u.dtype)
    if k > 1:
        chol = torch.linalg.cholesky(u.T@u/len(u)+1e-4*eye)
        inv = torch.linalg.solve_triangular(chol, eye, upper=False).T
    else:
        inv = eye
    return (u@inv).reshape_as(y), (center, sd, inv)


def rank(z):
    x = z.reshape(-1, z.shape[-1]).double()
    spectrum = torch.linalg.eigvalsh(torch.cov(x.T).reshape(x.shape[-1], -1)).clamp_min(0)
    p = spectrum/spectrum.sum()
    return float((-(p*p.clamp_min(1e-24).log()).sum()).exp())


def inputs(a, norm, tag):
    v = (torch.as_tensor(a)-norm[0])/norm[1]
    if tag == 'mask8':
        v[..., -4:-1] = 0.
    return v


def fit(job):
    path, d, tag, j = job
    torch.set_num_threads(1)
    torch.manual_seed(18000+j)
    rng = np.random.default_rng(28000+j)
    with np.load(path/f'{d}-v2_train.npz') as data:
        raw = torch.as_tensor(data['x'])
        fut = torch.as_tensor(data['obs'])
    xn, yn = standard(raw, .03), standard(fut, .03)
    x = inputs(raw, xn, tag)
    y = (fut-yn[0])/yn[1]
    if tag == 'mask8':
        y[..., -3:] = 0
    p, e = predictor(tag), mlp(39, width(tag))
    parameters = [*p.parameters(), *e.parameters()]
    optim = torch.optim.Adam(parameters, lr=.002)
    for it in range(400):
        if it == 320:
            optim.param_groups[0]['lr'] = .0005
        i = rng.choice(len(x), 64, replace=False)
        z, _ = whiten(e(y[i]))
        loss = latent_loss(p(x[i]), z, 'cross', None)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    assert torch.isfinite(loss)
    e.eval().requires_grad_(False)
    z, transform = whiten(e(y))
    state = dict(tag=tag, init=18000+j, encoder=e.state_dict(), transform=transform,
                 xn=xn, yn=yn, base={k: v.clone() for k, v in p.state_dict().items()},
                 train_params=sum(v.numel() for v in parameters),
                 deploy_params=sum(v.numel() for v in p.parameters()),
                 target_rank=rank(z), pred_rank=rank(p(x).detach()))
    opt = torch.optim.Adam(p.parameters(), lr=.001)
    for it in range(200):
        if it == 160:
            opt.param_groups[0]['lr'] = .00025
        i = rng.choice(len(x), 64, replace=False)
        loss = F.mse_loss(p(x[i]), z[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    state['refined'] = p.state_dict()
    torch.save(state, path/f'{d}-{tag}-{j}.pt')
    return d, tag, j


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=['archive', 'prepare', 'train', 'test'])
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=4)
    args = cli.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    if args.stage == 'train':
        fn = fit
        items = product([args.cache], DOMAINS, CONFIGS, range(N))
    else:
        splits = dict(archive=['dev', 'read', 'test'], prepare=['train', 'read', 'dev'], test=['test'])
        fn = prepare
        items = product([args.cache], DOMAINS, splits[args.stage], [args.stage == 'archive'])
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, done in enumerate(pool.map(fn, items)):
            if fn == prepare or (i+1) % N == 0:
                print(i+1, done, flush=True)
