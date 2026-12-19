"""Three existing or direct comparators. No new P2 memory mechanism."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import torch
from torch import nn
from contact_data import (Contact, TRAIN, SEEDS, PROBS, fixed, embed, decode, neural_input)
from evidence_net import (Predictor, normalize, tensor, objective, STEPS, BATCH, DRAWS)

MODES = ('adaptive', 'trace', 'direct')
S = 32


class Direct(nn.Module):
    """Unstructured joint trajectory distribution, four Gaussian factors."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(192, 128), nn.SiLU(),
                                   nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 5*128))

    def forward(self, x, eq, eps):
        v = self.trunk(x.flatten(1)).reshape(len(x), 5, 128)
        z = eps.flatten(2)[..., :4]
        return (v[:, :1]+.25*(z@v[:, 1:])).reshape(len(x), z.size(1), 8, 16)


def make(mode):
    return Direct() if mode == 'direct' else Predictor('platform', mode)


def name(mode, seed, q):
    return f'{mode}-{seed}-{round(100*q)}.pt'


def fit(job):
    path, mode, seed, q = job
    torch.set_num_threads(1)
    init = seed+2100
    torch.manual_seed(init)
    net = make(mode)
    ref = fixed()
    with np.load(path/f'train-{seed}-{round(100*q)}.npz') as raw:
        x = tensor(normalize(raw['x'], ref))
        y = raw['y']
        truth = tensor(embed(y, ref) if mode == 'adaptive' else (y-ref['mu'])/ref['scale'])
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    rng = torch.Generator().manual_seed(init+1000)
    eq = torch.zeros(BATCH, 3, dtype=torch.bool)
    for t in range(STEPS):
        if t in (600, 800):
            opt.param_groups[0]['lr'] *= .3
        i = torch.randint(TRAIN, (BATCH,), generator=rng)
        bridge = torch.randint(2, (BATCH,), generator=rng)
        noise = torch.randn(BATCH, DRAWS, 2, 3, 2, generator=rng)
        p, z = net(x[i, bridge], eq, noise), truth[i]
        loss = objective(p, z)+.5*objective(p[:, :, 1:]-p[:, :, :1], z[:, 1:]-z[:, :1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    assert torch.isfinite(loss)
    torch.save(net.state_dict(), path/name(mode, seed, q))
    return mode, seed, q, sum(v.numel() for v in net.parameters()), round(loss.item(), 7)


def load(path, mode, seed, q):
    net = make(mode)
    net.load_state_dict(torch.load(path/name(mode, seed, q), weights_only=True, map_location='cpu'))
    return net.eval()


@torch.no_grad()
def draw(net, mode, m, seed):
    ref = fixed()
    x = tensor(normalize(neural_input(m), ref))
    rng = np.random.default_rng([seed, 4800])
    eps = tensor(rng.normal(size=(len(x), S, 2, 3, 2)))
    eq = torch.zeros(len(x), 3, dtype=torch.bool)
    pred = []
    for i in range(0, len(x), 64):
        sl = slice(i, i+64)
        pair = [net(x[sl, k], eq[sl], e) for k, e in enumerate(eps[sl].chunk(2, 1))]
        pred.append(torch.cat(pair, 1).numpy())
    out = np.concatenate(pred).astype(np.float64)
    assert np.isfinite(out).all()
    if mode == 'adaptive':
        return decode(out, ref), out
    raw = out*ref['scale']+ref['mu']
    return raw, embed(raw, ref)


def train(path, jobs):
    torch.set_num_threads(1)
    fixed()
    path.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        f = Contact(TRAIN, seed)
        for q in PROBS:
            m, y = f.sampled(q)
            np.savez(path/f'train-{seed}-{round(100*q)}.npz', x=neural_input(m), y=y)
    tasks = product([path], MODES, SEEDS, PROBS)
    with ProcessPoolExecutor(jobs) as pool:
        for record in pool.map(fit, tasks):
            print(*record, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=4)
    cfg = p.parse_args()
    train(cfg.cache, cfg.jobs)
