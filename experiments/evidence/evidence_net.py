"""A conditional JEPA with one latent perturbation per physical pair."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import torch
from torch import nn
from benchmark import DOMAINS, Families, NOISE, reference, embed, commands
from model import tensor, multiply, invert

ADAPTIVE = ('adaptive', 'ungrouped', 'raw_gate')
MODES = (*ADAPTIVE, 'coupled', 'iid', 'trace', 'recursive', 'pooled')
STEPS, NTRAIN, BATCH, DRAWS = 900, 2048, 64, 4
DEV, TEST = (0, 1), tuple(range(2, 10))
INITS = (0, 1)


def normalize(x, ref):
    return (x-ref['center'])/np.hypot(ref['sd'], NOISE*ref['unit'])


def inputs(d, pop):
    ref = reference(d)
    f = Families(d, NTRAIN, 310000+10*pop+DOMAINS.index(d))
    rng = np.random.default_rng([321000, pop])
    amp = rng.integers(2, size=f.n)
    # No partial overlap in training. Each family supplies one memory.
    pick = rng.choice(3, f.n, p=[.4, .45, .15])
    x = np.empty((f.n, 2, 3, 32))
    eq = np.empty((f.n, 3), bool)
    for i, (_, t, q) in enumerate(f.evidence(3, amp, NOISE*ref['unit'],
                                             ('repeat', 'distinct', 'copy'))):
        mask = pick == i
        x[mask], eq[mask] = t[mask], q[mask]
    y = f.target(amp)
    return dict(x=normalize(x, ref), eq=eq, z=embed(y, ref), raw=(y-ref['mu'])/ref['scale'])


def network(a, b, width=48):
    return nn.Sequential(nn.Linear(a, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, b))


def matrix(v):
    theta, a, b, d = v.unbind(-1)
    c, s = torch.cos(theta), torch.sin(theta)
    r, u = torch.exp(torch.tanh(a)), torch.exp(torch.tanh(d))
    b = torch.tanh(b)
    return torch.stack((c*r, c*b-s*u, s*r, s*b+c*u), -1)


class Predictor(nn.Module):
    def __init__(self, d, mode):
        super().__init__()
        self.mode = mode
        self.encode = network(33, 12)
        self.head = network(6, 16 if mode in ('trace', 'raw_gate') else 2)
        u = commands(d)
        self.register_buffer('action', tensor((u-u.mean(0))/u.std(0)))
        self.register_buffer('identity', tensor([1, 0, 0, 1]))
        if mode in ADAPTIVE:
            self.gate = nn.Sequential(nn.Linear(2, 12), nn.SiLU(), nn.Linear(12, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        if mode == 'recursive':
            self.delta = network(12, 4, 20)
            nn.init.zeros_(self.delta[-1].weight)
            nn.init.zeros_(self.delta[-1].bias)
        if mode == 'pooled':
            self.pool = network(12, 4, 20)

    def reduce(self, v):
        # Flatten the batch, particle and route axes only.
        seq = v.reshape(-1, v.size(-2), 4)
        if self.mode == 'pooled':
            return self.pool(torch.cat((seq[:, 0], seq[:, -1], seq.mean(1)), -1))
        if self.mode != 'recursive':
            seq = matrix(seq)
        z = seq[:, 0]
        for j in range(1, seq.size(1), 2):
            b, c = seq[:, j], seq[:, j+1]
            if self.mode == 'recursive':
                z = z-b+c+self.delta(torch.cat((z, b, c), -1))
            else:
                z = multiply(c, multiply(invert(b), z))
        return z if self.mode == 'recursive' else z-self.identity

    def scale(self, loc, eq):
        n, _, l, _ = loc.shape
        # Compare two paths to the same unseen response before drawing particles.
        q = self.reduce(loc).reshape(n, 2, 4)
        delta = (q[:, 0]-q[:, 1]).square().sum(1)
        features = torch.stack((torch.log1p(100*delta/l), eq.float().mean(1)), 1)
        return (.05+2.95*torch.sigmoid(self.gate(features)-.75)).reshape(n, 1, 1, 1, 1)

    def forward(self, x, eq, eps, exchange=None):
        n, draws, _, length, _ = eps.shape
        mask = eq[:, None, :, None].expand(n, 2, length, 1)
        # All models receive raw records and equality tags. Coupling changes
        # only which random variable represents a shared, persistent error.
        loc, physical, measurement = self.encode(torch.cat((x, mask.float()), -1)).chunk(3, -1)
        copy = eq & (x[:, 0] == x[:, 1]).all(-1)
        shared = copy if self.mode in ('iid', 'ungrouped') else eq
        join = torch.stack((shared, copy), -1)[:, None]
        eps = torch.stack((eps[:, :, 0], torch.where(join, eps[:, :, 0], eps[:, :, 1])), 2)
        if self.mode in ADAPTIVE:
            noise = .25*(physical[:, None]*eps[..., :1]+measurement[:, None]*eps[..., 1:])
            gate_loc = loc
            if exchange is not None:
                # Evaluation-only negative control. Swap only the scale input.
                gate_loc = self.encode(torch.cat((exchange, mask.float()), -1))[..., :4]
            noise = noise*self.scale(gate_loc, eq)
            v = loc[:, None]+noise
        else:
            v = (loc[:, None]+.25*physical[:, None]*eps[..., :1]
                 + .25*measurement[:, None]*eps[..., 1:])
        q = self.reduce(v).reshape(n, draws, 2, 4).mean(2)
        h = torch.cat((q[:, :, None].expand(-1, -1, 8, -1),
                       self.action.expand(n, draws, -1, -1)), -1)
        return self.head(h)


def objective(y, target):
    """Unbiased Monte Carlo energy loss plus a mean stabilizer."""
    a = y.flatten(2)
    truth = target.flatten(1)
    s = a.size(1)
    norm = (a-truth[:, None]).norm(dim=-1).mean()
    diversity = (a[:, :s//2]-a[:, s//2:]).norm(dim=-1).mean()
    return (norm-.5*diversity)/(a.size(-1)**.5) + .1*(a.mean(1)-truth).square().mean()


def train(job):
    path, d, mode, pop, init = job
    torch.set_num_threads(1)
    seed = 330000+pop*10+init
    torch.manual_seed(seed)
    net = Predictor(d, mode)
    with np.load(path/f'{d}-{pop}.npz') as raw:
        x = tensor(raw['x'])
        same = torch.from_numpy(raw['eq'])
        y = tensor(raw['raw' if mode in ('trace', 'raw_gate') else 'z'])
    optim = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    rng = torch.Generator().manual_seed(seed+1000)
    for t in range(STEPS):
        if t in (600, 800):
            optim.param_groups[0]['lr'] *= .3
        i = torch.randint(NTRAIN, (BATCH,), generator=rng)
        noise = torch.randn(BATCH, DRAWS, 2, 3, 2, generator=rng)
        p = net(x[i], same[i], noise)
        loss = objective(p, y[i])+.5*objective(p[:, :, 1:]-p[:, :, :1],
                                               y[i, 1:]-y[i, :1])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optim.step()
    assert torch.isfinite(loss)
    torch.save(net.state_dict(), path/f'{d}-{mode}-{pop}-{init}.pt')
    return d, mode, pop, init, float(loss.detach()), sum(p.numel() for p in net.parameters())


def load_net(path, d, mode, pop, init):
    net = Predictor(d, mode)
    net.load_state_dict(torch.load(path/f'{d}-{mode}-{pop}-{init}.pt',
                                   map_location='cpu', weights_only=True))
    return net.eval()


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--split', choices=['dev', 'test'], required=True)
    cli.add_argument('--jobs', type=int, default=5)
    args = cli.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    pops = DEV if args.split == 'dev' else TEST
    for dom, k in product(DOMAINS, pops):
        np.savez(args.cache/f'{dom}-{k}.npz', **inputs(dom, k))
    tasks = product([args.cache], DOMAINS, MODES, pops, INITS)
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, done in enumerate(pool.map(train, tasks)):
            print(i, done, flush=True)
