"""Refit the existing controls with three input paths. No P2 weighting."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import torch
from torch import nn
from plant import Families, fixed, embed, decode, features, TRAIN, SEEDS, Q, ARMS
from evidence_net import Predictor, network, tensor, objective

METHODS = ('adaptive', 'trace', 'pooled_raw')
STEPS, BATCH, DRAWS, S = 1500, 64, 4, 32


class ThreePaths(Predictor):
    """Same reduction and disagreement gate, generalized from two to three routes."""
    def __init__(self, mode):
        super().__init__('spring', mode)
        self.encode = network(35, 12)  # two added amplitudes
        self.action.copy_(tensor(np.stack(((Q-Q.mean())/Q.std(), np.zeros(8)), -1)))

    def forward(self, x, eps):
        n = len(x)
        # Disjoint routes, hence overlap and exact-copy bits are always zero.
        v = torch.cat((x, torch.zeros_like(x[..., :1])), -1)
        loc, phys, meas = self.encode(v).chunk(3, -1)
        scale = 1.
        if self.mode == 'adaptive':
            q = self.reduce(loc).reshape(n, 3, 4)
            delta = (q-q.roll(1, dims=1)).square().sum(-1).mean(1)
            inputs = torch.stack((torch.log1p(100*delta/3), torch.zeros_like(delta)), 1)
            scale = (.05+2.95*torch.sigmoid(self.gate(inputs))).reshape(n,1,1,1,1)
        noise = .25*(phys[:, None]*eps[..., :1]+meas[:, None]*eps[..., 1:])
        q = self.reduce(loc[:, None]+scale*noise).reshape(n, eps.size(1), 3, 4).mean(2)
        h = torch.cat((q[:, :, None].expand(-1,-1,8,-1),
                       self.action.expand(n,eps.size(1),-1,-1)), -1)
        return self.head(h)


class Pool(nn.Module):
    """Unconstrained trajectory control. Preserve within-path order only."""
    def __init__(self):
        super().__init__()
        self.encode = network(102, 96, 96)
        self.out = network(96, 5*128, 128)

    def forward(self, x, eps):
        v = self.encode(x.flatten(2)).mean(1)
        m = self.out(v).reshape(len(x),5,128)
        return (m[:, :1]+.25*(eps.flatten(2)[..., :4]@m[:, 1:])).reshape(len(x),-1,8,16)


def model(mode):
    return Pool() if mode == 'pooled_raw' else ThreePaths(mode)


def fit(job):
    mode, seed, path = job
    torch.set_num_threads(1)
    torch.manual_seed(seed+500)
    gen = torch.Generator().manual_seed(seed+600)
    net = model(mode)
    f = Families(TRAIN, seed)
    layout = np.random.default_rng([seed, 5]).integers(len(ARMS), size=TRAIN)
    x = tensor(features(f.history(layout)))
    y = f.targets()
    target = tensor(embed(y) if mode == 'adaptive' else (y-fixed()['mu'])/fixed()['scale'])
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    for t in range(STEPS):
        if t in (1000, 1330):
            opt.param_groups[0]['lr'] *= .3
        idx = torch.randint(TRAIN, (BATCH,), generator=gen)
        noise = torch.randn(BATCH, DRAWS, 3, 3, 2, generator=gen)
        pred, truth = net(x[idx], noise), target[idx]
        loss = objective(pred, truth)+.5*objective(pred[:, :, 1:]-pred[:, :, :1],
                                                  truth[:, 1:]-truth[:, :1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    assert torch.isfinite(loss)
    torch.save(net.state_dict(), path/f'{mode}-{seed}.pt')
    return mode, seed, sum(p.numel() for p in net.parameters()), float(loss.detach())


@torch.no_grad()
def particles(path, mode, seed, s):
    net = model(mode)
    net.load_state_dict(torch.load(path/f'{mode}-{seed}.pt', map_location='cpu', weights_only=True))
    net.eval()
    x = tensor(features(s))
    gen = torch.Generator().manual_seed(seed+700)
    eps = torch.randn(len(x), S, 3, 3, 2, generator=gen)
    raw = torch.cat([net(x[j:j+64], eps[j:j+64]) for j in range(0,len(x),64)]).numpy().astype(float)
    if mode == 'adaptive':
        return decode(raw), raw
    raw = raw*fixed()['scale']+fixed()['mu']
    return raw, embed(raw)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=3)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    fixed()
    with ProcessPoolExecutor(a.jobs) as pool:
        for record in pool.map(fit, product(METHODS, SEEDS, [a.cache])):
            print(*record, flush=True)
