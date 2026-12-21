"""One fixed-budget development comparison, no search or validation stopping."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from dynamics import ARMS, SEEDS, TRAIN, Panel, Q, embed, features, fixed
from torch import nn
from torch.nn import functional as F

# isort: split
# dynamics sets up the earlier studies on the module path.
from evidence_net import network, objective, tensor
from learn import BATCH, DRAWS, STEPS, Pool, ThreePaths

METHODS = ("reliability", "command_gate", "no_query", "disagreement", "pooled_raw", "cnp")
ACTION = tensor((Q - Q.mean()) / Q.std())


class Memory(nn.Module):
    """Scores use only local records. The path encoder is identical in all three fits."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer("query", ACTION)
        self.edge = network(34, 16, 48)
        self.route = network(3 * 16, 24, 48)
        self.judge = network(34, 16, 32)
        self.logvar = network(17, 1, 16)
        self.read = network(26, 10, 64)

    def scores(self, x):
        if self.mode == "command_gate":
            x = torch.cat((torch.zeros_like(x[..., :32]), x[..., 32:]), -1)
        v = self.judge(x).unsqueeze(-2).expand(-1, -1, -1, 8, -1)
        query = self.query if self.mode != "no_query" else torch.zeros_like(self.query)
        q = query[:, None].expand(*v.shape[:-1], 1)
        log_var = self.logvar(torch.cat((v, q), -1)).squeeze(-1).clamp(-8, 8)
        return -torch.logsumexp(log_var, dim=2)  # log inverse variance per path and action

    def forward(self, x, eps, exchange=None):
        lp = self.scores(x if exchange is None else exchange)
        codes = self.route(self.edge(x).flatten(2))
        value = lp.softmax(1).transpose(1, 2) @ codes
        total = torch.logsumexp(lp, 1)
        query = self.query.expand(len(x), -1)
        h = self.read(torch.cat((value, total[..., None], query[..., None]), -1))
        m = h[..., :2]
        a = h[..., 2:].reshape(len(x), 8, 2, 4)
        # One four-dimensional draw for a complete future, shared across actions.
        return m[:, None] + 0.25 * torch.einsum("naik,nsk->nsai", a, eps.flatten(2)[..., :4])


class CNP(nn.Module):
    """Path-context adaptation of a conditional neural process. Factorized outputs."""

    def __init__(self):
        super().__init__()
        self.register_buffer("query", ACTION)
        self.enc = network(102, 48, 64)
        self.dec = network(49, 4, 64)

    def params(self, x):
        context = self.enc(x.flatten(2)).mean(1)
        pairs = torch.cat(
            (context[:, None].expand(-1, 8, -1), self.query[:, None].expand(len(x), -1, -1)), -1
        )
        mu, s = self.dec(pairs).chunk(2, -1)
        return mu, 0.01 + F.softplus(s)

    def forward(self, x, eps):
        mu, sigma = self.params(x)
        e = eps.flatten(2)[..., :16].reshape(len(x), eps.size(1), 8, 2)
        return mu[:, None] + sigma[:, None] * e


def model(name):
    if name == "cnp":
        return CNP()
    if name == "pooled_raw":
        return Pool()
    if name == "disagreement":
        return ThreePaths("adaptive")
    if name in METHODS[:3]:
        return Memory(name)
    raise ValueError(name)


def fit(job):
    name, seed, cache = job
    torch.set_num_threads(1)
    torch.manual_seed(seed + 500)
    gen = torch.Generator().manual_seed(seed + 600)
    net = model(name)
    f = Panel(TRAIN, seed)
    layout = np.random.default_rng([seed, 5]).integers(len(ARMS), size=TRAIN)
    x = tensor(features(f.history(layout)))
    y = f.targets()
    target = tensor((y - fixed()["mu"]) / fixed()["scale"] if name == "pooled_raw" else embed(y))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0001)
    for step in range(STEPS):
        if step in (1000, 1330):
            opt.param_groups[0]["lr"] *= 0.3
        idx = torch.randint(TRAIN, (BATCH,), generator=gen)
        noise = torch.randn(BATCH, DRAWS, 3, 3, 2, generator=gen)
        truth = target[idx]
        if name == "cnp":
            loc, sd = net.params(x[idx])
            loss = (0.5 * ((loc - truth) / sd).square() + sd.log()).mean()
        else:
            pred = net(x[idx], noise)
            loss = objective(pred, truth) + 0.5 * objective(
                pred[:, :, 1:] - pred[:, :, :1], truth[:, 1:] - truth[:, :1]
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    assert torch.isfinite(loss)
    torch.save(net.state_dict(), cache / f"{name}-{seed}.pt")
    return name, seed, sum(p.numel() for p in net.parameters()), float(loss.detach())


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    fixed()
    with ProcessPoolExecutor(a.jobs) as pool:
        for record in pool.map(fit, product(METHODS, SEEDS, [a.cache])):
            print(*record, flush=True)
