"""Independent three-bit messages and a calibration-only JEPA for selection."""
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from boundary import demix, uncertainty
from worlds import KNOTS, PAIR

sys.path.append(str(Path(__file__).resolve().parents[1]))
from model import spread

TOL = 1e-9
CHOICES = np.array(list(product(range(4), repeat=2)))
KEEP = np.array([[j for j in range(4) if j != i] for i in range(4)])
DIFF = np.stack([np.eye(8)[i]-np.eye(8)[j] for i, j in combinations(range(8), 2)])
FITS = ("ema", "edge", "fixed", "direct", "signed")
PRIMARY = "ema_guard"
ARMS = tuple(m+tag for m in FITS for tag in ("_guard", ""))+(
    "witness", "ridge", "mean_ridge", "both", "ridge_guard")


def bits(x):
    if x.shape[-1] != 4 or not np.isfinite(x).all():
        raise ValueError("four finite local channels required")
    return (x >= .5).astype(np.uint8)


def seal(x, omit):
    """One local row or any batch, no dependence on the other role."""
    if not 0 <= omit < 4:
        raise ValueError("invalid omission")
    return bits(x)[..., KEEP[omit]] @ np.array([1, 2, 4], dtype=np.uint8)


def expand(code, omit, fill):
    if (code.dtype != np.uint8 or not 0 <= omit < 4 or np.any(code > 7)):
        raise ValueError("invalid three-bit packet")
    x = np.empty((*code.shape, 4))
    x[..., KEEP[omit]] = (code[..., None] >> np.arange(3)) & 1
    x[..., omit] = fill
    return x


def products(x, u, edges):
    i, j = edges.T
    left, right = [np.column_stack((np.ones(len(z)), z)) for z in (x[i], u[j])]
    return (left[:, :, None]*right[:, None, :]).reshape(-1, 25)


def ridge(x, y):
    p = products(*x, PAIR)
    return np.linalg.solve(p.T @ p+.01*np.eye(25), p.T) @ y


def read(packets, choice, means, kernel, edges, commands):
    if np.any(np.abs(commands) > 1):
        raise ValueError("outside interpolation range")
    x, u = [expand(c, j, m[j]) for c, j, m in zip(packets, choice, means)]
    w = np.column_stack((np.maximum(-commands, 0), 1-abs(commands), np.maximum(commands, 0)))
    return np.einsum("qk,knd->qnd", w, products(x, u, edges) @ kernel)


def mixed_cost(kernel):
    """Euclidean norm of coefficients with at least one omitted coordinate."""
    square = (kernel.reshape(3, 5, 5, 8)[:, 1:, 1:, :]**2).sum((0, 3))
    return np.array([np.sqrt(square[a].sum()+square[:, b].sum()-square[a, b])
                     for a, b in CHOICES])


def double_change(z):
    grid = z.reshape(len(z), 8, 8, -1)
    return np.einsum("ri,sj,qijd->qrsd", DIFF, DIFF, grid, optimize=True)


def witnesses(x, y):
    """Worst observed interaction forced to zero for each strategy."""
    norms = np.linalg.norm(double_change(y), axis=-1).max(0)
    largest = []
    for side, inputs in enumerate(x):
        v = norms.max(1-side)
        largest.append([v[DIFF @ seal(inputs, omit) == 0].max(initial=0.)
                        for omit in range(4)])
    return np.maximum.outer(*largest).ravel()


def admissible(cost, delta):
    if delta is None:
        return np.ones(len(cost), dtype=bool)
    lower = np.maximum(0., cost-4*delta)
    return lower <= lower.min()+TOL


def choose(cost, allowed=None):
    if allowed is None:
        allowed = np.ones(len(cost), dtype=bool)
    if not np.any(allowed) or not np.isfinite(cost).all():
        raise ValueError("an admissible finite cost is required")
    return int(np.flatnonzero(allowed & (cost <= cost[allowed].min()+TOL))[0])


def contexts(x):
    """All sixteen discrete choices in parallel. Missing signs are zero."""
    local = np.stack([[2*expand(seal(z, j), j, .5)-1 for j in range(4)] for z in x])
    a, b = CHOICES.T
    i, j = PAIR.T
    return torch.as_tensor(np.concatenate([local[0, a][:, i], local[1, b][:, j]], axis=2))


def unit(t):
    centered = t-t.mean(dim=(0, 1), keepdim=True)
    s = centered.square().mean().sqrt()
    if not torch.isfinite(s) or s < 1e-12:
        raise ValueError("degenerate response")
    return centered/s, s


class Selector(nn.Module):
    """Both roles have already packed their messages before the context net."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 8))
        self.teacher = deepcopy(self.encoder).requires_grad_(False)
        self.predictor = nn.Sequential(nn.Linear(9, 32), nn.GELU(), nn.Linear(32, 8))

    def forward(self, evidence, q):
        x = self.encoder(evidence)
        a = x[:, None].expand(-1, len(q), -1, -1)
        b = q[None, :, None, None].expand(len(x), -1, x.shape[1], 1)
        return self.predictor(torch.cat((a, b), dim=-1)), x

    @torch.no_grad()
    def update(self):
        for target, online in zip(self.teacher.parameters(), self.encoder.parameters()):
            target.lerp_(online, .02)


def energy(pred, target, kind):
    r = (pred-target).reshape(len(CHOICES), 3, 8, 8, 8)
    row = r-r.mean(3, keepdim=True)
    mixed = row-row.mean(2, keepdim=True)
    def norm(a):
        return a.square().mean((1, 2, 3, 4))
    if kind == "edge":
        return norm(r)
    if kind == "signed":
        return norm(row)
    return norm(r)+norm(mixed)


def train(x, y, seed, kind):
    if kind not in FITS:
        raise ValueError(kind)
    torch.manual_seed(500000+seed)
    net = Selector().double()
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=.003)
    h, q = contexts(x), torch.as_tensor(KNOTS)
    source = unit(torch.as_tensor(y))[0]
    direct = kind in ("direct", "signed")

    @torch.no_grad()
    def target():
        return unit(source if direct else net.teacher(source))

    for _ in range(96):
        z, _ = target()
        pred, state = net(h, q)
        loss = energy(pred, z, kind).mean()+.05*spread(state.flatten(0, 1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if kind in ("ema", "edge"):
            net.update()
    with torch.no_grad():
        z, scale = target()
        pred, _ = net(h, q)
        singular = torch.linalg.svdvals(z.flatten(0, 1))
        power = singular.square()
        rank = power.sum().square()/power.square().sum()
        return energy(pred, z, kind).numpy(), np.array([rank.item(), scale.item()])


def fit(panel, seed):
    x = bits(panel.history)
    avg = panel.views.mean(0)
    if panel.setting == 1:
        y, delta = avg, None
    else:
        y = demix(panel.views, panel.setting)
        delta = uncertainty(panel.setting, panel.bound)
    kernel = ridge(x, y)
    cost = witnesses(x, y)
    ok = admissible(cost, delta)
    prior = x.mean(axis=1)
    energies, diagnostics, picks = [], [], {}
    for kind in FITS:
        e, r = train(x, y, seed, kind)
        picks[kind], picks[kind+"_guard"] = choose(e), choose(e, ok)
        energies.append(e)
        diagnostics.append(r)
    mixed = mixed_cost(kernel)
    # The two more frequent channels per role are the only ambiguous ones
    # in this fixture. This is a privileged structural assumption of the rule.
    low = np.array([prior[0, a] < .6 and prior[1, b] < .6 for a, b in CHOICES])
    picks.update(witness=choose(cost), ridge=choose(mixed),
                 mean_ridge=choose(mixed_cost(ridge(x, avg))),
                 both=choose(mixed, low), ridge_guard=choose(mixed, ok))
    return dict(kernel=kernel, means=prior, witness=cost, eligible=ok,
                energy=np.stack(energies), diagnostics=np.stack(diagnostics),
                choice=np.array([picks[m] for m in ARMS]))
