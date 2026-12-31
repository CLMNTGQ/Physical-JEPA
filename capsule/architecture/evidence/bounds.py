"""Two distinct interval queries for sealed packets.

MeanOpening describes conditional means in the specified finite response model.
CompletionOpening describes one frozen predictor under all compatible signs.
For both, the optional fourth object is a second, distinct body. Different
arguments denote distinct objects even if their byte strings collide.
"""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
from typing import NamedTuple

import torch
from torch import nn

from design import BLIND, TERMS

sys.path.append(str(Path(__file__).resolve().parents[1]/"reuse"))
from opening import groups, layout, unpack


class Decision(NamedTuple):
    lower: torch.Tensor
    upper: torch.Tensor
    sign: torch.Tensor


def decision(low, high, margin):
    if (margin < 0 or not torch.isfinite(low).all() or not torch.isfinite(high).all()
            or (low > high).any()):
        raise ValueError("invalid range or margin")
    return Decision(low, high, (low > margin).to(torch.int8)-(high < -margin).to(torch.int8))


def inputs(body, first, second, q, other):
    if not (body.shape == first.shape == second.shape and
            (other is None or other.shape == body.shape) and q.shape == (len(body), 1)
            and torch.isfinite(q).all()):
        raise ValueError("aligned packets and one finite command per row required")


class MeanOpening(nn.Module):
    """Expected signed change with a common conditional law, only for the stated model."""
    def __init__(self, full, region, passed_checks, margin=1e-9):
        super().__init__()
        if not passed_checks:
            raise ValueError("model rejected by calibration checks")
        if full.shape != (3, 386):
            raise ValueError("three knot rows and all products required")
        self.margin = margin
        self.register_buffer("coef", torch.tensor(full, dtype=torch.float64))
        self.register_buffer("center", torch.tensor(region.center, dtype=torch.float64))
        self.register_buffer("kernel", torch.tensor(region.null, dtype=torch.float64))
        self.register_buffer("radius", torch.tensor(region.radius, dtype=torch.float64))
        self.register_buffer("terms", torch.tensor([s+(10,)*(4-len(s)) for s in TERMS]))
        self.register_buffer("blind", torch.tensor(BLIND))

    def cell(self, x, y):
        signs = torch.cat((x, y, torch.ones_like(x[:, :1])), 1)
        features = signs[:, self.terms].prod(-1)
        scale = (x.prod(1)*y.prod(1)-1).unsqueeze(1)
        return torch.cat((features, scale*features[:, self.blind]), dim=1)

    @torch.no_grad()
    def forward(self, body, first, second, command, other=None):
        inputs(body, first, second, command, other)
        q = command.to(self.coef)
        if (q.abs() > 1).any():
            raise ValueError("the normalized command is outside the response family")
        b, s, t = (unpack(p, 5).to(self.coef) for p in (body, first, second))
        z = self.cell(b, s)-self.cell(b, t)
        if other is not None:
            v = unpack(other, 5).to(self.coef)
            z -= self.cell(v, s)-self.cell(v, t)
        weights = torch.cat((q*(q-1)/2, 1-q*q, q*(q+1)/2), dim=1)
        offset = torch.sum((weights @ self.coef)*z[:, :386], dim=-1)
        d = (1+.5*q)*z[:, 386:]
        mid = offset+d @ self.center
        half = self.radius*torch.linalg.vector_norm(d @ self.kernel, dim=1)
        return decision(mid-half, mid+half, self.margin)


def completions(packet, size, rule):
    """Inverse of opening.write for disjoint switches and fixed deletions."""
    rules = groups(rule)
    gates, free = layout(size, rules)
    signs = unpack(packet, size-len(rules))
    h = signs.new_tensor(list(product((-1, 1), repeat=len(rules))))
    n, m = len(packet), len(h)
    out = signs.new_empty((n, m, size))
    out[:, :, free] = signs[:, None, len(gates):len(gates)+len(free)]
    j = 0
    for bit, (selector, a, b) in enumerate(rules):
        if selector < 0:
            out[:, :, a] = h[:, bit]
            continue
        t = signs[:, j, None]
        z = signs[:, len(gates)+len(free)+j, None]
        out[:, :, selector] = t
        out[:, :, a] = torch.where(t > 0, z, h[:, bit])
        out[:, :, b] = torch.where(t < 0, z, h[:, bit])
        j += 1
    return out


class CompletionOpening(nn.Module):
    """Sharp range of a frozen linear projection of a bilinear latent response.

    One command kernel per batch. For each possible body difference, optimize
    the two support contributions separately. The two supports are distinct.
    """
    def __init__(self, source, body_rule, support_rule, readout, margin=1e-9):
        super().__init__()
        self.source = deepcopy(source).eval().double().requires_grad_(False)
        self.body_rule, self.support_rule = groups(body_rule), groups(support_rule)
        if len(self.body_rule) != len(self.support_rule):
            raise ValueError("use equal packet widths")
        for rule in (self.body_rule, self.support_rule):
            layout(source.bits, rule)
        v = torch.as_tensor(readout).detach().clone().to(next(self.source.kernel.parameters()))
        if v.shape != (source.latent,) or not torch.isfinite(v).all():
            raise ValueError("specify one finite scalar projection of the latent")
        self.register_buffer("readout", v)
        self.margin = margin

    def features(self, message, role):
        rule = self.body_rule if role == "body" else self.support_rule
        raw = completions(message, self.source.bits, rule).to(self.readout)
        u = self.source.expand(role, raw.flatten(0, 1))
        return u.reshape(len(message), raw.size(1), -1)

    @torch.no_grad()
    def forward(self, body, first, second, command, other=None):
        inputs(body, first, second, command, other)
        n = self.source.features+1
        kernel = self.source.kernel(command.to(self.readout)).view(len(body), n, n, -1) @ self.readout
        x = self.features(body, "body")
        if other is not None:
            v = self.features(other, "body")
            x = (x[:, :, None]-v[:, None, :]).flatten(1, 2)
        d = torch.bmm(x, kernel)
        a = torch.bmm(d, self.features(first, "support").transpose(1, 2))
        b = torch.bmm(d, self.features(second, "support").transpose(1, 2))
        hi = (a.amax(2)-b.amin(2)).amax(1)
        lo = (a.amin(2)-b.amax(2)).amin(1)
        return decision(lo, hi, self.margin)
