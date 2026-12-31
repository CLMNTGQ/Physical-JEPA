"""Compile a quadratic two-role opening after conditional deletion of one sign.

The conditional mean assumes independent hidden signs given the packets,
with optional local conditional means. No training, access
to a missing sign, or network call per completion is needed at deployment.
"""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from basis import affine_basis, compile_basis, layout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import pack, unpack


def terms(width):
    return [(i,) for i in range(width)] + list(combinations(range(width), 2))


def groups(rule):
    if len(rule) == 3 and isinstance(rule[0], (int, np.integer)):
        return [tuple(rule)]
    return [tuple(group) for group in rule]


def dictionary(d, rule):
    return compile_basis(d, groups(rule))[0]


def change_of_basis(d, rule, original=None):
    return compile_basis(d, groups(rule), original=original)[1]


def moments(coefficients, d):
    """Exact influence and conditional energy for a degree-two response profile.

    Rows follow terms(d), with no intercept. Flatten all remaining coordinates
    in an orthonormal basis. Squared Euclidean norms add across these coordinates.
    """
    coef = np.asarray(coefficients, float).reshape(len(terms(d)), -1)
    u = coef[:d]
    v = np.zeros((d, d, u.shape[1]))
    for (a, t), row in zip(combinations(range(d), 2), coef[d:], strict=True):
        v[a, t] = v[t, a] = row
    e = (u*u).sum(1) + (v*v).sum((1, 2))
    g = 2*np.einsum("ic,ijc->ij", u, v)
    return e, g


def write(x, rule):
    """Pack a batch of signed coordinates. The other role is absent."""
    gates, free = layout(x.shape[1], groups(rule))
    if not torch.all(x.abs() == 1):
        raise ValueError("need signed coordinates")
    cols = ([x[:, t] for t, _, _ in gates] + [x[:, j] for j in free] +
            [torch.where(x[:, t] > 0, x[:, a], x[:, b]) for t, a, b in gates])
    return pack(torch.stack(cols, 1))


class PacketMap(nn.Module):
    """Frozen projected features, including any products across disjoint gates."""
    def __init__(self, source, role, rule, means=None):
        super().__init__()
        d = source.bits
        module = source.maps[role]
        old = [(i,) for i in range(d)] + [tuple(v) for v in source.pairs.tolist()]
        if isinstance(module, nn.Linear) and module.bias is None:
            weight = module.weight.detach()
        elif isinstance(module, nn.Identity):
            like = next(source.kernel.parameters())
            weight = torch.eye(len(old), dtype=like.dtype, device=like.device)
        else:
            raise ValueError("only a linear map without bias or the identity is supported")
        keys, transform, shift = affine_basis(d, groups(rule), original=old, means=means)
        self.register_buffer("bias", weight @ weight.new_tensor(shift))
        self.register_buffer("weight", weight @ weight.new_tensor(transform))
        self.degrees = sorted({len(s) for s in keys if len(s) > 1})
        for degree in self.degrees:
            idx = torch.tensor([s for s in keys if len(s) == degree], dtype=torch.long)
            self.register_buffer(f"indices_{degree}", idx)

    def forward(self, signs):
        factors = [signs]
        for degree in self.degrees:
            idx = getattr(self, f"indices_{degree}")
            factors.append(signs[:, idx].prod(-1))
        mapped = nn.functional.linear(torch.cat(factors, dim=1), self.weight, self.bias)
        return torch.cat((torch.ones_like(signs[:, :1]), mapped), dim=1)


class CompiledOpening(nn.Module):
    """One command-conditioned kernel pass using only two canonical packets."""
    def __init__(self, source, body, support, *, body_means=None, support_means=None):
        super().__init__()
        if len(groups(body)) != len(groups(support)):
            raise ValueError("use the same bit budget on both sides")
        self.bits = source.bits-len(groups(body))
        self.features, self.latent = source.features, source.latent
        self.body = PacketMap(source, "body", body, body_means)
        self.support = PacketMap(source, "support", support, support_means)
        self.kernel = deepcopy(source.kernel).requires_grad_(False)
        self.to(device=next(source.kernel.parameters()).device)

    def forward(self, body_bytes, support_bytes, command):
        if not (body_bytes.shape == support_bytes.shape and command.shape == (len(body_bytes), 1)):
            raise ValueError("one packet pair and command per row")
        b = self.body(unpack(body_bytes, self.bits).to(self.body.weight))
        s = self.support(unpack(support_bytes, self.bits).to(self.support.weight))
        n = self.features+1
        k = self.kernel(command).view(len(b), n, n, self.latent)
        return torch.einsum("ni,nijd,nj->nd", b, k, s)
