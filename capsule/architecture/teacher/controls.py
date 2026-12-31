"""Smaller finite readers with the same local evidence, commands and bits."""
from itertools import combinations

import numpy as np

from fixture import QUERY


def ward(x, k):
    """Greedy minimum increase of total squared error, deterministic ties."""
    groups = [[i] for i in range(len(x))]
    while len(groups) > k:
        mu = [x[g].mean(0) for g in groups]
        def cost(ij):
            i, j = ij
            return np.sum((mu[i]-mu[j])**2)/(1/len(groups[i])+1/len(groups[j]))
        i, j = min(combinations(range(len(groups)), 2), key=cost)
        groups[i] += groups.pop(j)
    return np.array([x[g].mean(0) for g in groups])


def pack_indices(index, bits):
    if (index < 0).any() or (index >= 2**bits).any():
        raise ValueError("packet overflow")
    return ((index[:, None] >> (8*np.arange((bits+7)//8))) & 255).astype(np.uint8)


def open_indices(packet):
    return (packet.astype(np.int64) << (8*np.arange(packet.shape[1]))).sum(1)


class Codebook:
    def __init__(self, h, method, bits):
        x = h[:, 0, :4]
        self.method = method
        self.bits = bits
        if method == "squared":
            self.table = ward(x, 2**bits)
        elif method == "group":
            self.table = np.concatenate([
                np.column_stack((np.full(min(2**(bits-1), int(sum(x[:, 0] == c))), c),
                                 ward(x[x[:, 0] == c, 1:], 2**(bits-1))))
                for c in (-1., 1.)])
        elif method == "sign":
            self.table = np.empty((0, 4))
        else:
            raise ValueError(method)

    def seal(self, h):
        x = h[:, 0, :4]
        if self.method == "sign":
            raw = np.column_stack((x > 0, abs(x[:, 1]) > .5))[:, :self.bits]
            code = raw @ (1 << np.arange(raw.shape[1]))
        elif self.method == "squared":
            code = np.sum((x[:, None]-self.table)**2, axis=-1).argmin(1)
        else:
            groups = self.table[:, 0] > 0
            idx = np.empty(len(x), dtype=int)
            flag = (x[:, 0] > 0).astype(int)
            for c in (0, 1):
                ids = flag == c
                delta = x[ids, None, 1:]-self.table[groups == c, 1:]
                idx[ids] = np.sum(delta**2, axis=-1).argmin(1)
            code = (idx << 1)+flag
        return pack_indices(code, self.bits)

    def decode(self, packet):
        idx = open_indices(packet)
        if self.method == "sign":
            x = ((idx[:, None] >> np.arange(4)) & 1).astype(float)-.5
            x[:, 0] *= 2
            if self.bits < 4:
                x[:, 3] = 0.
            if self.bits >= 5:
                x[:, 1] *= .5+((idx >> 4) & 1)
            return x
        if self.method == "group":
            idx = (idx >> 1)+(idx & 1)*int(sum(self.table[:, 0] < 0))
        return self.table[idx]


def outer(x, u):
    a, b = [np.column_stack((np.ones(len(z)), z)) for z in (x, u)]
    return (a[:, :, None]*b[:, None, :]).reshape(len(x), 25)


def predict(panel, method, bits):
    if method == "zero":
        zero = np.zeros((2, len(panel.query), panel.y.shape[-1]))
        return dict(body=np.zeros((12, 1), np.uint8), support=np.zeros((12, 1), np.uint8),
                    forecast=zero, refit=zero), 0
    readers = [Codebook(h, method, bits) for h in (panel.bodies, panel.supports)]
    b, s = [r.seal(h) for r, h in zip(readers, (panel.bodies, panel.supports))]
    x, u = [r.decode(packet) for r, packet in zip(readers, (b, s))]
    i, j = panel.observed.T
    z = outer(x[i], u[j])
    weights = np.linalg.solve(z.T @ z+.01*np.eye(25), z.T) @ panel.y
    i, j = panel.query.T
    knots = outer(x[i], u[j]) @ weights
    mix = np.column_stack((np.maximum(-QUERY, 0), 1-abs(QUERY), np.maximum(QUERY, 0)))
    pred = np.einsum("qk,knd->qnd", mix, knots)
    cost = sum(r.table.nbytes for r in readers)+weights.nbytes
    return dict(body=b, support=s, forecast=pred, refit=pred), cost
