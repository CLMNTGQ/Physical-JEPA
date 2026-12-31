"""Retrospective capacity audit on two disjoint possible deployment blocks.

The designs, the deployment domains S and T and the three command knots
are public. A packet never receives the chosen domain, other object, or query.
Only the constructed tables satisfy the transfer assumption by design.
"""
from itertools import permutations
import json

import numpy as np
import torch
from torch import nn

from bridge import DOUBLE, S, T
from cross_seal import CROSS_SEEDS, forecast, fresh
from geometry import KNOTS
from latent import unpack

PERM = np.asarray(list(permutations(range(4))))
ALIGN = (4*PERM[:, None, :, None]+PERM[None, :, None, :]).reshape(-1, 16)
RECT = np.r_[S, T]


def gap(z):
    """Minimum penalty forced by a collision within this domain."""
    d = np.linalg.norm(DOUBLE @ z, axis=-1).reshape(3, 6, 6)
    return float(min(d.max((0, 1)).min(), d.max((0, 2)).min()))


def alignment(a, b):
    """Exact minimax value over codes injective inside each domain."""
    if (a.ndim != 3 or b.shape != a.shape or a.shape[:2] != (3, 16)
            or not a.shape[-1] or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("two finite 3 x 16 x D arrays")
    diff = a[None]-b[:, ALIGN].swapaxes(0, 1)
    cost = np.linalg.norm(DOUBLE @ diff, axis=-1).max((1, 2))/2
    i = int(cost.argmin())
    return i, float(cost[i]), min(gap(a), gap(b))


def midpoint(a, b, rows, cols):
    """Glue two vector tables along a specified partial match.

    Each array has shape (..., n, n, D). The first k rows and l columns
    of a are paired to rows and cols of b, respectively. Reorder a before
    calling to realize any partial matching. Unshared vertices copy the
    first shared one in the residual, preserving the interaction norm.
    """
    if (a.ndim < 3 or b.shape != a.shape or a.shape[-2] != a.shape[-3]
            or not a.shape[-1] or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("aligned square tables")
    n = a.shape[-2]

    def project(p):
        p = np.asarray(p)
        if p.ndim != 1 or (p.size and (p.dtype.kind not in "iu" or p.min() < 0
                                      or p.max() >= n or np.unique(p).size != p.size)):
            raise ValueError("invalid partial permutation")
        x = np.zeros(n, dtype=int)
        x[p.astype(int)] = np.arange(len(p))
        return x

    r, s = project(rows), project(cols)
    if not len(rows) or not len(cols):
        return a.copy(), b.copy()
    delta = (b[..., rows, :, :][..., cols, :]-a[..., :len(rows), :len(cols), :])/2
    i, j = project(np.arange(len(rows))), project(np.arange(len(cols)))
    return a+delta[..., i, :, :][..., j, :], b-delta[..., r, :, :][..., s, :]


class ContextOpening(nn.Module):
    """Two active bits per side plus an optional third on one named role.

    Fit from a recovered table. Queries are promised to belong to S or T.
    There is no assertion about within-diagonal or cross-domain contrasts.
    """
    def __init__(self, fitted, mode="shared"):
        super().__init__()
        f = np.asarray(fitted, float)
        if (f.ndim != 4 or f.shape[:3] != (3, 8, 8) or f.shape[-1] == 0
                or not np.isfinite(f).all() or mode not in ("T_only", "shared", "body", "support")):
            raise ValueError("invalid table or mode")
        f = f.reshape(3, 64, -1)
        a, b = f[:, S], f[:, T]
        ids = np.stack((S, T)).reshape(2, 4, 4)
        rb, rs = ids[:, :, 0]//8, ids[:, 0, :] % 8
        codes = np.zeros((2, 8), dtype=np.uint8)
        codes[0, rb] = codes[1, rs] = np.arange(4)
        if mode == "shared":
            k, _, _ = alignment(a, b)
            i, j = divmod(k, len(PERM))
            codes[0, rb[1, PERM[i]]] = np.arange(4)
            codes[1, rs[1, PERM[j]]] = np.arange(4)
            table = (a+b[:, ALIGN[k]])/2
        elif mode == "T_only":
            table = b
        else:
            role = int(mode == "support")
            codes[role, (rb, rs)[role][1]] += 4
            table = np.concatenate((a, b), axis=1)
        self.bits = (2+int(mode == "body"), 2+int(mode == "support"))
        self.register_buffer("codes", torch.tensor(codes))
        self.register_buffer("table", torch.tensor(table, dtype=torch.double))

    def seal(self, role, signs):
        if (role not in ("body", "support") or signs.ndim != 2 or signs.shape[1] != 3
                or not torch.all(signs.abs() == 1)):
            raise ValueError("one role's three signs required")
        d = (signs > 0).long()
        node = 4*d[:, 0]+2*d[:, 1]+d[:, 2]
        return self.codes[int(role == "support"), node, None]

    def forward(self, body, support, command):
        if (body.shape != support.shape or command.shape != (len(body), 1)
                or not torch.isfinite(command).all() or (command.abs() > 1).any()):
            raise ValueError("paired packets and normalized commands required")
        unpack(body, self.bits[0])
        unpack(support, self.bits[1])
        i, j = body[:, 0].long(), support[:, 0].long()
        cells = 4*(i % 4)+j % 4+16*(i//4+j//4)
        q = command.to(self.table)
        w = torch.cat(((-q).relu(), 1-q.abs(), q.relu()), 1)
        return torch.einsum("nk,knd->nd", w, self.table[:, cells])


def audit(seed):
    from geometry import X
    w = fresh(seed)
    f = forecast(w, "chosen").fitted
    _, optimum, sigma = alignment(f.reshape(3, 64, -1)[:, S], f.reshape(3, 64, -1)[:, T])
    readers = {m: ContextOpening(f, m) for m in ("T_only", "shared", "body", "support")}
    actual = w.read(RECT, KNOTS).reshape(3, 2, 16, -1)
    errors = {}
    ix = torch.as_tensor(RECT)
    x = torch.as_tensor(X)
    for m, reader in readers.items():
        b, s = reader.seal("body", x), reader.seal("support", x)
        pred = np.stack([reader(b[ix//8], s[ix % 8], torch.full((32, 1), q)).numpy()
                         for q in KNOTS]).reshape(actual.shape)
        errors[m] = np.linalg.norm(DOUBLE @ (pred-actual), axis=-1).max((0, 2)).tolist()
    if (sigma <= optimum or errors["T_only"][1] > 1e-10
            or max(errors["body"]+errors["support"]) > 1e-10
            or max(abs(v-optimum) for v in errors["shared"]) > 1e-10):
        raise ArithmeticError("capacity check failed")
    return dict(seed=seed, collision_floor=sigma, optimum=optimum, errors_S_T=errors)


def run():
    rows = [audit(k) for k in CROSS_SEEDS]
    return dict(note="Retrospective capacity on S and T. S includes fitting pairs.",
                alignments=len(ALIGN), worlds=len(rows),
                mean_optimum=float(np.mean([r["optimum"] for r in rows])),
                min_collision_floor=min(r["collision_floor"] for r in rows),
                max_errors_S_T={m: np.max([r["errors_S_T"][m] for r in rows], axis=0).tolist()
                                for m in rows[0]["errors_S_T"]}, records=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
