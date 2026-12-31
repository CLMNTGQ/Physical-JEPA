"""Finite dynamic range of each component and exact search over paired codes."""
from dataclasses import dataclass

import numpy as np

from geometry import DIFF, END, X, contrasts


def partitions(rows):
    if not rows:
        yield ()
    else:
        for i in range(1, len(rows)):
            for rest in partitions(rows[1:i]+rows[i+1:]):
                yield ((rows[0], rows[i]),)+rest


PAIRS = np.array(list(partitions(list(range(8)))))
CODES = np.argsort(PAIRS.reshape(-1, 8), axis=1)//2
MEANS = (CODES[:, None, :] == CODES[:, :, None]).astype(float)/2
DELTA = DIFF @ MEANS
EDGE, MAP = np.unique(DELTA.reshape(-1, 8), axis=0, return_inverse=True)
MAP = MAP.reshape(len(CODES), len(END))
IDX = {tuple(p): i for i, p in enumerate(CODES)}


def deletion(k):
    _, code = np.unique(np.delete(X, k, axis=1), axis=0, return_inverse=True)
    return IDX[tuple(code.reshape(-1))]


FIXED = {f"drop{i+1}{j+1}": (deletion(i), deletion(j))
         for i in range(3) for j in range(3)}


def message(policy, role, own_signs):
    """Two active bits in one byte. No access to partner, command or head."""
    x = np.asarray(own_signs)
    if role not in ("body", "support") or x.shape != (3,) or not np.isin(x, (-1, 1)).all():
        raise ValueError("expected one local three-sign input")
    p = policy[0 if role == "body" else 1]
    return bytes([int(CODES[p, int((x > 0) @ np.array([4, 2, 1]))])])


def block(f, policy):
    a, b = PAIRS[list(policy)]
    return f[:, a][:, :, :, b].mean((2, 4))


def expand(z, policy):
    i, j = CODES[list(policy)]
    return z[:, i][:, :, j]


def independent(f, square=False):
    if square:
        result = []
        for x in (f, f.swapaxes(1, 2)):
            x = x-x.mean(2, keepdims=True)
            d = x[:, END[:, 0]]-x[:, END[:, 1]]
            result.append(np.sum(d*d, axis=(0, 2, 3)))
    else:
        d = np.linalg.norm(contrasts(f), axis=-1)
        result = (d.max((0, 2)), d.max((0, 1)))
    out = []
    for costs in result:
        full = np.zeros((8, 8))
        full[END[:, 0], END[:, 1]] = costs
        joint = full[PAIRS[:, :, 0], PAIRS[:, :, 1]]
        out.append(int(np.argmin(joint.sum(1) if square else joint.max(1))))
    return tuple(out)


@dataclass
class Search:
    best: tuple
    value: float
    cuts: int
    checked: int


def error(f, policy, widths=0.):
    return np.linalg.norm(contrasts(f-expand(block(f, policy), policy)), axis=-1)+widths


def optimum(f, widths=None):
    """Exact finite minimax by constraint generation.

    Every visited query gives a lower bound for all 11,025 candidates. Stop
    only when the chosen candidate's full cost meets the global lower bound.
    """
    if widths is None:
        widths = np.zeros((3, 28, 28))
    if (f.ndim != 4 or f.shape[:3] != (3, 8, 8) or widths.shape != (3, 28, 28)
            or not np.isfinite(f).all() or not np.isfinite(widths).all() or (widths < 0).any()):
        raise ValueError("need finite knot tables and nonnegative widths")
    gt = contrasts(f)
    lower = np.full((len(PAIRS), len(PAIRS)), -np.inf)
    seen = set()
    count = 0
    while True:
        p = tuple(map(int, np.unravel_index(lower.argmin(), lower.shape)))
        d = error(f, p, widths)
        count += 1
        value = float(d.max())
        if value <= lower[p]+1e-11:
            return Search(p, value, len(seen), count)
        k = tuple(np.unravel_index(d.argmax(), d.shape))
        if k in seen:
            raise ArithmeticError("query cut and direct evaluation disagree")
        seen.add(k)
        q, i, j = k
        # The difference of two group means is a sparse row vector. Many
        # pairings give exactly the same vector on a particular query.
        u, rev = np.unique(MAP[:, i], return_inverse=True)
        v, col = np.unique(MAP[:, j], return_inverse=True)
        z = np.einsum("ai,ijd,bj->abd", EDGE[u], f[q], EDGE[v], optimize=True)
        cost = np.linalg.norm(z-gt[k], axis=-1)+widths[k]
        np.maximum(lower, cost[rev[:, None], col[None, :]], out=lower)


def fit(f, direction, widths=None):
    """Only center values, a specialist direction and optional widths."""
    nominal = optimum(f)
    specialized = optimum((f @ direction)[..., None], widths)
    policies = dict(FIXED, independent=independent(f), squared=independent(f, True),
                    joint=nominal.best, specialist=specialized.best)
    searches = dict(joint=vars(nominal), specialist=vars(specialized))
    if widths is not None:
        robust = optimum(f, widths)
        policies["robust"] = robust.best
        searches["robust"] = vars(robust)
    costs = {k: float(error(f, p, 0 if widths is None else widths).max()) for k, p in FIXED.items()}
    policies["fixed"] = FIXED[min(costs, key=costs.get)]
    return policies, searches
