"""Exact block transfer on the three-sign cube, no response calls in design."""
from itertools import combinations
import json

import numpy as np

from geometry import BASE, EXTRA, X

POS = np.flatnonzero(X.prod(1) > 0)
NEG = np.flatnonzero(X.prod(1) < 0)


def rectangle(a, b):
    return (8*a[:, None]+b).ravel()


E = rectangle(POS, 7-NEG)
G = rectangle(7-POS, NEG)
S = rectangle(POS, NEG)
T = rectangle(7-POS, 7-NEG)
OBS = np.r_[E, G]
FULL = np.c_[BASE, EXTRA]
H = np.eye(4)-.25
J = np.ones((4, 4))*.25
ENDS = np.array(list(combinations(range(4), 2)))
D = np.eye(4)[ENDS[:, 0]]-np.eye(4)[ENDS[:, 1]]
DOUBLE = np.kron(D, D)
SINGLE = np.kron(np.eye(4), D)
# Ten directions on S after the two diagonal blocks have been observed.
SPACE = np.column_stack((np.ones(16), np.kron(D[:3].T, D[:3].T)))
P = np.kron(H, H)
REFLECT = np.eye(16)-2*P
OFFSET = np.column_stack((np.kron(np.eye(4), J), np.kron(J, np.eye(4))))
TEST_CONTRAST = DOUBLE @ FULL[T]


def indices(anchor):
    a = np.asarray(anchor)
    if a.ndim != 1 or (a.size and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 15)):
        raise ValueError("use positions in the other off-diagonal block")
    if len(set(a)) != len(a):
        raise ValueError("repeated crossing")
    return a.astype(int)


def graph_ok(anchor):
    """Missing edges must form a forest with some unbalanced component."""
    present = set(indices(anchor))
    group = list(range(8))
    for k in range(16):
        if k not in present:
            a, b = group[k//4], group[4+k%4]
            if a == b:
                return False
            group = [a if x == b else x for x in group]
    return any(group[:4].count(i) != group[4:].count(i) for i in set(group))


def bridge(anchor):
    """16 by observed-pair transfer operator. Input order E, G, S[anchor]."""
    a = indices(anchor)
    if not graph_ok(a):
        raise ValueError("unidentifiable missing block")
    # S = offset + SPACE @ coefficients. Recover these from observed entries.
    coeff = SPACE @ np.linalg.pinv(SPACE[a], rcond=1e-10)
    operator = np.column_stack((REFLECT, REFLECT))-OFFSET+coeff @ OFFSET[a]
    return np.column_stack((operator, -coeff))


def solve(anchor):
    """Map all allowed observations to a full center, even on a deficient design."""
    take = np.r_[OBS, S[indices(anchor)]]
    x, y = BASE[take], EXTRA[take]
    low = np.linalg.pinv(x, rcond=1e-10)
    residual = np.eye(len(x))-x @ low
    high = np.linalg.pinv(residual @ y, rcond=1e-10) @ residual
    return BASE @ low+(EXTRA-BASE @ low @ y) @ high


def missing_rank(take):
    x = FULL[take]
    return int(np.linalg.matrix_rank(np.vstack([x, TEST_CONTRAST]))-np.linalg.matrix_rank(x))


def audit():
    best, worst = None, None
    hist = {}
    count = 0
    for a in combinations(range(16), 10):
        count += 1
        good = graph_ok(a)
        # Compare with an independent SVD of the full observed design.
        numerical = np.linalg.matrix_rank(FULL[np.r_[OBS, S[list(a)]]]) == 42
        if good != numerical:
            raise ArithmeticError("graph and numerical rank disagree")
        if not good:
            continue
        op = bridge(a)
        gain = round(float(np.linalg.norm(DOUBLE @ op, axis=1).max()), 10)
        hist[str(gain)] = hist.get(str(gain), 0)+1
        if best is None or gain < best[0]:
            best = (gain, a)
        if worst is None or gain > worst[0]:
            worst = (gain, a)
    return dict(subsets=count, full_rank=sum(hist.values()), best=best, worst=worst,
                gains=hist, all_gain=float(np.linalg.norm(DOUBLE @ bridge(range(16)), axis=1).max()),
                missing={key:missing_rank(np.r_[OBS, S[list(a)]])
                         for key, a in {"equal":(), "deficient":range(10),
                                        "chosen":best[1],"all":range(16)}.items()})


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
