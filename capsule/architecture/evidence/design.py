"""Fixed geometry of the constructed sign cubes. No response is used here."""
from itertools import product, combinations

import numpy as np
from scipy.linalg import qr


def mono(n, maximum):
    return [cols for d in range(maximum+1) for cols in combinations(range(n), d)]


def chars(x, keys):
    return np.stack([np.prod(x[..., k], axis=-1) for k in keys], axis=-1)


Z = np.array(list(product((-1., 1.), repeat=5)))
PARITY = Z.prod(1)
X, Y = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
EQUAL = PARITY[:, None] == PARITY[None, :]
OBS = np.column_stack((X[EQUAL], Y[EQUAL]))
KNOTS = np.array([-1., 0., 1.])
COMMANDS = np.array([-.5, .5])
CHECKS = np.array([-.25, .25])
RADIUS = .28
TERMS = [x+tuple(i+5 for i in y) for x in mono(5, 4) for y in mono(5, 4)
         if len(x)+len(y) <= 4]
LEFT = np.array([sum(j < 5 for j in c) for c in TERMS])
RIGHT = np.array(list(map(len, TERMS)))-LEFT
QUAD = (LEFT <= 2) & (RIGHT <= 2)
CORE = QUAD & (LEFT+RIGHT < 4)
R = [k for k in combinations(range(5), 2) if k != (0, 4)]
HIGH = chars(Z, R)
LOW = HIGH*PARITY[:, None]
BLIND = np.array([TERMS.index((4,)+tuple(i+5 for i in range(5) if i not in k)) for k in R])
ALL_PAIRS = np.column_stack((X.ravel(), Y.ravel()))
PHI = chars(np.column_stack((Z[ALL_PAIRS[:, 0]], Z[ALL_PAIRS[:, 1]])), TERMS).reshape(32, 32, -1)
ROWS = PHI[EQUAL]
BODY = np.array(list(combinations(range(16), 2)))
SUPPORT = np.array(list(combinations(range(8), 2)))


def gamma(q):
    return 1+.5*np.asarray(q, dtype=float)


def lagrange(q):
    q = np.asarray(q, dtype=float)
    if not np.all(np.isfinite(q) & (np.abs(q) <= 1)):
        raise ValueError("use finite normalized commands in [-1,1]")
    return np.stack((q*(q-1)/2, 1-q*q, q*(q+1)/2), axis=-1)


def paired(body, support):
    return np.column_stack((body, support)).astype(int)


def unpack_coords(pairs):
    p = np.asarray(pairs)
    if p.ndim != 2 or p.shape[1] != 2 or p.dtype.kind not in "iu" or not np.all((0 <= p) & (p < 32)):
        raise ValueError("expected a list of packet index pairs")
    return p[:, 0], p[:, 1]


def directions(pairs):
    i, j = unpack_coords(pairs)
    if EQUAL[i, j].any():
        raise ValueError("only opposite parity reveals additional directions")
    return Z[i, 4, None]*LOW[j]


def panel():
    """Choose supports first. Observe a full body rectangle only at scoring."""
    rng = np.random.default_rng(8327)
    for attempt in range(1, 1001):
        pool, validation, score, contrast = [], [], [], []
        for sign in (-1, 1):
            supports = rng.permutation(np.flatnonzero(PARITY == sign))
            bodies = np.flatnonzero(PARITY != sign)
            pool.extend([(bodies[i], j) for i, j in enumerate(supports[:6])])
            validation.extend([(bodies[i], j) for i, j in enumerate(supports[6:8])])
            score.extend(product(bodies, supports[8:]))
            v = LOW[supports[8:]]
            contrast.append(v-v.mean(0))
        v = directions(pool)
        if np.linalg.matrix_rank(v) == 9 and np.linalg.matrix_rank(np.vstack(contrast)) == 9:
            break
    else:
        raise ArithmeticError("no valid design")
    _, _, pivots = qr(v.T, mode="economic", pivoting=True)
    anchors = np.array(pool)[pivots[:9]]
    j = anchors[0, 1]
    repeated = paired(np.flatnonzero(PARITY != PARITY[j])[:9], np.full(9, j))
    return dict(attempt=attempt, anchors=anchors, repeated=repeated, validation=np.array(validation),
                score=np.array(score))


def contrasts(t, double=False):
    """Input shape (commands, 256, ...). Keep each unordered difference once."""
    x = t.reshape((len(t), 2, 16, 8)+t.shape[2:])
    y = x[:, :, :, SUPPORT[:, 0]]-x[:, :, :, SUPPORT[:, 1]]
    if double:
        y = y[:, :, BODY[:, 0]]-y[:, :, BODY[:, 1]]
    return y.reshape((-1,)+t.shape[2:])


def select(coef):
    energy = np.sum(coef**2, axis=0)*(RIGHT > 0)
    optional = np.flatnonzero(~CORE)
    selected = CORE.copy()
    selected[optional[np.argsort(-energy[optional], kind="stable")[:99]]] = True
    return selected


def make_relu():
    rng = np.random.default_rng(8801)
    return rng.standard_normal((10, 254))/np.sqrt(10), rng.standard_normal(254)*.35


def relu(pairs):
    i, j = unpack_coords(pairs)
    w, b = make_relu()
    return np.column_stack((np.ones(len(i)), np.maximum(np.column_stack((Z[i], Z[j])) @ w+b, 0.)))


def fit(observed):
    """The only fitting input is three vectors of 512 admissible observations."""
    y = np.asarray(observed, dtype=float)
    if y.shape != (3, 512) or not np.isfinite(y).all():
        raise ValueError("three separate calibration tables required")
    c = y @ ROWS/len(ROWS)
    if np.max(np.abs(c @ ROWS.T-y)) > 1e-8:
        raise ValueError("observations violate the assumed degree restriction")
    fixed = QUAD.copy()
    fixed[np.flatnonzero((LEFT == 2) & (RIGHT == 0))[0]] = False
    banks = dict(fixed255=fixed, selected=select(c), relu=None)
    out = {}
    for name, mask in banks.items():
        a = relu(OBS) if mask is None else ROWS[:, mask]
        q, r = np.linalg.qr(a, mode="reduced")
        if np.min(np.abs(np.diag(r))) < 1e-9:
            raise ValueError("linear readout is not identified")
        weights = np.linalg.solve(r, q.T @ y.T).T
        out[name] = (mask, weights)
    out["quadratic"] = (QUAD, c[:, QUAD])
    out["full"] = (np.ones(len(TERMS), dtype=bool), c)
    return out


def predict(readers, pairs, commands):
    i, j = unpack_coords(pairs)
    phi, basis = PHI[i, j], lagrange(commands)
    return {key: (basis @ w) @ (relu(pairs) if m is None else phi[:, m]).T
            for key, (m, w) in readers.items()}


def loadings(pairs, commands):
    return -2*gamma(commands)[:, None, None]*directions(pairs)[None, :, :]
