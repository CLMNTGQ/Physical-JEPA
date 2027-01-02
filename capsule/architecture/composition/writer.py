"""Learn two local three-bit messages from a grid of calibration interactions."""
from itertools import combinations

import numpy as np

ALL = np.arange(16)
PILOT = np.array([0, 1, 2, 4, 8, 15])
FIXED = np.setdiff1d(ALL, PILOT)
PAIRS = np.array(list(combinations(range(6), 2)))
KNOTS = np.array([-1., 0., 1.])
TOL = 1.e-9

# Profiles and masks use conventional binary notation, most significant bit first.
FEATURES = np.array([[(v & m).bit_count() % 2 for m in range(16)] for v in range(16)])
TRIPLES = np.array(list(combinations(range(1, 16), 3)))
MAPPING = FEATURES[:, TRIPLES].transpose(1, 0, 2) @ np.array([1, 2, 4])
BASIS = TRIPLES[(MAPPING == 0).sum(1) == 2]
CODES = FEATURES[:, BASIS].transpose(1, 0, 2) @ np.array([1, 2, 4])
GROUP = (CODES[:, 1:] == 0).argmax(1)+1
DELETIONS = np.flatnonzero(np.isin(BASIS, [1, 2, 4, 8]).all(1))
ALL_FEATURES = np.flatnonzero(np.bitwise_or.reduce(BASIS, axis=1) == 15)


def integers(a, high):
    a = np.asarray(a)
    if a.dtype.kind not in 'ui' or np.any(a < 0) or np.any(a >= high):
        raise ValueError("out-of-range integer")
    return a


def seal(profiles, index):
    """Only one local input and one frozen triple index enter the writer."""
    index = integers(index, len(BASIS))
    if index.ndim:
        raise ValueError("one index per role")
    profiles = integers(profiles, 16)
    return (FEATURES[profiles][..., BASIS[index]] @ np.array([1, 2, 4])).astype(np.uint8)


def unpack(packet):
    if np.asarray(packet).dtype != np.uint8:
        raise ValueError("padded bytes expected")
    return ((integers(packet, 8)[..., None] >> np.arange(3)) & 1).astype(float)


def center(y):
    """Remove arbitrary object terms at each knot."""
    z = y-y.mean(2, keepdims=True)
    return z-z.mean(1, keepdims=True)


def unfold(y, role):
    return np.moveaxis(y, role+1, 0).reshape(y.shape[role+1], -1)


def profile_distances(y, role):
    """Maximum double change for each unordered pair on this role."""
    a = np.moveaxis(y, role+1, 0)
    i, j = np.triu_indices(len(a), 1)
    d = a[i]-a[j]
    return np.linalg.norm(d[:, :, :, None]-d[:, :, None, :], axis=-1).max((1, 2, 3))


def extend(group):
    """Add the lowest representatives of two unseen groups, without outcomes."""
    if not 1 <= group <= 15:
        raise ValueError("invalid grouping")
    missing = [v for v in range(16) if v < (v ^ group)
               and v not in PILOT and (v ^ group) not in PILOT]
    if len(missing) != 3:
        raise ArithmeticError("expected five observed classes")
    return np.r_[PILOT, missing[:2]]


def design(y, eps):
    if y.shape[:3] != (3, 6, 6) or not np.isfinite(y).all() or eps < 0:
        raise ValueError("invalid pilot grid")
    dist = np.stack([profile_distances(y, r) for r in range(2)])
    pick = (dist <= dist.min(1, keepdims=True)+TOL).argmax(1)
    groups = np.bitwise_xor.reduce(PILOT[PAIRS[pick]], axis=1)
    return dict(distances=dist, pilot_allowed=dist <= 4*eps+TOL,
                group=groups, train=np.stack([extend(g) for g in groups]))


def residuals(profiles, data):
    """All 420 empirical distances to the centered feature spaces."""
    z = FEATURES[profiles][:, BASIS].transpose(1, 0, 2).astype(float)
    z -= z.mean(1, keepdims=True)
    coeff = np.linalg.pinv(z) @ data
    return np.linalg.norm(data-z@coeff, axis=(1, 2))


def choose(cost, idx):
    sub = cost[idx]
    return int(idx[np.flatnonzero(sub <= sub.min()+TOL)[0]])


def learn(plan, y, eps):
    if (y.shape[:3] != (3, 8, 8) or not np.isfinite(y).all()
            or not np.isfinite(eps) or eps < 0):
        raise ValueError("invalid calibration design")
    z = center(y)
    cost = np.stack([residuals(x, unfold(z, r)) for r, x in enumerate(plan["train"])])
    eligible = cost <= eps*np.sqrt(np.prod(y.shape[:3]))+TOL
    primary, canonical, free, drop = [], [], [], []
    for c, g in zip(cost, plan["group"]):
        idx = np.flatnonzero(GROUP == g)
        primary.append(choose(c, idx))
        canonical.append(idx[0])
        free.append(choose(c, np.arange(len(BASIS))))
        drop.append(choose(c, DELETIONS))
    unique = bool(np.all(eligible.sum(1) == 1))
    certified = unique and np.array_equal(eligible.argmax(1), primary)
    return dict(cost=cost, eligible=eligible, unique=unique, certified=certified,
                primary=np.array(primary), canonical=np.array(canonical),
                free=np.array(free), deletion=np.array(drop))


def fit(train_packets, y):
    """Minimum-norm mixed coefficients, no additive terms at opening."""
    x = unpack(train_packets)
    pinv = np.linalg.pinv(x-x.mean(1, keepdims=True))
    return np.einsum("ai,qijd,bj->qabd", pinv[0], center(y), pinv[1], optimize=True)


def table(train_packets, y):
    """Diagnostic lookup. Code zero is the reference on each side."""
    if not (train_packets[:, 0] == 0).all():
        raise ValueError("zero reference missing")
    g = (np.arange(8)[None, :, None] == train_packets[:, None, :]).astype(float)
    exists = g.sum(2) > 0
    g /= np.maximum(1., g.sum(2, keepdims=True))
    z = np.einsum("ai,qijd,bj->qabd", g[0], y, g[1], optimize=True)
    anchored = z-z[:, :1]-z[:, :, :1]+z[:, :1, :1]
    return anchored*(exists[0][:, None] & exists[1][None, :])[None, ..., None], exists


def read(body, support, commands, kernel):
    """Cartesian product. Only sealed packets, commands and shared coefficients."""
    x, u = unpack(body), unpack(support)
    q = np.asarray(commands)
    if q.ndim != 1 or not np.isfinite(q).all() or np.any(abs(q) > 1):
        raise ValueError("commands must be inside [-1,1]")
    weights = np.stack([np.maximum(-q, 0), 1-abs(q), np.maximum(q, 0)], axis=1)
    if kernel.shape[1:3] == (8, 8):
        x, u = np.eye(8)[body], np.eye(8)[support]
    return np.einsum("qk,ia,kabd,jb->qijd", weights, x, kernel, u, optimize=True)


def error_bounds(train_packets, new_packets, eps):
    """L1 amplification for held responses, support effects and double changes."""
    x, fresh = unpack(train_packets), unpack(new_packets)
    h = x-x.mean(1, keepdims=True)
    if np.any(np.linalg.matrix_rank(h) != 3):
        raise ValueError("feature span not excited")
    coeff = fresh @ np.linalg.pinv(h)
    single = np.abs(coeff).sum(-1).max(1)
    diff = np.abs(coeff[:, :, None]-coeff[:, None, :]).sum(-1).max((1, 2))
    return eps*np.array([single.prod(), single[0]*diff[1], diff.prod()])
