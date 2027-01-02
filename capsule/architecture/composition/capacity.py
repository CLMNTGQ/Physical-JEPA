"""Exact finite checks for the three-bit composition and its calibration designs."""
from itertools import combinations, permutations
import json

import numpy as np

from writer import (ALL, BASIS, CODES, DELETIONS, FEATURES, FIXED, GROUP, MAPPING,
                    PAIRS, PILOT, TRIPLES, extend, seal)

PLANTED = (3, 4, 8)


def determinant(a):
    """Integer Leibniz formula, with entries at most 16 and order at most 5."""
    n = a.shape[-1]
    if n > 5 or a.dtype != np.int64 or np.max(abs(a)) > 16:
        raise ValueError("outside validated integer bounds")
    result = np.zeros(a.shape[:-2], dtype=np.int64)
    for p in permutations(range(n)):
        inv = sum(p[i] > p[j] for i, j in combinations(range(n), 2))
        result += (-1)**inv*a[..., np.arange(n), list(p)].prod(-1)
    return result


def minors(profiles, ids):
    """Test intercept + three features and each possible extra feature."""
    triples = BASIS[ids]
    others = np.array([np.setdiff1d(ALL[1:], row) for row in triples])
    bank = np.column_stack((np.ones(len(profiles), np.int64), FEATURES[profiles, 1:]))
    gram = bank.T @ bank
    cols = np.ones((*others.shape, 5), np.int64)
    cols[..., 0], cols[..., 1:4], cols[..., 4] = 0, triples[:, None, :], others
    g = gram[cols[..., :, None], cols[..., None, :]]
    return determinant(g[:, 0, :4, :4]), determinant(g)


def proof():
    full, extra = minors(FIXED, np.arange(len(BASIS)))
    if not (np.all(full > 0) and np.all(extra > 0)):
        raise ArithmeticError("fixed design ambiguity")
    pair_mask = np.bitwise_xor.reduce(PILOT[PAIRS], axis=1)
    if sorted(pair_mask) != list(range(1, 16)):
        raise ArithmeticError("pilot difference coverage")
    adaptive = []
    for h in range(1, 16):
        ids = np.flatnonzero(GROUP == h)
        a = extend(h)
        p, _ = minors(PILOT, ids)
        b, c = minors(a, ids)
        if not (min(p) > 0 and min(b) > 0 and c.min() > 0):
            raise ArithmeticError("adaptive design ambiguity")
        adaptive.append(dict(group=h, added=a[6:].tolist(), triples=len(ids),
                             pilot_min=int(p.min()), basis_min=int(b.min()),
                             extra_min=int(c.min())))
    return dict(pilot_pairs=pair_mask.tolist(), adaptive=adaptive,
                fixed=FIXED.tolist(), fixed_min=int(full.min()),
                fixed_extra_min=int(extra.min()), all_extra=int(extra.size))


def ambiguity():
    """Two rank-three response laws on a fixed nine-profile calibration set."""
    # The unseen set includes the plane A=B=0. Outside it the sum of
    # characters for masks 1,5,9,13 vanishes, hence their bit sum equals 2.
    s = np.arange(4, 13)
    x = FEATURES[:, [1, 5, 9]].copy()
    z = FEATURES[:, [1, 5, 13]].copy()
    w = FEATURES[:, PLANTED]
    v = z.copy()
    v[:, 2] = 2-z.sum(1)
    a, b = x[:, None, :]*w[None, :, :], v[:, None, :]*w[None, :, :]
    if not np.array_equal(a[s], b[s]) or np.array_equal(a, b):
        raise ArithmeticError("invalid indistinguishable pair")
    # The support-only term 2*w can be included as an unknown main effect.
    delta = (a-b)[0, 13]-(a-b)[13, 13]-(a-b)[0, 0]+(a-b)[13, 0]
    if not np.any(delta):
        raise ArithmeticError("missing interaction witness")
    return dict(profiles=s.tolist(), first=[1, 5, 9], second=[1, 5, 13],
                same_calibration=bool(np.array_equal(a[s], b[s])),
                rectangle=[0, 13, 13, 0], difference=delta.tolist())


def partition_check():
    counts = np.array([len(np.unique(c)) for c in MAPPING])
    q = int(np.flatnonzero((BASIS == PLANTED).all(1))[0])
    z = FEATURES[:, PLANTED]
    p = z[:, None, :]*z[None, :, :]
    signatures = p-p[:, :1]-p[:1]+p[:1, :1]
    _, clusters = np.unique(signatures.reshape(16, -1), axis=0, return_inverse=True)
    truth = np.equal.outer(clusters, clusters)
    ok = [j for j, code in enumerate(MAPPING) if np.array_equal(np.equal.outer(code, code), truth)]
    if not np.array_equal(np.equal.outer(CODES[q], CODES[q]), truth):
        raise ArithmeticError("wrong grouping")
    witnesses = []
    for did in DELETIONS:
        packet = seal(ALL, did)
        i, j = np.argwhere(np.equal.outer(packet, packet) & ~truth)[0]
        k = int(np.argmax(np.linalg.norm(signatures[i]-signatures[j], axis=1)))
        witnesses.append(dict(masks=BASIS[did].tolist(), collision=[int(i), int(j)],
                              partner=[k, 0], forced_error=(signatures[i, k]-signatures[j, k]).tolist()))
    return dict(classes=int(len(np.unique(clusters))), profile_codes=CODES[q].tolist(),
                all_triples=len(TRIPLES), four_classes=int(sum(counts == 4)),
                eight_classes=int(sum(counts == 8)), same_partition=len(ok),
                distinct_partitions=len(np.unique(GROUP)), deletions=witnesses)


def target_order():
    """Two noncommutations, one due to offsets and one due to a curved target."""
    additive = np.array([[0, 1], [1, 2]])
    mixed = lambda y: int(y[0, 0]-y[0, 1]-y[1, 0]+y[1, 1])
    # Signs produce three pure interaction coordinates. A scalar squared sum
    # yields three additional orthogonal mixed products on the full product.
    z = 2*FEATURES[:, PLANTED]-1
    clean = z @ z.T
    curved = clean+clean**2
    centered = curved-curved.mean(0)-curved.mean(1)[:, None]+curved.mean()
    return dict(before=mixed(additive), after_square=mixed(additive**2),
                rank_before=int(np.linalg.matrix_rank(clean)),
                rank_after=int(np.linalg.matrix_rank(centered)))


def run():
    return dict(capacity=partition_check(), calibration=proof(),
                indistinguishable=ambiguity(), embedding=target_order())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
