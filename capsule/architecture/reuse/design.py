"""What can be identified on the parity split? Algebra only, no observations."""
from itertools import product
import json

import numpy as np
from scipy.linalg import qr

from basis import monomials
from opening import dictionary

MASK = 30  # first four of five packet signs
Z = np.array(list(product((-1, 1), repeat=5)), dtype=float)


def indices(keys):
    return [0]+[sum(1 << (4-i) for i in m) for m in keys]


def matrix(labels):
    return np.column_stack([np.prod(Z[:, [i for i in range(5) if z & (16 >> i)]], axis=1)
                            for z in labels])


def analyze(body, support):
    b, s = indices(body), indices(support)
    labels = list(product(b, s))
    positions = {t: i for i, t in enumerate(labels)}
    paired = []
    for i, (x, y) in enumerate(labels):
        j = positions.get((x ^ MASK, y ^ MASK), -1)
        if i < j:
            paired.append((i, j))
    m = np.kron(matrix(b), matrix(s))
    parity = Z[:, :4].prod(1)
    same = np.outer(parity, parity).ravel() == 1
    held = np.flatnonzero(~same)
    left, right = np.array(paired).T
    # Aliased columns agree on calibration and disagree on the rest.
    np.testing.assert_array_equal(m[same][:, left], m[same][:, right])
    np.testing.assert_array_equal(m[held][:, left], -m[held][:, right])
    full = m[held][:, left]
    np.testing.assert_array_equal(full.T @ full, 512*np.eye(len(left)))
    # Choose additional packet pairs by design values only. These rows
    # would be removed from testing in a prospective experiment.
    _, _, pivots = qr(full.T, pivoting=True, mode="economic")
    chosen = held[pivots[:len(left)]]
    extended = np.concatenate((m[same], m[chosen]))
    before = np.linalg.matrix_rank(m[same])
    singular = np.linalg.svd(extended, compute_uv=False)
    if before+len(chosen) != len(labels) or singular[-1] < 1e-8:
        raise ArithmeticError("rank mismatch")
    return dict(columns=len(labels), observed_rank=int(before), missing=len(chosen),
                augmented_rank=int(np.linalg.matrix_rank(extended)),
                augmented_condition=float(singular[0]/singular[-1]),
                smallest_singular=float(singular[-1]), remaining_pairs=len(held)-len(chosen),
                proposed_extra_pairs=[[int(i//32), int(i%32)] for i in chosen])


def run():
    base = monomials(5, 2)
    full = monomials(5, 3)
    return dict(quadratic=analyze(base, base),
                compiled=analyze(base, dictionary(6, (0, 4, 5))),
                cubic=analyze(full, full))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
