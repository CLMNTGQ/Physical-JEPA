"""Static checks of the capacity derivation and paired loss. No sampled data."""

from fractions import Fraction
from itertools import combinations, product
from math import comb, prod

import numpy as np
from sympy import Matrix, Rational, diff, expand, eye, symbols

from paired_objective import fit_whitener, loss_and_gradients, orthonormalize


def subsets(n):
    for size in range(n + 1):
        yield from combinations(range(n), size)


def nuisance_table(p, markers, s, deletion):
    """Exact scores of pure nuisance products for a common amplitude."""
    for action in subsets(p):
        for session in subsets(len(markers)):
            degree = len(action) + len(session)
            if not degree:
                continue
            lost = set().union(*(markers[j] for j in session))
            h = sum((deletion[i] for i in lost), Fraction(0))
            b2 = s ** (2 * degree)
            odd = len(action) % 2
            yield b2, b2 * odd, b2 * h, b2 * odd * h


def check_capacity():
    # The diagonal powers are rational. Count every product, including ties.
    s, r = Fraction(2, 3), Fraction(1, 3)
    assert s**3 < r < s**2
    for p, q in ((1, 1), (2, 3), (3, 2)):
        rows = list(nuisance_table(p, [{0}] * q, s, (1, 0, 0)))
        assert len(rows) == 2**(p + q) - 1
        counts = [sum(w > r**2 for w in column) for column in zip(*rows)]
        assert counts == [p+q+comb(p+q, 2), p+p*q, q+comb(q, 2)+p*q, p*q]
        assert all(w != r**2 for row in rows for w in row)
        threshold = s**2 / r**2 - 1
        for gamma, count in ((threshold, p*q + p + q), (threshold + 1, p*q)):
            assert sum(b2 + gamma*x >= (1 + gamma)*r**2
                       for b2, _, _, x in rows) == count
    tie = list(nuisance_table(1, [{0}], s, (1, 0, 0)))
    assert sum(row[3] == (s*s)**2 for row in tie) == 1
    # Uniform deletion and two distinct markers. Both pairwise products
    # lose but the triple product outranks the useful mode.
    s, r = Fraction(9, 10), Fraction(1, 2)
    rows = list(nuisance_table(1, [{0}, {1}], s, (Fraction(1, 3),) * 3))
    assert sorted(row[3] for row in rows if row[3]) == [s**4/3, s**4/3, 2*s**6/3]
    assert s**4/3 < r**2 < 2*s**6/3

    # Exact transition from ordinary prediction to the paired loss.
    threshold = max((b2-r**2)/(r**2-x) for b2, _, _, x in rows if x < r**2)
    assert threshold == Fraction(4061, 313)

    def deficits(gamma):
        return [(1+gamma)*r**2 - b2 - gamma*x for b2, _, _, x in rows]

    assert sum(d <= 0 for d in deficits(0)) == 7
    assert sum(d == 0 for d in deficits(threshold)) == 2
    assert sum(d < 0 for d in deficits(threshold)) == 1
    assert sum(d <= 0 for d in deficits(13)) == 1
    assert min(d for d in deficits(13) if d > 0) == Fraction(1, 1250)

    # Check the posterior cost and excess regret for a sign error rate t.
    delta, rho, t = symbols("delta rho t")
    expected = (1 + rho)/2 * (Rational(1, 2) + delta)
    expected += (1 - rho)/2 * (Rational(1, 2) - delta)
    assert expand(expected - (Rational(1, 2) + delta*rho)) == 0
    assert expand(2*delta*((1-rho)/2 + rho*t)
                  - (delta*(1-rho) + 2*delta*rho*t)) == 0


def check_three_cues():
    """Integrate the full even sector independently of the weight formula.

    The remaining eight directions are odd in Y, with conditional mean zero.
    Every edge deletion averages out H. The retained physical signs cannot
    affect this conditional average because the omitted sign is fair.
    """
    signs = list(product((-1, 1), repeat=4))
    modes = list(subsets(4))[1:]  # nonconstant products of F, U, V1 and V2
    basis = Matrix([[prod(o[i] for i in mode) for mode in modes] for o in signs])
    r, s = Rational(1, 2), Rational(9, 10)

    def forecasts(c):
        def mass(record, outcome):
            h, t, s1, s2 = record
            means = (c*r*h, c*s*t, s*s1, s*s2)
            return prod((1 + x*m)/2 for x, m in zip(outcome, means))

        law = Matrix([[mass(i, o) for o in signs] for i in signs])
        assert all(sum(row) == 1 for row in law.tolist())
        assert all(sum(col) == 1 for col in law.T.tolist())  # uniform pooled law
        return law * basis

    assert basis.T * basis == len(signs) * eye(len(modes))
    a, b = forecasts(1), forecasts(-1)
    pred = (a.T*a + b.T*b) / (2*len(signs))
    d = (a-b)/2
    joint = Matrix.zeros(len(modes))
    for retained in ((1, 3), (1, 2), (1, 2, 3)):
        def key(record):
            return tuple(record[j] for j in retained)

        reduced = Matrix([[
            Rational(2**len(retained), len(signs)) if key(i) == key(j) else 0
            for j in signs] for i in signs])
        centered = d - reduced*d
        joint += centered.T * centered / (3*len(signs))

    assert pred.is_diagonal() and joint.is_diagonal()
    useful = modes.index((0,))
    triple = modes.index((1, 2, 3))
    assert sum(1 for value in pred.diagonal() if value >= pred[useful, useful]) == 8
    for score in (joint, pred + 13*joint):
        assert {j for j, value in enumerate(score.diagonal())
                if value >= score[useful, useful]} == {useful, triple}
        assert score[triple, triple] > score[useful, useful]


def check_pair_identity():
    # A symbolic conditional law with two atoms of probability t and 1-t.
    t, g0, g1, d0, d1 = symbols("t g0 g1 d0 d1")
    dg, dd = g0 - g1, d0 - d1
    expected = 2*t*(1-t)*(dg**2/2 - dg*dd)

    def variance(x, y):
        return t*x**2 + (1-t)*y**2 - (t*x + (1-t)*y)**2

    assert expand(expected - variance(g0-d0, g1-d1) + variance(d0, d1)) == 0
    # Deliberately dependent copies change the target by their covariance.
    m2, cross, mu = symbols("m2 cross mu")
    assert expand((m2-cross) - ((m2-mu**2) - (cross-mu**2))) == 0


def check_gradients():
    # Fixed entries of a Hadamard matrix give centered orthogonal columns.
    # This fixture is algebraic, with axes (batch, record, plan, channel).
    x = np.array([[(-1)**((i & j).bit_count()) for j in (3, 1, 7)]
                  for i in range(8)], dtype=float).reshape(2, 2, 2, 3)
    frame = np.eye(3, 2)
    p = (np.arange(16, dtype=float).reshape(2, 2, 2, 2)**2 - 3) / 32
    gamma = Rational(5, 4)
    report = loss_and_gradients(p, x, frame, float(gamma))
    assert abs(report.paired_term) > 0
    assert np.linalg.norm(report.frame_gradient) > 0

    # Independently differentiate the unsimplified loss with three tangent
    # directions at the frame and one variable for every forecast entry.
    a, b, d = symbols("a b d")
    w = Matrix([[1, -a], [a, 1], [b, d]])
    pv = symbols("p:16")
    sub = dict(zip(pv, [Rational(float(v)) for v in p.flat]))
    sub.update({a: 0, b: 0, d: 0})
    loss = 0
    for batch in range(2):
        ps = [Matrix(pv[8*batch+2*j:8*batch+2*j+2]) for j in range(4)]
        zs = [w.T * Matrix(row) for row in x[batch].reshape(4, 3).astype(int).tolist()]
        for u, v in zip(ps, zs):
            loss += (u-v).dot(u-v) / 8

        def change(rows):
            return ((rows[0] - rows[1]) - (rows[2] - rows[3])) / 2

        u, v = change(ps), change(zs)
        loss += gamma * ((u-v).dot(u-v) - v.dot(v)) / 4

    np.testing.assert_allclose(float(loss.subs(sub)), report.loss, rtol=0, atol=1e-12)
    derivs = [float(diff(loss, z).subs(sub)) for z in (*pv, a, b, d)]
    np.testing.assert_allclose(derivs[:16], report.forecast_gradient.ravel(),
                               rtol=0, atol=1e-12)
    grad = report.frame_gradient
    np.testing.assert_allclose(derivs[16:], [grad[1, 0]-grad[0, 1], grad[2, 0], grad[2, 1]],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(frame.T @ grad + grad.T @ frame, 0, atol=1e-12)

    # Invariant to swapping records or relabeling both plans consistently.
    for axis in (1, 2):
        other = loss_and_gradients(np.flip(p, axis),
                                   np.flip(x, axis), frame, float(gamma))
        assert other.loss == report.loss
        np.testing.assert_allclose(other.frame_gradient, grad, atol=1e-12)
        np.testing.assert_allclose(other.forecast_gradient, np.flip(report.forecast_gradient, axis))
    exact = loss_and_gradients(x @ frame, x, frame, 0)
    assert exact.loss == 0 and not exact.forecast_gradient.any()
    w2 = orthonormalize([[1, 2], [3, 1], [1, 1]])
    np.testing.assert_allclose(w2.T @ w2, np.eye(2), atol=1e-12)
    rotated = np.array([[0, -1], [1, 0]], dtype=float)
    changed = loss_and_gradients(p @ rotated, x, frame @ rotated, float(gamma))
    assert changed.loss == report.loss
    np.testing.assert_allclose(changed.frame_gradient, grad @ rotated, atol=1e-12)

    raw = np.column_stack((x.reshape(8, 3), np.ones(8)))
    basis = fit_whitener(raw, 2).apply(raw)
    assert basis.shape == (8, 3)
    np.testing.assert_allclose(basis.T @ basis / 8, np.eye(3), atol=1e-12)
    with np.testing.assert_raises(ValueError):
        fit_whitener(raw, 4)
    with np.testing.assert_raises(ValueError):
        orthonormalize(np.ones((3, 2)))
    with np.testing.assert_raises(ValueError):
        loss_and_gradients(p, x, frame*0, 1)
    with np.testing.assert_raises(ValueError):
        loss_and_gradients(p, x, frame, -1)
    with np.testing.assert_raises(ValueError):
        loss_and_gradients(p[:, :1], x, frame, 1)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all identity checks execute.")
    check_capacity()
    check_three_cues()
    check_pair_identity()
    check_gradients()
    print("Verified width counts, three-cue spectra, paired identity, derivatives and constraints.")
