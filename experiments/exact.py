"""Exact finite-law audit. Run from the repository root with Python and SymPy."""
from itertools import product, combinations
from math import prod
from sympy import Matrix, Rational as R, eye, symbols, expand, sqrt, zeros, real_root


def check():
    # Physical parity and 3 observed nuisance cues. Integrating out an edge
    # averages out parity H, even when the remaining two signs are known.
    signs = list(product((-1, 1), repeat=4))
    obs = list(product((-1, 0, 1), (-1, 1), (-1, 1), (-1, 1)))
    modes = [u for j in range(1, 5) for u in combinations(range(4), j)]
    r, s = R(1, 2), R(9, 10)
    t = symbols("t", nonnegative=True)
    def row(y, u, v1, v2):
        fields = (2*y*y-1, u, v1, v2)
        even = [prod(fields[j] for j in sub) for sub in modes]
        return even + [sqrt(2)*y*prod(fields[j] for j in sub)
                       for sub in [()] + [m for m in modes if 0 not in m]]
    B = Matrix([row(*o) for o in obs])

    def conditional(c, rec, out):
        h, a, b, d = rec
        y, u, v, w = out
        py = (1+c*r*h)/4 if y else (1-c*r*h)/2
        return py*(1+u*c*s*a)*(1+v*s*b)*(1+w*s*d)/8

    mean = []
    for c in (1, -1):
        law = Matrix([[conditional(c, rec, out) for out in obs] for rec in signs])
        assert all(sum(x) == 1 for x in law.tolist())
        mass = Matrix.ones(1, 16)*law/16
        assert mass*B == zeros(1, 23)
        assert B.T*Matrix.diag(*list(mass))*B == eye(23)
        mean.append(law*B)
    a, b = mean
    P, d = (a.T*a+b.T*b)/32, (a-b)/2

    # Integrate the joint law of two replicas directly. The second record
    # in a pair has fresh parity and fresh markers on the omitted edge.
    # For equal vs distinct records use two different conditional kernels.
    cross = zeros(23)
    for omitted in ((0, 2), (0, 3), (0,)):
        def transition(i, j, same_record):
            out = R(1)
            for k, (x, y) in enumerate(zip(i, j)):
                if not same_record and k in omitted:
                    out *= R(1, 2)
                elif k == 0:
                    out *= int(x == y)
                else:
                    out *= (1+t*x*y)/2
            return expand(out)
        kernels = []
        for same in (True, False):
            K = Matrix([[transition(i, j, same) for j in signs] for i in signs])
            assert all(expand(sum(row)) == 1 for row in K.tolist())
            kernels.append(K)
        cross += d.T*(kernels[0]-kernels[1])*d/48
    cross = cross.applyfunc(expand)
    assert cross.is_diagonal() and P.is_diagonal()
    for j, sub in enumerate(modes):
        physical = 0 in sub
        degree = len(sub)-int(physical)
        b2 = r**(2*int(physical)) * s**(2*degree)
        hits = 1 if physical else R(len(set(sub) & {2, 3}), 3)
        odd = len(set(sub) & {0, 1}) % 2
        assert P[j, j] == b2
        assert cross[j, j] == odd*hits*b2*t**degree
    assert P[15:, 15:] == cross[15:, 15:] == zeros(8)
    scores = (P+13*cross).diagonal()
    f, triple = modes.index((0,)), modes.index((1, 2, 3))
    gap = expand(scores[f]-scores[triple])
    root3 = gap.subs(t, 0)/(-gap.coeff(t, 3))
    assert 0 < root3 < 1 and expand(gap.subs(t, real_root(root3, 3))) == 0
    rest = [score for j, score in enumerate(scores) if j not in (f, triple)]
    # All coefficients are nonnegative, so checking t=1 is sufficient.
    assert all(all(score.coeff(t, j) >= 0 for j in range(4)) for score in rest)
    assert min(scores[f]-score.subs(t, 1) for score in rest) == R(1, 1250)
    assert sum(1 for x in P.diagonal() if x >= r*r) == 8
    for v, width in [(0, 1), (R(4, 5), 1), (R(9, 10), 2), (1, 2)]:
        assert sum(1 for x in scores if x.subs(t, v) >= scores[f]) == width
    print("All 23 directions verified. Physical minus triple =", gap)
    print("Critical retention cubed =", root3, "critical retention =", float(root3)**(1/3))
    print("Nearest other competitor at t=1 trails F by 1/1250.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O.")
    check()
