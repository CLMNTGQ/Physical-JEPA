"""Exact algebra for reference-information.md. Requires SymPy, uses no data."""

from itertools import product

from sympy import Integer, Matrix, Rational, diag, expand, eye, sqrt, symbols


def average(expr, *signs):
    """Integrate over independent, symmetric signs."""
    for sign in signs:
        expr = (expr.subs(sign, 1) + expr.subs(sign, -1)) / 2
    return expand(expr)


def verify():
    h, t, s, c = symbols("H T S c")
    r, lam, kap = symbols("r lambda kappa", positive=True)
    names = ("F", "U", "V", "FU", "FV", "UV", "FUV", "Y", "YU", "YV", "YUV")
    size = len(names)
    total = Integer(0)
    pred = Matrix.zeros(size, 1)
    gram = Matrix.zeros(size)
    for y, u, v in product((-1, 0, 1), (-1, 1), (-1, 1)):
        py = (1 + c * r * h) / 4 if y else (1 - c * r * h) / 2
        prob = py * (1 + u * c * lam * t) * (1 + v * kap * s) / 4
        f = 2 * y**2 - 1
        g = sqrt(2) * y
        basis = Matrix([f, u, v, f*u, f*v, u*v, f*u*v, g, g*u, g*v, g*u*v])
        total += prob
        pred += prob * basis
        gram += average(prob, h, t, s, c) * basis * basis.T

    assert expand(total) == 1
    assert gram == eye(size)
    pred = pred.applyfunc(expand)
    assert pred.applyfunc(lambda z: average(z, h, t, s, c)) == Matrix.zeros(size, 1)

    action = (pred.subs(c, 1) - pred.subs(c, -1)) / 2

    def residual(vector, *hidden):
        return vector.applyfunc(lambda z: expand(z - average(z, *hidden)))

    coefficients = dict(F=r, U=lam, V=kap, FU=r*lam, FV=r*kap,
                        UV=lam*kap, FUV=r*lam*kap)
    scores = {
        "prediction": (pred, set(coefficients)),
        "action": (action, {"F", "U", "FV", "UV"}),
        "reference": (residual(pred, h, s), {"F", "V", "FU", "FV", "UV", "FUV"}),
        "joint": (residual(action, h, s), {"F", "FV", "UV"}),
        "outer deletion": (residual(action, h), {"F", "FV"}),
    }
    for name, (vector, active) in scores.items():
        moments = (vector * vector.T).applyfunc(lambda z: average(z, h, t, s, c))
        expected = diag(*(coefficients[n]**2 if n in active else 0 for n in names))
        assert moments == expected, name

    # Product of three independent error signs. This verifies the parity mean.
    reliabilities = symbols("rho00 rho01 rho10")
    mean = Integer(0)
    for signs in product((-1, 1), repeat=3):
        mass = Integer(1)
        for error, reliability in zip(signs, reliabilities):
            mass *= (1 + error * reliability) / 2
        mean += mass * signs[0] * signs[1] * signs[2]
    assert expand(mean) == reliabilities[0] * reliabilities[1] * reliabilities[2]

    # The L/R pair in the hard-stop example has opposite cost gaps.
    gaps = [gain * (1 - 3 * gain) for gain in (Rational(1, 4), Rational(1, 2))]
    assert gaps == [Rational(1, 16), -Rational(1, 4)]
    assert min(gaps[0], -gaps[1]) / 2 == Rational(1, 32)
    print("Verified basis, four score matrices, outer deletion, parity and L/R regret.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all identity checks execute.")
    verify()
