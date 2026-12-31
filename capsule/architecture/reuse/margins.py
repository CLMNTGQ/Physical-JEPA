"""Loss identities and sharp tie distances on a common centered response table."""
from itertools import product
import json

import numpy as np

from packets import (CAL, CONSTANTS, HERE, ONE, PARITY, bank, choice, ids, load,
                     losses, mates, rectangles)
from evaluate import grid
from writers import average, center_supports


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def margins(c, policy):
    """Uniform prefixes, one opposite policy fixed. Costs are conditional MSE."""
    w = np.full(len(c), 1./len(c))
    m = c[:, 0]-c[:, 1]
    a = choice(policy)
    if (a == 2).any():
        raise ValueError("the margin compares the two single signs")
    risk = lambda v: float(w @ c[np.arange(len(c)), v])
    incurred = risk(a)
    best = risk(c.argmin(1))
    fixed = min(risk(0), risk(1))
    one = min(risk(choice(v)) for v in ONE)
    correlation = max(abs(float((w*m) @ (2*choice(v)-1))) for v in ONE)
    gain = .5*(w @ np.abs(m)-abs(w @ m))
    regret = float((w*np.abs(m)) @ (a != c.argmin(1)))
    np.testing.assert_allclose([fixed-best, one-best, incurred-best],
                               [gain, .5*(w @ np.abs(m)-correlation), regret], atol=1e-12)
    return dict(margins=m.tolist(), best=best, one=one, fixed=fixed, selected=incurred,
                regret=regret, incorrect=int(np.count_nonzero((a != c.argmin(1)) & (m != 0))))


def conditional(e, pair):
    blocks = losses(e)[0]
    a, b = map(choice, pair)
    i = np.arange(16)
    # Every active prefix has eight opposite prefixes in this experiment.
    left = np.stack([blocks[:, i, x, b].sum(axis=1)/8 for x in (0, 1)], axis=1)
    right = np.stack([blocks[i, :, a, x].sum(axis=0)/8 for x in (0, 1)], axis=1)
    return dict(body=margins(left, pair[0]), support=margins(right, pair[1]))


def operator(data, pair):
    perms = []
    for a, b, _ in data:
        i, j = ids(a), ids(b)
        perms.append((np.searchsorted(i, mates(pair[0])[i]), np.searchsorted(j, mates(pair[1])[j])))

    def apply(t):
        return np.stack([average(x, u, v) for x, (u, v) in zip(t, perms, strict=True)])
    return apply


def distance(t, p, q):
    """Signed distances, positive when p wins. Norms use RMS per table entry."""
    x, y = p(t), q(t)
    common = q(x)
    np.testing.assert_allclose(p(y), common, atol=1e-13)
    u, v = x-common, y-common
    a, b = rms(u), rms(v)
    gap = a*a-b*b
    np.testing.assert_allclose(gap, rms(t-y)**2-rms(t-x)**2, atol=1e-12)
    radius = (a-b)/np.sqrt(2.)
    norm = np.hypot(a, b)
    frozen = gap/(2*norm) if norm else 0.
    # Construct nearest ties by matching both norms, and by projecting onto
    # the fixed-forecast bisector. Handle a zero direction by basis search.
    if norm:
        def direction(z, length, op):
            if length:
                return z/length
            for index in range(t.size):
                probe = np.zeros_like(t)
                probe.flat[index] = 1.
                probe -= probe.mean(axis=2, keepdims=True)
                w = op(probe)-q(p(probe))
                if rms(w) > 1e-12:
                    return w/rms(w)
            raise ValueError("no exclusive direction")

        change = (a-b)*.5*(direction(v, b, q)-direction(u, a, p))
        shifted = t+change
        bisector = t-frozen*(x-y)/norm
        np.testing.assert_allclose([rms(change), rms(bisector-t), rms(shifted-p(shifted)), rms(bisector-x)],
                                   [abs(radius), abs(frozen), rms(shifted-q(shifted)), rms(bisector-y)],
                                   atol=1e-12)
    return dict(advantage_mse=float(gap), a=a, b=b, projected_radius=float(radius),
                frozen_radius=float(frozen), rival_signed_rmse=np.sqrt(2.)*rms(t-y))


def report(tables, settings, orientation, pair):
    data = [(a, b, dict(scalar=np.concatenate(
            [tables[key]["scalar"][np.ix_(ids(a), ids(b))] for key in settings], axis=2)))
            for a, b in rectangles(orientation)]
    t = np.stack([center_supports(f["scalar"]) for _, _, f in data])
    p = operator(data, pair)
    checks = {}
    for rival in product(CONSTANTS+[PARITY], repeat=2):
        checks[str(rival)] = distance(t, p, operator(data, rival))
    costs = conditional(bank(data), pair)
    for role in costs.values():
        np.testing.assert_allclose(role["selected"], rms(t-p(t))**2, atol=1e-12)
    return dict(conditional=costs, signed_rmse=np.sqrt(2.)*rms(t-p(t)), rivals=checks)


def run():
    tables, _ = grid(load())
    result = {}
    sealed = json.loads((HERE/"sealed.json").read_text())
    for name in ("primary", "reverse"):
        item = sealed[name]
        pair = item["policies"]["one"]["rules"]
        o = item["train_xor"]
        result[name] = dict(calibration=report(tables, CAL, o, pair),
                            pooled=report(tables, list(tables), 1-o, pair),
                            cells=[dict(radius=r, index=k, **report(tables, [(r, k)], 1-o, pair))
                                   for r, k in tables])
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
