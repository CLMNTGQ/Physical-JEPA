"""Choose which axis to delete, including the cost of protecting a selector.

Rows of the tensor must follow the binary order (-1, +1)^d. A rule (t,a,b)
deletes a for selector -1 and b for +1. (-1,a,a) is a constant deletion.
A rule is global configuration, never part of a single object's evidence.
"""
from functools import lru_cache
from itertools import permutations

import numpy as np


@lru_cache(maxsize=12)
def rules(d):
    if d < 2:
        raise ValueError("two or more signs required")
    return tuple([(-1, a, a) for a in range(d)] + list(permutations(range(d), 3)))


def validate(d, rule):
    t, a, b = rule
    if not (0 <= a < d and 0 <= b < d and
            ((t == -1 and a == b) or (0 <= t < d and len({t, a, b}) == 3))):
        raise ValueError("a selector must survive both deletions")


def mate(d, rule):
    validate(d, rule)
    t, a, b = rule
    i = np.arange(2**d)
    drop = a if t < 0 else np.where((i >> (d-1-t)) & 1, b, a)
    return i ^ (1 << (d-1-drop))


def order(d, rule, positive):
    """Protected selector, untouched signs, then whichever candidate survived."""
    t, a, b = rule
    if t < 0:
        return [i for i in range(d) if i != a]
    return [t] + [i for i in range(d) if i not in (t, a, b)] + [a if positive else b]


def seal(signs, rule):
    """Emit the protected selector, unmodified signs and survivor, low bit first."""
    signs = np.asarray(signs)
    if signs.ndim != 1 or not np.isin(signs, (-1, 1)).all():
        raise ValueError("expected one object")
    validate(len(signs), rule)
    remaining = order(len(signs), rule, signs[rule[0]] > 0)
    return np.packbits(signs[remaining] > 0, bitorder="little").tobytes()


def decode(packet, d, rule):
    validate(d, rule)
    if not isinstance(packet, bytes) or len(packet) != (d+6)//8:
        raise ValueError("wrong packet length")
    bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8), bitorder="little")
    if bits[d-1:].any():
        raise ValueError("nonzero padding")
    t, a, b = rule
    drop = a if t < 0 or not bits[0] else b
    keep = order(d, rule, bits[0])
    lo = int(bits[:d-1] @ (1 << (d-1-np.array(keep))))
    return lo, lo + (1 << (d-1-drop))


def energies(tensor):
    """Return e[a] and g[a,t] from the energy of each possible deletion."""
    x = np.asarray(tensor, dtype=float)
    n = len(x)
    d = n.bit_length()-1
    if n != 1 << d or not np.isfinite(x).all():
        raise ValueError("a complete finite cube is required")
    x = x.reshape(n, -1)
    i = np.arange(n)
    flips = 1 << np.arange(d-1, -1, -1)
    signs = 2*((i[None, :] & flips[:, None]) > 0).astype(float)-1
    energy = np.array([np.mean(((x-x[i ^ v])*.5)**2, axis=1) for v in flips])
    return energy.mean(1), energy @ signs.T / n


def costs(e, g):
    """One exact cost per distinct conditional deletion, up to float arithmetic."""
    return np.array([e[a] if t < 0 else .5*(e[a]-g[a, t]+e[b]+g[b, t])
                     for t, a, b in rules(len(e))])


def optimum(e, g):
    """O(d squared) after e and g. A fixed deletion is preferred on ties."""
    best = int(np.argmin(e))
    answer = (float(e[best]), (-1, best, best))
    for t in range(len(e)):
        lo, hi = e-g[:, t], e+g[:, t]
        lo[t] = hi[t] = np.inf
        a, b = int(lo.argmin()), int(hi.argmin())
        if a != b:
            answer = min(answer, (float(.5*(lo[a]+hi[b])), (t, a, b)))
    return answer


def joint_costs(t):
    """All squared projection residuals on a pair of small uniform cubes."""
    n, m, d = t.shape
    if n != m or n not in (4, 8, 16, 32, 64):
        raise ValueError("enumerate only two to six signs")
    width = n.bit_length()-1
    indices = np.array([mate(width, rule) for rule in rules(width)])
    projected = .5*(t[None, ...]+t[indices])
    row = ((t[None, ...]-projected)**2).mean((1, 2, 3))
    # For each projected table, the Gram matrix contains all column distances.
    z = projected.transpose(0, 2, 1, 3).reshape(len(indices), n, n*d)
    gram = z @ z.transpose(0, 2, 1)
    trace = np.trace(gram, axis1=1, axis2=2)
    corr = gram[:, np.arange(n)[None, :], indices].sum(-1)
    return row[:, None] + np.maximum(0., trace[:, None]-corr) / (2*n*m*d)
