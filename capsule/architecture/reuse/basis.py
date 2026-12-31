"""Exact monomial basis after disjoint conditional sign deletions."""
from itertools import combinations, product
from math import comb

import numpy as np

from routing import validate


def rank(bits, switches, degree):
    """Nonconstant dimension of the conditional-mean image."""
    if min(bits, switches, degree) < 0 or 2*switches > bits:
        raise ValueError("invalid feature budget")
    return sum(comb(switches, j)*3**j * comb(bits-2*switches, i)
               for j in range(min(switches, degree)+1)
               for i in range(min(bits-2*switches, degree-j)+1) if i+j)


def layout(d, rules):
    """Order the selectors first, then untouched inputs, then survivors."""
    used = set()
    for rule in rules:
        validate(d, rule)
        ids = set(rule)-{-1}
        if ids & used:
            raise ValueError("groups must be disjoint")
        used.update(ids)
    gates = [g for g in rules if g[0] >= 0]
    return gates, [i for i in range(d) if i not in used]


def monomials(d, degree):
    return [s for k in range(1, min(degree, d)+1) for s in combinations(range(d), k)]


def affine_basis(d, rules, degree=2, original=None, means=None):
    """Compile monomials under a product of local conditional laws.

    Each switch has a 2 by 2 table of omitted-sign means, indexed by
    [selector, survivor] in (-1,+1) order. Plain omissions have zero mean.
    Include the constant separately. Only the local moments are needed.
    """
    gates, free = layout(d, rules)
    k = len(gates)
    bits = d-len(rules)
    if bits < 1:
        raise ValueError("empty packet")
    if means is None:
        means = np.zeros((k, 2, 2))
    means = np.asarray(means, dtype=float)
    if means.shape != (k, 2, 2) or not np.all(np.abs(means) < 1):
        raise ValueError("need one full-support conditional law per switch")

    # Fourier expansion of the eight possible monomials *within* one gate.
    # This is local interpolation on four points, even for many switches.
    local = []
    selector = np.array([[-1., -1.], [1., 1.]])
    survivor = selector.T
    for j, (t, a, b) in enumerate(gates):
        z = k+len(free)+j
        chars = {(): np.ones((2, 2)), (j,): selector, (z,): survivor,
                 (j, z): selector*survivor}
        lookup = {}
        for flags in range(8):
            f = selector if flags & 1 else chars[()]
            if flags & 2:
                f = f*np.where(selector > 0, survivor, means[j])
            if flags & 4:
                f = f*np.where(selector < 0, survivor, means[j])
            # Only one candidate can be hidden for each (selector, survivor).
            lookup[flags] = [(frozenset(key), float((f*v).mean())) for key, v in chars.items()]
        local.append(lookup)

    # Each active gate contributes any of three nonconstant characters
    # at degree cost one. A remaining unmodified bit has one such character.
    atoms = [[(i,)] for i in range(k, k+len(free))]
    atoms += [[(j,), (bits-k+j,), (j, bits-k+j)] for j in range(k)]
    keys = sorted((tuple(sorted(v for part in factors for v in part))
                   for level in range(1, min(degree, len(atoms))+1)
                   for subset in combinations(atoms, level) for factors in product(*subset)),
                  key=lambda x: (len(x), x))
    if len(keys) != rank(bits, k, degree):
        raise AssertionError("incorrect rank")
    index = {x: j for j, x in enumerate(keys)}
    requested = monomials(d, degree) if original is None else original
    matrix = np.zeros((len(requested), len(keys)))
    shift = np.zeros(len(requested))
    for i, term in enumerate(requested):
        if any(t < 0 and a in term for t, a, _ in rules):
            continue
        base = frozenset(k+h for h, var in enumerate(free) if var in term)
        poly = {base: 1.}
        for j, gate in enumerate(gates):
            flags = sum(1 << v for v, var in enumerate(gate) if var in term)
            if flags:
                poly = {m | key: c*factor for m, c in poly.items()
                        for key, factor in local[j][flags] if factor}
        for monomial, factor in poly.items():
            if monomial:
                matrix[i, index[tuple(sorted(monomial))]] = factor
            else:
                shift[i] = factor
    return keys, matrix, shift


def compile_basis(d, rules, degree=2, original=None):
    keys, matrix, shift = affine_basis(d, rules, degree, original)
    if shift.any():
        raise AssertionError("fair signs should induce no offset")
    return keys, matrix
